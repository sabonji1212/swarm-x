import argparse
import io
import json
import math
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from isaacsim import SimulationApp


def _parse_initial_mode() -> str:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--mode", choices=["simple", "ultra"], default=None)
    args, _ = parser.parse_known_args()
    env_mode = os.environ.get("SWARMX_3D_MODE", "ultra").strip().lower()
    mode = (args.mode or env_mode or "ultra").lower()
    return "simple" if mode == "simple" else "ultra"


INITIAL_QUALITY_MODE = _parse_initial_mode()

simulation_app = SimulationApp(
    {
        "headless": False,
        "width": 1440 if INITIAL_QUALITY_MODE == "ultra" else 1280,
        "height": 900 if INITIAL_QUALITY_MODE == "ultra" else 720,
    }
)

import carb
import numpy as np
import omni.client
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt
from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid, VisualCuboid, VisualCylinder, VisualSphere
from isaacsim.core.utils.viewports import set_camera_view
from isaacsim.util.debug_draw import _debug_draw

try:
    from isaacsim.sensors.camera import Camera as IsaacCamera
except Exception:
    IsaacCamera = None

try:
    from isaacsim.storage.native import get_assets_root_path
except Exception:
    get_assets_root_path = None

try:
    from PIL import Image as PILImage
except Exception:
    PILImage = None

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

try:
    from assets.pbr_textures import ensure_pbr_textures
except Exception:
    ensure_pbr_textures = None


API_BASE = os.environ.get("SWARMX_BRIDGE_URL", "http://127.0.0.1:8000").rstrip("/")

COLOR_ROVER_SCOUT = np.array([0.20, 0.76, 0.98], dtype=np.float32)
COLOR_ROVER_MAPPER = np.array([0.66, 0.52, 0.98], dtype=np.float32)
COLOR_ROVER_MEDIC = np.array([0.16, 0.88, 0.58], dtype=np.float32)
COLOR_ROVER_BETA = np.array([0.98, 0.54, 0.20], dtype=np.float32)
COLOR_ROVER_RELAY = np.array([0.98, 0.76, 0.14], dtype=np.float32)
COLOR_ROVER_TELEOP = np.array([0.88, 0.97, 1.00], dtype=np.float32)
COLOR_ROVER_FAULT = np.array([0.98, 0.22, 0.32], dtype=np.float32)

COLOR_SURV_HIDDEN = np.array([0.30, 0.36, 0.38], dtype=np.float32)
COLOR_SURV_FOUND = np.array([0.14, 0.96, 0.54], dtype=np.float32)
COLOR_SURV_RESCUED = np.array([0.98, 0.82, 0.16], dtype=np.float32)
COLOR_HAZARD = np.array([0.98, 0.75, 0.15], dtype=np.float32)


def fetch_json(endpoint: str, timeout: float = 2.0) -> dict:
    with urllib.request.urlopen(f"{API_BASE}{endpoint}", timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _yaw_to_quat_wxyz(yaw: float) -> np.ndarray:
    half = yaw * 0.5
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def _rover_visual_state(bot: dict, competitive_mode: bool) -> Tuple[str, np.ndarray]:
    if not bool(bot.get("active", True)):
        return "faulted", COLOR_ROVER_FAULT
    if str(bot.get("mission_state", "")) == "teleop":
        return "teleop", COLOR_ROVER_TELEOP
    if competitive_mode:
        if str(bot.get("team", "alpha")) == "beta":
            return "beta", COLOR_ROVER_BETA
        return "alpha", COLOR_ROVER_SCOUT
    if str(bot.get("role", "explorer")) == "relay":
        return "relay", COLOR_ROVER_RELAY
    u_cls = str(bot.get("unit_class", "scout")).lower()
    if u_cls == "mapper":
        return "mapper", COLOR_ROVER_MAPPER
    if u_cls == "medic":
        return "medic", COLOR_ROVER_MEDIC
    if u_cls == "tech":
        return "relay", COLOR_ROVER_RELAY
    return "scout", COLOR_ROVER_SCOUT


# ==============================================================================
# ASYNC BACKGROUND STATE POLLER (Zero main-thread HTTP stalls -> 60+ FPS!)
# ==============================================================================

class BridgeStatePoller:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.state: Optional[dict] = None
        self.gt: Optional[dict] = None
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop = True

    def get_latest(self) -> Tuple[Optional[dict], Optional[dict]]:
        with self._lock:
            return self.state, self.gt

    def _run(self) -> None:
        idx = 0
        while not self._stop:
            try:
                st = fetch_json("/api/state?lite=1", timeout=1.5)
                gt = None
                if idx % 2 == 0 or self.gt is None:
                    gt = fetch_json("/api/map/ground-truth", timeout=1.5)
                with self._lock:
                    self.state = st
                    if gt is not None:
                        self.gt = gt
            except Exception:
                pass
            idx += 1
            time.sleep(0.045)


# ==============================================================================
# OFFICIAL NVIDIA USD ASSET DISCOVERY (Cached once, instant fallback if offline)
# ==============================================================================

_NVIDIA_ASSET_CACHE: Optional[Dict[str, Any]] = None


def _omni_asset_exists(url: str) -> bool:
    try:
        res, _entry = omni.client.stat(url)
        return res == omni.client.Result.OK
    except Exception:
        return False


def _resolve_nvidia_assets() -> Dict[str, Any]:
    """Probe official NVIDIA Isaac Sim USD robots & humans once; cache result."""
    global _NVIDIA_ASSET_CACHE
    if _NVIDIA_ASSET_CACHE is not None:
        return _NVIDIA_ASSET_CACHE

    found: Dict[str, Any] = {"root": None, "robot_usd": None, "human_usds": []}
    # Opt-in only: synchronous Nucleus/S3 probing on the main thread can freeze Windows ("Not Responding")
    if os.environ.get("SWARMX_USE_CLOUD_ASSETS", "0") != "1" or get_assets_root_path is None:
        _NVIDIA_ASSET_CACHE = found
        return found

    try:
        root = get_assets_root_path()
        if not root:
            _NVIDIA_ASSET_CACHE = found
            return found
        root = root.rstrip("/")
        found["root"] = root

        robot_candidates = [
            f"{root}/Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd",
            f"{root}/Isaac/Robots/Carter/nova_carter.usd",
            f"{root}/Isaac/Robots/Clearpath/Jackal/jackal.usd",
            f"{root}/Isaac/Robots/NVIDIA/Jetbot/jetbot.usd",
            f"{root}/Isaac/Robots/Jetbot/jetbot.usd",
        ]
        for url in robot_candidates:
            if _omni_asset_exists(url):
                found["robot_usd"] = url
                break

        human_candidates = [
            f"{root}/Isaac/People/Characters/F_Medical_01/F_Medical_01.usd",
            f"{root}/Isaac/People/Characters/male_adult_construction_03/male_adult_construction_03.usd",
            f"{root}/Isaac/People/Characters/female_adult_police_01/female_adult_police_01.usd",
            f"{root}/Isaac/People/Characters/original_male_adult_construction_03/male_adult_construction_03.usd",
        ]
        for url in human_candidates:
            if _omni_asset_exists(url):
                found["human_usds"].append(url)
    except Exception:
        pass

    _NVIDIA_ASSET_CACHE = found
    return found


def _disable_physics_on_visual_subtree(stage: Usd.Stage, root_path: str) -> None:
    """Strip PhysX rigid/articulation/collider overhead on referenced visual USD models for 60+ FPS."""
    try:
        root_prim = stage.GetPrimAtPath(root_path)
        if not root_prim or not root_prim.IsValid():
            return
        for prim in Usd.PrimRange(root_prim):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    except Exception:
        pass


# ==============================================================================
# RTX 5060 Ti RENDERER, VOLUMETRIC FOG & SHADOW OPTIMIZATION
# ==============================================================================

def _apply_rtx_render_settings(quality_mode: str, half_m: float = 15.0) -> None:
    """Configure NVIDIA RTX 5060 Ti 16GB renderer: DLSS, Stage Lighting ON, >= 30-60 FPS."""
    try:
        settings = carb.settings.get_settings()
        # Force real Stage Lights ON (never fall back to dim default camera light)
        settings.set("/rtx/useViewLightingMode", False)
        settings.set("/app/viewport/defaultCameraLight", False)
        settings.set("/rtx/rendermode", "RayTracedLighting")
        # Enable NVIDIA DLSS Super Resolution explicitly
        settings.set("/rtx/post/aa/op", 3)  # 3 = NVIDIA DLSS
        settings.set("/rtx/post/dlss/sharpness", 0.35)
        if quality_mode == "ultra":
            settings.set("/rtx/post/dlss/execMode", 1)  # 1 = Balanced DLSS (razor sharp + 45-60+ FPS on 5060 Ti)
            settings.set("/rtx/reflections/enabled", True)
            settings.set("/rtx/reflections/maxRoughness", 0.45)
            settings.set("/rtx/reflections/maxBounces", 1)
            settings.set("/rtx/indirectDiffuse/enabled", False)  # 3-point + bounce rig is cleaner & 2x faster
            settings.set("/rtx/translucency/enabled", True)
            settings.set("/rtx/ambientOcclusion/enabled", True)
            settings.set("/rtx/ambientOcclusion/rayLength", 2.2)
            settings.set("/rtx/shadows/enabled", True)
            settings.set("/rtx/post/tonemap/op", 6)  # ACES Filmic
            settings.set("/rtx/post/bloom/enabled", True)
            settings.set("/rtx/post/bloom/intensity", 0.08)
            # Subtle atmospheric depth fog scaled cleanly to arena size (never obscures 120m terrains)
            settings.set("/rtx/fog/enabled", True)
            settings.set("/rtx/fog/fogColor", [0.06, 0.09, 0.14])
            settings.set("/rtx/fog/fogColorIntensity", 0.65)
            settings.set("/rtx/fog/fogStartDist", max(22.0, float(half_m) * 0.85))
            settings.set("/rtx/fog/fogEndDist", max(135.0, float(half_m) * 4.2))
            settings.set("/rtx/fog/fogStartHeight", -2.0)
            settings.set("/rtx/fog/fogEndHeight", 22.0)
            settings.set("/rtx/fog/fogHeightDensity", 0.004)
            settings.set("/rtx/fog/fogDistanceDensity", 0.0018)
        else:
            settings.set("/rtx/post/dlss/execMode", 0)  # 0 = Performance DLSS
            settings.set("/rtx/reflections/enabled", False)
            settings.set("/rtx/indirectDiffuse/enabled", False)
            settings.set("/rtx/ambientOcclusion/enabled", False)
            settings.set("/rtx/post/bloom/enabled", False)
            settings.set("/rtx/fog/enabled", False)
    except Exception:
        pass


def _disable_light_shadows(light_prim: Usd.Prim) -> None:
    """Turn off expensive shadow maps on secondary local accent lights to keep 60+ FPS."""
    try:
        attr = light_prim.CreateAttribute("shadow:enable", Sdf.ValueTypeNames.Bool)
        attr.Set(False)
    except Exception:
        pass


def _set_prim_color(obj, prim_path: str, rgb: np.ndarray) -> None:
    try:
        if obj is not None:
            mat = obj.get_applied_visual_material()
            if mat is not None:
                mat.set_color(rgb)
                return
    except Exception:
        pass
    try:
        stage = omni.usd.get_context().get_stage()
        if stage is not None:
            prim = stage.GetPrimAtPath(prim_path)
            if prim and prim.IsValid():
                attr = prim.GetAttribute("primvars:displayColor")
                if attr and attr.IsValid():
                    attr.Set(Vt.Vec3fArray([Gf.Vec3f(float(rgb[0]), float(rgb[1]), float(rgb[2]))]))
    except Exception:
        pass


# ==============================================================================
# TEXTURED PBR MATERIAL LIBRARY (Albedo + Normal + Roughness via UsdUVTexture)
# ==============================================================================

def _create_pbr_material(
    stage: Usd.Stage,
    mat_path: str,
    diffuse: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    roughness: float = 0.5,
    metallic: float = 0.0,
    opacity: float = 1.0,
    emissive: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    albedo_tex: Optional[str] = None,
    normal_tex: Optional[str] = None,
    rough_tex: Optional[str] = None,
    uv_scale: Tuple[float, float] = (1.0, 1.0),
) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))

    st_out = None
    if albedo_tex or normal_tex or rough_tex:
        st_reader = UsdShade.Shader.Define(stage, f"{mat_path}/stReader")
        st_reader.CreateIdAttr("UsdPrimvarReader_float2")
        st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        st_out = st_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

        if abs(uv_scale[0] - 1.0) > 1e-3 or abs(uv_scale[1] - 1.0) > 1e-3:
            xf2d = UsdShade.Shader.Define(stage, f"{mat_path}/uvTransform")
            xf2d.CreateIdAttr("UsdTransform2d")
            xf2d.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
            xf2d.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(float(uv_scale[0]), float(uv_scale[1])))
            st_out = xf2d.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    if albedo_tex and os.path.exists(albedo_tex):
        tex = UsdShade.Shader.Define(stage, f"{mat_path}/AlbedoTex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(albedo_tex.replace("\\", "/"))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        )
    else:
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*diffuse))

    if rough_tex and os.path.exists(rough_tex):
        rtex = UsdShade.Shader.Define(stage, f"{mat_path}/RoughTex")
        rtex.CreateIdAttr("UsdUVTexture")
        rtex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(rough_tex.replace("\\", "/"))
        rtex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        rtex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        rtex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        rtex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(
            rtex.CreateOutput("r", Sdf.ValueTypeNames.Float)
        )
    else:
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))

    if normal_tex and os.path.exists(normal_tex):
        ntex = UsdShade.Shader.Define(stage, f"{mat_path}/NormalTex")
        ntex.CreateIdAttr("UsdUVTexture")
        ntex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(normal_tex.replace("\\", "/"))
        ntex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        ntex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        ntex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        ntex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2.0, 2.0, 2.0, 1.0))
        ntex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1.0, -1.0, -1.0, 0.0))
        ntex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
        shader.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(
            ntex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        )

    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def _update_pbr_material(
    stage: Usd.Stage,
    mat_path: str,
    diffuse: Optional[Tuple[float, float, float]] = None,
    emissive: Optional[Tuple[float, float, float]] = None,
) -> None:
    try:
        shader = UsdShade.Shader(stage.GetPrimAtPath(f"{mat_path}/PreviewSurface"))
        if not shader or not shader.GetPrim().IsValid():
            return
        if diffuse is not None:
            shader.GetInput("diffuseColor").Set(Gf.Vec3f(*diffuse))
        if emissive is not None:
            shader.GetInput("emissiveColor").Set(Gf.Vec3f(*emissive))
    except Exception:
        pass


def _bind_material(prim: Usd.Prim, mat: UsdShade.Material) -> None:
    if prim and prim.IsValid() and mat:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def _build_ultra_materials(stage: Usd.Stage, half_m: float) -> Dict[str, UsdShade.Material]:
    tex = ensure_pbr_textures() if ensure_pbr_textures is not None else {}
    root = "/World/Looks"
    UsdGeom.Scope.Define(stage, root)
    floor_tile = max(6.0, round(half_m * 0.65))
    return {
        "asphalt": _create_pbr_material(
            stage, f"{root}/AsphaltFloor", (0.06, 0.075, 0.095),
            roughness=0.42, metallic=0.10,
            albedo_tex=tex.get("asphalt_albedo"),
            normal_tex=tex.get("asphalt_normal"),
            rough_tex=tex.get("asphalt_rough"),
            uv_scale=(floor_tile, floor_tile),
        ),
        "concrete": _create_pbr_material(
            stage, f"{root}/ConcreteWall", (0.24, 0.28, 0.33),
            roughness=0.80, metallic=0.04,
            albedo_tex=tex.get("concrete_albedo"),
            normal_tex=tex.get("concrete_normal"),
            rough_tex=tex.get("concrete_rough"),
            uv_scale=(2.0, 1.0),
        ),
        "hazard_stripe": _create_pbr_material(
            stage, f"{root}/HazardStripe", (0.85, 0.62, 0.08),
            roughness=0.52, metallic=0.18,
            albedo_tex=tex.get("hazard_albedo"),
            uv_scale=(3.0, 1.0),
        ),
        "crate": _create_pbr_material(
            stage, f"{root}/CargoCrate", (0.48, 0.32, 0.16),
            roughness=0.72, metallic=0.18,
            albedo_tex=tex.get("crate_albedo"),
            normal_tex=tex.get("crate_normal"),
            uv_scale=(1.0, 1.0),
        ),
        "carbon": _create_pbr_material(
            stage, f"{root}/CarbonArmor", (0.10, 0.12, 0.15),
            roughness=0.34, metallic=0.68,
            albedo_tex=tex.get("carbon_albedo"),
            rough_tex=tex.get("carbon_rough"),
            uv_scale=(2.0, 2.0),
        ),
        "wall_cap": _create_pbr_material(stage, f"{root}/WallCap", (0.11, 0.14, 0.18), roughness=0.44, metallic=0.52),
        "steel_dark": _create_pbr_material(stage, f"{root}/SteelDark", (0.07, 0.09, 0.12), roughness=0.34, metallic=0.84),
        "perimeter": _create_pbr_material(
            stage, f"{root}/PerimeterBarrier", (0.28, 0.30, 0.34),
            roughness=0.72, metallic=0.12,
            albedo_tex=tex.get("concrete_albedo"),
            normal_tex=tex.get("concrete_normal"),
            uv_scale=(4.0, 1.0),
        ),
        "bay_metal": _create_pbr_material(
            stage, f"{root}/BayMetal", (0.12, 0.17, 0.23),
            roughness=0.32, metallic=0.78,
            albedo_tex=tex.get("carbon_albedo"),
            rough_tex=tex.get("carbon_rough"),
            uv_scale=(2.0, 1.0),
        ),
        "portal_glow": _create_pbr_material(stage, f"{root}/PortalGlow", (0.10, 0.94, 0.56), roughness=0.18, metallic=0.10, emissive=(0.35, 2.4, 1.3)),
        "tire": _create_pbr_material(stage, f"{root}/RubberTire", (0.03, 0.033, 0.038), roughness=0.92, metallic=0.02),
        "rim": _create_pbr_material(stage, f"{root}/AlloyRim", (0.78, 0.82, 0.86), roughness=0.20, metallic=0.94),
        "optic_glass": _create_pbr_material(stage, f"{root}/OpticGlass", (0.03, 0.06, 0.10), roughness=0.06, metallic=0.30),
        "headlight": _create_pbr_material(stage, f"{root}/HeadlightEmit", (1.0, 0.98, 0.92), roughness=0.10, metallic=0.0, emissive=(4.5, 4.3, 3.6)),
        "medic_white": _create_pbr_material(stage, f"{root}/MedicWhite", (0.88, 0.91, 0.94), roughness=0.30, metallic=0.10),
        "medic_cross": _create_pbr_material(stage, f"{root}/MedicCross", (0.12, 0.92, 0.54), roughness=0.22, metallic=0.05, emissive=(0.15, 1.2, 0.65)),
        "dyn_body": _create_pbr_material(stage, f"{root}/DynBody", (0.88, 0.58, 0.08), roughness=0.38, metallic=0.36),
        "dyn_beacon": _create_pbr_material(stage, f"{root}/DynBeacon", (1.0, 0.36, 0.08), roughness=0.12, metallic=0.0, emissive=(4.2, 1.2, 0.20)),
        "skin": _create_pbr_material(stage, f"{root}/HumanSkin", (0.76, 0.58, 0.46), roughness=0.68, metallic=0.0),
        "pants": _create_pbr_material(stage, f"{root}/HumanPants", (0.11, 0.14, 0.20), roughness=0.84, metallic=0.0),
        "helmet": _create_pbr_material(stage, f"{root}/HumanHelmet", (0.90, 0.84, 0.22), roughness=0.30, metallic=0.12),
        "visor": _create_pbr_material(stage, f"{root}/HelmetVisor", (0.06, 0.10, 0.16), roughness=0.08, metallic=0.45),
        "haz_puddle": _create_pbr_material(stage, f"{root}/HazardPuddle", (0.58, 0.82, 0.10), roughness=0.12, metallic=0.10, opacity=0.72, emissive=(0.45, 0.72, 0.06)),
        "haz_cloud_inner": _create_pbr_material(stage, f"{root}/HazardCloudInner", (0.76, 0.84, 0.14), roughness=0.88, metallic=0.0, opacity=0.22, emissive=(0.42, 0.52, 0.05)),
        "haz_cloud_outer": _create_pbr_material(stage, f"{root}/HazardCloudOuter", (0.86, 0.78, 0.16), roughness=0.95, metallic=0.0, opacity=0.10, emissive=(0.24, 0.26, 0.03)),
    }


# ==============================================================================
# USD GEOMETRY & CACHED XFORMOP HELPERS (Fast O(1) updates per frame)
# ==============================================================================

def _set_xform_trs(
    prim: Usd.Prim,
    pos: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> None:
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))
    if any(abs(v) > 1e-6 for v in rot_xyz):
        xf.AddRotateXYZOp().Set(Gf.Vec3f(float(rot_xyz[0]), float(rot_xyz[1]), float(rot_xyz[2])))
    if any(abs(v - 1.0) > 1e-6 for v in scale):
        xf.AddScaleOp().Set(Gf.Vec3f(float(scale[0]), float(scale[1]), float(scale[2])))


def _make_cached_pose_ops(prim: Usd.Prim, x: float, y: float, z: float, yaw_deg: float = 0.0) -> Tuple[Any, Any]:
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    t_op = xf.AddTranslateOp()
    r_op = xf.AddRotateZOp()
    t_op.Set(Gf.Vec3d(float(x), float(y), float(z)))
    r_op.Set(float(yaw_deg))
    return t_op, r_op


def _define_box(
    stage: Usd.Stage,
    path: str,
    pos: Tuple[float, float, float],
    size: Tuple[float, float, float],
    mat: Optional[UsdShade.Material] = None,
    rot_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_z_deg: Optional[float] = None,
) -> Usd.Prim:
    if rot_z_deg is not None:
        rot_xyz = (float(rot_xyz[0]), float(rot_xyz[1]), float(rot_z_deg))
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    _set_xform_trs(cube.GetPrim(), pos=pos, rot_xyz=rot_xyz, scale=size)
    if mat is not None:
        _bind_material(cube.GetPrim(), mat)
    return cube.GetPrim()


def _define_cyl(
    stage: Usd.Stage,
    path: str,
    pos: Tuple[float, float, float],
    radius: float,
    height: float,
    axis: str = "Z",
    mat: Optional[UsdShade.Material] = None,
    rot_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Usd.Prim:
    cyl = UsdGeom.Cylinder.Define(stage, path)
    cyl.CreateRadiusAttr(float(radius))
    cyl.CreateHeightAttr(float(height))
    cyl.CreateAxisAttr(axis)
    _set_xform_trs(cyl.GetPrim(), pos=pos, rot_xyz=rot_xyz)
    if mat is not None:
        _bind_material(cyl.GetPrim(), mat)
    return cyl.GetPrim()


def _define_sphere(
    stage: Usd.Stage,
    path: str,
    pos: Tuple[float, float, float],
    radius: float,
    mat: Optional[UsdShade.Material] = None,
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Usd.Prim:
    sph = UsdGeom.Sphere.Define(stage, path)
    sph.CreateRadiusAttr(float(radius))
    _set_xform_trs(sph.GetPrim(), pos=pos, scale=scale)
    if mat is not None:
        _bind_material(sph.GetPrim(), mat)
    return sph.GetPrim()


def _define_capsule(
    stage: Usd.Stage,
    path: str,
    pos: Tuple[float, float, float],
    radius: float,
    height: float,
    axis: str = "Z",
    mat: Optional[UsdShade.Material] = None,
    rot_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Usd.Prim:
    cap = UsdGeom.Capsule.Define(stage, path)
    cap.CreateRadiusAttr(float(radius))
    cap.CreateHeightAttr(float(height))
    cap.CreateAxisAttr(axis)
    _set_xform_trs(cap.GetPrim(), pos=pos, rot_xyz=rot_xyz)
    if mat is not None:
        _bind_material(cap.GetPrim(), mat)
    return cap.GetPrim()


# ==============================================================================
# STAGE CLEANUP & LIGHTING
# ==============================================================================

def _clear_arena_stage(world: World) -> None:
    try:
        world.scene.clear(registry_only=False)
    except Exception:
        pass
    try:
        stage = omni.usd.get_context().get_stage()
        if stage is not None:
            world_prim = stage.GetPrimAtPath("/World")
            if world_prim and world_prim.IsValid():
                prefixes = (
                    "ArenaFloor",
                    "Perimeter_",
                    "EntryBay_",
                    "Portal_",
                    "Struct_",
                    "UpperFloor_",
                    "BuildingColumn_",
                    "Stair_",
                    "TerrainProp_",
                    "MovingHazard_",
                    "MicroDrone_",
                    "DynamicObstacle",
                    "Survivor_",
                    "Hazard_",
                    "Rover_",
                    "Looks",
                    "Materials",
                    "StudioDomeLight",
                    "StudioKeyLight",
                    "StudioFillLight",
                    "StudioBounceLight",
                    "Floor1_IntLight_",
                    "BayWorkLight",
                    "FpvSensorCam",
                )
                to_remove = [
                    child.GetPath()
                    for child in world_prim.GetChildren()
                    if any(child.GetName().startswith(p) for p in prefixes)
                ]
                for path in to_remove:
                    stage.RemovePrim(path)
    except Exception:
        pass


def _ensure_lighting(quality_mode: str, bay_xy: Tuple[float, float] = (0.0, 0.0), half_m: float = 15.0) -> None:
    try:
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            return
        if quality_mode == "ultra":
            # Sleek dark-slate tactical studio sky (high contrast, never blinding white)
            dome = UsdLux.DomeLight.Define(stage, "/World/StudioDomeLight")
            dome.CreateIntensityAttr(420.0)
            dome.CreateColorAttr(Gf.Vec3f(0.14, 0.21, 0.34))

            # Crisp warm-white directional key sunlight (gentle shadows)
            key = UsdLux.DistantLight.Define(stage, "/World/StudioKeyLight")
            key.CreateIntensityAttr(3600.0)
            key.CreateAngleAttr(3.2)
            key.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.91))
            xf = UsdGeom.Xformable(key.GetPrim())
            xf.ClearXformOpOrder()
            xf.AddRotateXYZOp().Set(Gf.Vec3f(-52.0, 32.0, 0.0))

            # Cool sky rim fill (shadow-disabled for fast 60 FPS RTX perf)
            fill = UsdLux.DistantLight.Define(stage, "/World/StudioFillLight")
            fill.CreateIntensityAttr(1650.0)
            fill.CreateAngleAttr(10.0)
            fill.CreateColorAttr(Gf.Vec3f(0.68, 0.85, 1.0))
            _disable_light_shadows(fill.GetPrim())
            xf2 = UsdGeom.Xformable(fill.GetPrim())
            xf2.ClearXformOpOrder()
            xf2.AddRotateXYZOp().Set(Gf.Vec3f(-35.0, -142.0, 0.0))

            # Soft upward ground bounce (shadow-disabled) so wall interiors never go dark
            bounce = UsdLux.DistantLight.Define(stage, "/World/StudioBounceLight")
            bounce.CreateIntensityAttr(950.0)
            bounce.CreateAngleAttr(18.0)
            bounce.CreateColorAttr(Gf.Vec3f(0.82, 0.88, 0.96))
            _disable_light_shadows(bounce.GetPrim())
            xf3 = UsdGeom.Xformable(bounce.GetPrim())
            xf3.ClearXformOpOrder()
            xf3.AddRotateXYZOp().Set(Gf.Vec3f(62.0, 18.0, 0.0))

            # Clean shadow-free overhead directional fill (no glowing SphereLight glare hotspots!)
            overhead = UsdLux.DistantLight.Define(stage, "/World/Floor1_IntLight_0")
            overhead.CreateIntensityAttr(1500.0)
            overhead.CreateAngleAttr(20.0)
            overhead.CreateColorAttr(Gf.Vec3f(0.92, 0.96, 1.0))
            _disable_light_shadows(overhead.GetPrim())
            xf_oh = UsdGeom.Xformable(overhead.GetPrim())
            xf_oh.ClearXformOpOrder()
            xf_oh.AddRotateXYZOp().Set(Gf.Vec3f(-82.0, 15.0, 0.0))

            # Command bay emerald worklight (shadow-disabled for perf)
            bay_l = UsdLux.SphereLight.Define(stage, "/World/BayWorkLight")
            bay_l.CreateIntensityAttr(16000.0)
            bay_l.CreateRadiusAttr(0.30)
            bay_l.CreateColorAttr(Gf.Vec3f(0.35, 0.95, 0.70))
            _disable_light_shadows(bay_l.GetPrim())
            _set_xform_trs(bay_l.GetPrim(), pos=(bay_xy[0], bay_xy[1], 2.2))
        else:
            dome = UsdLux.DomeLight.Define(stage, "/World/StudioDomeLight")
            dome.CreateIntensityAttr(950.0)
            dome.CreateColorAttr(Gf.Vec3f(0.28, 0.36, 0.48))

            key = UsdLux.DistantLight.Define(stage, "/World/StudioKeyLight")
            key.CreateIntensityAttr(3200.0)
            key.CreateAngleAttr(2.0)
            key.CreateColorAttr(Gf.Vec3f(1.0, 0.97, 0.92))
            xf = UsdGeom.Xformable(key.GetPrim())
            xf.ClearXformOpOrder()
            xf.AddRotateXYZOp().Set(Gf.Vec3f(-48.0, 32.0, 0.0))
    except Exception:
        pass


# ==============================================================================
# SIMPLE MODE BUILDERS (Potato PC — lightweight boxes & cylinders)
# ==============================================================================

def _spawn_segment_simple(
    world: World,
    prim_path: str,
    name: str,
    seg: dict,
    height_z: float = 1.10,
    is_perimeter: bool = False,
) -> None:
    x1, y1 = float(seg["x1"]), float(seg["y1"])
    x2, y2 = float(seg["x2"]), float(seg["y2"])
    dx = x2 - x1
    dy = y2 - y1
    thick = max(0.20, float(seg.get("thickness", 0.24)))
    length = max(0.20, math.hypot(dx, dy))
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5

    is_obs = seg.get("kind") == "obstacle"
    if is_perimeter:
        color = np.array([0.96, 0.58, 0.20], dtype=np.float32)
        z_h = height_z
    elif is_obs:
        color = np.array([0.98, 0.56, 0.22], dtype=np.float32)
        z_h = 0.65
    else:
        color = np.array([0.18, 0.72, 0.96], dtype=np.float32)
        z_h = height_z

    if abs(dx) < 1e-3:
        scale_xyz = np.array([thick, length, z_h], dtype=np.float64)
        orient = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    elif abs(dy) < 1e-3:
        scale_xyz = np.array([length, thick, z_h], dtype=np.float64)
        orient = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    else:
        angle = math.atan2(dy, dx)
        scale_xyz = np.array([length, thick, z_h], dtype=np.float64)
        orient = _yaw_to_quat_wxyz(angle)

    world.scene.add(
        FixedCuboid(
            prim_path=prim_path,
            name=name,
            position=np.array([cx, cy, z_h * 0.5], dtype=np.float64),
            orientation=orient,
            scale=scale_xyz,
            color=color,
        )
    )


# ==============================================================================
# ULTRA MODE BUILDERS (Textured Concrete, NVIDIA USD Robots/Humans, Hazmat Fog)
# ==============================================================================

def _spawn_segment_ultra(
    stage: Usd.Stage,
    mats: Dict[str, UsdShade.Material],
    prim_path: str,
    seg: dict,
    height_z: float = 1.70,
    is_perimeter: bool = False,
    is_bay: bool = False,
) -> None:
    x1, y1 = float(seg["x1"]), float(seg["y1"])
    x2, y2 = float(seg["x2"]), float(seg["y2"])
    dx = x2 - x1
    dy = y2 - y1
    thick = max(0.24, float(seg.get("thickness", 0.28)))
    length = max(0.24, math.hypot(dx, dy))
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    angle_deg = math.degrees(math.atan2(dy, dx))

    is_obs = seg.get("kind") == "obstacle"
    root = UsdGeom.Xform.Define(stage, prim_path).GetPrim()
    _set_xform_trs(root, pos=(cx, cy, 0.0), rot_xyz=(0.0, 0.0, angle_deg))

    if is_obs:
        z_h = 0.88
        _define_box(stage, f"{prim_path}/CrateBody", (0.0, 0.0, z_h * 0.5), (length, thick * 1.25, z_h), mats["crate"])
        _define_box(stage, f"{prim_path}/BaseBand", (0.0, 0.0, 0.06), (length + 0.04, thick * 1.32, 0.11), mats["steel_dark"])
        _define_box(stage, f"{prim_path}/TopCap", (0.0, 0.0, z_h + 0.025), (length + 0.04, thick * 1.32, 0.05), mats["steel_dark"])
        return

    z_h = max(height_z, 1.85) if is_perimeter else height_z
    body_mat = mats["perimeter"] if is_perimeter else (mats["bay_metal"] if is_bay else mats["concrete"])
    _define_box(stage, f"{prim_path}/Wall", (0.0, 0.0, z_h * 0.5), (length, thick, z_h), body_mat)

    # Hazard caution stripe curb along perimeter walls; dark steel baseboard on interior walls
    base_mat = mats["hazard_stripe"] if is_perimeter else mats["steel_dark"]
    _define_box(stage, f"{prim_path}/Baseboard", (0.0, 0.0, 0.11), (length + 0.02, thick + 0.06, 0.22), base_mat)
    # Architectural top coping rail
    _define_box(stage, f"{prim_path}/TopCap", (0.0, 0.0, z_h + 0.045), (length + 0.05, thick + 0.08, 0.09), mats["wall_cap"])
    # Clean structural end pilasters on longer walls for crisp architectural joints
    if length >= 1.6:
        for side, sx in (("P0", -length * 0.5), ("P1", length * 0.5)):
            _define_box(stage, f"{prim_path}/{side}", (sx, 0.0, z_h * 0.5), (thick * 1.18, thick * 1.18, z_h + 0.06), mats["wall_cap"])


def _spawn_ultra_rover(
    stage: Usd.Stage,
    mats: Dict[str, UsdShade.Material],
    nv_assets: Dict[str, Any],
    idx: int,
    rx: float,
    ry: float,
    unit_class: str,
    col: np.ndarray,
    scale_mult: float = 1.0,
) -> Dict[str, Any]:
    root_path = f"/World/Rover_{idx}"
    root_prim = UsdGeom.Xform.Define(stage, root_path).GetPrim()
    t_op, r_op = _make_cached_pose_ops(root_prim, rx, ry, 0.0, 0.0)

    accent_mat_path = f"/World/Looks/Rover_{idx}_Accent"
    led_mat_path = f"/World/Looks/Rover_{idx}_Led"
    accent_mat = _create_pbr_material(
        stage, accent_mat_path,
        (float(col[0]), float(col[1]), float(col[2])),
        roughness=0.30, metallic=0.45,
    )
    led_mat = _create_pbr_material(
        stage, led_mat_path,
        (float(col[0]), float(col[1]), float(col[2])),
        roughness=0.14, metallic=0.05,
        emissive=(float(col[0]) * 3.0, float(col[1]) * 3.0, float(col[2]) * 3.0),
    )

    s = max(0.88, min(1.45, scale_mult))
    robot_usd = nv_assets.get("robot_usd")
    wheel_ops: List[Any] = []
    lidar_op = None
    wheel_r = 0.135 * s

    if robot_usd:
        # Reference official NVIDIA USD robot mesh (e.g. Nova Carter / Clearpath Jackal / Jetbot)
        model_path = f"{root_path}/NvidiaRobot"
        model_prim = UsdGeom.Xform.Define(stage, model_path).GetPrim()
        model_prim.GetReferences().AddReference(robot_usd)
        _disable_physics_on_visual_subtree(stage, model_path)
        ref_scale = 0.92 * s if "carter" in robot_usd.lower() else (1.05 * s if "jackal" in robot_usd.lower() else 2.2 * s)
        _set_xform_trs(model_prim, pos=(0.0, 0.0, 0.02), scale=(ref_scale, ref_scale, ref_scale))
        top_h = 0.68 * s
        # Sleek floating holographic tactical ring + status LED puck above the real NVIDIA robot
        _define_cyl(stage, f"{root_path}/StatusHalo", (0.0, 0.0, top_h), 0.14 * s, 0.03 * s, axis="Z", mat=led_mat)
        _define_box(stage, f"{root_path}/ClassBadge", (-0.18 * s, 0.0, top_h - 0.06 * s), (0.05 * s, 0.34 * s, 0.05 * s), accent_mat)
    else:
        # Clean sculpted carbon-fiber tactical UGV fallback (zero blocky toy look)
        body_l = 0.72 * s
        body_w = 0.48 * s
        body_h = 0.16 * s
        deck_z = wheel_r + body_h * 0.50

        # Lower carbon-fiber skid tub & angled front/rear skid plates
        _define_box(stage, f"{root_path}/SkidTub", (0.0, 0.0, wheel_r + 0.02 * s), (body_l * 0.88, body_w * 0.72, 0.08 * s), mats["carbon"])
        _define_box(stage, f"{root_path}/FrontSkid", (body_l * 0.43, 0.0, wheel_r + 0.04 * s), (0.14 * s, body_w * 0.68, 0.05 * s), mats["steel_dark"], rot_xyz=(0.0, -24.0, 0.0))
        _define_box(stage, f"{root_path}/RearSkid", (-body_l * 0.43, 0.0, wheel_r + 0.04 * s), (0.14 * s, body_w * 0.68, 0.05 * s), mats["steel_dark"], rot_xyz=(0.0, 24.0, 0.0))

        # Tapered upper composite armor cowl
        shell_mat = mats["medic_white"] if unit_class == "medic" else mats["carbon"]
        _define_box(stage, f"{root_path}/UpperDeck", (-0.02 * s, 0.0, deck_z + 0.03 * s), (body_l * 0.82, body_w * 0.78, body_h * 0.88), shell_mat)
        _define_box(stage, f"{root_path}/HoodSlope", (body_l * 0.32, 0.0, deck_z + 0.01 * s), (0.20 * s, body_w * 0.72, body_h * 0.62), accent_mat, rot_xyz=(0.0, 18.0, 0.0))
        # Side colored armor rails
        _define_box(stage, f"{root_path}/Rail_L", (0.0, body_w * 0.41, deck_z + 0.02 * s), (body_l * 0.78, 0.045 * s, 0.065 * s), accent_mat)
        _define_box(stage, f"{root_path}/Rail_R", (0.0, -body_w * 0.41, deck_z + 0.02 * s), (body_l * 0.78, 0.045 * s, 0.065 * s), accent_mat)

        # 4 Articulated Wheels with cached RotateYOp
        for w_name, wx, wy in [("FL", body_l * 0.31, body_w * 0.50), ("FR", body_l * 0.31, -body_w * 0.50), ("RL", -body_l * 0.31, body_w * 0.50), ("RR", -body_l * 0.31, -body_w * 0.50)]:
            w_xf = UsdGeom.Xform.Define(stage, f"{root_path}/Wheel_{w_name}").GetPrim()
            xf = UsdGeom.Xformable(w_xf)
            xf.ClearXformOpOrder()
            xf.AddTranslateOp().Set(Gf.Vec3d(wx, wy, wheel_r))
            w_rot_op = xf.AddRotateYOp()
            w_rot_op.Set(0.0)
            _define_cyl(stage, f"{root_path}/Wheel_{w_name}/Tire", (0.0, 0.0, 0.0), wheel_r, 0.10 * s, axis="Y", mat=mats["tire"])
            _define_cyl(stage, f"{root_path}/Wheel_{w_name}/Rim", (0.0, 0.0, 0.0), wheel_r * 0.55, 0.108 * s, axis="Y", mat=mats["rim"])
            _define_box(stage, f"{root_path}/Wheel_{w_name}/Spoke", (0.0, 0.0, 0.0), (wheel_r * 0.90, 0.114 * s, wheel_r * 0.16), mats["steel_dark"])
            wheel_ops.append(w_rot_op)

        # Dual forward LED headlights
        hl_x = body_l * 0.44
        hl_z = deck_z + 0.02 * s
        _define_box(stage, f"{root_path}/Headlight_L", (hl_x, body_w * 0.25, hl_z), (0.035 * s, 0.08 * s, 0.04 * s), mats["headlight"])
        _define_box(stage, f"{root_path}/Headlight_R", (hl_x, -body_w * 0.25, hl_z), (0.035 * s, 0.08 * s, 0.04 * s), mats["headlight"])

        # Top spinning 360° Ouster-style LiDAR puck
        mast_h = (0.18 if unit_class == "mapper" else 0.10) * s
        mast_base_z = deck_z + body_h * 0.48
        _define_cyl(stage, f"{root_path}/LidarMast", (0.06 * s, 0.0, mast_base_z + mast_h * 0.5), 0.032 * s, mast_h, axis="Z", mat=mats["steel_dark"])
        lidar_xf = UsdGeom.Xform.Define(stage, f"{root_path}/LidarTurret").GetPrim()
        lxf = UsdGeom.Xformable(lidar_xf)
        lxf.ClearXformOpOrder()
        lxf.AddTranslateOp().Set(Gf.Vec3d(0.06 * s, 0.0, mast_base_z + mast_h + 0.05 * s))
        lidar_op = lxf.AddRotateZOp()
        lidar_op.Set(0.0)
        _define_cyl(stage, f"{root_path}/LidarTurret/Optic", (0.0, 0.0, 0.0), 0.082 * s, 0.09 * s, axis="Z", mat=mats["optic_glass"])
        _define_cyl(stage, f"{root_path}/LidarTurret/Cap", (0.0, 0.0, 0.052 * s), 0.085 * s, 0.02 * s, axis="Z", mat=mats["rim"])
        _define_box(stage, f"{root_path}/LidarTurret/Emitter", (0.072 * s, 0.0, 0.0), (0.025 * s, 0.055 * s, 0.036 * s), led_mat)

        # Rear emissive telemetry strip
        _define_box(stage, f"{root_path}/RearLed", (-body_l * 0.42, 0.0, deck_z + 0.04 * s), (0.035 * s, body_w * 0.64, 0.045 * s), led_mat)

        if unit_class == "scout":
            _define_cyl(stage, f"{root_path}/Ant_L", (-body_l * 0.34, body_w * 0.28, mast_base_z + 0.16 * s), 0.007 * s, 0.32 * s, axis="Z", mat=mats["steel_dark"])
            _define_cyl(stage, f"{root_path}/Ant_R", (-body_l * 0.34, -body_w * 0.28, mast_base_z + 0.12 * s), 0.007 * s, 0.24 * s, axis="Z", mat=mats["steel_dark"])
        elif unit_class == "mapper":
            _define_box(stage, f"{root_path}/ComputePod", (-body_l * 0.20, 0.0, mast_base_z + 0.065 * s), (0.24 * s, 0.28 * s, 0.13 * s), mats["carbon"])
        elif unit_class == "medic":
            _define_box(stage, f"{root_path}/MedPack", (-body_l * 0.20, 0.0, mast_base_z + 0.055 * s), (0.28 * s, 0.30 * s, 0.11 * s), mats["medic_white"])
            _define_box(stage, f"{root_path}/MedCross1", (-body_l * 0.20, 0.0, mast_base_z + 0.115 * s), (0.14 * s, 0.038 * s, 0.014 * s), mats["medic_cross"])
            _define_box(stage, f"{root_path}/MedCross2", (-body_l * 0.20, 0.0, mast_base_z + 0.115 * s), (0.038 * s, 0.14 * s, 0.014 * s), mats["medic_cross"])
        elif unit_class == "tech":
            _define_box(stage, f"{root_path}/ToolRig", (-body_l * 0.22, 0.0, mast_base_z + 0.06 * s), (0.26 * s, 0.30 * s, 0.12 * s), accent_mat)
            _define_box(stage, f"{root_path}/ServoArm", (-body_l * 0.12, body_w * 0.22, mast_base_z + 0.16 * s), (0.22 * s, 0.04 * s, 0.04 * s), mats["steel_dark"], rot_xyz=(0.0, -28.0, 0.0))
        top_h = mast_base_z + mast_h + 0.12 * s

    # Shadow-disabled headlight pool on first 4 rovers (fast & bright corridor illumination!)
    if idx < 4:
        hl_light = UsdLux.SphereLight.Define(stage, f"{root_path}/HeadlightPool")
        hl_light.CreateIntensityAttr(2400.0)
        hl_light.CreateRadiusAttr(0.07 * s)
        hl_light.CreateColorAttr(Gf.Vec3f(0.95, 0.98, 1.0))
        _disable_light_shadows(hl_light.GetPrim())
        _set_xform_trs(hl_light.GetPrim(), pos=(0.45 * s, 0.0, 0.32 * s))

    # Deployable Rescue Stretcher Cradle
    cradle_xf = UsdGeom.Xform.Define(stage, f"{root_path}/RescueCradle").GetPrim()
    c_xf = UsdGeom.Xformable(cradle_xf)
    c_xf.ClearXformOpOrder()
    cradle_t_op = c_xf.AddTranslateOp()
    cradle_t_op.Set(Gf.Vec3d(0.0, 0.0, -6.0))
    _define_box(stage, f"{root_path}/RescueCradle/Bed", (-0.04 * s, 0.0, 0.0), (0.60 * s, 0.40 * s, 0.045 * s), mats["medic_white"])
    _define_box(stage, f"{root_path}/RescueCradle/Rim", (-0.04 * s, 0.0, 0.025 * s), (0.62 * s, 0.42 * s, 0.018 * s), mats["medic_cross"])

    return {
        "mode": "ultra",
        "t_op": t_op,
        "r_op": r_op,
        "wheel_ops": wheel_ops,
        "wheel_angle": 0.0,
        "wheel_r": wheel_r,
        "lidar_op": lidar_op,
        "cradle_t_op": cradle_t_op,
        "accent_mat_path": accent_mat_path,
        "led_mat_path": led_mat_path,
        "h": top_h,
        "last_xy": (rx, ry),
        "last_yaw": 0.0,
        "last_carrying": False,
        "state_key": "",
    }


def _spawn_ultra_human_survivor(
    stage: Usd.Stage,
    mats: Dict[str, UsdShade.Material],
    nv_assets: Dict[str, Any],
    idx: int,
    sx: float,
    sy: float,
    st_key: str,
    discovered: bool,
) -> Dict[str, Any]:
    root_path = f"/World/Survivor_{idx}"
    root_prim = UsdGeom.Xform.Define(stage, root_path).GetPrim()
    init_yaw = (idx * 65.0) % 360.0
    t_op, r_op = _make_cached_pose_ops(root_prim, sx, sy, 0.0, init_yaw)

    vest_mat_path = f"/World/Looks/Survivor_{idx}_Vest"
    beacon_mat_path = f"/World/Looks/Survivor_{idx}_Beacon"
    col = COLOR_SURV_RESCUED if st_key == "rescued" else (COLOR_SURV_FOUND if discovered else COLOR_SURV_HIDDEN)
    emit_s = 1.6 if (discovered or st_key == "rescued") else 0.06
    vest_mat = _create_pbr_material(
        stage, vest_mat_path,
        (float(col[0]), float(col[1]), float(col[2])),
        roughness=0.52, metallic=0.05,
        emissive=(float(col[0]) * emit_s * 0.42, float(col[1]) * emit_s * 0.42, float(col[2]) * emit_s * 0.42),
    )
    beacon_mat = _create_pbr_material(
        stage, beacon_mat_path,
        (float(col[0]), float(col[1]), float(col[2])),
        roughness=0.18, metallic=0.0,
        opacity=0.68 if discovered else 0.14,
        emissive=(float(col[0]) * emit_s * 1.9, float(col[1]) * emit_s * 1.9, float(col[2]) * emit_s * 1.9),
    )

    human_usds = nv_assets.get("human_usds") or []
    if human_usds:
        h_url = human_usds[idx % len(human_usds)]
        h_path = f"{root_path}/NvidiaHuman"
        h_prim = UsdGeom.Xform.Define(stage, h_path).GetPrim()
        h_prim.GetReferences().AddReference(h_url)
        _disable_physics_on_visual_subtree(stage, h_path)
        _set_xform_trs(h_prim, pos=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0))
    else:
        # Smooth anatomical multi-segment humanoid figure (thighs, shins, boots, chest, shoulders, forearms, neck, helmet + visor)
        # Seated/kneeling survivor posture
        _define_capsule(stage, f"{root_path}/Thigh_L", (0.14, 0.10, 0.14), 0.072, 0.26, axis="X", mat=mats["pants"], rot_xyz=(0.0, -10.0, 8.0))
        _define_capsule(stage, f"{root_path}/Thigh_R", (0.14, -0.10, 0.14), 0.072, 0.26, axis="X", mat=mats["pants"], rot_xyz=(0.0, -10.0, -8.0))
        _define_capsule(stage, f"{root_path}/Shin_L", (0.31, 0.13, 0.11), 0.056, 0.22, axis="X", mat=mats["pants"], rot_xyz=(0.0, 22.0, 12.0))
        _define_capsule(stage, f"{root_path}/Shin_R", (0.31, -0.13, 0.11), 0.056, 0.22, axis="X", mat=mats["pants"], rot_xyz=(0.0, 22.0, -12.0))
        _define_box(stage, f"{root_path}/Boot_L", (0.43, 0.15, 0.06), (0.15, 0.09, 0.09), mats["steel_dark"])
        _define_box(stage, f"{root_path}/Boot_R", (0.43, -0.15, 0.06), (0.15, 0.09, 0.09), mats["steel_dark"])
        # Pelvis + tapered torso + broad shoulders
        _define_sphere(stage, f"{root_path}/Pelvis", (0.0, 0.0, 0.22), 0.14, mat=mats["pants"], scale=(0.95, 1.15, 0.85))
        _define_capsule(stage, f"{root_path}/Torso", (0.0, 0.0, 0.48), 0.145, 0.34, axis="Z", mat=vest_mat)
        _define_capsule(stage, f"{root_path}/Shoulders", (0.0, 0.0, 0.64), 0.078, 0.28, axis="Y", mat=vest_mat)
        # Arms (upper + forearm)
        _define_capsule(stage, f"{root_path}/UpArm_L", (0.04, 0.21, 0.56), 0.052, 0.18, axis="Z", mat=vest_mat, rot_xyz=(28.0, 15.0, 0.0))
        _define_capsule(stage, f"{root_path}/ForeArm_L", (0.12, 0.27, 0.68), 0.044, 0.18, axis="Z", mat=mats["skin"], rot_xyz=(-18.0, 22.0, 0.0))
        _define_capsule(stage, f"{root_path}/UpArm_R", (0.05, -0.21, 0.50), 0.052, 0.18, axis="Z", mat=vest_mat, rot_xyz=(-24.0, 18.0, 0.0))
        _define_capsule(stage, f"{root_path}/ForeArm_R", (0.14, -0.20, 0.36), 0.044, 0.18, axis="X", mat=mats["skin"])
        # Neck + head + rescue helmet with dark visor
        _define_cyl(stage, f"{root_path}/Neck", (0.01, 0.0, 0.72), 0.055, 0.08, axis="Z", mat=mats["skin"])
        _define_sphere(stage, f"{root_path}/Head", (0.02, 0.0, 0.82), 0.115, mat=mats["skin"], scale=(0.96, 0.92, 1.06))
        _define_sphere(stage, f"{root_path}/Helmet", (0.01, 0.0, 0.87), 0.128, mat=mats["helmet"], scale=(1.06, 1.02, 0.78))
        _define_box(stage, f"{root_path}/Visor", (0.11, 0.0, 0.84), (0.04, 0.16, 0.055), mats["visor"])

    # Ground glowing distress ring (always visible on both NVIDIA human and fallback)
    _define_cyl(stage, f"{root_path}/DistressRing", (0.0, 0.0, 0.02), 0.50, 0.028, axis="Z", mat=beacon_mat)

    return {
        "mode": "ultra",
        "t_op": t_op,
        "r_op": r_op,
        "vest_mat_path": vest_mat_path,
        "beacon_mat_path": beacon_mat_path,
        "status": st_key,
        "last_pos": (sx, sy, 0.0),
    }


def _spawn_ultra_dyn_agv(
    stage: Usd.Stage,
    mats: Dict[str, UsdShade.Material],
    dx: float,
    dy: float,
) -> Dict[str, Any]:
    """Industrial hazard patrol AGV with caution-striped bumpers, 4 wheels, and amber warning beacon."""
    root_path = "/World/DynamicObstacle"
    root_prim = UsdGeom.Xform.Define(stage, root_path).GetPrim()
    t_op, r_op = _make_cached_pose_ops(root_prim, dx, dy, 0.0, 0.0)

    _define_box(stage, f"{root_path}/Base", (0.0, 0.0, 0.24), (0.80, 0.62, 0.24), mats["dyn_body"])
    _define_box(stage, f"{root_path}/HazardBumper", (0.0, 0.0, 0.13), (0.86, 0.68, 0.10), mats["hazard_stripe"])
    _define_box(stage, f"{root_path}/CargoBox", (0.0, 0.0, 0.50), (0.58, 0.48, 0.28), mats["crate"])
    for w_name, wx, wy in [("FL", 0.26, 0.34), ("FR", 0.26, -0.34), ("RL", -0.26, 0.34), ("RR", -0.26, -0.34)]:
        _define_cyl(stage, f"{root_path}/Wheel_{w_name}", (wx, wy, 0.11), 0.11, 0.08, axis="Y", mat=mats["tire"])
    _define_cyl(stage, f"{root_path}/Beacon", (0.0, 0.0, 0.72), 0.085, 0.15, axis="Z", mat=mats["dyn_beacon"])

    b_light = UsdLux.SphereLight.Define(stage, f"{root_path}/BeaconLight")
    b_light.CreateIntensityAttr(3600.0)
    b_light.CreateRadiusAttr(0.10)
    b_light.CreateColorAttr(Gf.Vec3f(1.0, 0.45, 0.08))
    _disable_light_shadows(b_light.GetPrim())
    _set_xform_trs(b_light.GetPrim(), pos=(0.0, 0.0, 0.86))

    return {"mode": "ultra", "t_op": t_op, "r_op": r_op, "last_xy": (dx, dy)}


def _spawn_ultra_hazmat_cloud(
    stage: Usd.Stage,
    mats: Dict[str, UsdShade.Material],
    idx: int,
    hx: float,
    hy: float,
    hr: float,
) -> Dict[str, Any]:
    """Realistic leaking hazmat barrel + toxic spill puddle + swirling translucent gas plume."""
    h_path = f"/World/Hazard_{idx}"
    h_root = UsdGeom.Xform.Define(stage, h_path).GetPrim()
    _set_xform_trs(h_root, pos=(hx, hy, 0.0))

    # Tipped leaking steel hazmat drum with caution stripe band
    _define_cyl(stage, f"{h_path}/Drum", (0.0, 0.0, 0.24), 0.22, 0.64, axis="X", mat=mats["steel_dark"], rot_xyz=(0.0, 8.0, 25.0))
    _define_cyl(stage, f"{h_path}/DrumBand", (0.0, 0.0, 0.24), 0.228, 0.24, axis="X", mat=mats["hazard_stripe"], rot_xyz=(0.0, 8.0, 25.0))

    # Expanding toxic floor puddle + volumetric-style layered drifting gas cloud
    cloud_root = UsdGeom.Xform.Define(stage, f"{h_path}/Cloud").GetPrim()
    c_xf = UsdGeom.Xformable(cloud_root)
    c_xf.ClearXformOpOrder()
    c_rot_op = c_xf.AddRotateZOp()
    c_scale_op = c_xf.AddScaleOp()
    c_rot_op.Set(0.0)
    c_scale_op.Set(Gf.Vec3f(hr, hr, max(0.45, hr * 0.65)))

    _define_cyl(stage, f"{h_path}/Cloud/Puddle", (0.0, 0.0, 0.015), 0.96, 0.02, axis="Z", mat=mats["haz_puddle"])
    puff_specs = [
        ("P0", (0.0, 0.0, 0.34), 0.62, mats["haz_cloud_inner"]),
        ("P1", (0.36, 0.22, 0.48), 0.56, mats["haz_cloud_outer"]),
        ("P2", (-0.34, 0.28, 0.52), 0.54, mats["haz_cloud_outer"]),
        ("P3", (0.24, -0.35, 0.44), 0.58, mats["haz_cloud_outer"]),
        ("P4", (-0.30, -0.26, 0.62), 0.50, mats["haz_cloud_outer"]),
        ("P5", (0.05, 0.05, 0.78), 0.46, mats["haz_cloud_outer"]),
    ]
    for pname, ppos, prad, pmat in puff_specs:
        _define_sphere(stage, f"{h_path}/Cloud/{pname}", ppos, prad, mat=pmat, scale=(1.15, 1.15, 0.72))

    h_light = UsdLux.SphereLight.Define(stage, f"{h_path}/ToxicGlow")
    h_light.CreateIntensityAttr(2600.0)
    h_light.CreateRadiusAttr(0.25)
    h_light.CreateColorAttr(Gf.Vec3f(0.75, 0.95, 0.15))
    _disable_light_shadows(h_light.GetPrim())
    _set_xform_trs(h_light.GetPrim(), pos=(0.0, 0.0, 0.55))

    return {"mode": "ultra", "c_rot_op": c_rot_op, "c_scale_op": c_scale_op, "x": hx, "y": hy, "last_r": hr}


# ==============================================================================
# UNIFIED ARENA BUILDER (Dispatches Simple vs Ultra cleanly)
# ==============================================================================

def build_procedural_arena(world: World, gt_state: dict, quality_mode: str) -> Dict[str, Any]:
    half_m = float(gt_state.get("arena_half_size_m", 15.0))
    _apply_rtx_render_settings(quality_mode, half_m=half_m)
    stage = omni.usd.get_context().get_stage()
    world_half = float(gt_state.get("half_size_m", half_m + 1.75))
    ent = gt_state.get("entrance") or {}
    edge = str(ent.get("edge", "west")).lower()
    off = float(ent.get("offset_m", 0.0))
    door_w = float(ent.get("door_width_m", 2.20))
    bay_d = float(ent.get("bay_depth_m", 1.40))
    bay_w = float(ent.get("bay_width_m", 2.80))
    comp_mode = bool(gt_state.get("competitive_mode", False))

    d_half = door_w * 0.5
    max_off = max(0.0, half_m - bay_w * 0.5 - 0.25)
    c_off = float(np.clip(off, -max_off, max_off))

    if edge == "west":
        bay_center = (-half_m - bay_d * 0.5, c_off)
    elif edge == "east":
        bay_center = (half_m + bay_d * 0.5, c_off)
    elif edge == "south":
        bay_center = (c_off, -half_m - bay_d * 0.5)
    else:
        bay_center = (c_off, half_m + bay_d * 0.5)

    _ensure_lighting(quality_mode, bay_xy=bay_center, half_m=half_m)

    perim_segs = []
    if edge == "west":
        perim_segs += [
            {"x1": -half_m, "y1": -half_m, "x2": -half_m, "y2": c_off - d_half, "thickness": 0.28, "kind": "wall"},
            {"x1": -half_m, "y1": c_off + d_half, "x2": -half_m, "y2": half_m, "thickness": 0.28, "kind": "wall"},
        ]
    else:
        perim_segs.append({"x1": -half_m, "y1": -half_m, "x2": -half_m, "y2": half_m, "thickness": 0.28, "kind": "wall"})

    if edge == "east":
        perim_segs += [
            {"x1": half_m, "y1": -half_m, "x2": half_m, "y2": c_off - d_half, "thickness": 0.28, "kind": "wall"},
            {"x1": half_m, "y1": c_off + d_half, "x2": half_m, "y2": half_m, "thickness": 0.28, "kind": "wall"},
        ]
    else:
        perim_segs.append({"x1": half_m, "y1": -half_m, "x2": half_m, "y2": half_m, "thickness": 0.28, "kind": "wall"})

    if edge == "south":
        perim_segs += [
            {"x1": -half_m, "y1": -half_m, "x2": c_off - d_half, "y2": -half_m, "thickness": 0.28, "kind": "wall"},
            {"x1": c_off + d_half, "y1": -half_m, "x2": half_m, "y2": -half_m, "thickness": 0.28, "kind": "wall"},
        ]
    else:
        perim_segs.append({"x1": -half_m, "y1": -half_m, "x2": half_m, "y2": -half_m, "thickness": 0.28, "kind": "wall"})

    if edge == "north":
        perim_segs += [
            {"x1": -half_m, "y1": half_m, "x2": c_off - d_half, "y2": half_m, "thickness": 0.28, "kind": "wall"},
            {"x1": c_off + d_half, "y1": half_m, "x2": half_m, "y2": half_m, "thickness": 0.28, "kind": "wall"},
        ]
    else:
        perim_segs.append({"x1": -half_m, "y1": half_m, "x2": half_m, "y2": half_m, "thickness": 0.28, "kind": "wall"})

    hb = bay_w * 0.5
    if edge == "west":
        bx = -half_m - bay_d
        bay_segs = [
            {"x1": bx, "y1": c_off - hb, "x2": -half_m, "y2": c_off - hb, "thickness": 0.22, "kind": "wall"},
            {"x1": bx, "y1": c_off + hb, "x2": -half_m, "y2": c_off + hb, "thickness": 0.22, "kind": "wall"},
            {"x1": bx, "y1": c_off - hb, "x2": bx, "y2": c_off + hb, "thickness": 0.22, "kind": "wall"},
        ]
        portal_pos, portal_size = (-half_m, c_off, 1.88), (0.12, door_w, 0.12)
    elif edge == "east":
        bx = half_m + bay_d
        bay_segs = [
            {"x1": half_m, "y1": c_off - hb, "x2": bx, "y2": c_off - hb, "thickness": 0.22, "kind": "wall"},
            {"x1": half_m, "y1": c_off + hb, "x2": bx, "y2": c_off + hb, "thickness": 0.22, "kind": "wall"},
            {"x1": bx, "y1": c_off - hb, "x2": bx, "y2": c_off + hb, "thickness": 0.22, "kind": "wall"},
        ]
        portal_pos, portal_size = (half_m, c_off, 1.88), (0.12, door_w, 0.12)
    elif edge == "south":
        by = -half_m - bay_d
        bay_segs = [
            {"x1": c_off - hb, "y1": by, "x2": c_off - hb, "y2": -half_m, "thickness": 0.22, "kind": "wall"},
            {"x1": c_off + hb, "y1": by, "x2": c_off + hb, "y2": -half_m, "thickness": 0.22, "kind": "wall"},
            {"x1": c_off - hb, "y1": by, "x2": c_off + hb, "y2": by, "thickness": 0.22, "kind": "wall"},
        ]
        portal_pos, portal_size = (c_off, -half_m, 1.88), (door_w, 0.12, 0.12)
    else:
        by = half_m + bay_d
        bay_segs = [
            {"x1": c_off - hb, "y1": half_m, "x2": c_off - hb, "y2": by, "thickness": 0.22, "kind": "wall"},
            {"x1": c_off + hb, "y1": half_m, "x2": c_off + hb, "y2": by, "thickness": 0.22, "kind": "wall"},
            {"x1": c_off - hb, "y1": by, "x2": c_off + hb, "y2": by, "thickness": 0.22, "kind": "wall"},
        ]
        portal_pos, portal_size = (c_off, half_m, 1.88), (door_w, 0.12, 0.12)

    floor_span = world_half * 2.0
    robots_init = gt_state.get("robots", [])
    dyn_raw = gt_state.get("dynamic_xy")
    has_dyn = isinstance(dyn_raw, list) and len(dyn_raw) >= 2
    dyn_xy = [float(dyn_raw[0]), float(dyn_raw[1])] if has_dyn else [0.0, 0.0]

    # ------------------------------------------------------------------
    # ULTRA RTX 5060 Ti MODE (Textured PBR + NVIDIA USD Assets + Fog)
    # ------------------------------------------------------------------
    if quality_mode == "ultra" and stage is not None:
        mats = _build_ultra_materials(stage, half_m)
        nv_assets = _resolve_nvidia_assets()

        env_type = str(gt_state.get("environment_type", "building")).lower()
        terrain_id = str(gt_state.get("terrain_id") or "").lower()
        is_outdoor_terrain = (env_type in ("terrain", "city")) or bool(terrain_id) or (half_m >= 40.0 and len(gt_state.get("floors") or []) <= 1)

        # Realistic per-biome PBR materials for 1-floor outdoor terrains (Desert, Cave, Village, Plane Crash)
        biome_palettes = {
            "desert_canyon": {
                "floor": (0.48, 0.34, 0.20),
                "wall": (0.60, 0.32, 0.18),
                "roof": (0.72, 0.42, 0.24),
                "road": (0.10, 0.42, 0.62),  # flash-flood riverbed
                "wall_h": 3.4,
            },
            "organic_cave": {
                "floor": (0.10, 0.12, 0.15),
                "wall": (0.20, 0.23, 0.28),
                "roof": (0.26, 0.30, 0.36),
                "road": (0.14, 0.18, 0.22),
                "wall_h": 3.8,
            },
            "earthquake_village": {
                "floor": (0.24, 0.22, 0.19),
                "wall": (0.50, 0.43, 0.36),
                "roof": (0.54, 0.25, 0.17),  # terracotta tile roofs
                "road": (0.16, 0.17, 0.20),
                "wall_h": 3.2,
            },
            "plane_crash": {
                "floor": (0.18, 0.21, 0.16),
                "wall": (0.62, 0.66, 0.72),  # aluminum fuselage & wings
                "roof": (0.70, 0.74, 0.80),
                "road": (0.12, 0.10, 0.09),
                "wall_h": 3.0,
            },
        }
        bp = biome_palettes.get(terrain_id)
        if is_outdoor_terrain and bp is not None:
            floor_mat = _create_pbr_material(stage, "/World/Materials/BiomeFloor", diffuse=bp["floor"], roughness=0.90, metallic=0.02)
            biome_wall_mat = _create_pbr_material(stage, "/World/Materials/BiomeWall", diffuse=bp["wall"], roughness=0.78, metallic=0.35 if terrain_id == "plane_crash" else 0.05)
            mat_roof = _create_pbr_material(stage, "/World/Materials/TerrainRoof", diffuse=bp["roof"], roughness=0.68, metallic=0.35 if terrain_id == "plane_crash" else 0.06)
            mat_road = _create_pbr_material(stage, "/World/Materials/TerrainRoad", diffuse=bp["road"], roughness=0.18 if terrain_id == "desert_canyon" else 0.82, metallic=0.12 if terrain_id == "desert_canyon" else 0.02)
            terrain_wall_h = float(bp["wall_h"])
        else:
            floor_mat = mats["asphalt"]
            biome_wall_mat = None
            mat_roof = _create_pbr_material(stage, "/World/Materials/TerrainRoof", diffuse=(0.24, 0.29, 0.38), roughness=0.68, metallic=0.12)
            mat_road = _create_pbr_material(stage, "/World/Materials/TerrainRoad", diffuse=(0.14, 0.16, 0.20), roughness=0.85, metallic=0.02)
            terrain_wall_h = min(28.0, max(6.0, half_m * 0.015)) if env_type == "city" else (2.6 if half_m >= 40.0 else 1.25)

        _define_box(stage, "/World/ArenaFloor", (0.0, 0.0, -0.05), (floor_span, floor_span, 0.10), floor_mat)

        perim_h = 0.55 if is_outdoor_terrain else 1.18
        for idx, pseg in enumerate(perim_segs):
            _spawn_segment_ultra(stage, mats, f"/World/Perimeter_{idx}", pseg, height_z=perim_h, is_perimeter=True)
        for idx, bseg in enumerate(bay_segs):
            _spawn_segment_ultra(stage, mats, f"/World/EntryBay_{idx}", bseg, height_z=1.25, is_bay=True)
        _define_box(stage, "/World/Portal_Header", (portal_pos[0], portal_pos[1], 1.30), portal_size, mats["portal_glow"])
        _define_box(stage, "/World/Portal_FloorStrip", (portal_pos[0], portal_pos[1], 0.008), (portal_size[0], portal_size[1], 0.016), mats["portal_glow"])

        for idx, seg in enumerate(gt_state.get("walls", [])):
            if biome_wall_mat is not None and str(seg.get("kind", "wall")) == "wall":
                x1, y1 = float(seg["x1"]), float(seg["y1"])
                x2, y2 = float(seg["x2"]), float(seg["y2"])
                ln = max(0.30, math.hypot(x2 - x1, y2 - y1))
                ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
                th = max(0.35, float(seg.get("thickness", 0.45)))
                _define_box(stage, f"/World/Struct_{idx}", ((x1 + x2) * 0.5, (y1 + y2) * 0.5, terrain_wall_h * 0.5), (ln, th, terrain_wall_h), biome_wall_mat, rot_z_deg=ang)
            else:
                _spawn_segment_ultra(stage, mats, f"/World/Struct_{idx}", seg, height_z=terrain_wall_h if str(seg.get("kind", "wall")) == "wall" else min(1.4, terrain_wall_h * 0.45))

        # Rich 3D Outdoor Terrain & Mega-City Props (water pools, rivers, parks, plazas, roads, scorched trenches & FLUSH solid roofs/skyscrapers)
        t_props = gt_state.get("terrain_props") or []
        if t_props:
            mat_water = _create_pbr_material(stage, "/World/Materials/TerrainWater", diffuse=(0.06, 0.48, 0.78), roughness=0.06, metallic=0.18, opacity=0.82, emissive=(0.02, 0.16, 0.28))
            mat_park = _create_pbr_material(stage, "/World/Materials/TerrainPark", diffuse=(0.12, 0.44, 0.22), roughness=0.85, metallic=0.02)
            mat_plaza = _create_pbr_material(stage, "/World/Materials/TerrainPlaza", diffuse=(0.34, 0.33, 0.30), roughness=0.78, metallic=0.04)
            mat_scorch = _create_pbr_material(stage, "/World/Materials/TerrainScorch", diffuse=(0.09, 0.05, 0.03), roughness=0.92, metallic=0.02, emissive=(0.22, 0.06, 0.01))
            for p_idx, tp in enumerate(t_props):
                kind = str(tp.get("kind", ""))
                if kind == "water_pool":
                    _define_cyl(stage, f"/World/TerrainProp_{p_idx}", (float(tp.get("x", 0.0)), float(tp.get("y", 0.0)), 0.04), max(0.8, float(tp.get("radius", 3.5))), 0.08, axis="Z", mat=mat_water)
                elif kind == "park":
                    _define_cyl(stage, f"/World/TerrainProp_{p_idx}", (float(tp.get("x", 0.0)), float(tp.get("y", 0.0)), 0.035), max(1.0, float(tp.get("radius", 8.0))), 0.07, axis="Z", mat=mat_park)
                elif kind == "plaza":
                    _define_cyl(stage, f"/World/TerrainProp_{p_idx}", (float(tp.get("x", 0.0)), float(tp.get("y", 0.0)), 0.035), max(1.0, float(tp.get("radius", 5.0))), 0.07, axis="Z", mat=mat_plaza)
                elif kind in ("road", "river", "scorch_trench"):
                    x1, y1 = float(tp.get("x1", 0.0)), float(tp.get("y1", 0.0))
                    x2, y2 = float(tp.get("x2", 0.0)), float(tp.get("y2", 0.0))
                    ln = max(0.5, math.hypot(x2 - x1, y2 - y1))
                    ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
                    wd = max(0.8, float(tp.get("width", 4.0)))
                    m_strip = mat_water if kind == "river" else (mat_scorch if kind == "scorch_trench" else mat_road)
                    _define_box(stage, f"/World/TerrainProp_{p_idx}", ((x1 + x2) * 0.5, (y1 + y2) * 0.5, 0.03), (ln, wd, 0.06), m_strip, rot_z_deg=ang)
                elif kind == "roof_poly":
                    pts = tp.get("pts") or []
                    if len(pts) >= 3:
                        try:
                            mesh = UsdGeom.Mesh.Define(stage, f"/World/TerrainProp_{p_idx}")
                            z_top = terrain_wall_h + 0.02  # Flush directly on top of the 3D walls!
                            vtx = [Gf.Vec3f(float(pt[0]), float(pt[1]), z_top) for pt in pts]
                            mesh.CreatePointsAttr(Vt.Vec3fArray(vtx))
                            mesh.CreateFaceVertexCountsAttr(Vt.IntArray([len(vtx)]))
                            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(list(range(len(vtx)))))
                            mesh.CreateDoubleSidedAttr(True)
                            _bind_material(mesh.GetPrim(), mat_roof)
                        except Exception:
                            pass

        # Multi-floor Clean Exploded Architectural Cutaway (Floors 2..4):
        # - No milky overlapping glass planes (zero glare, 100% razor-sharp visibility on every floor!)
        # - 4 vertical steel corner columns connecting all floors cleanly
        # - Generous vertical spacing (7.2m) + subtle dark structural ribs + crisp color-coded walls
        # - Live 1-click floor isolation synced with F1/F2/F3/F4 dashboard buttons!
        FLOOR_Z_STEP = 7.2
        floors_gt = gt_state.get("floors") or []
        max_fl_num = max([1] + [int(f.get("floor", 1)) for f in floors_gt])
        if max_fl_num >= 2:
            col_h = (max_fl_num - 1) * FLOOR_Z_STEP + 1.35
            col_mat = _create_pbr_material(stage, "/World/Materials/SteelColumn", diffuse=(0.14, 0.18, 0.24), roughness=0.42, metallic=0.75)
            for c_idx, (cx_p, cy_p) in enumerate([(-half_m, -half_m), (half_m, -half_m), (-half_m, half_m), (half_m, half_m)]):
                cp = _define_box(stage, f"/World/BuildingColumn_{c_idx}", (cx_p, cy_p, col_h * 0.5), (0.34, 0.34, col_h), col_mat)
                cp.CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)

        upper_floor_roots: Dict[int, str] = {}
        for fl_obj in floors_gt:
            fl_num = int(fl_obj.get("floor", 1))
            if fl_num <= 1:
                continue
            z_base = (fl_num - 1) * FLOOR_Z_STEP
            fl_root = f"/World/UpperFloor_{fl_num}"
            UsdGeom.Xform.Define(stage, fl_root)
            upper_floor_roots[fl_num] = fl_root

            frame_col = (0.14, 0.68, 0.86) if fl_num == 2 else ((0.88, 0.56, 0.16) if fl_num == 3 else (0.62, 0.44, 0.88))
            frame_mat = _create_pbr_material(
                stage,
                f"/World/Materials/FloorFrame_{fl_num}",
                diffuse=frame_col,
                roughness=0.35,
                metallic=0.45,
                emissive=(frame_col[0] * 0.16, frame_col[1] * 0.16, frame_col[2] * 0.16),
            )
            rib_mat = _create_pbr_material(
                stage,
                f"/World/Materials/FloorRib_{fl_num}",
                diffuse=(0.16, 0.22, 0.30),
                roughness=0.55,
                metallic=0.35,
            )

            # 4 crisp color-coded structural perimeter deck beams (zero milky glass glare!)
            span = half_m * 2.0
            for g_idx, (gx, gy, gsx, gsy) in enumerate([
                (0.0, -half_m, span, 0.18),
                (0.0, half_m, span, 0.18),
                (-half_m, 0.0, 0.18, span),
                (half_m, 0.0, 0.18, span),
            ]):
                gp = _define_box(stage, f"{fl_root}/Frame_{g_idx}", (gx, gy, z_base - 0.05), (gsx, gsy, 0.10), frame_mat)
                gp.CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)

            # Subtle dark-slate open floor grid ribs (every ~10m, zero shadow, zero clutter)
            rib_step = max(8.0, round(half_m / 2.0))
            r_pos = -half_m + rib_step
            r_cnt = 0
            while r_pos < half_m - 1.0:
                rxp = _define_box(stage, f"{fl_root}/RibX_{r_cnt}", (0.0, r_pos, z_base - 0.03), (span, 0.05, 0.03), rib_mat)
                rxp.CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
                ryp = _define_box(stage, f"{fl_root}/RibY_{r_cnt}", (r_pos, 0.0, z_base - 0.03), (0.05, span, 0.03), rib_mat)
                ryp.CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
                r_pos += rib_step
                r_cnt += 1

            # Matte rich architectural walls (no white bloom glare!) with crisp non-blinding top cap
            wall_mat = _create_pbr_material(
                stage,
                f"/World/Materials/UpperWall_{fl_num}",
                diffuse=(0.18, 0.36, 0.48) if fl_num == 2 else ((0.46, 0.32, 0.18) if fl_num == 3 else (0.34, 0.24, 0.46)),
                roughness=0.68,
                metallic=0.10,
            )
            trim_mat = _create_pbr_material(
                stage,
                f"/World/Materials/UpperWallTrim_{fl_num}",
                diffuse=frame_col,
                roughness=0.40,
                metallic=0.35,
            )
            for w_idx, wseg in enumerate(fl_obj.get("walls") or []):
                x1, y1 = float(wseg.get("x1", 0.0)), float(wseg.get("y1", 0.0))
                x2, y2 = float(wseg.get("x2", 0.0)), float(wseg.get("y2", 0.0))
                length = max(0.25, math.hypot(x2 - x1, y2 - y1))
                ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
                thick = max(0.22, float(wseg.get("thickness", 0.26)))
                h_z = 1.25 if str(wseg.get("kind", "wall")) == "wall" else 0.65
                mx, my = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                wp = _define_box(stage, f"{fl_root}/Wall_{w_idx}", (mx, my, z_base + h_z * 0.5), (length, thick, h_z), wall_mat, rot_z_deg=ang)
                wp.CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
                tp_w = _define_box(stage, f"{fl_root}/WallTrim_{w_idx}", (mx, my, z_base + h_z + 0.025), (length, thick + 0.02, 0.05), trim_mat, rot_z_deg=ang)
                tp_w.CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)

        stair_mat = _create_pbr_material(
            stage,
            "/World/Materials/StaircaseMetal",
            diffuse=(0.24, 0.78, 0.96),
            roughness=0.35,
            metallic=0.65,
            emissive=(0.04, 0.16, 0.24),
        )
        for st_idx, st in enumerate(gt_state.get("stairs") or []):
            bot_xy = st.get("bot_xy") or [0.0, 0.0]
            top_xy = st.get("top_xy") or [2.0, 0.0]
            f_from = int(st.get("from_floor", 1))
            f_to = int(st.get("to_floor", 2))
            z_bot = (f_from - 1) * FLOOR_Z_STEP
            z_top = (f_to - 1) * FLOOR_Z_STEP
            bx, by = float(bot_xy[0]), float(bot_xy[1])
            tx, ty = float(top_xy[0]), float(top_xy[1])
            ang = math.degrees(math.atan2(ty - by, tx - bx))
            steps_n = 8
            step_len = max(0.32, math.hypot(tx - bx, ty - by) / steps_n)
            for k in range(steps_n):
                frac = (k + 0.5) / steps_n
                sx = bx + (tx - bx) * frac
                sy = by + (ty - by) * frac
                sz = z_bot + (z_top - z_bot) * frac
                _define_box(
                    stage,
                    f"/World/Stair_{st_idx}_Step_{k}",
                    (sx, sy, sz),
                    (step_len * 0.96, 1.35, 0.14),
                    stair_mat,
                    rot_z_deg=ang,
                )

        dyn_meta = _spawn_ultra_dyn_agv(stage, mats, dyn_xy[0], dyn_xy[1])
        if not has_dyn:
            dyn_meta["t_op"].Set(Gf.Vec3d(0.0, 0.0, -8.0))

        survivor_prims: Dict[str, Any] = {}
        for idx, sv in enumerate(gt_state.get("survivors", [])):
            sid = str(sv.get("id", f"SURV-{idx + 1}"))
            sx, sy = float(sv.get("x", 0.0)), float(sv.get("y", 0.0))
            st_key = str(sv.get("status", "discovered" if sv.get("discovered") else "hidden"))
            survivor_prims[sid] = _spawn_ultra_human_survivor(
                stage, mats, nv_assets, idx, sx, sy, st_key, bool(sv.get("discovered"))
            )

        hazard_prims: List[Dict[str, Any]] = []
        for idx, hz in enumerate(gt_state.get("hazards", [])):
            hx, hy = float(hz.get("x", 0.0)), float(hz.get("y", 0.0))
            hr = max(0.35, float(hz.get("radius_m", 0.45)))
            hazard_prims.append(_spawn_ultra_hazmat_cloud(stage, mats, idx, hx, hy, hr))

        scale_mult = max(0.95, min(2.35, half_m / 22.0)) if half_m >= 35.0 else max(0.95, min(1.45, half_m / 13.5))
        num_bots = max(1, len(robots_init)) if robots_init else 10
        rovers = []
        for i in range(num_bots):
            bot_init = robots_init[i] if i < len(robots_init) else {}
            rx = float(bot_init.get("x", bay_center[0]))
            ry = float(bot_init.get("y", bay_center[1] - 0.8 + i * 0.18))
            u_cls = str(bot_init.get("unit_class", "scout")).lower()
            state_key, col = _rover_visual_state(bot_init, comp_mode)
            r_meta = _spawn_ultra_rover(stage, mats, nv_assets, i, rx, ry, u_cls, col, scale_mult=scale_mult)
            r_meta["state_key"] = state_key
            rovers.append(r_meta)

        fpv_cam = None
        if IsaacCamera is not None:
            try:
                fpv_cam = IsaacCamera(prim_path="/World/FpvSensorCam", resolution=(480, 270), frequency=15)
            except Exception:
                fpv_cam = None

        cam_dist = max(20.0, half_m * 1.90)
        set_camera_view(
            eye=np.array([0.0, -cam_dist * 0.65, cam_dist * 0.90], dtype=np.float64),
            target=np.array([0.0, 0.0, 0.0], dtype=np.float64),
        )
        drone_objs = []
        for u_i in range(6):
            drone_objs.append(
                world.scene.add(
                    VisualCylinder(
                        prim_path=f"/World/MicroDrone_{u_i}",
                        name=f"micro_drone_{u_i}",
                        position=np.array([0.0, 0.0, -8.0], dtype=np.float64),
                        radius=0.38,
                        height=0.14,
                        color=np.array([0.22, 0.85, 0.98], dtype=np.float32),
                    )
                )
            )
        moving_haz_objs = []
        mh_rad = 2.05 if half_m >= 40.0 else 1.15
        for mh_i in range(4):
            moving_haz_objs.append(
                world.scene.add(
                    VisualSphere(
                        prim_path=f"/World/MovingHazard_{mh_i}",
                        name=f"moving_hazard_{mh_i}",
                        position=np.array([0.0, 0.0, -10.0], dtype=np.float64),
                        radius=mh_rad,
                        color=np.array([0.98, 0.36, 0.14], dtype=np.float32),
                    )
                )
            )
        return {
            "mode": "ultra",
            "half_m": half_m,
            "rovers": rovers,
            "drones": drone_objs,
            "moving_hazards": moving_haz_objs,
            "upper_floor_roots": upper_floor_roots,
            "last_view_floor": -1,
            "dyn": dyn_meta,
            "survivors": survivor_prims,
            "hazards": hazard_prims,
            "fpv_cam": fpv_cam,
        }

    # ------------------------------------------------------------------
    # SIMPLE MODE (Potato PC — lightweight cuboids & cylinders)
    # ------------------------------------------------------------------
    world.scene.add(
        FixedCuboid(
            prim_path="/World/ArenaFloor",
            name="arena_floor",
            position=np.array([0.0, 0.0, -0.05], dtype=np.float64),
            scale=np.array([floor_span, floor_span, 0.10], dtype=np.float64),
            color=np.array([0.06, 0.09, 0.14], dtype=np.float32),
        )
    )
    for idx, pseg in enumerate(perim_segs):
        _spawn_segment_simple(world, f"/World/Perimeter_{idx}", f"perim_{idx}", pseg, height_z=1.25, is_perimeter=True)
    for idx, bseg in enumerate(bay_segs):
        _spawn_segment_simple(world, f"/World/EntryBay_{idx}", f"bay_{idx}", bseg, height_z=1.25, is_perimeter=False)
    for idx, seg in enumerate(gt_state.get("walls", [])):
        _spawn_segment_simple(world, f"/World/Struct_{idx}", f"struct_{idx}", seg, height_z=1.10, is_perimeter=False)

    # Multi-floor architectural slabs, upper walls & stepped staircases (Simple Mode)
    FLOOR_Z_STEP = 4.2
    for fl_obj in (gt_state.get("floors") or []):
        fl_num = int(fl_obj.get("floor", 1))
        if fl_num <= 1:
            continue
        z_base = (fl_num - 1) * FLOOR_Z_STEP
        world.scene.add(
            VisualCuboid(
                prim_path=f"/World/UpperFloor_{fl_num}_Slab",
                name=f"upper_floor_{fl_num}_slab",
                position=np.array([0.0, 0.0, z_base - 0.05], dtype=np.float64),
                scale=np.array([half_m * 2.0, half_m * 2.0, 0.08], dtype=np.float64),
                color=np.array([0.10, 0.14, 0.24], dtype=np.float32),
            )
        )
        for w_idx, wseg in enumerate(fl_obj.get("walls") or []):
            x1, y1 = float(wseg.get("x1", 0.0)), float(wseg.get("y1", 0.0))
            x2, y2 = float(wseg.get("x2", 0.0)), float(wseg.get("y2", 0.0))
            length = max(0.25, math.hypot(x2 - x1, y2 - y1))
            ang = math.atan2(y2 - y1, x2 - x1)
            thick = max(0.18, float(wseg.get("thickness", 0.22)))
            h_z = 1.05 if str(wseg.get("kind", "wall")) == "wall" else 0.55
            world.scene.add(
                VisualCuboid(
                    prim_path=f"/World/UpperFloor_{fl_num}_Wall_{w_idx}",
                    name=f"uf_{fl_num}_w_{w_idx}",
                    position=np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5, z_base + h_z * 0.5], dtype=np.float64),
                    orientation=_yaw_to_quat_wxyz(ang),
                    scale=np.array([length, thick, h_z], dtype=np.float64),
                    color=np.array([0.36, 0.42, 0.68], dtype=np.float32),
                )
            )
    for st_idx, st in enumerate(gt_state.get("stairs") or []):
        bot_xy = st.get("bot_xy") or [0.0, 0.0]
        top_xy = st.get("top_xy") or [2.0, 0.0]
        z_bot = (int(st.get("from_floor", 1)) - 1) * FLOOR_Z_STEP
        z_top = (int(st.get("to_floor", 2)) - 1) * FLOOR_Z_STEP
        bx, by = float(bot_xy[0]), float(bot_xy[1])
        tx, ty = float(top_xy[0]), float(top_xy[1])
        ang = math.atan2(ty - by, tx - bx)
        steps_n = 7
        step_len = max(0.32, math.hypot(tx - bx, ty - by) / steps_n)
        for k in range(steps_n):
            frac = (k + 0.5) / steps_n
            world.scene.add(
                VisualCuboid(
                    prim_path=f"/World/Stair_{st_idx}_Step_{k}",
                    name=f"stair_{st_idx}_s_{k}",
                    position=np.array([bx + (tx - bx) * frac, by + (ty - by) * frac, z_bot + (z_top - z_bot) * frac], dtype=np.float64),
                    orientation=_yaw_to_quat_wxyz(ang),
                    scale=np.array([step_len * 0.94, 1.30, 0.14], dtype=np.float64),
                    color=np.array([0.22, 0.78, 0.96], dtype=np.float32),
                )
            )

    dyn_h = 0.70
    dyn_cube = world.scene.add(
        VisualCuboid(
            prim_path="/World/DynamicObstacle",
            name="dynamic_obstacle",
            position=np.array([dyn_xy[0], dyn_xy[1], dyn_h * 0.5 if has_dyn else -6.0], dtype=np.float64),
            scale=np.array([0.60, 0.60, dyn_h], dtype=np.float64),
            color=np.array([0.98, 0.42, 0.52], dtype=np.float32),
        )
    )

    survivor_prims = {}
    for idx, sv in enumerate(gt_state.get("survivors", [])):
        sid = str(sv.get("id", f"SURV-{idx + 1}"))
        sx, sy = float(sv.get("x", 0.0)), float(sv.get("y", 0.0))
        st_key = str(sv.get("status", "discovered" if sv.get("discovered") else "hidden"))
        s_col = COLOR_SURV_RESCUED if st_key == "rescued" else (COLOR_SURV_FOUND if sv.get("discovered") else COLOR_SURV_HIDDEN)
        p_path = f"/World/Survivor_{idx}"
        cyl = world.scene.add(
            VisualCylinder(
                prim_path=p_path,
                name=f"survivor_{idx}",
                position=np.array([sx, sy, 0.45], dtype=np.float64),
                radius=0.22,
                height=0.90,
                color=s_col,
            )
        )
        survivor_prims[sid] = {"mode": "simple", "obj": cyl, "path": p_path, "status": st_key}

    hazard_prims = []
    for idx, hz in enumerate(gt_state.get("hazards", [])):
        hx, hy = float(hz.get("x", 0.0)), float(hz.get("y", 0.0))
        hr = max(0.30, float(hz.get("radius_m", 0.45)))
        sph = world.scene.add(
            VisualSphere(
                prim_path=f"/World/Hazard_{idx}",
                name=f"hazard_{idx}",
                position=np.array([hx, hy, 0.18], dtype=np.float64),
                radius=1.0,
                scale=np.array([hr, hr, max(0.28, hr * 0.55)], dtype=np.float64),
                color=COLOR_HAZARD,
            )
        )
        hazard_prims.append({"mode": "simple", "obj": sph, "x": hx, "y": hy})

    rover_h = min(2.4, max(0.32, half_m * 0.022))
    rover_xy = min(3.8, max(0.50, half_m * 0.035))
    num_bots = max(1, len(robots_init)) if robots_init else 10
    rovers = []
    for i in range(num_bots):
        bot_init = robots_init[i] if i < len(robots_init) else {}
        rx = float(bot_init.get("x", -half_m - 0.7))
        ry = float(bot_init.get("y", -0.9 + i * 0.2))
        state_key, col = _rover_visual_state(bot_init, comp_mode)
        p_path = f"/World/Rover_{i}"
        rover = world.scene.add(
            VisualCuboid(
                prim_path=p_path,
                name=f"rover_{i}",
                position=np.array([rx, ry, rover_h * 0.5], dtype=np.float64),
                scale=np.array([rover_xy * 1.25, rover_xy, rover_h], dtype=np.float64),
                color=col,
            )
        )
        lidar_obj = world.scene.add(
            VisualCuboid(
                prim_path=f"/World/Rover_{i}_Lidar",
                name=f"rover_{i}_lidar",
                position=np.array([rx, ry, rover_h + 0.08], dtype=np.float64),
                scale=np.array([rover_xy * 0.65, rover_xy * 0.22, 0.12], dtype=np.float64),
                color=np.array([0.85, 0.96, 1.0], dtype=np.float32),
            )
        )
        led_path = f"/World/Rover_{i}_Led"
        led_obj = world.scene.add(
            VisualSphere(
                prim_path=led_path,
                name=f"rover_{i}_led",
                position=np.array([rx, ry, rover_h + 0.22], dtype=np.float64),
                radius=max(0.08, rover_xy * 0.18),
                color=col,
            )
        )
        cradle_obj = world.scene.add(
            VisualCuboid(
                prim_path=f"/World/Rover_{i}_Cradle",
                name=f"rover_{i}_cradle",
                position=np.array([rx, ry, -5.0], dtype=np.float64),
                scale=np.array([rover_xy * 0.85, rover_xy * 0.85, 0.10], dtype=np.float64),
                color=np.array([0.98, 0.84, 0.18], dtype=np.float32),
            )
        )
        rovers.append({
            "mode": "simple",
            "obj": rover,
            "path": p_path,
            "lidar": lidar_obj,
            "led": led_obj,
            "led_path": led_path,
            "cradle": cradle_obj,
            "h": rover_h,
            "state_key": state_key,
        })

    cam_z = max(24.0, half_m * 2.4)
    set_camera_view(
        eye=np.array([0.0, -0.01, cam_z], dtype=np.float64),
        target=np.array([0.0, 0.0, 0.0], dtype=np.float64),
    )
    drone_objs_simple = []
    for u_i in range(6):
        drone_objs_simple.append(
            world.scene.add(
                VisualCylinder(
                    prim_path=f"/World/MicroDrone_{u_i}",
                    name=f"micro_drone_{u_i}",
                    position=np.array([0.0, 0.0, -8.0], dtype=np.float64),
                    radius=0.36,
                    height=0.14,
                    color=np.array([0.22, 0.85, 0.98], dtype=np.float32),
                )
            )
        )
    moving_haz_simple = []
    for mh_i in range(4):
        moving_haz_simple.append(
            world.scene.add(
                VisualSphere(
                    prim_path=f"/World/MovingHazard_{mh_i}",
                    name=f"moving_hazard_{mh_i}",
                    position=np.array([0.0, 0.0, -10.0], dtype=np.float64),
                    radius=1.05,
                    color=np.array([0.98, 0.36, 0.14], dtype=np.float32),
                )
            )
        )
    return {
        "mode": "simple",
        "half_m": half_m,
        "rovers": rovers,
        "drones": drone_objs_simple,
        "moving_hazards": moving_haz_simple,
        "dyn": {"mode": "simple", "obj": dyn_cube, "h": dyn_h},
        "survivors": survivor_prims,
        "hazards": hazard_prims,
        "fpv_cam": None,
    }


# ==============================================================================
# DEBUG DRAW OVERLAYS
# ==============================================================================

_ISAAC_ROVER_TRAILS: dict = {}


def draw_3d_overlays(draw_iface, live_state: dict) -> None:
    if draw_iface is None:
        return
    try:
        draw_iface.clear_lines()
        draw_iface.clear_points()

        line_starts: List[Tuple[float, float, float]] = []
        line_ends: List[Tuple[float, float, float]] = []
        line_colors: List[Tuple[float, float, float, float]] = []
        line_widths: List[float] = []

        pt_coords: List[Tuple[float, float, float]] = []
        pt_colors: List[Tuple[float, float, float, float]] = []
        pt_sizes: List[float] = []

        bots = live_state.get("robots", [])
        active_bots = [b for b in bots if b.get("active", True)]
        comms_pairs = live_state.get("comms_pairs") or []
        bot_by_id = {int(b.get("id", idx)): b for idx, b in enumerate(bots)}

        # Glowing 3D breadcrumb movement trails behind active rovers
        for idx, b in enumerate(active_bots):
            bid = int(b.get("id", idx))
            bx, by = float(b.get("x", 0.0)), float(b.get("y", 0.0))
            bz = max(0.0, (float(b.get("z_level", b.get("floor", 1))) - 1.0) * 7.2) + 0.14
            tr = _ISAAC_ROVER_TRAILS.setdefault(bid, [])
            if not tr or math.hypot(bx - tr[-1][0], by - tr[-1][1]) > 0.35:
                tr.append((bx, by, bz))
                if len(tr) > 22:
                    tr.pop(0)
            for k in range(1, len(tr)):
                frac = k / max(1, len(tr))
                line_starts.append(tr[k - 1])
                line_ends.append(tr[k])
                line_colors.append((0.22, 0.78, 0.98, 0.14 + 0.52 * frac))
                line_widths.append(1.6)

        for pair in comms_pairs:
            if isinstance(pair, list) and len(pair) >= 2:
                b1 = bot_by_id.get(int(pair[0]))
                b2 = bot_by_id.get(int(pair[1]))
                if b1 and b2:
                    line_starts.append((float(b1["x"]), float(b1["y"]), 0.48))
                    line_ends.append((float(b2["x"]), float(b2["y"]), 0.48))
                    line_colors.append((0.22, 0.82, 0.98, 0.68))
                    line_widths.append(1.8)

        for rp in live_state.get("rescue_paths", []):
            wps = rp.get("waypoints") or []
            col = (0.98, 0.82, 0.16, 0.95) if rp.get("status") == "carried" else (0.15, 0.95, 0.55, 0.95)
            for k in range(len(wps) - 1):
                p0, p1 = wps[k], wps[k + 1]
                line_starts.append((float(p0[0]), float(p0[1]), 0.10))
                line_ends.append((float(p1[0]), float(p1[1]), 0.10))
                line_colors.append(col)
                line_widths.append(4.0)

        for ng in live_state.get("no_go_zones", []):
            nx, ny = float(ng.get("x", 0.0)), float(ng.get("y", 0.0))
            nr = max(0.6, float(ng.get("radius_m", 2.0)))
            segs = 24
            for k in range(segs):
                a0 = (2.0 * math.pi * k) / segs
                a1 = (2.0 * math.pi * (k + 1)) / segs
                line_starts.append((nx + nr * math.cos(a0), ny + nr * math.sin(a0), 0.14))
                line_ends.append((nx + nr * math.cos(a1), ny + nr * math.sin(a1), 0.14))
                line_colors.append((0.98, 0.30, 0.42, 0.95))
                line_widths.append(3.0)

        for wp in live_state.get("priority_waypoints", []):
            wx, wy = float(wp.get("x", 0.0)), float(wp.get("y", 0.0))
            line_starts.append((wx, wy, 0.10))
            line_ends.append((wx, wy, 2.05))
            line_colors.append((0.98, 0.84, 0.18, 0.95))
            line_widths.append(4.0)
            pt_coords.append((wx, wy, 2.10))
            pt_colors.append((0.98, 0.84, 0.18, 1.0))
            pt_sizes.append(12.0)

        for b in active_bots:
            tgt = b.get("target")
            if isinstance(tgt, list) and len(tgt) >= 2:
                tx, ty = float(tgt[0]), float(tgt[1])
                pt_coords.append((tx, ty, 0.22))
                pt_colors.append((0.98, 0.82, 0.16, 0.85))
                pt_sizes.append(8.0)

        if line_starts:
            draw_iface.draw_lines(line_starts, line_ends, line_colors, line_widths)
        if pt_coords:
            draw_iface.draw_points(pt_coords, pt_colors, pt_sizes)
    except Exception:
        pass


# ==============================================================================
# ASYNC FPV JPEG UPLOADER
# ==============================================================================

class FpvFrameUploader:
    def __init__(self) -> None:
        self._busy = False

    def submit(self, rgba_arr: np.ndarray, robot_id: int) -> None:
        if self._busy or PILImage is None or rgba_arr is None or rgba_arr.size == 0:
            return
        self._busy = True
        arr_copy = np.array(rgba_arr[:, :, :3], dtype=np.uint8, copy=True)

        def _worker():
            try:
                img = PILImage.fromarray(arr_copy, mode="RGB")
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=72)
                req = urllib.request.Request(
                    f"{API_BASE}/api/isaac/fpv-frame?robot_id={int(robot_id)}&mode=rgb",
                    data=buf.getvalue(),
                    headers={"Content-Type": "image/jpeg"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=1.0):
                    pass
            except Exception:
                pass
            finally:
                self._busy = False

        threading.Thread(target=_worker, daemon=True).start()


def _orient_fpv_camera(fpv_cam, rx: float, ry: float, yaw: float, height: float) -> None:
    if fpv_cam is None:
        return
    try:
        fwd_x = math.cos(yaw)
        fwd_y = math.sin(yaw)
        cam_x = rx + fwd_x * 0.36
        cam_y = ry + fwd_y * 0.36
        cam_z = max(0.48, height * 0.86)
        stage = omni.usd.get_context().get_stage()
        prim = stage.GetPrimAtPath("/World/FpvSensorCam")
        if prim and prim.IsValid():
            eye = Gf.Vec3d(cam_x, cam_y, cam_z)
            target = Gf.Vec3d(cam_x + fwd_x * 4.0, cam_y + fwd_y * 4.0, cam_z - 0.16)
            look = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0.0, 0.0, 1.0)).GetInverse()
            xf = UsdGeom.Xformable(prim)
            xf.ClearXformOpOrder()
            xf.AddTransformOp().Set(look)
    except Exception:
        pass


# ==============================================================================
# MAIN LOOP (Async Polled, Cached XformOps, Zero-Stutter 60+ FPS)
# ==============================================================================

def main() -> None:
    gt_state = fetch_json("/api/map/ground-truth")
    loaded_map_version = int(gt_state.get("map_version", 1))
    loaded_quality_mode = INITIAL_QUALITY_MODE

    world = World(stage_units_in_meters=1.0)
    simulation_app.update()
    scene_refs = build_procedural_arena(world, gt_state, loaded_quality_mode)
    simulation_app.update()
    world.reset()
    fpv_cam_inited = False
    fpv_init_countdown = 12

    try:
        draw_iface = _debug_draw.acquire_debug_draw_interface()
    except Exception:
        draw_iface = None

    poller = BridgeStatePoller()
    poller.start()

    fpv_uploader = FpvFrameUploader()
    cam_eye_smooth: Optional[np.ndarray] = None
    cam_tgt_smooth: Optional[np.ndarray] = None
    director_bot_id: int = 0
    director_switch_tick: int = 0
    seen_discovered_survs: set = set()
    last_cam_mode: str = "overview"
    last_focus_id: Optional[int] = None
    tick = 0

    try:
        while simulation_app.is_running():
            world.step(render=True)
            cur, gt_live = poller.get_latest()
            if cur is None:
                tick += 1
                continue

            try:
                cur_version = int(cur.get("map_version", loaded_map_version))
                req_quality = str(cur.get("isaac_quality_mode", loaded_quality_mode)).lower()
                if req_quality not in ("simple", "ultra"):
                    req_quality = loaded_quality_mode

                if cur_version != loaded_map_version or req_quality != loaded_quality_mode:
                    if draw_iface is not None:
                        try:
                            draw_iface.clear_lines()
                            draw_iface.clear_points()
                        except Exception:
                            pass
                    _clear_arena_stage(world)
                    simulation_app.update()
                    gt_state = fetch_json("/api/map/ground-truth")
                    loaded_map_version = int(gt_state.get("map_version", cur_version))
                    loaded_quality_mode = req_quality
                    scene_refs = build_procedural_arena(world, gt_state, loaded_quality_mode)
                    simulation_app.update()
                    world.reset()
                    fpv_cam_inited = False
                    fpv_init_countdown = 12
                    cam_eye_smooth = None
                    cam_tgt_smooth = None
                    seen_discovered_survs.clear()
                    last_focus_id = None
                    tick += 1
                    continue

                stage = omni.usd.get_context().get_stage()
                # Sync Dashboard Floor Focus (All / F1 / F2 / F3 / F4) -> Isaac Sim Cutaway Visibility!
                vf_live = int(cur.get("view_floor", 0) or 0)
                uf_roots = scene_refs.get("upper_floor_roots") or {}
                if stage is not None and uf_roots and vf_live != scene_refs.get("last_view_floor", -1):
                    for fl_k, fl_path in uf_roots.items():
                        prim_fl = stage.GetPrimAtPath(fl_path)
                        if prim_fl and prim_fl.IsValid():
                            img = UsdGeom.Imageable(prim_fl)
                            # Show all floors when vf_live == 0; otherwise hide floors above the focused floor!
                            if vf_live == 0 or fl_k <= vf_live:
                                img.MakeVisible()
                            else:
                                img.MakeInvisible()
                    scene_refs["last_view_floor"] = vf_live

                comp_mode = bool((cur.get("competitive_stats") or {}).get("enabled", False))
                bots = cur.get("robots", [])

                # 1. Update Rovers (O(1) cached XformOps)
                for i, r_meta in enumerate(scene_refs["rovers"]):
                    if i >= len(bots):
                        continue
                    b = bots[i]
                    x = float(b["x"])
                    y = float(b["y"])
                    yaw = float(b["yaw"])
                    is_active = bool(b.get("active", True))
                    is_carrying = bool(b.get("carrying_survivor_id"))
                    is_charging = str(b.get("role", "")) == "charging" or str(b.get("mission_state", "")) in {"rtb_charge", "dock_charging"}

                    new_key, col = _rover_visual_state(b, comp_mode)
                    if is_charging:
                        new_key = "charging"
                        col = np.array([0.98, 0.78, 0.16], dtype=np.float32)
                    elif is_carrying:
                        new_key = "carrying"
                        col = np.array([0.16, 0.96, 0.56], dtype=np.float32)

                    z_lvl = b.get("z_level", None)
                    rz = max(0.0, (float(z_lvl) - 1.0) * 7.2) if z_lvl is not None else float(b.get("z", max(0, int(b.get("floor", 1)) - 1) * 7.2))
                    if r_meta["mode"] == "ultra":
                        lx, ly = r_meta["last_xy"]
                        step_dist = math.hypot(x - lx, y - ly)
                        if step_dist > 1e-4 or abs(yaw - r_meta["last_yaw"]) > 1e-4 or abs(rz - float(r_meta.get("last_z", 0.0))) > 1e-3:
                            r_meta["t_op"].Set(Gf.Vec3d(x, y, rz))
                            r_meta["r_op"].Set(float(math.degrees(yaw)))
                            r_meta["last_xy"] = (x, y)
                            r_meta["last_z"] = rz
                            r_meta["last_yaw"] = yaw
                        if step_dist > 1e-4 and is_active and r_meta["wheel_ops"]:
                            r_meta["wheel_angle"] = (r_meta["wheel_angle"] + math.degrees(step_dist / max(0.05, r_meta["wheel_r"]))) % 360.0
                            for w_op in r_meta["wheel_ops"]:
                                w_op.Set(float(r_meta["wheel_angle"]))
                        if is_active and r_meta["lidar_op"] is not None:
                            r_meta["lidar_op"].Set(float((tick * 12.0 + i * 37.0) % 360.0))
                        if is_carrying != r_meta["last_carrying"]:
                            r_meta["cradle_t_op"].Set(Gf.Vec3d(0.0, 0.0, (r_meta["h"] + 0.04) if is_carrying else -6.0))
                            r_meta["last_carrying"] = is_carrying
                        if new_key != r_meta["state_key"] and stage is not None:
                            rgb_t = (float(col[0]), float(col[1]), float(col[2]))
                            _update_pbr_material(stage, r_meta["accent_mat_path"], diffuse=rgb_t)
                            _update_pbr_material(stage, r_meta["led_mat_path"], diffuse=rgb_t, emissive=(rgb_t[0] * 3.0, rgb_t[1] * 3.0, rgb_t[2] * 3.0))
                            r_meta["state_key"] = new_key
                    else:
                        rh = float(r_meta["h"])
                        r_meta["obj"].set_world_pose(position=np.array([x, y, rz + rh * 0.5], dtype=np.float64), orientation=_yaw_to_quat_wxyz(yaw))
                        spin_yaw = (yaw + (tick * 0.22 if is_active else 0.0)) % (2.0 * math.pi)
                        r_meta["lidar"].set_world_pose(position=np.array([x, y, rz + rh + 0.08], dtype=np.float64), orientation=_yaw_to_quat_wxyz(spin_yaw))
                        pulse_z = rz + rh + 0.22 + (0.04 * math.sin(tick * 0.25 + i) if is_active else 0.0)
                        r_meta["led"].set_world_pose(position=np.array([x, y, pulse_z], dtype=np.float64))
                        cradle_z = (rz + rh + 0.36) if is_carrying else -5.0
                        r_meta["cradle"].set_world_pose(position=np.array([x, y, cradle_z], dtype=np.float64), orientation=_yaw_to_quat_wxyz(yaw))
                        if new_key != r_meta["state_key"]:
                            _set_prim_color(r_meta["obj"], r_meta["path"], col)
                            _set_prim_color(r_meta["led"], r_meta["led_path"], col)
                            r_meta["state_key"] = new_key

                # 2. Update Dynamic Patrol AGV
                d_xy = (gt_live.get("dynamic_xy") if gt_live else None) or cur.get("dynamic_xy")
                dyn_meta = scene_refs["dyn"]
                if isinstance(d_xy, list) and len(d_xy) >= 2:
                    dx_cur, dy_cur = float(d_xy[0]), float(d_xy[1])
                    if dyn_meta["mode"] == "ultra":
                        ldx, ldy = dyn_meta["last_xy"]
                        if math.hypot(dx_cur - ldx, dy_cur - ldy) > 1e-4:
                            d_yaw = math.degrees(math.atan2(dy_cur - ldy, dx_cur - ldx))
                            dyn_meta["t_op"].Set(Gf.Vec3d(dx_cur, dy_cur, 0.0))
                            dyn_meta["r_op"].Set(float(d_yaw))
                            dyn_meta["last_xy"] = (dx_cur, dy_cur)
                    else:
                        dyn_meta["obj"].set_world_pose(position=np.array([dx_cur, dy_cur, float(dyn_meta["h"]) * 0.5], dtype=np.float64))
                else:
                    if dyn_meta["mode"] == "ultra":
                        dyn_meta["t_op"].Set(Gf.Vec3d(0.0, 0.0, -8.0))
                    else:
                        dyn_meta["obj"].set_world_pose(position=np.array([0.0, 0.0, -6.0], dtype=np.float64))

                # 2.5 Update Autonomous Micro-Drones (UAV-0..5)
                live_drones = cur.get("drones") or []
                for u_i, u_obj in enumerate(scene_refs.get("drones") or []):
                    if u_i < len(live_drones):
                        ud = live_drones[u_i]
                        uz = max(0.6, (float(ud.get("z_level", 1.5)) - 1.0) * 7.2 + 2.2)
                        u_obj.set_world_pose(position=np.array([float(ud.get("x", 0.0)), float(ud.get("y", 0.0)), uz], dtype=np.float64))
                    else:
                        u_obj.set_world_pose(position=np.array([0.0, 0.0, -8.0], dtype=np.float64))

                # 2.6 Update Dynamic Moving Environmental Hazards (Rockfall, Ember Gust, Flood Wave)
                live_mh = (cur.get("disaster") or {}).get("moving_hazards") or []
                for mh_i, mh_obj in enumerate(scene_refs.get("moving_hazards") or []):
                    if mh_i < len(live_mh):
                        mh = live_mh[mh_i]
                        m_z = 1.1 + 0.25 * math.sin(tick * 0.2 + mh_i * 1.3)
                        mh_obj.set_world_pose(position=np.array([float(mh.get("x", 0.0)), float(mh.get("y", 0.0)), m_z], dtype=np.float64))
                    else:
                        mh_obj.set_world_pose(position=np.array([0.0, 0.0, -10.0], dtype=np.float64))

                # 3. Update Human Survivors
                live_survs = (gt_live.get("survivors") if gt_live else None) or cur.get("survivors", [])
                for sv in live_survs:
                    sid = str(sv.get("id", ""))
                    if sid not in scene_refs["survivors"]:
                        continue
                    s_meta = scene_refs["survivors"][sid]
                    st_key = str(sv.get("status", "discovered" if sv.get("discovered") else "hidden"))
                    is_disc = bool(sv.get("discovered"))
                    sx, sy = sv.get("x"), sv.get("y")

                    if is_disc and sid not in seen_discovered_survs:
                        seen_discovered_survs.add(sid)
                        if bots and sx is not None and sy is not None:
                            director_bot_id = min(
                                range(len(bots)),
                                key=lambda bi: math.hypot(float(bots[bi]["x"]) - float(sx), float(bots[bi]["y"]) - float(sy)),
                            )
                            director_switch_tick = tick

                    if s_meta["mode"] == "ultra":
                        if sx is not None and sy is not None:
                            z_pos = 0.65 if st_key == "carried" else 0.0
                            new_p = (float(sx), float(sy), z_pos)
                            if abs(new_p[0] - s_meta["last_pos"][0]) > 1e-3 or abs(new_p[1] - s_meta["last_pos"][1]) > 1e-3 or abs(new_p[2] - s_meta["last_pos"][2]) > 1e-3:
                                s_meta["t_op"].Set(Gf.Vec3d(*new_p))
                                s_meta["last_pos"] = new_p
                        if st_key != s_meta["status"] and stage is not None:
                            col = COLOR_SURV_RESCUED if st_key == "rescued" else (COLOR_SURV_FOUND if is_disc else COLOR_SURV_HIDDEN)
                            rgb_t = (float(col[0]), float(col[1]), float(col[2]))
                            emit_s = 1.6 if (is_disc or st_key == "rescued") else 0.06
                            _update_pbr_material(stage, s_meta["vest_mat_path"], diffuse=rgb_t, emissive=(rgb_t[0] * emit_s * 0.42, rgb_t[1] * emit_s * 0.42, rgb_t[2] * emit_s * 0.42))
                            _update_pbr_material(stage, s_meta["beacon_mat_path"], diffuse=rgb_t, emissive=(rgb_t[0] * emit_s * 1.9, rgb_t[1] * emit_s * 1.9, rgb_t[2] * emit_s * 1.9))
                            s_meta["status"] = st_key
                    else:
                        if sx is not None and sy is not None:
                            z_pos = 0.85 if st_key == "carried" else 0.45
                            s_meta["obj"].set_world_pose(position=np.array([float(sx), float(sy), z_pos], dtype=np.float64))
                        if st_key != s_meta["status"]:
                            col = COLOR_SURV_RESCUED if st_key == "rescued" else (COLOR_SURV_FOUND if is_disc else COLOR_SURV_HIDDEN)
                            _set_prim_color(s_meta["obj"], s_meta["path"], col)
                            s_meta["status"] = st_key

                # 4. Update Swirling Hazmat Gas Plumes
                live_hazs = (gt_live.get("hazards") if gt_live else None) or cur.get("hazards", [])
                for idx, h_meta in enumerate(scene_refs["hazards"]):
                    if idx >= len(live_hazs):
                        continue
                    hr = max(0.32, float(live_hazs[idx].get("radius_m", 0.45)))
                    if h_meta["mode"] == "ultra":
                        # Gentle continuous toxic cloud swirl
                        h_meta["c_rot_op"].Set(float((tick * 0.65 + idx * 45.0) % 360.0))
                        if abs(hr - h_meta["last_r"]) > 1e-3:
                            h_meta["c_scale_op"].Set(Gf.Vec3f(hr, hr, max(0.45, hr * 0.65)))
                            h_meta["last_r"] = hr
                    else:
                        h_meta["obj"].set_local_scale(np.array([hr, hr, max(0.28, hr * 0.55)], dtype=np.float64))
                        h_meta["obj"].set_world_pose(position=np.array([h_meta["x"], h_meta["y"], 0.18], dtype=np.float64))

                # 5. Live Real RTX Onboard FPV Camera Stream -> Web Dashboard (Ultra Mode)
                focus_id = cur.get("focused_robot_id")
                fpv_bot_id = focus_id if (isinstance(focus_id, int) and 0 <= focus_id < len(bots)) else 0
                fpv_cam = scene_refs.get("fpv_cam")
                if loaded_quality_mode == "ultra" and fpv_cam is not None and fpv_bot_id < len(bots):
                    if not fpv_cam_inited:
                        if fpv_init_countdown > 0:
                            fpv_init_countdown -= 1
                        else:
                            try:
                                fpv_cam.initialize()
                                fpv_cam_inited = True
                            except Exception:
                                scene_refs["fpv_cam"] = None
                                fpv_cam = None
                    if fpv_cam_inited and fpv_cam is not None:
                        fb = bots[fpv_bot_id]
                        r_h = float(scene_refs["rovers"][fpv_bot_id]["h"]) if fpv_bot_id < len(scene_refs["rovers"]) else 0.55
                        _orient_fpv_camera(fpv_cam, float(fb["x"]), float(fb["y"]), float(fb["yaw"]), r_h)
                        if tick % 5 == 0:
                            try:
                                rgba = fpv_cam.get_rgba()
                                if rgba is not None and len(rgba.shape) == 3:
                                    fpv_uploader.submit(rgba, fpv_bot_id)
                            except Exception:
                                pass

                # 6. Cinematic 3D Camera Controller (6 easy hands-free modes: orbit, overview, top, chase, director, fpv)
                cam_mode = str(cur.get("isaac_camera_mode", "orbit")).lower()
                if cam_mode not in ("orbit", "overview", "top", "chase", "director", "fpv"):
                    cam_mode = "orbit"

                desired_eye = None
                desired_tgt = None

                if cam_mode == "orbit":
                    # Smooth 360° cinematic side-angled turntable so ALL floors separate cleanly!
                    ang = tick * 0.0045
                    nf_cam = max(1, int(cur.get("num_floors", 1) or 1))
                    cam_dist = max(24.0, float(scene_refs["half_m"]) * 2.15 + (nf_cam - 1) * 4.0)
                    mid_z = (nf_cam - 1) * 3.6
                    desired_eye = np.array([
                        math.cos(ang) * cam_dist * 0.96,
                        math.sin(ang) * cam_dist * 0.96,
                        mid_z + cam_dist * 0.52,
                    ], dtype=np.float64)
                    desired_tgt = np.array([0.0, 0.0, mid_z * 0.85], dtype=np.float64)
                elif cam_mode == "top":
                    # Crisp straight-down architectural cutaway view!
                    cam_z = max(26.0, float(scene_refs["half_m"]) * 2.55)
                    desired_eye = np.array([0.0, -0.5, cam_z], dtype=np.float64)
                    desired_tgt = np.array([0.0, 0.0, 0.0], dtype=np.float64)
                elif cam_mode == "director" and bots:
                    if tick - director_switch_tick > 200:
                        carrying_ids = [i for i, b in enumerate(bots) if b.get("carrying_survivor_id")]
                        active_ids = [i for i, b in enumerate(bots) if b.get("active", True)]
                        if carrying_ids:
                            director_bot_id = carrying_ids[0]
                        elif active_ids:
                            director_bot_id = active_ids[(tick // 200) % len(active_ids)]
                        director_switch_tick = tick
                    db = bots[min(director_bot_id, len(bots) - 1)]
                    bx, by, byaw = float(db["x"]), float(db["y"]), float(db["yaw"])
                    bz = max(0.0, (float(db.get("z_level", db.get("floor", 1))) - 1.0) * 7.2)
                    desired_eye = np.array([bx - math.cos(byaw) * 4.5, by - math.sin(byaw) * 4.5, bz + 3.2], dtype=np.float64)
                    desired_tgt = np.array([bx + math.cos(byaw) * 1.6, by + math.sin(byaw) * 1.6, bz + 0.50], dtype=np.float64)
                elif cam_mode == "fpv" and bots:
                    fb = bots[fpv_bot_id]
                    bx, by, byaw = float(fb["x"]), float(fb["y"]), float(fb["yaw"])
                    bz = max(0.0, (float(fb.get("z_level", fb.get("floor", 1))) - 1.0) * 7.2)
                    desired_eye = np.array([bx + math.cos(byaw) * 0.36, by + math.sin(byaw) * 0.36, bz + 0.58], dtype=np.float64)
                    desired_tgt = np.array([bx + math.cos(byaw) * 5.0, by + math.sin(byaw) * 5.0, bz + 0.38], dtype=np.float64)
                elif (cam_mode == "chase" or (isinstance(focus_id, int) and 0 <= focus_id < len(bots))) and bots:
                    fb = bots[fpv_bot_id]
                    bx, by, byaw = float(fb["x"]), float(fb["y"]), float(fb["yaw"])
                    bz = max(0.0, (float(fb.get("z_level", fb.get("floor", 1))) - 1.0) * 7.2)
                    desired_eye = np.array([bx - math.cos(byaw) * 4.2, by - math.sin(byaw) * 4.2, bz + 3.0], dtype=np.float64)
                    desired_tgt = np.array([bx + math.cos(byaw) * 1.4, by + math.sin(byaw) * 1.4, bz + 0.45], dtype=np.float64)
                elif cam_mode != last_cam_mode or last_focus_id is not None:
                    cam_dist = max(20.0, float(scene_refs["half_m"]) * 1.90)
                    if loaded_quality_mode == "ultra":
                        desired_eye = np.array([0.0, -cam_dist * 0.65, cam_dist * 0.90], dtype=np.float64)
                    else:
                        desired_eye = np.array([0.0, -0.01, max(24.0, float(scene_refs["half_m"]) * 2.4)], dtype=np.float64)
                    desired_tgt = np.array([0.0, 0.0, 0.0], dtype=np.float64)

                if desired_eye is not None and desired_tgt is not None:
                    alpha = 0.42 if cam_mode == "fpv" else 0.14
                    if cam_eye_smooth is None:
                        cam_eye_smooth = desired_eye
                        cam_tgt_smooth = desired_tgt
                    else:
                        cam_eye_smooth = cam_eye_smooth * (1.0 - alpha) + desired_eye * alpha
                        cam_tgt_smooth = cam_tgt_smooth * (1.0 - alpha) + desired_tgt * alpha
                    set_camera_view(eye=cam_eye_smooth, target=cam_tgt_smooth)

                last_cam_mode = cam_mode
                last_focus_id = focus_id
                if tick % 2 == 0:
                    draw_3d_overlays(draw_iface, cur)
            except Exception:
                pass
            tick += 1
    finally:
        poller.stop()


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception:
        tb = traceback.format_exc()
        print(tb, flush=True)
        try:
            err_path = BASE_DIR / "exports" / "isaac_last_error.log"
            err_path.parent.mkdir(parents=True, exist_ok=True)
            err_path.write_text(tb, encoding="utf-8")
        except Exception:
            pass
    finally:
        simulation_app.close()
