"""
SWARM-X Phase 3: NVIDIA Isaac Sim GPU PhysX Physics-in-the-Loop + 3D LiDAR Point-Cloud Runner.

- Runs 10 real PhysX dynamic rigid-body rovers with mass, friction, momentum, and wall/crate collisions.
- Spawns pushable PhysX dynamic debris crates in corridors.
- Fires real 3D PhysX scene-query LiDAR rays from every active rover against the 3D USD world,
  rendering a live 3D laser point-cloud overlay and building the blind DiscoveredOccupancyGrid2D.
- Streams real onboard RTX FPV camera frames to the web dashboard (POST /api/isaac/fpv-frame).
- Pushes live physics telemetry to POST /api/telemetry so the dashboard switches to ISAAC SIM LIVE
  and controls Pause, Faults, Camera Modes, and Map Hot-Reload bidirectionally.
"""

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

simulation_app = SimulationApp(
    {
        "headless": False,
        "width": 1440,
        "height": 900,
    }
)

import carb
import numpy as np
import omni.physx
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid
from isaacsim.core.utils.viewports import set_camera_view
from isaacsim.util.debug_draw import _debug_draw

try:
    from isaacsim.sensors.camera import Camera as IsaacCamera
except Exception:
    IsaacCamera = None

try:
    from PIL import Image as PILImage
except Exception:
    PILImage = None

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ai.frontier_swarm import FrontierRepulsionSwarm, SwarmPlannerConfig
from mapping.occupancy_grid_2d import (
    DiscoveredOccupancyGrid2D,
    GridConfig,
    SEMANTIC_STATIC_OBSTACLE,
    SEMANTIC_WALL,
)

try:
    from assets.pbr_textures import ensure_pbr_textures
except Exception:
    ensure_pbr_textures = None


API_BASE = os.environ.get("SWARMX_BRIDGE_URL", "http://127.0.0.1:8000").rstrip("/")

COLOR_SCOUT = (0.20, 0.76, 0.98)
COLOR_MAPPER = (0.66, 0.52, 0.98)
COLOR_MEDIC = (0.16, 0.88, 0.58)
COLOR_FAULT = (0.98, 0.22, 0.32)


def fetch_json(endpoint: str, timeout: float = 2.0) -> dict:
    with urllib.request.urlopen(f"{API_BASE}{endpoint}", timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def post_json(endpoint: str, payload: dict, timeout: float = 1.5) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{API_BASE}{endpoint}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _quat_to_yaw(q_wxyz: np.ndarray) -> float:
    w, x, y, z = float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def _yaw_to_quat_wxyz(yaw: float) -> np.ndarray:
    half = yaw * 0.5
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def _apply_rtx_settings() -> None:
    try:
        s = carb.settings.get_settings()
        s.set("/rtx/rendermode", "RayTracedLighting")
        s.set("/rtx/post/dlss/execMode", 2)
        s.set("/rtx/reflections/enabled", True)
        s.set("/rtx/reflections/maxRoughness", 0.55)
        s.set("/rtx/translucency/enabled", True)
        s.set("/rtx/ambientOcclusion/enabled", True)
        s.set("/rtx/shadows/enabled", True)
        s.set("/rtx/post/tonemap/op", 6)
        s.set("/rtx/post/bloom/enabled", True)
        s.set("/rtx/post/bloom/intensity", 0.12)
        s.set("/rtx/fog/enabled", True)
        s.set("/rtx/fog/fogColor", [0.05, 0.08, 0.12])
        s.set("/rtx/fog/fogStartDist", 12.0)
        s.set("/rtx/fog/fogEndDist", 82.0)
        s.set("/rtx/fog/fogDistanceDensity", 0.006)
    except Exception:
        pass


def _disable_light_shadows(light_prim: Usd.Prim) -> None:
    try:
        light_prim.CreateAttribute("shadow:enable", Sdf.ValueTypeNames.Bool).Set(False)
    except Exception:
        pass


def _create_pbr_mat(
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
        st_r = UsdShade.Shader.Define(stage, f"{mat_path}/stReader")
        st_r.CreateIdAttr("UsdPrimvarReader_float2")
        st_r.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        st_out = st_r.CreateOutput("result", Sdf.ValueTypeNames.Float2)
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
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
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
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(rtex.CreateOutput("r", Sdf.ValueTypeNames.Float))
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
        shader.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(ntex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))

    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def _bind_mat(prim: Usd.Prim, mat: UsdShade.Material) -> None:
    if prim and prim.IsValid() and mat:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def _set_trs(prim: Usd.Prim, pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0)) -> None:
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))
    if any(abs(v) > 1e-6 for v in rot):
        xf.AddRotateXYZOp().Set(Gf.Vec3f(float(rot[0]), float(rot[1]), float(rot[2])))
    if any(abs(v - 1.0) > 1e-6 for v in scale):
        xf.AddScaleOp().Set(Gf.Vec3f(float(scale[0]), float(scale[1]), float(scale[2])))


def _define_box(stage: Usd.Stage, path: str, pos, size, mat=None, rot=(0.0, 0.0, 0.0), collider: bool = False) -> Usd.Prim:
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    prim = cube.GetPrim()
    _set_trs(prim, pos=pos, rot=rot, scale=size)
    if mat is not None:
        _bind_mat(prim, mat)
    if collider:
        UsdPhysics.CollisionAPI.Apply(prim)
    return prim


def _define_cyl(stage: Usd.Stage, path: str, pos, radius: float, height: float, axis: str = "Z", mat=None, rot=(0.0, 0.0, 0.0)) -> Usd.Prim:
    cyl = UsdGeom.Cylinder.Define(stage, path)
    cyl.CreateRadiusAttr(float(radius))
    cyl.CreateHeightAttr(float(height))
    cyl.CreateAxisAttr(axis)
    prim = cyl.GetPrim()
    _set_trs(prim, pos=pos, rot=rot)
    if mat is not None:
        _bind_mat(prim, mat)
    return prim


def _clear_stage(world: World) -> None:
    try:
        world.scene.clear(registry_only=False)
    except Exception:
        pass
    try:
        stage = omni.usd.get_context().get_stage()
        if stage is not None:
            wp = stage.GetPrimAtPath("/World")
            if wp and wp.IsValid():
                prefixes = (
                    "ArenaFloor", "Perimeter_", "EntryBay_", "Portal_", "Struct_",
                    "Debris_", "DynamicObstacle", "Survivor_", "Hazard_", "Rover_",
                    "Looks", "StudioDomeLight", "StudioKeyLight", "StudioFillLight",
                    "BayWorkLight", "FpvSensorCam",
                )
                for c in list(wp.GetChildren()):
                    if any(c.GetName().startswith(p) for p in prefixes):
                        stage.RemovePrim(c.GetPath())
    except Exception:
        pass


def _build_physx_arena(world: World, gt_state: dict) -> Dict[str, Any]:
    _apply_rtx_settings()
    stage = omni.usd.get_context().get_stage()
    tex = ensure_pbr_textures() if ensure_pbr_textures is not None else {}

    half_m = float(gt_state.get("arena_half_size_m", 15.0))
    world_half = float(gt_state.get("half_size_m", half_m + 1.75))
    ent = gt_state.get("entrance") or {}
    edge = str(ent.get("edge", "west")).lower()
    off = float(ent.get("offset_m", 0.0))
    door_w = float(ent.get("door_width_m", 2.20))
    bay_d = float(ent.get("bay_depth_m", 1.40))
    bay_w = float(ent.get("bay_width_m", 2.80))

    d_half = door_w * 0.5
    max_off = max(0.0, half_m - bay_w * 0.5 - 0.25)
    c_off = float(np.clip(off, -max_off, max_off))

    bay_center = (
        (-half_m - bay_d * 0.5, c_off) if edge == "west"
        else (half_m + bay_d * 0.5, c_off) if edge == "east"
        else (c_off, -half_m - bay_d * 0.5) if edge == "south"
        else (c_off, half_m + bay_d * 0.5)
    )

    # Studio lighting
    dome = UsdLux.DomeLight.Define(stage, "/World/StudioDomeLight")
    dome.CreateIntensityAttr(540.0)
    dome.CreateColorAttr(Gf.Vec3f(0.76, 0.85, 0.98))
    key = UsdLux.DistantLight.Define(stage, "/World/StudioKeyLight")
    key.CreateIntensityAttr(3100.0)
    key.CreateAngleAttr(2.4)
    key.CreateColorAttr(Gf.Vec3f(1.0, 0.95, 0.88))
    _set_trs(key.GetPrim(), rot=(-42.0, 28.0, 0.0))
    bay_l = UsdLux.SphereLight.Define(stage, "/World/BayWorkLight")
    bay_l.CreateIntensityAttr(14000.0)
    bay_l.CreateRadiusAttr(0.35)
    bay_l.CreateColorAttr(Gf.Vec3f(0.45, 0.98, 0.74))
    _disable_light_shadows(bay_l.GetPrim())
    _set_trs(bay_l.GetPrim(), pos=(bay_center[0], bay_center[1], 2.2))

    # PBR Materials
    root = "/World/Looks"
    UsdGeom.Scope.Define(stage, root)
    floor_tile = max(6.0, round(half_m * 0.65))
    mats = {
        "asphalt": _create_pbr_mat(stage, f"{root}/Asphalt", (0.06, 0.075, 0.095), 0.42, 0.10, albedo_tex=tex.get("asphalt_albedo"), normal_tex=tex.get("asphalt_normal"), rough_tex=tex.get("asphalt_rough"), uv_scale=(floor_tile, floor_tile)),
        "concrete": _create_pbr_mat(stage, f"{root}/Concrete", (0.24, 0.28, 0.33), 0.80, 0.04, albedo_tex=tex.get("concrete_albedo"), normal_tex=tex.get("concrete_normal"), rough_tex=tex.get("concrete_rough"), uv_scale=(2.0, 1.0)),
        "hazard": _create_pbr_mat(stage, f"{root}/Hazard", (0.85, 0.62, 0.08), 0.50, 0.18, albedo_tex=tex.get("hazard_albedo"), uv_scale=(3.0, 1.0)),
        "crate": _create_pbr_mat(stage, f"{root}/Crate", (0.48, 0.32, 0.16), 0.72, 0.18, albedo_tex=tex.get("crate_albedo"), normal_tex=tex.get("crate_normal")),
        "carbon": _create_pbr_mat(stage, f"{root}/Carbon", (0.10, 0.12, 0.15), 0.34, 0.68, albedo_tex=tex.get("carbon_albedo"), rough_tex=tex.get("carbon_rough"), uv_scale=(2.0, 2.0)),
        "steel": _create_pbr_mat(stage, f"{root}/Steel", (0.07, 0.09, 0.12), 0.34, 0.84),
        "cap": _create_pbr_mat(stage, f"{root}/Cap", (0.11, 0.14, 0.18), 0.44, 0.52),
        "portal": _create_pbr_mat(stage, f"{root}/Portal", (0.10, 0.94, 0.56), 0.18, 0.10, emissive=(0.35, 2.4, 1.3)),
        "tire": _create_pbr_mat(stage, f"{root}/Tire", (0.03, 0.033, 0.038), 0.92, 0.02),
        "rim": _create_pbr_mat(stage, f"{root}/Rim", (0.78, 0.82, 0.86), 0.20, 0.94),
        "headlight": _create_pbr_mat(stage, f"{root}/Headlight", (1.0, 0.98, 0.92), 0.10, 0.0, emissive=(4.2, 4.0, 3.4)),
    }

    # PhysX Ground Floor Collider
    floor_span = world_half * 2.0
    _define_box(stage, "/World/ArenaFloor", (0.0, 0.0, -0.05), (floor_span, floor_span, 0.10), mats["asphalt"], collider=True)

    # Perimeter + Bay + Interior Walls (all with PhysX CollisionAPI!)
    def _spawn_physx_wall(p_path: str, seg: dict, height_z: float, is_perim: bool = False) -> None:
        x1, y1, x2, y2 = float(seg["x1"]), float(seg["y1"]), float(seg["x2"]), float(seg["y2"])
        dx, dy = x2 - x1, y2 - y1
        thick = max(0.24, float(seg.get("thickness", 0.28)))
        length = max(0.24, math.hypot(dx, dy))
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        ang = math.degrees(math.atan2(dy, dx))
        is_obs = seg.get("kind") == "obstacle"
        zh = 0.88 if is_obs else (max(height_z, 1.85) if is_perim else height_z)
        root_p = UsdGeom.Xform.Define(stage, p_path).GetPrim()
        _set_trs(root_p, pos=(cx, cy, 0.0), rot=(0.0, 0.0, ang))
        _define_box(stage, f"{p_path}/Body", (0.0, 0.0, zh * 0.5), (length, thick, zh), mats["crate"] if is_obs else mats["concrete"], collider=True)
        _define_box(stage, f"{p_path}/Base", (0.0, 0.0, 0.11), (length + 0.02, thick + 0.05, 0.22), mats["hazard"] if is_perim else mats["steel"])
        _define_box(stage, f"{p_path}/Cap", (0.0, 0.0, zh + 0.04), (length + 0.04, thick + 0.06, 0.08), mats["cap"])

    perim_segs = []
    if edge == "west":
        perim_segs += [{"x1": -half_m, "y1": -half_m, "x2": -half_m, "y2": c_off - d_half}, {"x1": -half_m, "y1": c_off + d_half, "x2": -half_m, "y2": half_m}]
    else:
        perim_segs.append({"x1": -half_m, "y1": -half_m, "x2": -half_m, "y2": half_m})
    if edge == "east":
        perim_segs += [{"x1": half_m, "y1": -half_m, "x2": half_m, "y2": c_off - d_half}, {"x1": half_m, "y1": c_off + d_half, "x2": half_m, "y2": half_m}]
    else:
        perim_segs.append({"x1": half_m, "y1": -half_m, "x2": half_m, "y2": half_m})
    if edge == "south":
        perim_segs += [{"x1": -half_m, "y1": -half_m, "x2": c_off - d_half, "y2": -half_m}, {"x1": c_off + d_half, "y1": -half_m, "x2": half_m, "y2": -half_m}]
    else:
        perim_segs.append({"x1": -half_m, "y1": -half_m, "x2": half_m, "y2": -half_m})
    if edge == "north":
        perim_segs += [{"x1": -half_m, "y1": half_m, "x2": c_off - d_half, "y2": half_m}, {"x1": c_off + d_half, "y1": half_m, "x2": half_m, "y2": half_m}]
    else:
        perim_segs.append({"x1": -half_m, "y1": half_m, "x2": half_m, "y2": half_m})

    for idx, ps in enumerate(perim_segs):
        _spawn_physx_wall(f"/World/Perimeter_{idx}", ps, 1.85, is_perim=True)

    hb = bay_w * 0.5
    if edge == "west":
        bx = -half_m - bay_d
        bay_segs = [{"x1": bx, "y1": c_off - hb, "x2": -half_m, "y2": c_off - hb}, {"x1": bx, "y1": c_off + hb, "x2": -half_m, "y2": c_off + hb}, {"x1": bx, "y1": c_off - hb, "x2": bx, "y2": c_off + hb}]
        _define_box(stage, "/World/Portal_Header", (-half_m, c_off, 1.88), (0.12, door_w, 0.12), mats["portal"])
    elif edge == "east":
        bx = half_m + bay_d
        bay_segs = [{"x1": half_m, "y1": c_off - hb, "x2": bx, "y2": c_off - hb}, {"x1": half_m, "y1": c_off + hb, "x2": bx, "y2": c_off + hb}, {"x1": bx, "y1": c_off - hb, "x2": bx, "y2": c_off + hb}]
        _define_box(stage, "/World/Portal_Header", (half_m, c_off, 1.88), (0.12, door_w, 0.12), mats["portal"])
    elif edge == "south":
        by = -half_m - bay_d
        bay_segs = [{"x1": c_off - hb, "y1": by, "x2": c_off - hb, "y2": -half_m}, {"x1": c_off + hb, "y1": by, "x2": c_off + hb, "y2": -half_m}, {"x1": c_off - hb, "y1": by, "x2": c_off + hb, "y2": by}]
        _define_box(stage, "/World/Portal_Header", (c_off, -half_m, 1.88), (door_w, 0.12, 0.12), mats["portal"])
    else:
        by = half_m + bay_d
        bay_segs = [{"x1": c_off - hb, "y1": half_m, "x2": c_off - hb, "y2": by}, {"x1": c_off + hb, "y1": half_m, "x2": c_off + hb, "y2": by}, {"x1": c_off - hb, "y1": by, "x2": c_off + hb, "y2": by}]
        _define_box(stage, "/World/Portal_Header", (c_off, half_m, 1.88), (door_w, 0.12, 0.12), mats["portal"])

    for idx, bs in enumerate(bay_segs):
        _spawn_physx_wall(f"/World/EntryBay_{idx}", bs, 1.85, is_perim=False)

    for idx, seg in enumerate(gt_state.get("walls", [])):
        _spawn_physx_wall(f"/World/Struct_{idx}", seg, 1.70, is_perim=False)

    # Pushable PhysX Dynamic Debris Crates (rovers can physically bump & push these!)
    debris_coords = [
        (0.0, 0.0),
        (half_m * 0.35, half_m * 0.28),
        (-half_m * 0.25, -half_m * 0.32),
        (half_m * 0.28, -half_m * 0.40),
    ]
    for di, (dx_d, dy_d) in enumerate(debris_coords):
        d_obj = world.scene.add(
            DynamicCuboid(
                prim_path=f"/World/Debris_{di}",
                name=f"debris_{di}",
                position=np.array([dx_d, dy_d, 0.22], dtype=np.float64),
                scale=np.array([0.42, 0.42, 0.42], dtype=np.float64),
                mass=3.5,
                color=np.array([0.62, 0.42, 0.20], dtype=np.float32),
            )
        )
        _bind_mat(stage.GetPrimAtPath(f"/World/Debris_{di}"), mats["crate"])

    # Real PhysX Dynamic Rigid-Body Rovers with Sculpted Carbon UGV Visuals
    robots_init = gt_state.get("robots", [])
    num_bots = max(1, len(robots_init)) if robots_init else 10
    rovers = []
    for i in range(num_bots):
        bi = robots_init[i] if i < len(robots_init) else {}
        rx = float(bi.get("x", bay_center[0]))
        ry = float(bi.get("y", bay_center[1] - 0.8 + i * 0.18))
        u_cls = str(bi.get("unit_class", "scout")).lower()
        rgb = COLOR_MEDIC if u_cls == "medic" else (COLOR_MAPPER if u_cls == "mapper" else COLOR_SCOUT)
        p_path = f"/World/Rover_{i}"
        body = world.scene.add(
            DynamicCuboid(
                prim_path=p_path,
                name=f"physx_rover_{i}",
                position=np.array([rx, ry, 0.20], dtype=np.float64),
                scale=np.array([0.64, 0.46, 0.28], dtype=np.float64),
                mass=14.0,
                color=np.array(rgb, dtype=np.float32),
            )
        )
        # Attach realistic wheels, LiDAR mast & LED beacon as child visual prims on the PhysX body
        _bind_mat(stage.GetPrimAtPath(p_path), mats["carbon"])
        led_mat_path = f"/World/Looks/Rover_{i}_Led"
        led_mat = _create_pbr_mat(stage, led_mat_path, rgb, 0.15, 0.05, emissive=(rgb[0] * 3.0, rgb[1] * 3.0, rgb[2] * 3.0))
        _define_cyl(stage, f"{p_path}/LidarPuck", (0.10, 0.0, 0.72), 0.16, 0.34, axis="Z", mat=mats["rim"])
        _define_box(stage, f"{p_path}/StatusBar", (-0.46, 0.0, 0.45), (0.08, 0.86, 0.18), led_mat)
        _define_box(stage, f"{p_path}/Headlight", (0.50, 0.0, 0.20), (0.06, 0.64, 0.16), mats["headlight"])
        for wn, wx, wy in [("FL", 0.34, 0.56), ("FR", 0.34, -0.56), ("RL", -0.34, 0.56), ("RR", -0.34, -0.56)]:
            _define_cyl(stage, f"{p_path}/Wheel_{wn}", (wx, wy, -0.18), 0.26, 0.22, axis="Y", mat=mats["tire"])
        rovers.append({"body": body, "path": p_path, "led_mat_path": led_mat_path, "unit_class": u_cls, "rgb": rgb, "faulted": False})

    # Real 2D Occupancy Grid fed by 3D PhysX LiDAR raycasts
    res_m = 0.25 if half_m <= 16.0 else 0.40
    ray_r = min(14.0, max(5.5, half_m * 0.45))
    occ_grid = DiscoveredOccupancyGrid2D(
        GridConfig(half_size_m=world_half, resolution_m=res_m, max_range_m=ray_r),
        use_gpu="auto",
    )
    planner = FrontierRepulsionSwarm(
        config=SwarmPlannerConfig(
            num_robots=num_bots,
            arena_half_size_m=half_m,
            max_linear_speed=2.1,
            max_angular_speed=2.6,
            robot_repulsion_radius_m=1.45,
        ),
    )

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

    return {
        "half_m": half_m,
        "world_half": world_half,
        "ray_range": ray_r,
        "rovers": rovers,
        "grid": occ_grid,
        "planner": planner,
        "fpv_cam": fpv_cam,
        "scenario": str(gt_state.get("scenario", "PhysX Arena")),
    }


def _scan_physx_lidar(
    sq_iface,
    poses: np.ndarray,
    active_mask: np.ndarray,
    max_range: float,
    num_rays: int = 32,
) -> Tuple[List[Tuple[float, float, float]], np.ndarray, List[np.ndarray], List[Tuple[float, float, float]]]:
    """Fire real 3D PhysX scene-query LiDAR rays from each active rover against 3D USD geometry."""
    rel_angles = np.linspace(-math.pi, math.pi, num_rays, endpoint=False, dtype=np.float32)
    origin_yaws: List[Tuple[float, float, float]] = []
    dists_list: List[np.ndarray] = []
    hit_pts_3d: List[Tuple[float, float, float]] = []
    z_ray = 0.42

    for i in range(len(poses)):
        if not active_mask[i]:
            continue
        rx, ry, yaw = float(poses[i, 0]), float(poses[i, 1]), float(poses[i, 2])
        dists = np.full(num_rays, max_range, dtype=np.float32)
        for k in range(num_rays):
            ang = float(rel_angles[k]) + yaw
            dx, dy = math.cos(ang), math.sin(ang)
            ox, oy = rx + dx * 0.46, ry + dy * 0.46
            hit = sq_iface.raycast_closest(
                carb.Float3(ox, oy, z_ray),
                carb.Float3(dx, dy, 0.0),
                float(max(0.5, max_range - 0.46)),
            )
            if hit and hit.get("hit", False):
                d = float(hit.get("distance", max_range)) + 0.46
                dists[k] = min(max_range, d)
                pos = hit.get("position")
                if pos is not None:
                    hit_pts_3d.append((float(pos[0]), float(pos[1]), float(pos[2])))
        origin_yaws.append((rx, ry, yaw))
        dists_list.append(dists)

    return origin_yaws, rel_angles, dists_list, hit_pts_3d


class FpvUploader:
    def __init__(self) -> None:
        self._busy = False

    def submit(self, rgba: np.ndarray, rid: int) -> None:
        if self._busy or PILImage is None or rgba is None or rgba.size == 0:
            return
        self._busy = True
        rgb = np.array(rgba[:, :, :3], dtype=np.uint8, copy=True)

        def _job():
            try:
                buf = io.BytesIO()
                PILImage.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=72)
                req = urllib.request.Request(
                    f"{API_BASE}/api/isaac/fpv-frame?robot_id={int(rid)}&mode=rgb",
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

        threading.Thread(target=_job, daemon=True).start()


def main() -> None:
    gt_state = fetch_json("/api/map/ground-truth")
    loaded_map_version = int(gt_state.get("map_version", 1))

    world = World(stage_units_in_meters=1.0)
    simulation_app.update()
    refs = _build_physx_arena(world, gt_state)
    simulation_app.update()
    world.reset()

    sq_iface = omni.physx.get_physx_scene_query_interface()
    try:
        draw_iface = _debug_draw.acquire_debug_draw_interface()
    except Exception:
        draw_iface = None

    fpv_uploader = FpvUploader()
    fpv_inited = False
    fpv_countdown = 14

    running = True
    num_bots = len(refs["rovers"])
    active_mask = np.ones(num_bots, dtype=bool)
    focused_id: Optional[int] = None
    cam_mode = "overview"
    step_idx = 0

    while simulation_app.is_running():
        world.step(render=True)
        step_idx += 1
        num_bots = len(refs["rovers"])
        if len(active_mask) != num_bots:
            active_mask = np.ones(num_bots, dtype=bool)

        # Read real PhysX 3D poses for all rovers
        poses = np.zeros((num_bots, 3), dtype=np.float32)
        for i, rm in enumerate(refs["rovers"]):
            pos, quat = rm["body"].get_world_pose()
            poses[i, 0] = float(pos[0])
            poses[i, 1] = float(pos[1])
            poses[i, 2] = _quat_to_yaw(quat)

        # 1. Real 3D PhysX LiDAR scan + 3D laser point-cloud overlay
        origin_yaws, rel_angles, dists_l, hit_pts_3d = _scan_physx_lidar(
            sq_iface, poses, active_mask, refs["ray_range"], num_rays=32
        )
        for (ox, oy, oyaw), dsts in zip(origin_yaws, dists_l):
            sems = np.where(dsts < refs["ray_range"] - 0.15, SEMANTIC_WALL, SEMANTIC_STATIC_OBSTACLE).astype(np.uint8)
            refs["grid"].update_from_rays(
                robot_xy=(ox, oy),
                yaw_rad=oyaw,
                ray_angles_rel=rel_angles,
                ray_distances=dsts,
                hit_semantics=sems,
            )

        if draw_iface is not None and step_idx % 2 == 0:
            try:
                draw_iface.clear_points()
                if hit_pts_3d:
                    cols = [(0.18, 0.92, 0.98, 0.92)] * len(hit_pts_3d)
                    szs = [5.0] * len(hit_pts_3d)
                    draw_iface.draw_points(hit_pts_3d, cols, szs)
            except Exception:
                pass

        # 2. Compute Frontier Swarm Commands & Apply Real PhysX Velocities!
        if running:
            cmds, _info = refs["planner"].compute_commands(
                grid_obj=refs["grid"],
                poses=poses,
                active_mask=active_mask,
                dt=0.05,
                arena_half_limit_m=refs["half_m"],
            )
        else:
            cmds = np.zeros((num_bots, 2), dtype=np.float32)

        for i, rm in enumerate(refs["rovers"]):
            if not active_mask[i] or not running:
                rm["body"].set_linear_velocity(np.array([0.0, 0.0, 0.0], dtype=np.float64))
                rm["body"].set_angular_velocity(np.array([0.0, 0.0, 0.0], dtype=np.float64))
            else:
                v_lin = float(cmds[i, 0])
                w_ang = float(cmds[i, 1])
                yaw = float(poses[i, 2])
                cur_vel = rm["body"].get_linear_velocity()
                rm["body"].set_linear_velocity(
                    np.array([v_lin * math.cos(yaw), v_lin * math.sin(yaw), float(cur_vel[2])], dtype=np.float64)
                )
                rm["body"].set_angular_velocity(np.array([0.0, 0.0, w_ang], dtype=np.float64))

        # 3. Onboard RTX FPV Camera Stream
        fpv_bot_id = focused_id if (isinstance(focused_id, int) and 0 <= focused_id < num_bots) else 0
        fpv_cam = refs.get("fpv_cam")
        if fpv_cam is not None:
            if not fpv_inited:
                if fpv_countdown > 0:
                    fpv_countdown -= 1
                else:
                    try:
                        fpv_cam.initialize()
                        fpv_inited = True
                    except Exception:
                        refs["fpv_cam"] = None
            elif step_idx % 5 == 0:
                try:
                    rx, ry, yaw = float(poses[fpv_bot_id, 0]), float(poses[fpv_bot_id, 1]), float(poses[fpv_bot_id, 2])
                    fx, fy = math.cos(yaw), math.sin(yaw)
                    stage = omni.usd.get_context().get_stage()
                    prim = stage.GetPrimAtPath("/World/FpvSensorCam")
                    if prim and prim.IsValid():
                        eye = Gf.Vec3d(rx + fx * 0.38, ry + fy * 0.38, 0.52)
                        tgt = Gf.Vec3d(rx + fx * 4.5, ry + fy * 4.5, 0.36)
                        look = Gf.Matrix4d().SetLookAt(eye, tgt, Gf.Vec3d(0.0, 0.0, 1.0)).GetInverse()
                        xf = UsdGeom.Xformable(prim)
                        xf.ClearXformOpOrder()
                        xf.AddTransformOp().Set(look)
                    rgba = fpv_cam.get_rgba()
                    if rgba is not None and len(rgba.shape) == 3:
                        fpv_uploader.submit(rgba, fpv_bot_id)
                except Exception:
                    pass

        # 4. Push Live PhysX Telemetry to Bridge every 3 ticks (~20 Hz)
        if step_idx % 3 == 0:
            try:
                cov_pct = round(refs["grid"].coverage_ratio() * 100.0, 2)
                robots_payload = []
                for i in range(num_bots):
                    tgt = refs["planner"].current_targets[i]
                    robots_payload.append({
                        "id": i,
                        "name": f"Robot_{i}",
                        "x": round(float(poses[i, 0]), 3),
                        "y": round(float(poses[i, 1]), 3),
                        "yaw": round(float(poses[i, 2]), 3),
                        "active": bool(active_mask[i]),
                        "unit_class": refs["rovers"][i]["unit_class"],
                        "role": "explorer" if active_mask[i] else "faulted",
                        "battery_pct": 95.0,
                        "target": [round(float(tgt[0]), 2), round(float(tgt[1]), 2)] if tgt is not None else None,
                    })
                resp = post_json(
                    "/api/telemetry",
                    {
                        "step": step_idx,
                        "scenario": refs["scenario"] + " [PhysX GPU]",
                        "coverage": cov_pct,
                        "half_size_m": refs["world_half"],
                        "arena_half_size_m": refs["half_m"],
                        "resolution_m": refs["grid"].config.resolution_m,
                        "num_cells": refs["grid"].config.num_cells,
                        "robots": robots_payload,
                    },
                )
                running = bool(resp.get("running", True))
                focused_id = resp.get("focused_robot_id")
                cam_mode = str(resp.get("isaac_camera_mode", "overview")).lower()
                am = resp.get("active_mask")
                if isinstance(am, list) and len(am) == num_bots:
                    active_mask = np.array([bool(v) for v in am], dtype=bool)
                new_ver = int(resp.get("map_version", loaded_map_version))
                if new_ver != loaded_map_version:
                    _clear_stage(world)
                    simulation_app.update()
                    gt_state = fetch_json("/api/map/ground-truth")
                    loaded_map_version = int(gt_state.get("map_version", new_ver))
                    refs = _build_physx_arena(world, gt_state)
                    simulation_app.update()
                    world.reset()
                    fpv_inited = False
                    fpv_countdown = 14
            except Exception:
                pass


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
