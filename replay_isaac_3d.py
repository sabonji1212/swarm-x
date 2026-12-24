"""
SWARM-X Photorealistic Offline Cinema Renderer (NVIDIA Isaac Sim RTX Path Tracing)
==================================================================================
Renders any saved `.swarmx.json` mission recording into a Blender / Bodycam-grade
1080p HD Path-Traced MP4 review film with OptiX AI Denoising, realistic PBR biome
materials, articulated 3D rovers, and multi-act cinematic camera choreography.
"""

import glob
import json
import math
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

RENDER_MODE = os.environ.get("SWARMX_RENDER_MODE", "pathtracing").strip().lower()
OUT_WIDTH = int(os.environ.get("SWARMX_RENDER_W", "1920" if RENDER_MODE == "pathtracing" else "1280"))
OUT_HEIGHT = int(os.environ.get("SWARMX_RENDER_H", "1080" if RENDER_MODE == "pathtracing" else "720"))
PT_SPP = max(16, min(256, int(os.environ.get("SWARMX_PT_SPP", "128"))))
CAMERA_STYLE = os.environ.get("SWARMX_CAMERA_STYLE", "director_review").strip().lower()
HEADLESS = os.environ.get("SWARMX_RENDER_HEADLESS", "0") == "1"
HOST_PYTHON = os.environ.get("SWARMX_HOST_PYTHON", "").strip()
TEX_DIR = os.environ.get("SWARMX_TEX_DIR", r"C:\isaacsim\swarm-x\exports\cinema_textures").strip()

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": HEADLESS, "width": OUT_WIDTH, "height": OUT_HEIGHT})

import carb
import numpy as np
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt
from isaacsim.core.api import World
from isaacsim.core.utils.viewports import set_camera_view
from isaacsim.util.debug_draw import _debug_draw

EXPORTS_DIR = r"C:\isaacsim\swarm-x\exports"
PROGRESS_JSON = os.path.join(EXPORTS_DIR, "cinematic_progress.json")
FLOOR_Z_STEP = 7.2


def _write_progress(
    status: str,
    frame: int = 0,
    total_frames: int = 0,
    mp4_name: Optional[str] = None,
    message: str = "",
) -> None:
    try:
        os.makedirs(EXPORTS_DIR, exist_ok=True)
        pct = round(100.0 * frame / max(1, total_frames), 1) if total_frames > 0 else 0.0
        payload = {
            "status": status,
            "frame": int(frame),
            "total_frames": int(total_frames),
            "progress_pct": pct,
            "render_mode": RENDER_MODE,
            "camera_style": CAMERA_STYLE,
            "resolution": f"{OUT_WIDTH}x{OUT_HEIGHT}",
            "mp4_name": mp4_name,
            "mp4_url": f"/exports/{mp4_name}" if mp4_name else None,
            "message": message,
            "updated_at": time.time(),
        }
        with open(PROGRESS_JSON, "w", encoding="utf-8") as f:
            json.dump(payload, f)
    except Exception:
        pass


def _resolve_recording_path() -> str:
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        return sys.argv[1]
    env_p = os.environ.get("SWARMX_REPLAY_FILE", "").strip()
    if env_p and os.path.exists(env_p):
        return env_p
    cands = sorted(glob.glob(os.path.join(EXPORTS_DIR, "*.swarmx.json")), key=os.path.getmtime, reverse=True)
    if not cands:
        raise FileNotFoundError(f"No .swarmx.json mission recordings found in {EXPORTS_DIR}")
    return cands[0]


def _configure_cinema_rtx(half_m: float) -> None:
    """Configure true offline RTX Path Tracing + OptiX AI Denoiser (Blender / Bodycam quality)."""
    try:
        settings = carb.settings.get_settings()
        settings.set("/rtx/useViewLightingMode", False)
        settings.set("/app/viewport/defaultCameraLight", False)
        settings.set("/rtx/post/tonemap/op", 6)  # ACES Filmic
        settings.set("/rtx/post/bloom/enabled", True)
        settings.set("/rtx/post/bloom/intensity", 0.07)

        if RENDER_MODE == "pathtracing":
            settings.set("/rtx/rendermode", "PathTracing")
            settings.set("/rtx/pathtracing/spp", PT_SPP)
            settings.set("/rtx/pathtracing/totalSpp", PT_SPP * 2)
            settings.set("/rtx/pathtracing/maxBounces", 8)
            settings.set("/rtx/pathtracing/maxSpecularAndTransmissionBounces", 8)
            settings.set("/rtx/pathtracing/optixDenoiser/enabled", True)
            settings.set("/rtx/pathtracing/fireflyFilter/enable", True)
            settings.set("/rtx/pathtracing/adaptiveSampling/enabled", True)
            settings.set("/rtx/post/aa/op", 3)
            settings.set("/rtx/post/dlss/execMode", 2)  # Quality DLSS + PathTracing
        else:
            settings.set("/rtx/rendermode", "RayTracedLighting")
            settings.set("/rtx/post/aa/op", 3)
            settings.set("/rtx/post/dlss/execMode", 2)
            settings.set("/rtx/reflections/enabled", True)
            settings.set("/rtx/ambientOcclusion/enabled", True)
            settings.set("/rtx/shadows/enabled", True)

        # Subtle atmospheric cinema depth haze scaled to arena size
        settings.set("/rtx/fog/enabled", True)
        settings.set("/rtx/fog/fogColor", [0.07, 0.10, 0.16])
        settings.set("/rtx/fog/fogColorIntensity", 0.55)
        settings.set("/rtx/fog/fogStartDist", max(20.0, half_m * 0.90))
        settings.set("/rtx/fog/fogEndDist", max(140.0, half_m * 4.5))
        settings.set("/rtx/fog/fogDistanceDensity", 0.0014)
    except Exception:
        pass


def _create_pbr_mat(
    stage: Usd.Stage,
    path: str,
    diffuse: Tuple[float, float, float],
    roughness: float = 0.55,
    metallic: float = 0.08,
    emissive: Optional[Tuple[float, float, float]] = None,
    opacity: float = 1.0,
    albedo_tex: Optional[str] = None,
    normal_tex: Optional[str] = None,
    rough_tex: Optional[str] = None,
    uv_scale: float = 1.0,
) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    if opacity < 0.999:
        sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    if emissive is not None:
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))

    st_out = None
    if any(p and os.path.exists(p) for p in (albedo_tex, normal_tex, rough_tex)):
        st_reader = UsdShade.Shader.Define(stage, f"{path}/PrimvarReader")
        st_reader.CreateIdAttr("UsdPrimvarReader_float2")
        st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        st_out = st_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        if abs(uv_scale - 1.0) > 1e-3:
            xf2d = UsdShade.Shader.Define(stage, f"{path}/UvTransform")
            xf2d.CreateIdAttr("UsdTransform2d")
            xf2d.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
            xf2d.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(float(uv_scale), float(uv_scale)))
            st_out = xf2d.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    if albedo_tex and os.path.exists(albedo_tex) and st_out is not None:
        tex_a = UsdShade.Shader.Define(stage, f"{path}/AlbedoTex")
        tex_a.CreateIdAttr("UsdUVTexture")
        tex_a.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(albedo_tex.replace("\\", "/"))
        tex_a.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
        tex_a.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex_a.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex_a.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex_a.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    else:
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*diffuse))

    if rough_tex and os.path.exists(rough_tex) and st_out is not None:
        tex_r = UsdShade.Shader.Define(stage, f"{path}/RoughTex")
        tex_r.CreateIdAttr("UsdUVTexture")
        tex_r.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(rough_tex.replace("\\", "/"))
        tex_r.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
        tex_r.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex_r.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex_r.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(tex_r.CreateOutput("r", Sdf.ValueTypeNames.Float))
    else:
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))

    if normal_tex and os.path.exists(normal_tex) and st_out is not None:
        tex_n = UsdShade.Shader.Define(stage, f"{path}/NormalTex")
        tex_n.CreateIdAttr("UsdUVTexture")
        tex_n.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(normal_tex.replace("\\", "/"))
        tex_n.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
        tex_n.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex_n.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex_n.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        tex_n.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2.0, 2.0, 2.0, 1.0))
        tex_n.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1.0, -1.0, -1.0, 0.0))
        sh.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(tex_n.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))

    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _bind(prim: Usd.Prim, mat: Optional[UsdShade.Material]) -> None:
    if mat is not None:
        UsdShade.MaterialBindingAPI(prim).Bind(mat)


def _set_trs(
    prim: Usd.Prim,
    pos: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> None:
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in pos]))
    if any(abs(v) > 1e-4 for v in rot_xyz):
        xf.AddRotateXYZOp().Set(Gf.Vec3f(*[float(v) for v in rot_xyz]))
    if any(abs(v - 1.0) > 1e-4 for v in scale):
        xf.AddScaleOp().Set(Gf.Vec3f(*[float(v) for v in scale]))


def _box(
    stage: Usd.Stage,
    path: str,
    pos: Tuple[float, float, float],
    size: Tuple[float, float, float],
    mat: Optional[UsdShade.Material] = None,
    rot_z_deg: float = 0.0,
    no_shadow: bool = False,
) -> Usd.Prim:
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    _set_trs(c.GetPrim(), pos=pos, rot_xyz=(0.0, 0.0, rot_z_deg), scale=size)
    _bind(c.GetPrim(), mat)
    if no_shadow:
        c.GetPrim().CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    return c.GetPrim()


def _cyl(
    stage: Usd.Stage,
    path: str,
    pos: Tuple[float, float, float],
    radius: float,
    height: float,
    mat: Optional[UsdShade.Material] = None,
    axis: str = "Z",
) -> Usd.Prim:
    c = UsdGeom.Cylinder.Define(stage, path)
    c.CreateRadiusAttr(float(radius))
    c.CreateHeightAttr(float(height))
    c.CreateAxisAttr(axis)
    _set_trs(c.GetPrim(), pos=pos)
    _bind(c.GetPrim(), mat)
    return c.GetPrim()


def _sphere(
    stage: Usd.Stage,
    path: str,
    pos: Tuple[float, float, float],
    radius: float,
    mat: Optional[UsdShade.Material] = None,
) -> Usd.Prim:
    s = UsdGeom.Sphere.Define(stage, path)
    s.CreateRadiusAttr(float(radius))
    _set_trs(s.GetPrim(), pos=pos)
    _bind(s.GetPrim(), mat)
    return s.GetPrim()


def _setup_cinema_lights(stage: Usd.Stage, half_m: float, terrain_id: str, sky_tex: Optional[str] = None) -> None:
    """Physically based Golden-Hour Cinema lighting rig with equirectangular sky dome texture."""
    is_cave = terrain_id == "organic_cave"
    dome = UsdLux.DomeLight.Define(stage, "/World/CinemaDome")
    dome.CreateIntensityAttr(0.95 if (sky_tex and os.path.exists(sky_tex)) else (260.0 if is_cave else 580.0))
    if sky_tex and os.path.exists(sky_tex):
        dome.CreateTextureFileAttr(sky_tex.replace("\\", "/"))
        dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
    else:
        dome.CreateColorAttr(Gf.Vec3f(0.16, 0.24, 0.38) if is_cave else Gf.Vec3f(0.42, 0.56, 0.78))

    # Dramatic low golden-hour physical sunlight for long photorealistic shadows & sculptural depth
    sun = UsdLux.DistantLight.Define(stage, "/World/CinemaSun")
    sun.CreateIntensityAttr(3600.0 if is_cave else 5200.0)
    sun.CreateAngleAttr(1.4)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.86, 0.68) if terrain_id == "desert_canyon" else Gf.Vec3f(1.0, 0.92, 0.80))
    xf = UsdGeom.Xformable(sun.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddRotateXYZOp().Set(Gf.Vec3f(-24.0, 42.0, 0.0))

    # Cool atmospheric sky bounce fill
    rim = UsdLux.DistantLight.Define(stage, "/World/CinemaRim")
    rim.CreateIntensityAttr(1050.0)
    rim.CreateAngleAttr(14.0)
    rim.CreateColorAttr(Gf.Vec3f(0.48, 0.72, 1.0))
    rim.GetPrim().CreateAttribute("shadow:enable", Sdf.ValueTypeNames.Bool).Set(False)
    xf2 = UsdGeom.Xformable(rim.GetPrim())
    xf2.ClearXformOpOrder()
    xf2.AddRotateXYZOp().Set(Gf.Vec3f(-32.0, -145.0, 0.0))


def _spawn_cinema_rover(
    stage: Usd.Stage,
    idx: int,
    accent_rgb: Tuple[float, float, float],
    scale_m: float,
) -> Dict[str, Any]:
    """Articulated multi-part tactical rover (chassis, 4 wheels, LiDAR dome, headlights, LED beacon)."""
    root = f"/World/CinemaRover_{idx}"
    xf_prim = UsdGeom.Xform.Define(stage, root).GetPrim()
    xf = UsdGeom.Xformable(xf_prim)
    xf.ClearXformOpOrder()
    t_op = xf.AddTranslateOp()
    r_op = xf.AddRotateZOp()
    t_op.Set(Gf.Vec3d(0.0, 0.0, -20.0))
    r_op.Set(0.0)

    mat_body = _create_pbr_mat(stage, f"/World/Materials/RoverBody_{idx}", (0.12, 0.14, 0.18), roughness=0.38, metallic=0.72)
    mat_acc = _create_pbr_mat(stage, f"/World/Materials/RoverAcc_{idx}", accent_rgb, roughness=0.30, metallic=0.45, emissive=(accent_rgb[0] * 0.35, accent_rgb[1] * 0.35, accent_rgb[2] * 0.35))
    mat_wheel = _create_pbr_mat(stage, f"/World/Materials/RoverWheel_{idx}", (0.05, 0.05, 0.06), roughness=0.88, metallic=0.05)
    mat_hl = _create_pbr_mat(stage, f"/World/Materials/RoverHL_{idx}", (1.0, 0.98, 0.92), roughness=0.10, metallic=0.0, emissive=(6.0, 5.6, 4.4))

    s = scale_m
    _box(stage, f"{root}/Chassis", (0.0, 0.0, 0.24 * s), (0.82 * s, 0.54 * s, 0.24 * s), mat_body)
    _box(stage, f"{root}/TopDeck", (-0.04 * s, 0.0, 0.38 * s), (0.56 * s, 0.42 * s, 0.08 * s), mat_acc)
    _cyl(stage, f"{root}/Lidar", (0.08 * s, 0.0, 0.49 * s), 0.11 * s, 0.14 * s, mat_body)
    _sphere(stage, f"{root}/Beacon", (-0.22 * s, 0.0, 0.50 * s), 0.07 * s, mat_acc)
    _box(stage, f"{root}/HeadlightL", (0.42 * s, 0.16 * s, 0.26 * s), (0.04 * s, 0.10 * s, 0.06 * s), mat_hl)
    _box(stage, f"{root}/HeadlightR", (0.42 * s, -0.16 * s, 0.26 * s), (0.04 * s, 0.10 * s, 0.06 * s), mat_hl)

    for w_i, (wx, wy) in enumerate([(0.26, 0.31), (0.26, -0.31), (-0.26, 0.31), (-0.26, -0.31)]):
        _cyl(stage, f"{root}/Wheel_{w_i}", (wx * s, wy * s, 0.14 * s), 0.14 * s, 0.11 * s, mat_wheel, axis="Y")

    return {"t_op": t_op, "r_op": r_op}


def _spawn_cinema_survivor(stage: Usd.Stage, idx: int, scale_m: float) -> Dict[str, Any]:
    root = f"/World/CinemaSurv_{idx}"
    xf_prim = UsdGeom.Xform.Define(stage, root).GetPrim()
    xf = UsdGeom.Xformable(xf_prim)
    xf.ClearXformOpOrder()
    t_op = xf.AddTranslateOp()
    t_op.Set(Gf.Vec3d(0.0, 0.0, -20.0))

    mat_vest = _create_pbr_mat(stage, f"/World/Materials/SurvVest_{idx}", (0.14, 0.92, 0.52), roughness=0.42, metallic=0.05, emissive=(0.12, 0.85, 0.46))
    mat_head = _create_pbr_mat(stage, f"/World/Materials/SurvHead_{idx}", (0.86, 0.70, 0.58), roughness=0.60, metallic=0.0)
    s = scale_m
    _cyl(stage, f"{root}/Torso", (0.0, 0.0, 0.52 * s), 0.18 * s, 0.70 * s, mat_vest)
    _sphere(stage, f"{root}/Head", (0.0, 0.0, 1.00 * s), 0.14 * s, mat_head)
    return {"t_op": t_op}


def _stitch_cinema_mp4(frame_dir: str, out_mp4: str, fps: int = 20) -> Optional[str]:
    pngs = sorted(glob.glob(os.path.join(frame_dir, "frame_*.png")))
    if not pngs:
        return None
    # 1) Try OpenCV directly if present in current Python
    try:
        import cv2
        first = cv2.imread(pngs[0])
        if first is not None:
            h, w = first.shape[:2]
            writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
            if writer.isOpened():
                for p in pngs:
                    im = cv2.imread(p)
                    if im is not None:
                        writer.write(im)
                writer.release()
                if os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 1024:
                    return out_mp4
    except Exception:
        pass
    # 2) Reliable fallback: invoke host Python's OpenCV encoder (tools/cinema_pbr_assets.py)
    stitch_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools", "cinema_pbr_assets.py")
    py_cands = [HOST_PYTHON, r"C:\Users\Administrateur\AppData\Local\Python\bin\python.exe", "python"]
    for py_exe in py_cands:
        if not py_exe:
            continue
        try:
            proc = subprocess.run(
                [py_exe, stitch_script, "stitch", frame_dir, out_mp4, str(int(fps))],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode == 0 and os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 1024:
                return out_mp4
        except Exception:
            continue
    return None


def main() -> None:
    rec_path = _resolve_recording_path()
    with open(rec_path, "r", encoding="utf-8") as f:
        rec = json.load(f)

    all_frames = rec.get("frames") or []
    if not all_frames:
        raise RuntimeError(f"Recording {rec_path} has 0 frames.")

    # Sample up to 160 keyframes so a full 1080p Path-Traced HD movie renders in ~1-2 min at 20 FPS (~8 sec film)
    max_render_frames = max(30, min(240, int(os.environ.get("SWARMX_MAX_FRAMES", "140"))))
    if len(all_frames) > max_render_frames:
        idxs = np.linspace(0, len(all_frames) - 1, max_render_frames, dtype=int)
        frames = [all_frames[int(k)] for k in idxs]
    else:
        frames = list(all_frames)

    half_m = float(rec.get("arena_half_size_m", 15.0))
    world_half = float(rec.get("half_size_m", half_m + 1.75))
    env_type = str(rec.get("environment_type", "building")).lower()
    terrain_id = str(rec.get("terrain_id") or "").lower()
    is_outdoor = (env_type == "terrain") or bool(terrain_id) or (half_m >= 40.0 and len(rec.get("floors") or []) <= 1)
    out_mp4_name = os.environ.get("SWARMX_OUT_MP4", f"swarmx_cinema_{int(time.time()) % 100000}.mp4")

    _write_progress("initializing", 0, len(frames), out_mp4_name, "Launching NVIDIA RTX Path-Traced Cinema Engine...")

    world = World(stage_units_in_meters=1.0)
    simulation_app.update()
    _configure_cinema_rtx(half_m)
    stage = omni.usd.get_context().get_stage()

    tid_tex = terrain_id if terrain_id in ("desert_canyon", "organic_cave", "earthquake_village", "plane_crash") else "building"
    t_floor_a = os.path.join(TEX_DIR, f"{tid_tex}_floor_albedo.png")
    t_floor_n = os.path.join(TEX_DIR, f"{tid_tex}_floor_normal.png")
    t_floor_r = os.path.join(TEX_DIR, f"{tid_tex}_floor_rough.png")
    t_wall_a = os.path.join(TEX_DIR, f"{tid_tex}_wall_albedo.png")
    t_wall_n = os.path.join(TEX_DIR, f"{tid_tex}_wall_normal.png")
    t_roof_a = os.path.join(TEX_DIR, f"{tid_tex}_roof_albedo.png")
    t_water_n = os.path.join(TEX_DIR, "water_normal.png")
    t_sky = os.path.join(TEX_DIR, f"{tid_tex}_sky_dome.png")

    _setup_cinema_lights(stage, half_m, terrain_id, sky_tex=t_sky)

    # Biome PBR palettes with real 1024x1024 Albedo + Normal + Roughness maps
    biome_palettes = {
        "desert_canyon": {"floor": (0.48, 0.34, 0.20), "wall": (0.60, 0.32, 0.18), "roof": (0.72, 0.42, 0.24), "road": (0.06, 0.38, 0.56), "wall_h": 4.2},
        "organic_cave": {"floor": (0.10, 0.12, 0.15), "wall": (0.20, 0.23, 0.28), "roof": (0.26, 0.30, 0.36), "road": (0.14, 0.18, 0.22), "wall_h": 4.6},
        "earthquake_village": {"floor": (0.24, 0.22, 0.19), "wall": (0.50, 0.43, 0.36), "roof": (0.54, 0.25, 0.17), "road": (0.16, 0.17, 0.20), "wall_h": 3.8},
        "plane_crash": {"floor": (0.18, 0.21, 0.16), "wall": (0.62, 0.66, 0.72), "roof": (0.70, 0.74, 0.80), "road": (0.12, 0.10, 0.09), "wall_h": 3.4},
    }
    bp = biome_palettes.get(terrain_id)
    uv_fl = max(6.0, world_half * 0.28)
    if is_outdoor and bp:
        mat_floor = _create_pbr_mat(stage, "/World/Materials/Floor", bp["floor"], roughness=0.88, metallic=0.02, albedo_tex=t_floor_a, normal_tex=t_floor_n, rough_tex=t_floor_r, uv_scale=uv_fl)
        mat_horizon = _create_pbr_mat(stage, "/World/Materials/Horizon", bp["floor"], roughness=0.92, metallic=0.02, albedo_tex=t_floor_a, normal_tex=t_floor_n, uv_scale=uv_fl * 6.0)
        mat_wall = _create_pbr_mat(stage, "/World/Materials/Wall", bp["wall"], roughness=0.72, metallic=0.38 if terrain_id == "plane_crash" else 0.05, albedo_tex=t_wall_a, normal_tex=t_wall_n, uv_scale=3.0)
        mat_roof = _create_pbr_mat(stage, "/World/Materials/Roof", bp["roof"], roughness=0.68, metallic=0.35 if terrain_id == "plane_crash" else 0.06, albedo_tex=t_roof_a, normal_tex=t_wall_n, uv_scale=2.0)
        mat_road = _create_pbr_mat(stage, "/World/Materials/Road", bp["road"], roughness=0.06 if terrain_id == "desert_canyon" else 0.82, metallic=0.14 if terrain_id == "desert_canyon" else 0.02, normal_tex=t_water_n if terrain_id == "desert_canyon" else t_floor_n, uv_scale=8.0)
        wall_h = float(bp["wall_h"])
    else:
        mat_floor = _create_pbr_mat(stage, "/World/Materials/Floor", (0.09, 0.11, 0.15), roughness=0.62, metallic=0.10, albedo_tex=t_floor_a, normal_tex=t_floor_n, rough_tex=t_floor_r, uv_scale=uv_fl)
        mat_horizon = _create_pbr_mat(stage, "/World/Materials/Horizon", (0.06, 0.07, 0.10), roughness=0.85, metallic=0.05, albedo_tex=t_floor_a, uv_scale=uv_fl * 6.0)
        mat_wall = _create_pbr_mat(stage, "/World/Materials/Wall", (0.26, 0.32, 0.42), roughness=0.65, metallic=0.14, albedo_tex=t_wall_a, normal_tex=t_wall_n, uv_scale=2.5)
        mat_roof = _create_pbr_mat(stage, "/World/Materials/Roof", (0.24, 0.29, 0.38), roughness=0.65, metallic=0.14, albedo_tex=t_roof_a, normal_tex=t_wall_n, uv_scale=2.0)
        mat_road = _create_pbr_mat(stage, "/World/Materials/Road", (0.14, 0.16, 0.20), roughness=0.82, metallic=0.04)
        wall_h = 2.6 if half_m >= 40.0 else 1.45

    mat_obs = _create_pbr_mat(stage, "/World/Materials/Obstacle", (0.48, 0.28, 0.16), roughness=0.84, metallic=0.08, albedo_tex=t_wall_a, normal_tex=t_wall_n, uv_scale=1.5)
    mat_perim = _create_pbr_mat(stage, "/World/Materials/Perim", (0.18, 0.22, 0.28), roughness=0.55, metallic=0.25)

    # Infinite-horizon surrounding terrain plane scaled to arena so even 5km Mega City never floats in void!
    horiz_span = max(1200.0, world_half * 4.5)
    _box(stage, "/World/InfiniteHorizon", (0.0, 0.0, -0.22), (horiz_span, horiz_span, 0.20), mat_horizon)
    # Main arena floor slab
    _box(stage, "/World/ArenaFloor", (0.0, 0.0, -0.06), (world_half * 2.0, world_half * 2.0, 0.12), mat_floor)

    # Scatter 90 realistic natural 3D boulders / rubble rocks along the terrain edges for photorealistic ground detail
    if is_outdoor:
        rng_r = np.random.default_rng(77)
        for ri in range(90):
            rx = float(rng_r.uniform(-half_m * 1.35, half_m * 1.35))
            ry = float(rng_r.uniform(-half_m * 1.35, half_m * 1.35))
            if abs(rx) < half_m * 0.85 and abs(ry) < half_m * 0.85 and ri < 55:
                continue
            rs = float(rng_r.uniform(0.65, 2.4))
            _box(stage, f"/World/NaturalRock_{ri}", (rx, ry, rs * 0.28), (rs * 1.3, rs * 0.95, rs * 0.65), mat_obs, rot_z_deg=float(rng_r.uniform(0, 360)))

    # Subtle outer boundary curb
    perim_h = 0.55 if is_outdoor else 1.25
    span = half_m * 2.0
    for p_i, (px, py, sx, sy) in enumerate([
        (0.0, -half_m, span, 0.28), (0.0, half_m, span, 0.28),
        (half_m, 0.0, 0.28, span),
    ]):
        _box(stage, f"/World/Perim_{p_i}", (px, py, perim_h * 0.5), (sx, sy, perim_h), mat_perim)

    # Ground-truth Floor 1 walls & rubble
    for idx, seg in enumerate(rec.get("ground_truth_walls") or []):
        x1, y1 = float(seg["x1"]), float(seg["y1"])
        x2, y2 = float(seg["x2"]), float(seg["y2"])
        ln = max(0.25, math.hypot(x2 - x1, y2 - y1))
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
        th = max(0.24, float(seg.get("thickness", 0.30)))
        is_obs = str(seg.get("kind", "wall")) == "obstacle"
        hz = min(1.3, wall_h * 0.45) if is_obs else wall_h
        _box(stage, f"/World/Wall_{idx}", ((x1 + x2) * 0.5, (y1 + y2) * 0.5, hz * 0.5), (ln, th, hz), mat_obs if is_obs else mat_wall, rot_z_deg=ang)

    # Terrain props (water pools, plazas, roads, scorched trench, flush 3D roofs)
    t_props = rec.get("terrain_props") or []
    if t_props:
        mat_water = _create_pbr_mat(stage, "/World/Materials/Water", (0.05, 0.46, 0.78), roughness=0.05, metallic=0.18, opacity=0.85, emissive=(0.02, 0.16, 0.30))
        mat_park = _create_pbr_mat(stage, "/World/Materials/Park", (0.12, 0.44, 0.22), roughness=0.85, metallic=0.02)
        mat_plaza = _create_pbr_mat(stage, "/World/Materials/Plaza", (0.34, 0.33, 0.30), roughness=0.76, metallic=0.05)
        mat_scorch = _create_pbr_mat(stage, "/World/Materials/Scorch", (0.09, 0.05, 0.03), roughness=0.92, metallic=0.02, emissive=(0.24, 0.06, 0.01))
        for p_idx, tp in enumerate(t_props):
            kind = str(tp.get("kind", ""))
            if kind == "water_pool":
                _cyl(stage, f"/World/Prop_{p_idx}", (float(tp.get("x", 0.0)), float(tp.get("y", 0.0)), 0.04), max(0.8, float(tp.get("radius", 3.5))), 0.08, mat_water)
            elif kind == "park":
                _cyl(stage, f"/World/Prop_{p_idx}", (float(tp.get("x", 0.0)), float(tp.get("y", 0.0)), 0.035), max(1.0, float(tp.get("radius", 8.0))), 0.07, mat_park)
            elif kind == "plaza":
                _cyl(stage, f"/World/Prop_{p_idx}", (float(tp.get("x", 0.0)), float(tp.get("y", 0.0)), 0.035), max(1.0, float(tp.get("radius", 5.0))), 0.07, mat_plaza)
            elif kind in ("road", "river", "scorch_trench"):
                x1, y1, x2, y2 = float(tp.get("x1", 0.0)), float(tp.get("y1", 0.0)), float(tp.get("x2", 0.0)), float(tp.get("y2", 0.0))
                ln = max(0.5, math.hypot(x2 - x1, y2 - y1))
                ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
                wd = max(0.8, float(tp.get("width", 4.0)))
                m_strip = mat_water if kind == "river" else (mat_scorch if kind == "scorch_trench" else mat_road)
                _box(stage, f"/World/Prop_{p_idx}", ((x1 + x2) * 0.5, (y1 + y2) * 0.5, 0.03), (ln, wd, 0.06), m_strip, rot_z_deg=ang)
            elif kind == "roof_poly":
                pts = tp.get("pts") or []
                if len(pts) >= 3:
                    mesh = UsdGeom.Mesh.Define(stage, f"/World/Prop_{p_idx}")
                    vtx = [Gf.Vec3f(float(pt[0]), float(pt[1]), wall_h + 0.02) for pt in pts]
                    mesh.CreatePointsAttr(Vt.Vec3fArray(vtx))
                    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([len(vtx)]))
                    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(list(range(len(vtx)))))
                    mesh.CreateDoubleSidedAttr(True)
                    _bind(mesh.GetPrim(), mat_roof)

    # Multi-floor exploded architectural cutaway for multi-story buildings
    floors_rec = rec.get("floors") or []
    max_fl = max([1] + [int(fl.get("floor", 1)) for fl in floors_rec])
    if max_fl >= 2:
        col_h = (max_fl - 1) * FLOOR_Z_STEP + 1.35
        mat_col = _create_pbr_mat(stage, "/World/Materials/Col", (0.14, 0.18, 0.24), roughness=0.40, metallic=0.78)
        for ci, (cx, cy) in enumerate([(-half_m, -half_m), (half_m, -half_m), (-half_m, half_m), (half_m, half_m)]):
            _box(stage, f"/World/Col_{ci}", (cx, cy, col_h * 0.5), (0.34, 0.34, col_h), mat_col, no_shadow=True)
        for fl_obj in floors_rec:
            fl_n = int(fl_obj.get("floor", 1))
            if fl_n <= 1:
                continue
            zb = (fl_n - 1) * FLOOR_Z_STEP
            fcol = (0.16, 0.72, 0.88) if fl_n == 2 else ((0.90, 0.58, 0.18) if fl_n == 3 else (0.64, 0.44, 0.90))
            fmat = _create_pbr_mat(stage, f"/World/Materials/Frame_{fl_n}", fcol, roughness=0.35, metallic=0.50, emissive=(fcol[0] * 0.16, fcol[1] * 0.16, fcol[2] * 0.16))
            wmat = _create_pbr_mat(stage, f"/World/Materials/UWall_{fl_n}", (0.18, 0.36, 0.48) if fl_n == 2 else (0.46, 0.32, 0.18), roughness=0.65, metallic=0.12)
            for gi, (gx, gy, gsx, gsy) in enumerate([(0, -half_m, span, 0.18), (0, half_m, span, 0.18), (-half_m, 0, 0.18, span), (half_m, 0, 0.18, span)]):
                _box(stage, f"/World/UF_{fl_n}_F_{gi}", (gx, gy, zb - 0.05), (gsx, gsy, 0.10), fmat, no_shadow=True)
            for wi, wseg in enumerate(fl_obj.get("walls") or []):
                x1, y1, x2, y2 = float(wseg["x1"]), float(wseg["y1"]), float(wseg["x2"]), float(wseg["y2"])
                ln = max(0.25, math.hypot(x2 - x1, y2 - y1))
                ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
                _box(stage, f"/World/UF_{fl_n}_W_{wi}", ((x1 + x2) * 0.5, (y1 + y2) * 0.5, zb + 0.62), (ln, 0.24, 1.24), wmat, rot_z_deg=ang, no_shadow=True)

    # Articulated Rovers, Survivors, Drones & Dynamic Hazards
    rover_scale = max(1.0, min(2.3, half_m / 22.0)) if half_m >= 35.0 else 1.15
    palette_bots = [(0.16, 0.78, 0.98), (0.64, 0.50, 0.98), (0.16, 0.88, 0.58), (0.98, 0.64, 0.16)]
    first_bots = frames[0].get("robots") or []
    num_bots = max(1, len(first_bots))
    rovers = [_spawn_cinema_rover(stage, i, palette_bots[i % len(palette_bots)], rover_scale) for i in range(num_bots)]
    survs = {f"SURV-{i + 1}": _spawn_cinema_survivor(stage, i, rover_scale) for i in range(6)}

    mat_haz = _create_pbr_mat(stage, "/World/Materials/CinemaHaz", (0.98, 0.36, 0.10), roughness=0.35, metallic=0.05, emissive=(2.8, 0.85, 0.18), opacity=0.72)
    haz_xf = []
    for hi in range(4):
        hp = _sphere(stage, f"/World/CinemaHaz_{hi}", (0.0, 0.0, -20.0), 1.4 if half_m >= 40.0 else 0.65, mat_haz)
        xf_h = UsdGeom.Xformable(hp)
        xf_h.ClearXformOpOrder()
        haz_xf.append(xf_h.AddTranslateOp())

    mat_uav = _create_pbr_mat(stage, "/World/Materials/CinemaUAV", (0.20, 0.90, 1.0), roughness=0.25, metallic=0.65, emissive=(0.45, 1.8, 2.2))
    uav_xf = []
    for ui in range(6):
        up = _cyl(stage, f"/World/CinemaUAV_{ui}", (0.0, 0.0, -20.0), 0.42 * rover_scale, 0.14 * rover_scale, mat_uav)
        xf_u = UsdGeom.Xformable(up)
        xf_u.ClearXformOpOrder()
        uav_xf.append(xf_u.AddTranslateOp())

    world.reset()
    try:
        draw_iface = _debug_draw.acquire_debug_draw_interface()
    except Exception:
        draw_iface = None

    frame_dir = os.path.join(EXPORTS_DIR, "cinematic_frames")
    os.makedirs(frame_dir, exist_ok=True)
    for old_png in glob.glob(os.path.join(frame_dir, "frame_*.png")):
        try:
            os.remove(old_png)
        except Exception:
            pass

    from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
    viewport_api = get_active_viewport()

    cam_eye_s: Optional[np.ndarray] = None
    cam_tgt_s: Optional[np.ndarray] = None
    subframes = 18 if RENDER_MODE == "pathtracing" else 4
    total_f = len(frames)

    for f_idx, fr in enumerate(frames):
        if not simulation_app.is_running():
            break
        t_norm = f_idx / float(max(1, total_f - 1))
        bots = fr.get("robots") or []
        hero_bot = None

        for i, r_m in enumerate(rovers):
            if i < len(bots):
                b = bots[i]
                bz = max(0.0, (float(b.get("z_level", b.get("floor", 1))) - 1.0) * FLOOR_Z_STEP)
                r_m["t_op"].Set(Gf.Vec3d(float(b["x"]), float(b["y"]), bz))
                r_m["r_op"].Set(float(math.degrees(float(b.get("yaw", 0.0)))))
                if b.get("carrying_survivor_id") or b.get("mission_state") in {"rescue_pickup", "rescue_extract"}:
                    hero_bot = b
        if hero_bot is None and bots:
            hero_bot = bots[0]

        for sv in fr.get("survivors") or []:
            sid = str(sv.get("id", ""))
            if sid in survs and sv.get("x") is not None and sv.get("y") is not None:
                sz = 0.75 if str(sv.get("status", "")) == "carried" else 0.0
                survs[sid]["t_op"].Set(Gf.Vec3d(float(sv["x"]), float(sv["y"]), sz))

        hazs = fr.get("hazards") or []
        for hi, h_op in enumerate(haz_xf):
            if hi < len(hazs) and hazs[hi].get("x") is not None:
                h_op.Set(Gf.Vec3d(float(hazs[hi]["x"]), float(hazs[hi]["y"]), 0.9))
            else:
                h_op.Set(Gf.Vec3d(0.0, 0.0, -20.0))

        uavs = fr.get("drones") or []
        for ui, u_op in enumerate(uav_xf):
            if ui < len(uavs):
                uz = max(1.8, (float(uavs[ui].get("z_level", 1.6)) - 1.0) * FLOOR_Z_STEP + 2.4)
                u_op.Set(Gf.Vec3d(float(uavs[ui].get("x", 0.0)), float(uavs[ui].get("y", 0.0)), uz))
            else:
                u_op.Set(Gf.Vec3d(0.0, 0.0, -20.0))

        # Cinematic Camera Choreography
        mid_z = (max_fl - 1) * FLOOR_Z_STEP * 0.45
        if CAMERA_STYLE == "orbit_showcase":
            ang = -math.pi * 0.65 + t_norm * math.pi * 2.0
            rad = max(24.0, half_m * 1.95)
            d_eye = np.array([math.cos(ang) * rad, math.sin(ang) * rad, mid_z + rad * 0.56], dtype=np.float64)
            d_tgt = np.array([0.0, 0.0, mid_z * 0.7], dtype=np.float64)
        elif CAMERA_STYLE == "bodycam_chase" and hero_bot is not None:
            bx, by, byaw = float(hero_bot["x"]), float(hero_bot["y"]), float(hero_bot.get("yaw", 0.0))
            bz = max(0.0, (float(hero_bot.get("z_level", hero_bot.get("floor", 1))) - 1.0) * FLOOR_Z_STEP)
            d_eye = np.array([bx - math.cos(byaw) * 3.8 * rover_scale, by - math.sin(byaw) * 3.8 * rover_scale, bz + 1.85 * rover_scale], dtype=np.float64)
            d_tgt = np.array([bx + math.cos(byaw) * 4.5, by + math.sin(byaw) * 4.5, bz + 0.55], dtype=np.float64)
        else:
            # 4-Act Documentary Mission Review Film
            if t_norm < 0.28:
                u = t_norm / 0.28
                ang = -math.pi * 0.75 + u * math.pi * 0.60
                rad = max(22.0, half_m * (2.05 - 0.35 * u))
                d_eye = np.array([math.cos(ang) * rad, math.sin(ang) * rad, mid_z + rad * (0.68 - 0.16 * u)], dtype=np.float64)
                d_tgt = np.array([0.0, 0.0, mid_z * 0.6], dtype=np.float64)
            elif t_norm < 0.76 and hero_bot is not None:
                bx, by, byaw = float(hero_bot["x"]), float(hero_bot["y"]), float(hero_bot.get("yaw", 0.0))
                bz = max(0.0, (float(hero_bot.get("z_level", hero_bot.get("floor", 1))) - 1.0) * FLOOR_Z_STEP)
                d_eye = np.array([bx - math.cos(byaw) * 4.6 * rover_scale, by - math.sin(byaw) * 4.6 * rover_scale, bz + 2.8 * rover_scale], dtype=np.float64)
                d_tgt = np.array([bx + math.cos(byaw) * 2.5, by + math.sin(byaw) * 2.5, bz + 0.6], dtype=np.float64)
            else:
                u = (t_norm - 0.76) / 0.24
                ang = -math.pi * 0.15 + u * math.pi * 0.75
                rad = max(24.0, half_m * (1.55 + 0.55 * u))
                d_eye = np.array([math.cos(ang) * rad, math.sin(ang) * rad, mid_z + rad * (0.50 + 0.28 * u)], dtype=np.float64)
                d_tgt = np.array([0.0, 0.0, mid_z * 0.5], dtype=np.float64)

        if cam_eye_s is None:
            cam_eye_s, cam_tgt_s = d_eye, d_tgt
        else:
            cam_eye_s = cam_eye_s * 0.82 + d_eye * 0.18
            cam_tgt_s = cam_tgt_s * 0.82 + d_tgt * 0.18
        set_camera_view(eye=cam_eye_s, target=cam_tgt_s)

        # Pure Photorealistic Cinema Mode: NO neon debug lines breaking realism!
        if draw_iface is not None and f_idx == 0:
            try:
                draw_iface.clear_lines()
            except Exception:
                pass

        # Accumulate Path-Traced subframes so OptiX AI Denoiser produces silky noise-free film frames
        for _ in range(subframes):
            world.step(render=True)

        if viewport_api is not None:
            try:
                capture_viewport_to_file(viewport_api, os.path.join(frame_dir, f"frame_{f_idx:04d}.png"))
                simulation_app.update()
            except Exception:
                pass

        _write_progress("rendering", f_idx + 1, total_f, out_mp4_name, f"Path-Tracing Frame {f_idx + 1}/{total_f} ({OUT_WIDTH}x{OUT_HEIGHT})...")

    # Wait briefly for final async viewport PNG capture to flush to disk
    time.sleep(0.45)
    _write_progress("stitching", total_f, total_f, out_mp4_name, "Encoding final 1080p HD MP4 cinema review...")
    out_mp4 = os.path.join(EXPORTS_DIR, out_mp4_name)
    stitched = _stitch_cinema_mp4(frame_dir, out_mp4, fps=20)
    if stitched and os.path.exists(stitched):
        # Clean up temporary raw PNG frames automatically after successful MP4 mux!
        for tmp_png in glob.glob(os.path.join(frame_dir, "frame_*.png")):
            try:
                os.remove(tmp_png)
            except Exception:
                pass
        _write_progress("done", total_f, total_f, out_mp4_name, f"Photorealistic Cinema MP4 Ready: {out_mp4_name}")
        print(f"[SWARM-X] Saved Path-Traced Cinema MP4 to {stitched}", flush=True)
    else:
        _write_progress("error", total_f, total_f, None, "Failed to encode MP4 (check exports/cinematic_frames).")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        _write_progress("error", 0, 0, None, f"Render error: {exc}")
        raise
    finally:
        simulation_app.close()
