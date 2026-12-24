"""
SWARM-X Cinema PBR Texture Synthesizer & Bulletproof MP4 Encoder
================================================================
Generates high-resolution 1024x1024 tileable PBR maps (Albedo, Normal, Roughness)
plus an equirectangular Golden-Hour Sky Dome texture for NVIDIA Isaac Sim RTX
Path Tracing, and provides a reliable OpenCV MP4 video encoder.
"""

import glob
import math
import os
import sys
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


def _fbm_noise(size: int, octaves: Tuple[Tuple[int, float], ...], seed: int = 42) -> np.ndarray:
    """Fast multi-octave tileable fractal noise in [0, 1] using OpenCV cubic upsampling."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    total_w = 0.0
    for grid_n, weight in octaves:
        base = rng.random((grid_n, grid_n), dtype=np.float32)
        # Pad with wrap-around for seamless tiling
        padded = np.pad(base, 2, mode="wrap")
        up = cv2.resize(padded, (size + int(4 * size / grid_n), size + int(4 * size / grid_n)), interpolation=cv2.INTER_CUBIC)
        crop = int(2 * size / grid_n)
        tile = up[crop : crop + size, crop : crop + size]
        if tile.shape != (size, size):
            tile = cv2.resize(tile, (size, size), interpolation=cv2.INTER_LINEAR)
        acc += tile * float(weight)
        total_w += float(weight)
    acc /= max(1e-6, total_w)
    mn, mx = float(acc.min()), float(acc.max())
    return (acc - mn) / max(1e-6, mx - mn)


def _height_to_normal(h: np.ndarray, strength: float = 2.6) -> np.ndarray:
    """Convert [0,1] heightmap to tangent-space RGB normal map (uint8 BGR for cv2.imwrite)."""
    dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength * 4.0
    dy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5 * strength * 4.0
    dz = np.ones_like(h, dtype=np.float32)
    norm = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-6
    nx = (-dx / norm) * 0.5 + 0.5
    ny = (-dy / norm) * 0.5 + 0.5
    nz = (dz / norm) * 0.5 + 0.5
    # BGR order for OpenCV imwrite -> RGB when read by USD
    bgr = np.stack([nz, ny, nx], axis=-1)
    return np.clip(bgr * 255.0, 0, 255).astype(np.uint8)


def _write_rgb(path: str, rgb_f: np.ndarray) -> None:
    bgr = np.clip(rgb_f[:, :, ::-1] * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(path, bgr)


def _write_gray(path: str, g_f: np.ndarray) -> None:
    cv2.imwrite(path, np.clip(g_f * 255.0, 0, 255).astype(np.uint8))


def generate_biome_pbr_pack(out_dir: str, terrain_id: str = "desert_canyon", size: int = 1024) -> Dict[str, str]:
    """Generate tileable PBR Albedo/Normal/Roughness textures + Golden-Hour Sky Dome."""
    os.makedirs(out_dir, exist_ok=True)
    tid = (terrain_id or "building").strip().lower()
    paths: Dict[str, str] = {}

    y_idx, x_idx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    n_macro = _fbm_noise(size, ((8, 0.5), (16, 0.3), (32, 0.15), (64, 0.05)), seed=101)
    n_micro = _fbm_noise(size, ((32, 0.4), (64, 0.35), (128, 0.25)), seed=202)
    n_fine = _fbm_noise(size, ((64, 0.5), (128, 0.5)), seed=303)

    # 1. Floor Albedo + Normal + Roughness
    if tid == "desert_canyon":
        # Wind-rippled desert sand dunes + scattered gravel
        ripples = 0.5 + 0.5 * np.sin((x_idx * 24.0 + n_macro * 2.4) * math.pi * 2.0)
        h_fl = 0.50 * n_macro + 0.28 * ripples + 0.22 * n_micro
        base_col = np.array([0.58, 0.42, 0.26], dtype=np.float32)
        dark_col = np.array([0.36, 0.23, 0.13], dtype=np.float32)
        albedo_fl = dark_col + (base_col - dark_col) * h_fl[:, :, None]
        rough_fl = 0.78 + 0.18 * n_fine
    elif tid == "organic_cave":
        # Wet fractured dark limestone cavern floor
        h_fl = 0.55 * n_macro + 0.45 * n_micro
        base_col = np.array([0.19, 0.21, 0.24], dtype=np.float32)
        dark_col = np.array([0.07, 0.08, 0.10], dtype=np.float32)
        albedo_fl = dark_col + (base_col - dark_col) * h_fl[:, :, None]
        # Wet puddles have low roughness (0.18), dry stone high (0.85)
        rough_fl = np.where(n_macro < 0.35, 0.18, 0.72 + 0.20 * n_fine)
    elif tid == "earthquake_village":
        # Cracked dusty earth & cobblestone streets
        h_fl = 0.45 * n_macro + 0.35 * n_micro + 0.20 * n_fine
        base_col = np.array([0.38, 0.34, 0.29], dtype=np.float32)
        dark_col = np.array([0.19, 0.17, 0.15], dtype=np.float32)
        albedo_fl = dark_col + (base_col - dark_col) * h_fl[:, :, None]
        rough_fl = 0.75 + 0.20 * n_micro
    elif tid == "plane_crash":
        # Muddy tundra earth + scorched patches
        h_fl = 0.50 * n_macro + 0.35 * n_micro + 0.15 * n_fine
        base_col = np.array([0.28, 0.30, 0.22], dtype=np.float32)
        dark_col = np.array([0.13, 0.12, 0.10], dtype=np.float32)
        albedo_fl = dark_col + (base_col - dark_col) * h_fl[:, :, None]
        rough_fl = 0.70 + 0.25 * n_fine
    else:
        # Weathered dark industrial concrete
        h_fl = 0.45 * n_macro + 0.35 * n_micro + 0.20 * n_fine
        base_col = np.array([0.22, 0.24, 0.28], dtype=np.float32)
        dark_col = np.array([0.09, 0.10, 0.13], dtype=np.float32)
        albedo_fl = dark_col + (base_col - dark_col) * h_fl[:, :, None]
        rough_fl = 0.55 + 0.32 * n_micro

    paths["floor_albedo"] = os.path.join(out_dir, f"{tid}_floor_albedo.png")
    paths["floor_normal"] = os.path.join(out_dir, f"{tid}_floor_normal.png")
    paths["floor_rough"] = os.path.join(out_dir, f"{tid}_floor_rough.png")
    _write_rgb(paths["floor_albedo"], albedo_fl)
    cv2.imwrite(paths["floor_normal"], _height_to_normal(h_fl, strength=3.4))
    _write_gray(paths["floor_rough"], rough_fl)

    # 2. Wall Albedo + Normal (Sedimentary Sandstone / Fractured Slate / Stucco Brick / Riveted Aluminum)
    if tid == "desert_canyon":
        strata = 0.5 + 0.5 * np.sin((y_idx * 18.0 + n_macro * 1.4) * math.pi * 2.0)
        h_w = 0.45 * strata + 0.35 * n_micro + 0.20 * n_fine
        c1 = np.array([0.42, 0.20, 0.11], dtype=np.float32)
        c2 = np.array([0.74, 0.42, 0.24], dtype=np.float32)
        albedo_w = c1 + (c2 - c1) * h_w[:, :, None]
    elif tid == "organic_cave":
        h_w = 0.55 * n_macro + 0.45 * n_micro
        c1 = np.array([0.11, 0.12, 0.15], dtype=np.float32)
        c2 = np.array([0.30, 0.32, 0.36], dtype=np.float32)
        albedo_w = c1 + (c2 - c1) * h_w[:, :, None]
    elif tid == "earthquake_village":
        # Weathered stucco & masonry cracks
        h_w = 0.50 * n_macro + 0.30 * n_micro + 0.20 * n_fine
        c1 = np.array([0.38, 0.31, 0.25], dtype=np.float32)
        c2 = np.array([0.66, 0.58, 0.48], dtype=np.float32)
        albedo_w = c1 + (c2 - c1) * h_w[:, :, None]
    elif tid == "plane_crash":
        # Brushed aluminum fuselage panels with panel seams
        seam_x = (np.abs(np.sin(x_idx * 8.0 * math.pi)) < 0.025).astype(np.float32)
        seam_y = (np.abs(np.sin(y_idx * 6.0 * math.pi)) < 0.025).astype(np.float32)
        seams = np.maximum(seam_x, seam_y)
        h_w = 0.75 * (1.0 - seams * 0.65) + 0.25 * n_fine
        c1 = np.array([0.42, 0.46, 0.52], dtype=np.float32)
        c2 = np.array([0.78, 0.81, 0.86], dtype=np.float32)
        albedo_w = c1 + (c2 - c1) * h_w[:, :, None]
    else:
        h_w = 0.45 * n_macro + 0.35 * n_micro + 0.20 * n_fine
        c1 = np.array([0.18, 0.22, 0.28], dtype=np.float32)
        c2 = np.array([0.42, 0.47, 0.55], dtype=np.float32)
        albedo_w = c1 + (c2 - c1) * h_w[:, :, None]

    paths["wall_albedo"] = os.path.join(out_dir, f"{tid}_wall_albedo.png")
    paths["wall_normal"] = os.path.join(out_dir, f"{tid}_wall_normal.png")
    _write_rgb(paths["wall_albedo"], albedo_w)
    cv2.imwrite(paths["wall_normal"], _height_to_normal(h_w, strength=4.2))

    # 3. Roof / Mesa Cap Albedo
    if tid == "earthquake_village":
        # Terracotta roof tiles
        tiles = 0.5 + 0.5 * np.sin(x_idx * 32.0 * math.pi * 2.0) * np.sin(y_idx * 16.0 * math.pi * 2.0)
        h_r = 0.60 * tiles + 0.40 * n_micro
        c1 = np.array([0.42, 0.16, 0.10], dtype=np.float32)
        c2 = np.array([0.68, 0.32, 0.20], dtype=np.float32)
        albedo_r = c1 + (c2 - c1) * h_r[:, :, None]
    else:
        albedo_r = np.clip(albedo_w * 1.12, 0.0, 1.0)
    paths["roof_albedo"] = os.path.join(out_dir, f"{tid}_roof_albedo.png")
    _write_rgb(paths["roof_albedo"], albedo_r)

    # 4. Water Ripples Normal Map
    wave1 = np.sin((x_idx * 14.0 + y_idx * 9.0 + n_macro * 1.8) * math.pi * 2.0)
    wave2 = np.cos((x_idx * 21.0 - y_idx * 17.0 + n_micro * 1.4) * math.pi * 2.0)
    h_wat = (wave1 * 0.5 + wave2 * 0.5) * 0.5 + 0.5
    paths["water_normal"] = os.path.join(out_dir, "water_normal.png")
    cv2.imwrite(paths["water_normal"], _height_to_normal(h_wat, strength=2.2))

    # 5. Equirectangular Golden-Hour Physical Sky Dome (1024x512)
    sky_w, sky_h = 1024, 512
    sy, sx = np.mgrid[0:sky_h, 0:sky_w].astype(np.float32)
    elev = 1.0 - (sy / float(sky_h)) * 2.0  # +1 zenith, 0 horizon, -1 nadir
    az = (sx / float(sky_w)) * 2.0 * math.pi
    sky = np.zeros((sky_h, sky_w, 3), dtype=np.float32)

    if tid == "organic_cave":
        zenith = np.array([0.05, 0.08, 0.14], dtype=np.float32)
        horiz = np.array([0.14, 0.20, 0.28], dtype=np.float32)
        ground = np.array([0.04, 0.05, 0.07], dtype=np.float32)
    else:
        zenith = np.array([0.14, 0.28, 0.56], dtype=np.float32)
        horiz = np.array([0.92, 0.68, 0.46], dtype=np.float32)
        ground = np.array([0.22, 0.18, 0.15], dtype=np.float32)

    t_up = np.clip(elev, 0.0, 1.0) ** 0.55
    t_dn = np.clip(-elev, 0.0, 1.0) ** 0.6
    up_col = horiz[None, None, :] * (1.0 - t_up[:, :, None]) + zenith[None, None, :] * t_up[:, :, None]
    dn_col = horiz[None, None, :] * (1.0 - t_dn[:, :, None]) + ground[None, None, :] * t_dn[:, :, None]
    sky = np.where(elev[:, :, None] >= 0.0, up_col, dn_col)

    # Golden sun glow disc near horizon
    if tid != "organic_cave":
        sun_az, sun_el = 0.85, 0.22
        d_ang = np.sqrt(((az - sun_az + math.pi) % (2 * math.pi) - math.pi) ** 2 + (elev - sun_el) ** 2)
        sun_glow = np.exp(-d_ang * 5.5)[:, :, None] * np.array([1.0, 0.78, 0.48], dtype=np.float32)
        sky = np.clip(sky + sun_glow * 0.95, 0.0, 1.0)

    # Soft wispy clouds
    cloud_n = _fbm_noise(512, ((6, 0.5), (12, 0.3), (24, 0.2)), seed=777)
    cloud_r = cv2.resize(cloud_n, (sky_w, sky_h), interpolation=cv2.INTER_CUBIC)
    cloud_mask = np.clip((cloud_r - 0.52) * 3.0, 0.0, 1.0) * np.clip(elev * 3.0, 0.0, 1.0)
    sky = np.clip(sky * (1.0 - cloud_mask[:, :, None] * 0.35) + np.array([0.98, 0.88, 0.76]) * (cloud_mask[:, :, None] * 0.45), 0.0, 1.0)

    paths["sky_dome"] = os.path.join(out_dir, f"{tid}_sky_dome.png")
    _write_rgb(paths["sky_dome"], sky)
    return paths


def stitch_frames_to_mp4(frame_dir: str, out_mp4: str, fps: int = 24) -> Optional[str]:
    """Encode frame_*.png into a browser-playable H.264 MP4 (ffmpeg preferred, OpenCV fallback)."""
    import shutil
    import subprocess
    pngs = sorted(glob.glob(os.path.join(frame_dir, "frame_*.png")))
    if not pngs:
        return None
    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
    # 1) Prefer ffmpeg libx264 + yuv420p + faststart for 100% Chrome/Edge HTML5 <video> playback
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        try:
            pattern = os.path.join(frame_dir, "frame_%04d.png")
            proc = subprocess.run(
                [
                    ffmpeg_bin, "-y", "-framerate", str(int(fps)),
                    "-i", pattern, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "18", "-movflags", "+faststart", out_mp4,
                ],
                capture_output=True, text=True, timeout=120,
            )
            if proc.returncode == 0 and os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 1024:
                return out_mp4
        except Exception:
            pass
    # 2) OpenCV fallback when ffmpeg is not installed
    first = cv2.imread(pngs[0])
    if first is None:
        return None
    h, w = first.shape[:2]
    for fourcc_str in ("mp4v", "avc1", "H264"):
        writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*fourcc_str), float(fps), (w, h))
        if writer.isOpened():
            for p in pngs:
                im = cv2.imread(p)
                if im is not None:
                    if im.shape[0] != h or im.shape[1] != w:
                        im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
                    writer.write(im)
            writer.release()
            if os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 1024:
                return out_mp4
    return None


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "stitch":
        res = stitch_frames_to_mp4(sys.argv[2], sys.argv[3], fps=int(sys.argv[4]) if len(sys.argv) > 4 else 24)
        print("STITCHED:", res)
        sys.exit(0 if res else 1)
    elif len(sys.argv) >= 3 and sys.argv[1] == "textures":
        out = generate_biome_pbr_pack(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "desert_canyon")
        print("TEXTURES:", len(out))
        sys.exit(0)
