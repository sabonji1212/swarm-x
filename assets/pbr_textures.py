"""
Procedural PBR Texture Generator for SWARM-X Ultra RTX 3D Mode.
Generates tileable Albedo, Normal, and Roughness PNG maps once into
C:\\isaacsim\\swarm-x\\assets\\textures\\ using NumPy + Pillow.
"""

import os
from pathlib import Path
from typing import Dict

import numpy as np

try:
    from PIL import Image
except Exception:
    Image = None


TEX_DIR = Path(__file__).resolve().parent / "textures"


def _height_to_normal(height: np.ndarray, strength: float = 2.0) -> np.ndarray:
    """Convert a 2D float32 heightmap [0..1] into a tangent-space RGB normal map [0..255]."""
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * strength
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * strength
    dz = np.ones_like(height, dtype=np.float32)
    norm = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-6
    nx = (-dx / norm) * 0.5 + 0.5
    ny = (-dy / norm) * 0.5 + 0.5
    nz = (dz / norm) * 0.5 + 0.5
    rgb = np.stack([nx, ny, nz], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def _tileable_fbm(size: int, seed: int, octaves: int = 4) -> np.ndarray:
    """Fast tileable multi-octave value noise in [0..1] using periodic interpolation."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    amp = 0.5
    total_amp = 0.0
    for o in range(octaves):
        freq = 4 * (2 ** o)
        grid = rng.random((freq, freq), dtype=np.float32)
        # Upsample with periodic bilinear interpolation
        y_idx = np.linspace(0, freq, size, endpoint=False, dtype=np.float32)
        x_idx = np.linspace(0, freq, size, endpoint=False, dtype=np.float32)
        y0 = np.floor(y_idx).astype(np.int32) % freq
        x0 = np.floor(x_idx).astype(np.int32) % freq
        y1 = (y0 + 1) % freq
        x1 = (x0 + 1) % freq
        fy = (y_idx - np.floor(y_idx))[:, None]
        fx = (x_idx - np.floor(x_idx))[None, :]
        # Smoothstep
        fy = fy * fy * (3.0 - 2.0 * fy)
        fx = fx * fx * (3.0 - 2.0 * fx)
        v00 = grid[np.ix_(y0, x0)]
        v10 = grid[np.ix_(y1, x0)]
        v01 = grid[np.ix_(y0, x1)]
        v11 = grid[np.ix_(y1, x1)]
        layer = (v00 * (1 - fx) + v01 * fx) * (1 - fy) + (v10 * (1 - fx) + v11 * fx) * fy
        acc += layer * amp
        total_amp += amp
        amp *= 0.5
    return np.clip(acc / max(total_amp, 1e-6), 0.0, 1.0)


def _save_rgb(path: Path, arr: np.ndarray) -> None:
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB").save(path, format="PNG")


def _save_gray(path: Path, arr: np.ndarray) -> None:
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L").save(path, format="PNG")


def ensure_pbr_textures() -> Dict[str, str]:
    """Generate all PBR texture maps if missing and return {key: absolute_path}."""
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "asphalt_albedo": TEX_DIR / "asphalt_albedo.png",
        "asphalt_normal": TEX_DIR / "asphalt_normal.png",
        "asphalt_rough": TEX_DIR / "asphalt_rough.png",
        "concrete_albedo": TEX_DIR / "concrete_albedo.png",
        "concrete_normal": TEX_DIR / "concrete_normal.png",
        "concrete_rough": TEX_DIR / "concrete_rough.png",
        "hazard_albedo": TEX_DIR / "hazard_albedo.png",
        "crate_albedo": TEX_DIR / "crate_albedo.png",
        "crate_normal": TEX_DIR / "crate_normal.png",
        "carbon_albedo": TEX_DIR / "carbon_albedo.png",
        "carbon_rough": TEX_DIR / "carbon_rough.png",
    }
    if Image is None:
        return {}

    if all(p.exists() for p in paths.values()):
        return {k: str(v) for k, v in paths.items()}

    sz = 512

    # 1. Industrial Epoxy / Asphalt Floor (micro-aggregate + expansion seams + specular variation)
    fbm_a = _tileable_fbm(sz, seed=101, octaves=5)
    fine_a = np.random.default_rng(102).normal(0.0, 0.045, (sz, sz)).astype(np.float32)
    h_asphalt = np.clip(fbm_a * 0.75 + fine_a + 0.15, 0.0, 1.0)
    # Expansion joint grid
    seam = np.zeros((sz, sz), dtype=np.float32)
    seam[0:3, :] = 1.0
    seam[:, 0:3] = 1.0
    seam[sz // 2 : sz // 2 + 2, :] = 0.7
    seam[:, sz // 2 : sz // 2 + 2] = 0.7
    h_asphalt = np.clip(h_asphalt - seam * 0.35, 0.0, 1.0)
    base_a = 22.0 + h_asphalt * 28.0
    asphalt_rgb = np.stack([base_a * 0.92, base_a * 1.02, base_a * 1.18], axis=-1)
    _save_rgb(paths["asphalt_albedo"], asphalt_rgb)
    _save_rgb(paths["asphalt_normal"], _height_to_normal(h_asphalt, strength=3.2))
    asphalt_rough = np.clip((0.34 + (1.0 - fbm_a) * 0.38 + seam * 0.25) * 255.0, 45, 240)
    _save_gray(paths["asphalt_rough"], asphalt_rough)

    # 2. Architectural Poured Concrete Wall (formwork panels + tie holes + subtle grunge)
    fbm_c = _tileable_fbm(sz, seed=201, octaves=5)
    fine_c = np.random.default_rng(202).normal(0.0, 0.03, (sz, sz)).astype(np.float32)
    h_conc = np.clip(fbm_c * 0.65 + fine_c + 0.25, 0.0, 1.0)
    # Horizontal & vertical formwork seams
    c_seam = np.zeros((sz, sz), dtype=np.float32)
    for y_s in (0, sz // 2):
        c_seam[y_s : y_s + 3, :] = 1.0
    for x_s in (0, sz // 2):
        c_seam[:, x_s : x_s + 3] = 1.0
    # Formwork tie-rod indentations
    yy, xx = np.mgrid[0:sz, 0:sz]
    for ty in (sz // 4, 3 * sz // 4):
        for tx in (sz // 4, 3 * sz // 4):
            d2 = (yy - ty) ** 2 + (xx - tx) ** 2
            c_seam = np.maximum(c_seam, (d2 < 36).astype(np.float32) * 0.85)
    h_conc = np.clip(h_conc - c_seam * 0.38, 0.0, 1.0)
    # Subtle vertical weathering gradient (darker near floor)
    v_grad = np.linspace(1.06, 0.84, sz, dtype=np.float32)[:, None]
    base_c = (72.0 + h_conc * 52.0) * v_grad
    conc_rgb = np.stack([base_c * 0.90, base_c * 0.98, base_c * 1.08], axis=-1)
    _save_rgb(paths["concrete_albedo"], conc_rgb)
    _save_rgb(paths["concrete_normal"], _height_to_normal(h_conc, strength=3.6))
    conc_rough = np.clip((0.68 + (1.0 - fbm_c) * 0.25) * 255.0, 110, 245)
    _save_gray(paths["concrete_rough"], conc_rough)

    # 3. Industrial Yellow/Black Caution Hazard Stripes
    stripe_mask = (((xx + yy) // 32) % 2 == 0).astype(np.float32)
    grunge_h = _tileable_fbm(sz, seed=301, octaves=3) * 0.22 + 0.84
    haz_r = (stripe_mask * 232.0 + (1.0 - stripe_mask) * 24.0) * grunge_h
    haz_g = (stripe_mask * 168.0 + (1.0 - stripe_mask) * 26.0) * grunge_h
    haz_b = (stripe_mask * 18.0 + (1.0 - stripe_mask) * 30.0) * grunge_h
    _save_rgb(paths["hazard_albedo"], np.stack([haz_r, haz_g, haz_b], axis=-1))

    # 4. Corrugated Industrial Cargo Crate
    rib = (np.sin(xx * (2.0 * np.pi * 12.0 / sz)) * 0.5 + 0.5) * 0.55
    frame = np.zeros((sz, sz), dtype=np.float32)
    bw = 26
    frame[:bw, :] = 1.0
    frame[-bw:, :] = 1.0
    frame[:, :bw] = 1.0
    frame[:, -bw:] = 1.0
    fbm_k = _tileable_fbm(sz, seed=401, octaves=4)
    h_crate = np.clip(rib * (1.0 - frame) + frame * 0.85 + (fbm_k - 0.5) * 0.18, 0.0, 1.0)
    cr_r = (112.0 + h_crate * 52.0) * (1.0 - frame * 0.45)
    cr_g = (74.0 + h_crate * 34.0) * (1.0 - frame * 0.42)
    cr_b = (42.0 + h_crate * 20.0) * (1.0 - frame * 0.35)
    _save_rgb(paths["crate_albedo"], np.stack([cr_r, cr_g, cr_b], axis=-1))
    _save_rgb(paths["crate_normal"], _height_to_normal(h_crate, strength=4.0))

    # 5. Carbon-Fiber / Brushed Titanium Armor Texture
    weave = (((xx // 6) + (yy // 6)) % 2).astype(np.float32)
    fbm_m = _tileable_fbm(sz, seed=501, octaves=3)
    carb_val = 28.0 + weave * 14.0 + fbm_m * 10.0
    _save_rgb(paths["carbon_albedo"], np.stack([carb_val * 0.92, carb_val * 1.0, carb_val * 1.12], axis=-1))
    carb_rough = np.clip((0.26 + weave * 0.18) * 255.0, 45, 160)
    _save_gray(paths["carbon_rough"], carb_rough)

    return {k: str(v) for k, v in paths.items()}


if __name__ == "__main__":
    out = ensure_pbr_textures()
    print(f"Generated {len(out)} PBR textures in {TEX_DIR}")
