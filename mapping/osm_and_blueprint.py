"""Upgraded Blueprint Vectorizer & OpenStreetMap Real-Building Importer.

1. `vectorize_blueprint_image(...)`:
   Converts uploaded PNG/JPG architectural floorplans into crisp, snapped
   horizontal & vertical walls with speckle denoising, collinear segment merging,
   and automatic doorway-gap preservation.
2. `import_osm_building(...)`:
   Geocodes a real address/landmark via Nominatim + queries Overpass API for
   the real building footprint/walls (with instant offline synthetic-footprint
   fallback when offline or rate-limited) and builds a playable SWARM-X twin.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter


def vectorize_blueprint_image(
    image_data_url: str,
    half_size_m: float,
    entrance_edge: str = "west",
    entrance_offset_m: float = 0.0,
    title: str = "Imported Blueprint Twin",
) -> Dict[str, Any]:
    """Extract clean, snapped architectural walls with doorway preservation from a PNG/JPG data URL."""
    if "," in image_data_url:
        _, b64 = image_data_url.split(",", 1)
    else:
        b64 = image_data_url
    raw_bytes = base64.b64decode(b64)
    im = Image.open(io.BytesIO(raw_bytes)).convert("L")

    # Normalize to 160x160 for fast, crisp line extraction
    grid_n = 160
    im_small = im.resize((grid_n, grid_n), Image.Resampling.BILINEAR)
    # Light median filter removes scan speckles/text noise while preserving crisp walls
    im_clean = im_small.filter(ImageFilter.MedianFilter(size=3))
    arr = np.asarray(im_clean, dtype=np.float32)

    # Adaptive dark-ink vs light-line detection (handles white-on-black CAD and black-on-white PDFs)
    mean_val = float(np.mean(arr))
    if mean_val > 127.0:
        # Dark lines on light background
        thresh = max(45.0, min(195.0, mean_val - float(np.std(arr)) * 0.85))
        mask = arr < thresh
    else:
        # Bright lines on dark blueprint background
        thresh = min(210.0, max(60.0, mean_val + float(np.std(arr)) * 0.85))
        mask = arr > thresh

    # Strip outer 4-pixel border (perimeter is handled by SWARM-X boundary)
    mask[:4, :] = False
    mask[-4:, :] = False
    mask[:, :4] = False
    mask[:, -4:] = False

    span_m = float(half_size_m) * 2.0
    m_per_px = span_m / float(grid_n)
    min_run_px = max(5, int(round(1.6 / max(0.08, m_per_px))))
    # Doorway preservation: gap >= 0.85m stays open; tiny 1-2px scan breaks are bridged
    bridge_gap_px = max(1, min(3, int(round(0.45 / max(0.08, m_per_px)))))

    def _px_to_world(col: float, row: float) -> Tuple[float, float]:
        wx = -half_size_m + (col / float(grid_n)) * span_m
        wy = half_size_m - (row / float(grid_n)) * span_m
        return round(wx, 2), round(wy, 2)

    raw_h: List[Tuple[int, int, int]] = []  # (row, c1, c2)
    for r in range(4, grid_n - 4):
        row_bits = mask[r]
        c = 4
        while c < grid_n - 4:
            if row_bits[c]:
                start = c
                while c < grid_n - 4:
                    if row_bits[c]:
                        c += 1
                    else:
                        # Bridge tiny 1..bridge_gap_px noise gaps, but preserve real doorways
                        gap_end = c
                        while gap_end < grid_n - 4 and not row_bits[gap_end] and (gap_end - c) <= bridge_gap_px:
                            gap_end += 1
                        if gap_end < grid_n - 4 and row_bits[gap_end] and (gap_end - c) <= bridge_gap_px:
                            c = gap_end
                        else:
                            break
                if (c - start) >= min_run_px:
                    raw_h.append((r, start, c - 1))
            else:
                c += 1

    raw_v: List[Tuple[int, int, int]] = []  # (col, r1, r2)
    for c in range(4, grid_n - 4):
        col_bits = mask[:, c]
        r = 4
        while r < grid_n - 4:
            if col_bits[r]:
                start = r
                while r < grid_n - 4:
                    if col_bits[r]:
                        r += 1
                    else:
                        gap_end = r
                        while gap_end < grid_n - 4 and not col_bits[gap_end] and (gap_end - r) <= bridge_gap_px:
                            gap_end += 1
                        if gap_end < grid_n - 4 and col_bits[gap_end] and (gap_end - r) <= bridge_gap_px:
                            r = gap_end
                        else:
                            break
                if (r - start) >= min_run_px:
                    raw_v.append((c, start, r - 1))
            else:
                r += 1

    # Merge adjacent parallel scanlines (thick walls in PNG) into single crisp wall centerlines
    def _merge_bands(runs: List[Tuple[int, int, int]], tol_band: int = 3) -> List[Tuple[float, int, int, float]]:
        merged: List[Tuple[float, int, int, float]] = []  # (center_idx, a, b, thickness_px)
        used = [False] * len(runs)
        for i, (idx, a, b) in enumerate(runs):
            if used[i]:
                continue
            used[i] = True
            group_idx = [idx]
            ga, gb = a, b
            for j in range(i + 1, len(runs)):
                if used[j]:
                    continue
                jdx, ja, jb = runs[j]
                if abs(jdx - group_idx[-1]) <= tol_band:
                    ov = min(gb, jb) - max(ga, ja)
                    min_l = max(1, min(gb - ga, jb - ja))
                    if ov >= 0.55 * min_l:
                        used[j] = True
                        group_idx.append(jdx)
                        ga = min(ga, ja)
                        gb = max(gb, jb)
            center = sum(group_idx) / float(len(group_idx))
            thick_px = max(1.0, float(max(group_idx) - min(group_idx) + 1))
            merged.append((center, ga, gb, thick_px))
        return merged

    h_merged = _merge_bands(raw_h)
    v_merged = _merge_bands(raw_v)

    walls: List[Dict[str, Any]] = []
    # Snap coordinates to 0.25m architectural grid
    def _snap(v: float) -> float:
        return round(v * 4.0) / 4.0

    for cy, c1, c2, tpx in h_merged:
        x1, y1 = _px_to_world(c1, cy)
        x2, y2 = _px_to_world(c2, cy)
        y_snap = _snap(y1)
        x1s, x2s = _snap(x1), _snap(x2)
        if abs(x2s - x1s) >= max(1.2, m_per_px * 3.0):
            walls.append({
                "x1": x1s, "y1": y_snap, "x2": x2s, "y2": y_snap,
                "thickness": round(max(0.28, min(0.85, tpx * m_per_px)), 2),
                "kind": "wall",
            })

    for cx, r1, r2, tpx in v_merged:
        x1, y1 = _px_to_world(cx, r1)
        x2, y2 = _px_to_world(cx, r2)
        x_snap = _snap(x1)
        y1s, y2s = _snap(y1), _snap(y2)
        if abs(y2s - y1s) >= max(1.2, m_per_px * 3.0):
            walls.append({
                "x1": x_snap, "y1": y1s, "x2": x_snap, "y2": y2s,
                "thickness": round(max(0.28, min(0.85, tpx * m_per_px)), 2),
                "kind": "wall",
            })

    # Keep longest architectural walls up to 180 segments
    walls.sort(key=lambda w: math.hypot(w["x2"] - w["x1"], w["y2"] - w["y1"]), reverse=True)
    walls = walls[:180]

    # Clear immediate entrance threshold so robots never spawn blocked
    ex, ey = (
        (-half_size_m, entrance_offset_m) if entrance_edge == "west"
        else (half_size_m, entrance_offset_m) if entrance_edge == "east"
        else (entrance_offset_m, half_size_m) if entrance_edge == "north"
        else (entrance_offset_m, -half_size_m)
    )
    clear_r = max(3.5, half_size_m * 0.14)
    filtered: List[Dict[str, Any]] = []
    for w in walls:
        mx = 0.5 * (w["x1"] + w["x2"])
        my = 0.5 * (w["y1"] + w["y2"])
        if math.hypot(mx - ex, my - ey) < clear_r:
            continue
        filtered.append(w)

    return {
        "title": title.strip() or "Vectorized Blueprint Twin",
        "rationale": f"Clean straight-line vectorized floorplan ({len(filtered)} snapped walls, doorways preserved).",
        "walls": filtered,
        "intact_walls": list(filtered),
        "dynamic_obstacle_xy": [round(half_size_m * 0.15, 2), round(-half_size_m * 0.15, 2)],
        "building_type": "blueprint",
        "rooms": [],
    }


def _http_get_json(url: str, timeout: float = 6.0) -> Optional[Any]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "SWARM-X-RescueTwin/1.0 (https://github.com/swarm-x)"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def import_osm_building(
    query: str,
    half_size_m: float = 50.0,
    entrance_edge: str = "west",
    entrance_offset_m: float = 0.0,
) -> Dict[str, Any]:
    """Import a real-world building/campus layout from OpenStreetMap (Nominatim + Overpass) with offline fallback."""
    q = (query or "").strip() or "Hospital"
    source = "openstreetmap"
    lat: Optional[float] = None
    lon: Optional[float] = None
    display_name = q
    osm_walls: List[Dict[str, Any]] = []
    rooms: List[Dict[str, Any]] = []

    try:
        nom_url = (
            "https://nominatim.openstreetmap.org/search?format=json&limit=1&q="
            + urllib.parse.quote(q)
        )
        nom = _http_get_json(nom_url, timeout=5.0)
        if isinstance(nom, list) and nom:
            lat = float(nom[0]["lat"])
            lon = float(nom[0]["lon"])
            display_name = str(nom[0].get("display_name", q)).split(",")[0].strip()

            # Query Overpass for building footprints within radius = half_size_m
            rad_m = max(35, min(110, int(half_size_m * 1.15)))
            ov_query = (
                f'[out:json][timeout:6];(way["building"](around:{rad_m},{lat},{lon}););out body;>;out skel qt;'
            )
            ov_url = "https://overpass-api.de/api/interpreter?data=" + urllib.parse.quote(ov_query)
            ov = _http_get_json(ov_url, timeout=7.0)
            if isinstance(ov, dict) and isinstance(ov.get("elements"), list):
                nodes: Dict[int, Tuple[float, float]] = {}
                ways: List[Dict[str, Any]] = []
                for el in ov["elements"]:
                    if el.get("type") == "node":
                        nodes[int(el["id"])] = (float(el["lat"]), float(el["lon"]))
                    elif el.get("type") == "way" and el.get("nodes"):
                        ways.append(el)

                m_per_deg_lat = 111320.0
                m_per_deg_lon = 111320.0 * math.cos(math.radians(lat))
                limit = half_size_m - 2.0

                for idx, way in enumerate(ways[:18]):
                    pts: List[Tuple[float, float]] = []
                    for nid in way["nodes"]:
                        if int(nid) in nodes:
                            nlat, nlon = nodes[int(nid)]
                            wx = (nlon - lon) * m_per_deg_lon
                            wy = (nlat - lat) * m_per_deg_lat
                            pts.append((wx, wy))
                    if len(pts) < 3:
                        continue
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    if max(abs(min(xs)), abs(max(xs))) > half_size_m * 1.4:
                        continue
                    if max(abs(min(ys)), abs(max(ys))) > half_size_m * 1.4:
                        continue
                    tags = way.get("tags") or {}
                    bname = str(tags.get("name") or tags.get("building") or f"Block {idx + 1}").title()
                    rooms.append({
                        "name": f"osm_{idx}",
                        "label": bname[:22],
                        "bounds": [
                            round(max(-limit, min(xs)), 2),
                            round(min(limit, max(xs)), 2),
                            round(max(-limit, min(ys)), 2),
                            round(min(limit, max(ys)), 2),
                        ],
                        "cx": round(sum(xs) / len(xs), 2),
                        "cy": round(sum(ys) / len(ys), 2),
                    })
                    # Leave one doorway opening on the longest edge so rovers can enter each building
                    edge_lens = [
                        math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1])
                        for k in range(len(pts) - 1)
                    ]
                    door_edge = int(np.argmax(edge_lens)) if edge_lens else -1
                    for k in range(len(pts) - 1):
                        x1 = max(-limit, min(limit, pts[k][0]))
                        y1 = max(-limit, min(limit, pts[k][1]))
                        x2 = max(-limit, min(limit, pts[k + 1][0]))
                        y2 = max(-limit, min(limit, pts[k + 1][1]))
                        L = math.hypot(x2 - x1, y2 - y1)
                        if L < 1.0:
                            continue
                        if k == door_edge and L > 4.5:
                            # Split edge around a 3.2m doorway
                            mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                            ux, uy = (x2 - x1) / L, (y2 - y1) / L
                            g = min(1.8, L * 0.25)
                            osm_walls.append({"x1": round(x1, 2), "y1": round(y1, 2), "x2": round(mx - ux * g, 2), "y2": round(my - uy * g, 2), "thickness": 0.45, "kind": "wall"})
                            osm_walls.append({"x1": round(mx + ux * g, 2), "y1": round(my + uy * g, 2), "x2": round(x2, 2), "y2": round(y2, 2), "thickness": 0.45, "kind": "wall"})
                        else:
                            osm_walls.append({"x1": round(x1, 2), "y1": round(y1, 2), "x2": round(x2, 2), "y2": round(y2, 2), "thickness": 0.45, "kind": "wall"})
    except Exception:
        source = "osm_offline_synthesizer"

    if len(osm_walls) < 4:
        # Offline deterministic urban-campus synthesizer seeded by address string
        source = "osm_offline_synthesizer"
        seed = int(hashlib.sha256(q.encode("utf-8")).hexdigest()[:8], 16)
        from mapping.architectural_gen import generate_architectural_from_prompt

        spec = generate_architectural_from_prompt(
            prompt=f"urban campus {q}",
            half_size_m=half_size_m,
            entrance_edge=entrance_edge,
            entrance_offset_m=entrance_offset_m,
            seed=seed,
            damage_mode="earthquake",
            time_of_day="day",
        )
        spec["title"] = f"OSM Twin: {display_name[:32]}"
        spec["rationale"] = f"Synthesized geospatial rescue twin for '{display_name}' (offline OSM fallback)."
        spec["osm_source"] = source
        return spec

    return {
        "title": f"OSM: {display_name[:36]}",
        "rationale": f"Imported real OpenStreetMap building footprints around {display_name} ({lat:.4f}, {lon:.4f}) — {len(osm_walls)} walls.",
        "walls": osm_walls[:220],
        "intact_walls": list(osm_walls[:220]),
        "rooms": rooms[:16],
        "dynamic_obstacle_xy": [0.0, 0.0],
        "building_type": "osm_real",
        "osm_source": source,
        "coordinates": {"lat": lat, "lon": lon},
    }
