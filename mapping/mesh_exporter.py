"""3D Discovered Arena Mesh & Point-Cloud Exporter (.obj & .ply).

Reconstructs ONLY the strictly blind-discovered walls, obstacles, and explored
floor into industry-standard Wavefront `.obj` and Stanford `.ply` files ready
for Blender, MeshLab, or CloudCompare — respecting strict Fog-of-War.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def _wall_box_verts_faces(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    thickness: float,
    height: float,
) -> Tuple[List[Tuple[float, float, float]], List[Tuple[int, int, int]]]:
    dx = x2 - x1
    dy = y2 - y1
    L = math.hypot(dx, dy)
    if L < 1e-4:
        return [], []
    nx = -dy / L * (thickness * 0.5)
    ny = dx / L * (thickness * 0.5)

    v = [
        (x1 + nx, y1 + ny, 0.0),
        (x2 + nx, y2 + ny, 0.0),
        (x2 - nx, y2 - ny, 0.0),
        (x1 - nx, y1 - ny, 0.0),
        (x1 + nx, y1 + ny, height),
        (x2 + nx, y2 + ny, height),
        (x2 - nx, y2 - ny, height),
        (x1 - nx, y1 - ny, height),
    ]
    # 12 triangles (0-indexed local, outward CCW winding)
    f = [
        (0, 5, 1), (0, 4, 5),
        (1, 6, 2), (1, 5, 6),
        (2, 7, 3), (2, 6, 7),
        (3, 4, 0), (3, 7, 4),
        (4, 6, 5), (4, 7, 6),
        (0, 1, 2), (0, 2, 3),
    ]
    return v, f


def export_discovered_mesh_3d(
    exports_root: Path,
    discovered_walls: List[Dict[str, Any]],
    masked_grid: np.ndarray,
    world_half_size_m: float,
    resolution_m: float,
    step: int,
) -> Dict[str, Any]:
    """Export discovered 3D walls as .obj and discovered floor+wall point cloud as .ply."""
    exports_root.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    obj_name = f"discovered_arena_step_{step}_{ts}.obj"
    ply_name = f"discovered_pointcloud_step_{step}_{ts}.ply"
    obj_path = exports_root / obj_name
    ply_path = exports_root / ply_name

    all_verts: List[Tuple[float, float, float]] = []
    all_faces: List[Tuple[int, int, int]] = []

    # Extrude each discovered wall/rubble segment into a 3D prism
    for w in discovered_walls:
        kind = str(w.get("kind", "wall"))
        h = 3.2 if kind == "wall" else 1.25
        thick = max(0.22, float(w.get("thickness", 0.35)))
        v, f = _wall_box_verts_faces(
            float(w["x1"]), float(w["y1"]), float(w["x2"]), float(w["y2"]), thick, h
        )
        if not v:
            continue
        base_idx = len(all_verts) + 1  # OBJ is 1-indexed
        all_verts.extend(v)
        for a, b, c in f:
            all_faces.append((base_idx + a, base_idx + b, base_idx + c))

    # Write Wavefront .obj
    with open(obj_path, "w", encoding="utf-8") as of:
        of.write(f"# SWARM-X Strictly Blind-Discovered 3D Mesh (step={step}, walls={len(discovered_walls)})\n")
        for vx, vy, vz in all_verts:
            of.write(f"v {vx:.3f} {vy:.3f} {vz:.3f}\n")
        for a, b, c in all_faces:
            of.write(f"f {a} {b} {c}\n")

    # Build colored 3D point cloud (.ply) from discovered free/occupied occupancy cells
    ply_pts: List[Tuple[float, float, float, int, int, int]] = []
    rows, cols = masked_grid.shape
    stride = max(1, rows // 110)
    for r in range(0, rows, stride):
        for c in range(0, cols, stride):
            val = int(masked_grid[r, c])
            if val == -1:
                continue
            wx = -world_half_size_m + (c + 0.5) * resolution_m
            wy = -world_half_size_m + (r + 0.5) * resolution_m
            if val == 0:
                ply_pts.append((wx, wy, 0.0, 56, 189, 248))  # explored floor
            else:
                for z in (0.4, 1.4, 2.4):
                    ply_pts.append((wx, wy, z, 245, 158, 11))  # discovered occupied

    with open(ply_path, "w", encoding="utf-8") as pf:
        pf.write("ply\nformat ascii 1.0\n")
        pf.write(f"element vertex {len(ply_pts)}\n")
        pf.write("property float x\nproperty float y\nproperty float z\n")
        pf.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        pf.write("end_header\n")
        for x, y, z, cr, cg, cb in ply_pts:
            pf.write(f"{x:.3f} {y:.3f} {z:.3f} {cr} {cg} {cb}\n")

    return {
        "status": "ok",
        "obj_path": str(obj_path),
        "ply_path": str(ply_path),
        "obj_url": f"/exports/{obj_name}",
        "ply_url": f"/exports/{ply_name}",
        "num_walls": len(discovered_walls),
        "num_vertices": len(all_verts),
        "num_triangles": len(all_faces),
        "num_points": len(ply_pts),
    }
