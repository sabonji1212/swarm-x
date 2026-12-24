"""Example Drop-In SWARM-X Custom Policy Plugin: Perimeter-First Spiral Sweep.

Robotics engineers can duplicate this file into `plugins/` to test their own
frontier allocation or auction policy directly inside SWARM-X 2D & 3D PhysX.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

POLICY_NAME = "spiral_perimeter"
POLICY_LABEL = "Plugin: Perimeter Spiral"
POLICY_DESCRIPTION = "Prioritizes outer perimeter frontiers first to seal building boundaries, then spirals inward."


def select_targets(context: Dict[str, Any]) -> Dict[int, Tuple[float, float]]:
    """Assign each active rover a frontier weighted toward outer perimeter walls.

    context keys:
      - robots: list of {id, x, y, yaw, active, role}
      - frontiers: list of (x, y) world coordinates
      - arena_half_size_m: float
      - step: int
    """
    robots: List[Dict[str, Any]] = context.get("robots") or []
    frontiers: List[Tuple[float, float]] = context.get("frontiers") or []
    half_m = float(context.get("arena_half_size_m", 15.0))
    if not frontiers:
        return {}

    assigned: Dict[int, Tuple[float, float]] = {}
    chosen: List[Tuple[float, float]] = []
    min_sep = max(2.8, half_m * 0.22)

    for bot in robots:
        if not bot.get("active", True) or bot.get("role") == "relay":
            continue
        rid = int(bot["id"])
        rx, ry = float(bot["x"]), float(bot["y"])
        best_pt = None
        best_score = -1e9
        for fx, fy in frontiers:
            # Perimeter affinity: higher near outer boundary
            edge_r = max(abs(fx), abs(fy)) / max(1.0, half_m)
            dist = math.hypot(fx - rx, fy - ry)
            # Deconflict from already-picked peer targets
            sep_pen = 0.0
            for cx, cy in chosen:
                cd = math.hypot(fx - cx, fy - cy)
                if cd < min_sep:
                    sep_pen += (min_sep - cd) * 2.5
            score = (edge_r * 14.0) - (dist * 0.45) - sep_pen
            if score > best_score:
                best_score = score
                best_pt = (float(fx), float(fy))
        if best_pt is not None:
            assigned[rid] = best_pt
            chosen.append(best_pt)
    return assigned
