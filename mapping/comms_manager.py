import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from mapping.occupancy_grid_2d import (
    DiscoveredOccupancyGrid2D,
    SEMANTIC_UNKNOWN,
    UNEXPLORED,
)


def _ccw(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _segments_properly_intersect(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
    dx: float,
    dy: float,
) -> bool:
    if max(ax, bx) < min(cx, dx) - 1e-6 or max(cx, dx) < min(ax, bx) - 1e-6:
        return False
    if max(ay, by) < min(cy, dy) - 1e-6 or max(cy, dy) < min(ay, by) - 1e-6:
        return False
    d1 = _ccw(ax, ay, bx, by, cx, cy)
    d2 = _ccw(ax, ay, bx, by, dx, dy)
    d3 = _ccw(cx, cy, dx, dy, ax, ay)
    d4 = _ccw(cx, cy, dx, dy, bx, by)
    return (d1 * d2 <= 0.0) and (d3 * d4 <= 0.0)


def count_blocking_walls(
    p1_xy: Tuple[float, float],
    p2_xy: Tuple[float, float],
    wall_segments: Optional[List[Dict[str, Any]]],
    max_stop: int = 2,
) -> int:
    """Count solid structural wall segments intersecting segment (p1_xy, p2_xy)."""
    if not wall_segments:
        return 0
    ax, ay = float(p1_xy[0]), float(p1_xy[1])
    bx, by = float(p2_xy[0]), float(p2_xy[1])
    if math.hypot(bx - ax, by - ay) < 1e-5:
        return 0

    hits = 0
    for seg in wall_segments:
        if seg.get("kind", "wall") != "wall":
            continue
        cx, cy = float(seg["x1"]), float(seg["y1"])
        dx, dy = float(seg["x2"]), float(seg["y2"])
        if _segments_properly_intersect(ax, ay, bx, by, cx, cy, dx, dy):
            hits += 1
            if hits >= max_stop:
                return hits
    return hits


class PeerCommsMapManager:
    """Simulates wall-occluded peer-to-peer communication radius and multi-hop gossip map merging."""

    def __init__(self, num_robots: int = 10, comms_radius_m: float = 2.5) -> None:
        self.num_robots = int(num_robots)
        self.comms_radius_m = float(comms_radius_m)
        self._local_discovered: Optional[np.ndarray] = None
        self._local_grid: Optional[np.ndarray] = None
        self._local_sem: Optional[np.ndarray] = None
        self.last_active_pairs: List[List[int]] = []

    def reset(self, num_cells: int) -> None:
        n = int(num_cells)
        self._local_discovered = np.zeros((self.num_robots, n, n), dtype=bool)
        self._local_grid = np.full((self.num_robots, n, n), UNEXPLORED, dtype=np.int8)
        self._local_sem = np.full((self.num_robots, n, n), SEMANTIC_UNKNOWN, dtype=np.uint8)
        self.last_active_pairs = []

    def sync_and_exchange(
        self,
        global_grid: DiscoveredOccupancyGrid2D,
        poses_xy: np.ndarray,
        active_mask: np.ndarray,
        wall_segments: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[np.ndarray, int]:
        """Pull local sensor discoveries for active rovers and exchange cells across line-of-sight links."""
        masked_g, masked_s = global_grid.get_discovered_view()
        n_cells = masked_g.shape[0]
        if self._local_discovered is None or self._local_discovered.shape[1:] != (n_cells, n_cells):
            self.reset(n_cells)

        pos = np.asarray(poses_xy, dtype=np.float32).reshape(self.num_robots, 2)
        act = np.asarray(active_mask, dtype=bool).reshape(self.num_robots)

        res_m = max(0.05, float(global_grid.config.resolution_m))
        obs_rad = max(15, int(math.ceil(float(global_grid.config.max_range_m) / res_m)))

        for i in range(self.num_robots):
            if not act[i]:
                continue
            r_idx, c_idx, ok = global_grid.world_to_grid(pos[i : i + 1])
            if ok[0]:
                rr0 = max(0, int(r_idx[0]) - obs_rad)
                rr1 = min(n_cells, int(r_idx[0]) + obs_rad + 1)
                cc0 = max(0, int(c_idx[0]) - obs_rad)
                cc1 = min(n_cells, int(c_idx[0]) + obs_rad + 1)
                seen_sub = global_grid.discovered_mask[rr0:rr1, cc0:cc1]
                self._local_discovered[i, rr0:rr1, cc0:cc1] |= seen_sub
                self._local_grid[i, rr0:rr1, cc0:cc1] = np.where(
                    seen_sub, masked_g[rr0:rr1, cc0:cc1], self._local_grid[i, rr0:rr1, cc0:cc1]
                )
                self._local_sem[i, rr0:rr1, cc0:cc1] = np.where(
                    seen_sub, masked_s[rr0:rr1, cc0:cc1], self._local_sem[i, rr0:rr1, cc0:cc1]
                )

        pairs: List[List[int]] = []
        for i in range(self.num_robots):
            if not act[i]:
                continue
            for j in range(i + 1, self.num_robots):
                if not act[j]:
                    continue
                dist = float(np.linalg.norm(pos[i] - pos[j]))
                if dist > self.comms_radius_m:
                    continue
                walls_between = count_blocking_walls(
                    (float(pos[i, 0]), float(pos[i, 1])),
                    (float(pos[j, 0]), float(pos[j, 1])),
                    wall_segments,
                    max_stop=2,
                )
                if walls_between >= 2:
                    continue
                if walls_between == 1 and dist > (0.55 * self.comms_radius_m):
                    continue
                pairs.append([i, j])

        for _hop in range(2):
            for i, j in pairs:
                union_mask = self._local_discovered[i] | self._local_discovered[j]
                merged_g = np.where(
                    self._local_discovered[i], self._local_grid[i], self._local_grid[j]
                )
                merged_s = np.where(
                    self._local_discovered[i], self._local_sem[i], self._local_sem[j]
                )
                self._local_discovered[i] = union_mask
                self._local_discovered[j] = union_mask
                self._local_grid[i] = merged_g
                self._local_grid[j] = merged_g
                self._local_sem[i] = merged_s
                self._local_sem[j] = merged_s

        self.last_active_pairs = pairs
        links = len(pairs)
        shared_union = (
            np.any(self._local_discovered[act], axis=0)
            if np.any(act)
            else np.zeros((n_cells, n_cells), dtype=bool)
        )
        return shared_union, links

    def broadcast_dropout_handoff(
        self,
        dropped_idx: int,
        poses_xy: np.ndarray,
        active_mask: np.ndarray,
        wall_segments: Optional[List[Dict[str, Any]]] = None,
    ) -> int:
        """Broadcast a dropping-out rover's local map to reachable active peers before going offline."""
        if self._local_discovered is None or not (0 <= dropped_idx < self.num_robots):
            return 0
        pos = np.asarray(poses_xy, dtype=np.float32).reshape(self.num_robots, 2)
        act = np.asarray(active_mask, dtype=bool).reshape(self.num_robots)
        notified = 0
        for j in range(self.num_robots):
            if j == dropped_idx or not act[j]:
                continue
            dist = float(np.linalg.norm(pos[dropped_idx] - pos[j]))
            if dist > self.comms_radius_m:
                continue
            walls_between = count_blocking_walls(
                (float(pos[dropped_idx, 0]), float(pos[dropped_idx, 1])),
                (float(pos[j, 0]), float(pos[j, 1])),
                wall_segments,
                max_stop=2,
            )
            if walls_between >= 2 or (walls_between == 1 and dist > 0.55 * self.comms_radius_m):
                continue
            union_mask = self._local_discovered[j] | self._local_discovered[dropped_idx]
            self._local_grid[j] = np.where(
                self._local_discovered[j], self._local_grid[j], self._local_grid[dropped_idx]
            )
            self._local_sem[j] = np.where(
                self._local_discovered[j], self._local_sem[j], self._local_sem[dropped_idx]
            )
            self._local_discovered[j] = union_mask
            notified += 1
        return notified

    def rover_coverage_pct(self, robot_idx: int, valid_mask: Optional[np.ndarray] = None) -> float:
        """Fraction (0..100%) of the playable arena known locally by robot_idx."""
        if self._local_discovered is None or not (0 <= robot_idx < self.num_robots):
            return 0.0
        arr = self._local_discovered[robot_idx]
        if valid_mask is not None and valid_mask.shape == arr.shape and np.any(valid_mask):
            return round(float(np.mean(arr[valid_mask])) * 100.0, 2)
        return round(float(np.mean(arr)) * 100.0, 2)

    def rover_discovered_cells(self, robot_idx: int) -> int:
        """Total cell count known locally by robot_idx."""
        if self._local_discovered is None or not (0 <= robot_idx < self.num_robots):
            return 0
        return int(np.sum(self._local_discovered[robot_idx]))

    def mean_rover_coverage_pct(
        self,
        active_mask: Optional[np.ndarray] = None,
        valid_mask: Optional[np.ndarray] = None,
    ) -> float:
        """Average fraction of the playable arena known locally by individual rovers."""
        if self._local_discovered is None:
            return 0.0
        if active_mask is None:
            sub = self._local_discovered
        else:
            act = np.asarray(active_mask, dtype=bool)
            if not np.any(act):
                return 0.0
            sub = self._local_discovered[act]
        if valid_mask is not None and valid_mask.shape == sub.shape[1:] and np.any(valid_mask):
            return round(float(np.mean(sub[:, valid_mask])) * 100.0, 2)
        return round(float(np.mean(sub, axis=(1, 2)).mean()) * 100.0, 2)
