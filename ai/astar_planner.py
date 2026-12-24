from dataclasses import dataclass
import heapq
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np


@dataclass
class AStarConfig:
    """Configuration for 2D occupancy-grid A* path planning."""

    obstacle_inflation_cells: int = 1
    soft_inflation_cost: float = 6.5
    allow_diagonal: bool = True
    diagonal_cost: float = 1.41421356
    unknown_cost: float = 1.35
    heuristic_weight: float = 1.40
    max_expansions: int = 6000
    fallback_straight_if_capped: bool = False


class GridAStarPlanner:
    """2D A* planner over DiscoveredOccupancyGrid2D (-1=unknown, 0=free, 1=occupied)."""

    def __init__(self, config: Optional[AStarConfig] = None) -> None:
        self.config = config or AStarConfig()

    @staticmethod
    def _to_rc(rc) -> Tuple[int, int]:
        arr = np.asarray(rc).ravel()
        return (int(arr[0]), int(arr[1]))

    @staticmethod
    def _heuristic(r0: int, c0: int, r1: int, c1: int, allow_diagonal: bool) -> float:
        dr = abs(r1 - r0)
        dc = abs(c1 - c0)
        if not allow_diagonal:
            return float(dr + dc)
        diag = min(dr, dc)
        straight = abs(dr - dc)
        return float(straight) + 1.41421356 * float(diag)

    def _build_blocked_and_cost_grid(
        self,
        grid: np.ndarray,
        extra_cost_cells: Optional[Dict[Tuple[int, int], float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Build hard-blocked obstacle mask + soft wall-clearance cost map so doorways stay open."""
        n = grid.shape[0]
        occupied = grid == 1
        cost_map = np.ones((n, n), dtype=np.float32)
        cost_map[grid == -1] = float(self.config.unknown_cost)

        rad = max(0, int(self.config.obstacle_inflation_cells))
        if rad > 0 and np.any(occupied):
            # 1-cell soft halo around walls keeps rovers centered in corridors without sealing doorways
            padded1 = np.pad(occupied, 1, mode="constant", constant_values=False)
            near1 = np.zeros_like(occupied)
            for dr in range(3):
                for dc in range(3):
                    near1 |= padded1[dr : dr + n, dc : dc + n]
            cost_map[near1 & ~occupied] += float(self.config.soft_inflation_cost)

            if rad >= 2:
                padded2 = np.pad(near1, 1, mode="constant", constant_values=False)
                near2 = np.zeros_like(occupied)
                for dr in range(3):
                    for dc in range(3):
                        near2 |= padded2[dr : dr + n, dc : dc + n]
                cost_map[near2 & ~near1] += float(self.config.soft_inflation_cost) * 0.35

        cost_map[occupied] = np.inf

        if extra_cost_cells:
            for (rc, cc), penalty in extra_cost_cells.items():
                if 0 <= rc < n and 0 <= cc < n and np.isfinite(cost_map[rc, cc]):
                    cost_map[rc, cc] = float(cost_map[rc, cc]) + max(0.0, float(penalty))

        return occupied, cost_map

    def _nearest_walkable(
        self,
        rc,
        blocked: np.ndarray,
        max_radius: int = 8,
    ) -> Optional[Tuple[int, int]]:
        """Find nearest non-blocked cell within max_radius if start/goal sits on an obstacle."""
        n = blocked.shape[0]
        r0, c0 = self._to_rc(rc)
        if 0 <= r0 < n and 0 <= c0 < n and not blocked[r0, c0]:
            return (r0, c0)

        best_cell: Optional[Tuple[int, int]] = None
        best_dist2 = 10**9
        for rad in range(1, max_radius + 1):
            r_min = max(0, r0 - rad)
            r_max = min(n, r0 + rad + 1)
            c_min = max(0, c0 - rad)
            c_max = min(n, c0 + rad + 1)
            for r in range(r_min, r_max):
                for c in range(c_min, c_max):
                    if not blocked[r, c]:
                        d2 = (r - r0) ** 2 + (c - c0) ** 2
                        if d2 < best_dist2:
                            best_dist2 = d2
                            best_cell = (r, c)
            if best_cell is not None:
                return best_cell
        return None

    def prepare_world_grid(
        self,
        grid_obj,
        extra_cost_world_pts: Optional[Iterable[Tuple[float, float, float]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, List[float]]:
        """Precompute blocked & traversal cost arrays once per step for all robots."""
        masked_grid, _ = grid_obj.get_discovered_view()
        extra_cells: Dict[Tuple[int, int], float] = {}
        if extra_cost_world_pts is not None:
            for wx, wy, penalty in extra_cost_world_pts:
                rc = self._to_rc(grid_obj.world_to_grid((float(wx), float(wy))))
                extra_cells[rc] = max(extra_cells.get(rc, 0.0), float(penalty))
        blocked, cost_map = self._build_blocked_and_cost_grid(masked_grid, extra_cost_cells=extra_cells)
        return blocked, cost_map, cost_map.ravel().tolist()

    def plan_grid(
        self,
        grid: np.ndarray,
        start_rc,
        goal_rc,
        extra_cost_cells: Optional[Dict[Tuple[int, int], float]] = None,
        prebuilt: Optional[Tuple[np.ndarray, np.ndarray, List[float]]] = None,
    ) -> List[Tuple[int, int]]:
        """Plan a collision-aware grid path from start_rc to goal_rc."""
        if prebuilt is not None:
            blocked, cost_map, cost_flat = prebuilt
            n = blocked.shape[0]
        else:
            n = grid.shape[0]
            blocked, cost_map = self._build_blocked_and_cost_grid(grid, extra_cost_cells=extra_cost_cells)
            cost_flat = cost_map.ravel().tolist()

        start = self._nearest_walkable(start_rc, blocked, max_radius=6)
        goal = self._nearest_walkable(goal_rc, blocked, max_radius=8)
        if start is None or goal is None:
            return []
        if start == goal:
            return [goal]

        allow_diag = bool(self.config.allow_diagonal)
        h_weight = float(self.config.heuristic_weight)
        neighbors: List[Tuple[int, int, float]] = [
            (-1, 0, 1.0),
            (1, 0, 1.0),
            (0, -1, 1.0),
            (0, 1, 1.0),
        ]
        if allow_diag:
            dc_c = float(self.config.diagonal_cost)
            neighbors.extend([
                (-1, -1, dc_c),
                (-1, 1, dc_c),
                (1, -1, dc_c),
                (1, 1, dc_c),
            ])

        sr, sc = start
        gr, gc = goal
        start_k = sr * n + sc
        goal_k = gr * n + gc
        inf = float("inf")

        def _h(r: int, c: int) -> float:
            dr = abs(gr - r)
            dc = abs(gc - c)
            if not allow_diag:
                return float(dr + dc)
            return float(dr + dc) + 0.41421356 * float(dr if dr < dc else dc)

        h0 = _h(sr, sc)
        open_heap: List[Tuple[float, float, int]] = [(h0 * h_weight, 0.0, start_k)]
        came_from: Dict[int, int] = {}
        g_score: Dict[int, float] = {start_k: 0.0}
        closed: Set[int] = set()
        expansions = 0
        max_exp = max(1, int(self.config.max_expansions))

        while open_heap and expansions < max_exp:
            _, cur_g, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            closed.add(current)
            expansions += 1

            if current == goal_k:
                path: List[Tuple[int, int]] = [(current // n, current % n)]
                while current in came_from:
                    current = came_from[current]
                    path.append((current // n, current % n))
                path.reverse()
                return path

            cr, cc = divmod(current, n)

            for dr, dc_step, base_move_cost in neighbors:
                nr = cr + dr
                nc = cc + dc_step
                if nr < 0 or nr >= n or nc < 0 or nc >= n:
                    continue
                nxt = nr * n + nc
                if nxt in closed:
                    continue
                cell_cost = cost_flat[nxt]
                if cell_cost == inf:
                    continue
                if dr != 0 and dc_step != 0:
                    if cost_flat[cr * n + nc] == inf or cost_flat[nr * n + cc] == inf:
                        continue

                tentative_g = cur_g + base_move_cost * cell_cost
                prev_g = g_score.get(nxt)
                if prev_g is None or tentative_g < prev_g:
                    came_from[nxt] = current
                    g_score[nxt] = tentative_g
                    heapq.heappush(open_heap, (tentative_g + _h(nr, nc) * h_weight, tentative_g, nxt))

        if self.config.fallback_straight_if_capped:
            return [start, goal]
        return []

    def plan_world(
        self,
        grid_obj,
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
        extra_cost_world_pts: Optional[Iterable[Tuple[float, float, float]]] = None,
        prebuilt: Optional[Tuple[np.ndarray, np.ndarray, List[float]]] = None,
    ) -> List[Tuple[float, float]]:
        """Plan a path in world (x, y) meters using a DiscoveredOccupancyGrid2D-like object."""
        start_rc = self._to_rc(grid_obj.world_to_grid((float(start_xy[0]), float(start_xy[1]))))
        goal_rc = self._to_rc(grid_obj.world_to_grid((float(goal_xy[0]), float(goal_xy[1]))))

        if prebuilt is not None:
            rc_path = self.plan_grid(None, start_rc, goal_rc, prebuilt=prebuilt)
        else:
            masked_grid, _ = grid_obj.get_discovered_view()
            extra_cells: Dict[Tuple[int, int], float] = {}
            if extra_cost_world_pts is not None:
                for wx, wy, penalty in extra_cost_world_pts:
                    rc = self._to_rc(grid_obj.world_to_grid((float(wx), float(wy))))
                    extra_cells[rc] = max(extra_cells.get(rc, 0.0), float(penalty))
            rc_path = self.plan_grid(masked_grid, start_rc, goal_rc, extra_cost_cells=extra_cells)
        if not rc_path:
            return []
        return [grid_obj.grid_to_world(r, c) for (r, c) in rc_path]
