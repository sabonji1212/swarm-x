import json
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

# Grid cell state codes
UNEXPLORED: int = -1
FREE: int = 0
OCCUPIED: int = 1

# Semantic class codes for occupied cells
SEMANTIC_UNKNOWN: int = 0
SEMANTIC_WALL: int = 1
SEMANTIC_STATIC_OBSTACLE: int = 2
SEMANTIC_DYNAMIC_OBSTACLE: int = 3
SEMANTIC_ROBOT: int = 4
SEMANTIC_SURVIVOR: int = 5
SEMANTIC_HAZARD: int = 6

DEFAULT_SEMANTIC_NAMES: Dict[int, str] = {
    SEMANTIC_UNKNOWN: "unknown",
    SEMANTIC_WALL: "wall",
    SEMANTIC_STATIC_OBSTACLE: "static_obstacle",
    SEMANTIC_DYNAMIC_OBSTACLE: "dynamic_obstacle",
    SEMANTIC_ROBOT: "robot",
    SEMANTIC_SURVIVOR: "survivor",
    SEMANTIC_HAZARD: "hazard",
}


@dataclass
class GridConfig:
    """Configuration for a bounded 2D world grid centered at (0, 0)."""

    half_size_m: float = 4.0
    resolution_m: float = 0.10
    max_range_m: float = 3.0
    ray_step_m: float = 0.05
    range_noise_std_m: float = 0.0
    ray_dropout_prob: float = 0.0

    def __post_init__(self) -> None:
        # Guard against multi-GB OOMs on km-scale maps if caller forgets to scale resolution_m
        max_cells = 512
        if self.resolution_m <= 0.0 or (2.0 * self.half_size_m) / self.resolution_m > max_cells:
            self.resolution_m = round((2.0 * self.half_size_m) / float(max_cells), 3)

    @property
    def num_cells(self) -> int:
        return max(16, int(round((2.0 * self.half_size_m) / self.resolution_m)))


class DiscoveredOccupancyGrid2D:
    """Discovered-only 2D occupancy grid with automatic CPU/CUDA selection and batched updates."""

    def __init__(
        self,
        config: Optional[GridConfig] = None,
        use_gpu: Union[bool, str] = "auto",
        expected_rays_per_step: int = 360,
        calibrate_on_init: bool = False,
        seed: int = 42,
    ) -> None:
        self.config = config or GridConfig()
        self._rng = np.random.default_rng(seed)
        n = self.config.num_cells
        self.origin_xy = np.array([-self.config.half_size_m, -self.config.half_size_m], dtype=np.float32)

        self._torch = None
        cuda_available = False
        try:
            import torch

            if torch.cuda.is_available():
                self._torch = torch
                cuda_available = True
        except Exception:
            self._torch = None
            cuda_available = False

        self._gpu_dirty = False
        self._g_gpu = None
        self._d_gpu = None
        self._s_gpu = None
        self._c_gpu = None

        self.discovered_mask = np.zeros((n, n), dtype=bool)
        self.grid = np.full((n, n), UNEXPLORED, dtype=np.int8)
        self.semantic_grid = np.full((n, n), SEMANTIC_UNKNOWN, dtype=np.uint8)
        self.hit_counts = np.zeros((n, n), dtype=np.int32)

        chosen_device = self._select_backend(
            use_gpu=use_gpu,
            cuda_available=cuda_available,
            expected_rays_per_step=expected_rays_per_step,
            calibrate_on_init=calibrate_on_init,
        )
        self._device = chosen_device
        if self._device == "cuda" and self._torch is not None:
            self._init_gpu_tensors()

    def _select_backend(
        self,
        use_gpu: Union[bool, str],
        cuda_available: bool,
        expected_rays_per_step: int,
        calibrate_on_init: bool,
    ) -> str:
        """Choose 'cuda' or 'cpu' based on explicit flag, workload size, or startup calibration."""
        if isinstance(use_gpu, bool):
            return "cuda" if (use_gpu and cuda_available) else "cpu"

        mode = str(use_gpu).lower()
        if mode == "cpu" or not cuda_available:
            return "cpu"
        if mode == "cuda":
            return "cuda"

        n = self.config.num_cells
        total_cells = n * n
        samples_per_ray = max(1.0, float(self.config.max_range_m) / max(1e-3, float(self.config.ray_step_m)))
        est_ray_samples = float(expected_rays_per_step) * samples_per_ray

        if calibrate_on_init:
            cpu_ms, cuda_ms = self._micro_benchmark(sample_rays=max(36, expected_rays_per_step))
            return "cuda" if cuda_ms < cpu_ms else "cpu"

        if total_cells >= 250_000 or est_ray_samples >= 25_000:
            return "cuda"
        return "cpu"

    def _micro_benchmark(self, sample_rays: int = 180, steps: int = 5) -> Tuple[float, float]:
        """Measure quick CPU vs CUDA step time to pick the faster backend at startup."""
        rel_ang = np.linspace(-np.pi, np.pi, sample_rays, endpoint=False, dtype=np.float32)
        dists = np.full(sample_rays, self.config.max_range_m * 0.7, dtype=np.float32)
        sems = np.full(sample_rays, SEMANTIC_WALL, dtype=np.uint8)

        t0 = time.perf_counter()
        for s in range(steps):
            fr, fc, orow, ocol, osem = self._extract_ray_cells((0.0, 0.0), 0.1 * s, rel_ang, dists, sems)
            self._mark_cells_cpu(fr, fc, orow, ocol, osem)
        cpu_ms = ((time.perf_counter() - t0) / steps) * 1000.0
        self.reset()

        self._init_gpu_tensors()
        self._torch.cuda.synchronize()
        t1 = time.perf_counter()
        for s in range(steps):
            fr, fc, orow, ocol, osem = self._extract_ray_cells((0.0, 0.0), 0.1 * s, rel_ang, dists, sems)
            self._mark_cells_gpu(fr, fc, orow, ocol, osem)
        self._torch.cuda.synchronize()
        cuda_ms = ((time.perf_counter() - t1) / steps) * 1000.0
        self.reset()
        return cpu_ms, cuda_ms

    def _init_gpu_tensors(self) -> None:
        torch = self._torch
        dev = self._device
        self._g_gpu = torch.from_numpy(self.grid).to(dev)
        self._d_gpu = torch.from_numpy(self.discovered_mask).to(dev)
        self._s_gpu = torch.from_numpy(self.semantic_grid).to(dev)
        self._c_gpu = torch.from_numpy(self.hit_counts).to(dev)
        self._gpu_dirty = False

    def _sync_from_gpu_if_needed(self) -> None:
        if self._device == "cuda" and self._torch is not None and self._gpu_dirty:
            self._torch.cuda.synchronize()
            self.grid = self._g_gpu.cpu().numpy()
            self.discovered_mask = self._d_gpu.cpu().numpy()
            self.semantic_grid = self._s_gpu.cpu().numpy()
            self.hit_counts = self._c_gpu.cpu().numpy()
            self._gpu_dirty = False

    def reset(self) -> None:
        """Clear all discovered cells back to UNEXPLORED."""
        self.discovered_mask.fill(False)
        self.grid.fill(UNEXPLORED)
        self.semantic_grid.fill(SEMANTIC_UNKNOWN)
        self.hit_counts.fill(0)
        if self._device == "cuda" and self._torch is not None:
            self._init_gpu_tensors()

    def clear_dynamic_obstacles(self) -> None:
        """Reset previously observed dynamic-obstacle cells back to FREE so trails don't linger."""
        self._sync_from_gpu_if_needed()
        dyn_mask = (self.grid == OCCUPIED) & (self.semantic_grid == SEMANTIC_DYNAMIC_OBSTACLE)
        if np.any(dyn_mask):
            self.grid[dyn_mask] = FREE
            self.semantic_grid[dyn_mask] = SEMANTIC_UNKNOWN
            if self._device == "cuda" and self._torch is not None:
                self._init_gpu_tensors()

    def mark_box_occupied(
        self,
        center_xy: Tuple[float, float],
        half_width_m: float,
        semantic_code: int = SEMANTIC_STATIC_OBSTACLE,
    ) -> None:
        """Mark the full axis-aligned box footprint as solid OCCUPIED once sensed."""
        self._sync_from_gpu_if_needed()
        cx, cy = float(center_xy[0]), float(center_xy[1])
        hw = float(half_width_m)
        res = float(self.config.resolution_m)
        n = self.config.num_cells

        eps = 1e-5
        c0 = int(np.floor((cx - hw + eps - self.origin_xy[0]) / res))
        c1 = int(np.floor((cx + hw - eps - self.origin_xy[0]) / res))
        r0 = int(np.floor((cy - hw + eps - self.origin_xy[1]) / res))
        r1 = int(np.floor((cy + hw - eps - self.origin_xy[1]) / res))

        r_start = max(0, min(r0, r1))
        r_end = min(n - 1, max(r0, r1))
        c_start = max(0, min(c0, c1))
        c_end = min(n - 1, max(c0, c1))

        if r_start > r_end or c_start > c_end:
            return

        sub_disc = self.discovered_mask[r_start : r_end + 1, c_start : c_end + 1]
        if np.any(sub_disc):
            self.discovered_mask[r_start : r_end + 1, c_start : c_end + 1] = True
            self.grid[r_start : r_end + 1, c_start : c_end + 1] = OCCUPIED
            self.semantic_grid[r_start : r_end + 1, c_start : c_end + 1] = np.uint8(semantic_code)
            if self._device == "cuda" and self._torch is not None:
                self._init_gpu_tensors()

    def world_to_grid(self, xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert (M, 2) world coordinates to (row, col) indices and in-bounds boolean mask."""
        pts = np.asarray(xy, dtype=np.float32).reshape(-1, 2)
        res = float(self.config.resolution_m)
        n = self.config.num_cells

        cols = np.floor((pts[:, 0] - self.origin_xy[0]) / res).astype(np.int32)
        rows = np.floor((pts[:, 1] - self.origin_xy[1]) / res).astype(np.int32)

        in_bounds = (rows >= 0) & (rows < n) & (cols >= 0) & (cols < n)
        return rows, cols, in_bounds

    def grid_to_world(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Convert (row, col) cell indices to cell-center (x, y) world coordinates."""
        res = float(self.config.resolution_m)
        x = self.origin_xy[0] + (np.asarray(cols, dtype=np.float32) + 0.5) * res
        y = self.origin_xy[1] + (np.asarray(rows, dtype=np.float32) + 0.5) * res
        return np.stack([x, y], axis=-1)

    def _extract_ray_cells(
        self,
        robot_xy: Tuple[float, float],
        yaw_rad: float,
        ray_angles_rel: np.ndarray,
        ray_distances: np.ndarray,
        hit_semantics: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute free and occupied cell indices for a single robot scan with optional noise/dropout."""
        angles = np.asarray(ray_angles_rel, dtype=np.float32) + float(yaw_rad)
        dists = np.asarray(ray_distances, dtype=np.float32).copy()
        max_r = float(self.config.max_range_m)
        step_m = float(self.config.ray_step_m)

        if self.config.range_noise_std_m > 0.0 and dists.size > 0:
            jitter = self._rng.normal(0.0, float(self.config.range_noise_std_m), size=dists.shape).astype(np.float32)
            dists = np.clip(dists + jitter, 0.05, max_r)

        drop_mask = np.zeros(dists.shape, dtype=bool)
        if self.config.ray_dropout_prob > 0.0 and dists.size > 0:
            drop_mask = self._rng.random(size=dists.shape) < float(self.config.ray_dropout_prob)

        has_sem_array = hit_semantics is not None
        if hit_semantics is None:
            hit_semantics = np.full(dists.shape, SEMANTIC_UNKNOWN, dtype=np.uint8)
        else:
            hit_semantics = np.asarray(hit_semantics, dtype=np.uint8)

        free_pts_list = []
        occ_pts_list = []
        occ_sem_list = []
        rx, ry = float(robot_xy[0]), float(robot_xy[1])

        for ang, dist, sem, dropped in zip(angles, dists, hit_semantics, drop_mask):
            if dropped:
                continue
            sem_i = int(sem)
            if has_sem_array:
                has_hit = bool(np.isfinite(dist) and dist > 0.0 and sem_i != SEMANTIC_UNKNOWN)
                travel_dist = float(dist) if (np.isfinite(dist) and dist > 0.0) else max_r
            else:
                has_hit = bool(np.isfinite(dist) and (0.0 < dist < max_r - 1e-4))
                travel_dist = float(dist) if has_hit else max_r
            n_steps = max(1, int(travel_dist / step_m))
            sample_dists = np.linspace(step_m, travel_dist, n_steps, dtype=np.float32)

            free_dists = sample_dists[:-1] if (has_hit and sample_dists.size > 0) else sample_dists
            if free_dists.size > 0:
                fx = rx + free_dists * np.cos(ang)
                fy = ry + free_dists * np.sin(ang)
                free_pts_list.append(np.stack([fx, fy], axis=-1))

            if has_hit:
                hx = rx + travel_dist * np.cos(ang)
                hy = ry + travel_dist * np.sin(ang)
                occ_pts_list.append([hx, hy])
                occ_sem_list.append(sem_i)

        if free_pts_list:
            all_free = np.concatenate(free_pts_list, axis=0)
            f_rows, f_cols, f_valid = self.world_to_grid(all_free)
            f_rows, f_cols = f_rows[f_valid], f_cols[f_valid]
        else:
            f_rows = np.empty(0, dtype=np.int32)
            f_cols = np.empty(0, dtype=np.int32)

        if occ_pts_list:
            all_occ = np.asarray(occ_pts_list, dtype=np.float32)
            o_rows, o_cols, o_valid = self.world_to_grid(all_occ)
            o_rows = o_rows[o_valid]
            o_cols = o_cols[o_valid]
            o_sem = np.asarray(occ_sem_list, dtype=np.uint8)[o_valid]
        else:
            o_rows = np.empty(0, dtype=np.int32)
            o_cols = np.empty(0, dtype=np.int32)
            o_sem = np.empty(0, dtype=np.uint8)

        return f_rows, f_cols, o_rows, o_cols, o_sem

    def _mark_cells_gpu(
        self,
        free_rows: np.ndarray,
        free_cols: np.ndarray,
        occ_rows: np.ndarray,
        occ_cols: np.ndarray,
        occ_semantics: np.ndarray,
    ) -> None:
        """Update persistent GPU grid tensors in-place."""
        torch = self._torch
        dev = self._device

        g_t = self._g_gpu
        d_t = self._d_gpu
        s_t = self._s_gpu
        c_t = self._c_gpu

        if free_rows.size > 0:
            fr = torch.from_numpy(free_rows).to(dev, dtype=torch.long)
            fc = torch.from_numpy(free_cols).to(dev, dtype=torch.long)
            d_t[fr, fc] = True
            c_t[fr, fc] += 1
            clearable = (g_t[fr, fc] == UNEXPLORED) | (
                (g_t[fr, fc] == OCCUPIED) & (s_t[fr, fc] == SEMANTIC_UNKNOWN)
            )
            g_t[fr[clearable], fc[clearable]] = FREE

        if occ_rows.size > 0:
            orow = torch.from_numpy(occ_rows).to(dev, dtype=torch.long)
            ocol = torch.from_numpy(occ_cols).to(dev, dtype=torch.long)
            osem = torch.from_numpy(occ_semantics).to(dev, dtype=torch.uint8)
            d_t[orow, ocol] = True
            c_t[orow, ocol] += 1
            g_t[orow, ocol] = OCCUPIED
            s_t[orow, ocol] = osem

        self._gpu_dirty = True

    def _mark_cells_cpu(
        self,
        free_rows: np.ndarray,
        free_cols: np.ndarray,
        occ_rows: np.ndarray,
        occ_cols: np.ndarray,
        occ_semantics: np.ndarray,
    ) -> None:
        """NumPy fallback for updating discovered cells."""
        if free_rows.size > 0:
            self.discovered_mask[free_rows, free_cols] = True
            self.hit_counts[free_rows, free_cols] += 1
            clearable = (self.grid[free_rows, free_cols] == UNEXPLORED) | (
                (self.grid[free_rows, free_cols] == OCCUPIED)
                & (self.semantic_grid[free_rows, free_cols] == SEMANTIC_UNKNOWN)
            )
            self.grid[free_rows[clearable], free_cols[clearable]] = FREE

        if occ_rows.size > 0:
            self.discovered_mask[occ_rows, occ_cols] = True
            self.hit_counts[occ_rows, occ_cols] += 1
            self.grid[occ_rows, occ_cols] = OCCUPIED
            self.semantic_grid[occ_rows, occ_cols] = occ_semantics

    def update_from_rays(
        self,
        robot_xy: Tuple[float, float],
        yaw_rad: float,
        ray_angles_rel: np.ndarray,
        ray_distances: np.ndarray,
        hit_semantics: Optional[np.ndarray] = None,
    ) -> None:
        """Cast 2D sensor rays from a single robot pose and update occupancy."""
        f_rows, f_cols, o_rows, o_cols, o_sem = self._extract_ray_cells(
            robot_xy, yaw_rad, ray_angles_rel, ray_distances, hit_semantics
        )
        if self._device == "cuda" and self._torch is not None:
            self._mark_cells_gpu(f_rows, f_cols, o_rows, o_cols, o_sem)
        else:
            self._mark_cells_cpu(f_rows, f_cols, o_rows, o_cols, o_sem)

    def update_from_rays_batch(
        self,
        scans: List[Tuple[Tuple[float, float], float, np.ndarray, np.ndarray, Optional[np.ndarray]]],
    ) -> None:
        """Batch multiple robots' ray scans into a single grid update pass."""
        if not scans:
            return
        fr_list, fc_list, or_list, oc_list, os_list = [], [], [], [], []
        for r_xy, yaw, rel_ang, dists, sems in scans:
            fr, fc, orow, ocol, osem = self._extract_ray_cells(r_xy, yaw, rel_ang, dists, sems)
            if fr.size > 0:
                fr_list.append(fr)
                fc_list.append(fc)
            if orow.size > 0:
                or_list.append(orow)
                oc_list.append(ocol)
                os_list.append(osem)

        f_rows = np.concatenate(fr_list) if fr_list else np.empty(0, dtype=np.int32)
        f_cols = np.concatenate(fc_list) if fc_list else np.empty(0, dtype=np.int32)
        o_rows = np.concatenate(or_list) if or_list else np.empty(0, dtype=np.int32)
        o_cols = np.concatenate(oc_list) if oc_list else np.empty(0, dtype=np.int32)
        o_sem = np.concatenate(os_list) if os_list else np.empty(0, dtype=np.uint8)

        if self._device == "cuda" and self._torch is not None:
            self._mark_cells_gpu(f_rows, f_cols, o_rows, o_cols, o_sem)
        else:
            self._mark_cells_cpu(f_rows, f_cols, o_rows, o_cols, o_sem)

    def find_frontier_cells(
        self,
        connectivity: int = 8,
        min_unexplored_neighbors: int = 1,
        max_candidates: Optional[int] = None,
        robot_xy: Optional[Tuple[float, float]] = None,
        min_obstacle_clearance_cells: int = 3,
        border_margin_cells: int = 5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Find discovered FREE cells adjacent to UNEXPLORED cells with wall/obstacle clearance."""
        if connectivity not in (4, 8):
            raise ValueError("connectivity must be 4 or 8")

        masked_grid, _ = self.get_discovered_view()
        n = self.config.num_cells
        is_known_free = self.discovered_mask & (masked_grid == FREE)
        is_unexplored = (~self.discovered_mask) | (masked_grid == UNEXPLORED)

        padded_unexp = np.pad(is_unexplored, pad_width=1, mode="constant", constant_values=False)

        unexp_neighbor_count = (
            padded_unexp[:-2, 1:-1].astype(np.int32)
            + padded_unexp[2:, 1:-1].astype(np.int32)
            + padded_unexp[1:-1, :-2].astype(np.int32)
            + padded_unexp[1:-1, 2:].astype(np.int32)
        )

        if connectivity == 8:
            unexp_neighbor_count += (
                padded_unexp[:-2, :-2].astype(np.int32)
                + padded_unexp[:-2, 2:].astype(np.int32)
                + padded_unexp[2:, :-2].astype(np.int32)
                + padded_unexp[2:, 2:].astype(np.int32)
            )

        frontier_mask = is_known_free & (unexp_neighbor_count >= int(min_unexplored_neighbors))

        if border_margin_cells > 0 and n > 2 * border_margin_cells:
            safe_interior = np.zeros((n, n), dtype=bool)
            m = int(border_margin_cells)
            safe_interior[m:-m, m:-m] = True
            frontier_mask &= safe_interior

        if min_obstacle_clearance_cells > 0:
            is_occ = masked_grid == OCCUPIED
            if np.any(is_occ):
                k = int(min_obstacle_clearance_cells)
                padded_occ = np.pad(is_occ, pad_width=k, mode="constant", constant_values=False)
                near_occ = np.zeros((n, n), dtype=bool)
                for dr in range(-k, k + 1):
                    for dc in range(-k, k + 1):
                        r0 = k + dr
                        c0 = k + dc
                        near_occ |= padded_occ[r0 : r0 + n, c0 : c0 + n]
                frontier_mask &= ~near_occ

        f_rows, f_cols = np.where(frontier_mask)

        if f_rows.size == 0:
            return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.int32)

        frontier_rc = np.stack([f_rows.astype(np.int32), f_cols.astype(np.int32)], axis=-1)
        frontier_xy = self.grid_to_world(f_rows, f_cols).astype(np.float32)

        if robot_xy is not None:
            rx, ry = float(robot_xy[0]), float(robot_xy[1])
            dists_sq = (frontier_xy[:, 0] - rx) ** 2 + (frontier_xy[:, 1] - ry) ** 2
            order = np.argsort(dists_sq)
            frontier_xy = frontier_xy[order]
            frontier_rc = frontier_rc[order]

        if max_candidates is not None and max_candidates > 0:
            frontier_xy = frontier_xy[:max_candidates]
            frontier_rc = frontier_rc[:max_candidates]

        return frontier_xy, frontier_rc

    def coverage_ratio(self) -> float:
        """Fraction of total arena cells discovered so far (0.0 to 1.0)."""
        self._sync_from_gpu_if_needed()
        return float(np.mean(self.discovered_mask))

    def get_discovered_view(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (grid, semantic_grid) masked so undiscovered cells stay UNEXPLORED (-1)."""
        self._sync_from_gpu_if_needed()
        masked_grid = np.where(self.discovered_mask, self.grid, UNEXPLORED).astype(np.int8)
        masked_sem = np.where(self.discovered_mask, self.semantic_grid, SEMANTIC_UNKNOWN).astype(np.uint8)
        return masked_grid, masked_sem

    def export_snapshot(self, base_path: str) -> Tuple[str, str]:
        """Save discovered occupancy snapshot to <base_path>.npz and metadata to <base_path>.json."""
        self._sync_from_gpu_if_needed()
        parent = os.path.dirname(base_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        npz_path = f"{base_path}.npz"
        json_path = f"{base_path}.json"

        masked_grid, masked_sem = self.get_discovered_view()
        np.savez_compressed(
            npz_path,
            grid=masked_grid,
            semantic_grid=masked_sem,
            discovered_mask=self.discovered_mask,
            hit_counts=self.hit_counts,
        )

        meta = {
            "half_size_m": self.config.half_size_m,
            "resolution_m": self.config.resolution_m,
            "num_cells": self.config.num_cells,
            "coverage_ratio": self.coverage_ratio(),
            "free_cells": int(np.sum(masked_grid == FREE)),
            "occupied_cells": int(np.sum(masked_grid == OCCUPIED)),
            "unexplored_cells": int(np.sum(masked_grid == UNEXPLORED)),
            "semantic_legend": DEFAULT_SEMANTIC_NAMES,
            "backend": self._device,
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        return npz_path, json_path