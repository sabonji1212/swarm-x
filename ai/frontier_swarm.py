from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ai.astar_planner import AStarConfig, GridAStarPlanner
from ai.rl_policy import RLFrontierPolicy, build_frontier_features


@dataclass
class SwarmPlannerConfig:
    """Competition-grade configuration for multi-robot frontier exploration."""

    num_robots: int = 10
    arena_half_size_m: float = 4.0
    max_linear_speed: float = 0.52
    max_angular_speed: float = 1.75
    goal_tolerance_m: float = 0.45
    robot_repulsion_radius_m: float = 0.55
    robot_repulsion_gain: float = 0.32
    wall_margin_m: float = 0.45
    min_target_separation_m: float = 0.90
    max_target_distance_m: float = 28.0
    frontier_subsample: int = 2
    replan_every_n_steps: int = 45
    use_astar: bool = True
    astar_inflation_cells: int = 1
    astar_max_expansions: int = 6000
    waypoint_reach_m: float = 0.65
    waypoint_lookahead_m: float = 1.05
    complete_coverage_threshold: float = 0.995
    # Predictive dynamic obstacle parameters
    dynamic_lookahead_steps: int = 5
    dynamic_avoid_radius_m: float = 1.20
    dynamic_avoid_gain: float = 0.90
    # Multi-robot path/waypoint deconfliction parameters
    deconflict_radius_m: float = 0.85
    deconflict_penalty: float = 2.5
    # Late-stage pocket cleanup boost
    late_stage_coverage_threshold: float = 0.78
    late_stage_gain_boost: float = 1.95


class FrontierRepulsionSwarm:
    """
    Coordinates N robots via Voronoi-biased IG frontiers + A*, RL Neural Policy, or Greedy policy,
    with predictive obstacle avoidance, no-go zones, priority waypoints, and dropout reallocation.
    """

    def __init__(
        self,
        config: Optional[SwarmPlannerConfig] = None,
        rl_policy: Optional[RLFrontierPolicy] = None,
    ) -> None:
        self.config = config or SwarmPlannerConfig()
        self.rl_policy = rl_policy or RLFrontierPolicy()
        self.policy_mode: str = "voronoi_astar"
        self.current_targets: List[Optional[np.ndarray]] = [
            None for _ in range(self.config.num_robots)
        ]
        self.current_paths: List[List[Tuple[float, float]]] = [
            [] for _ in range(self.config.num_robots)
        ]
        self._target_age: List[int] = [0 for _ in range(self.config.num_robots)]
        self._blacklist: List[List[Tuple[float, float, int]]] = [
            [] for _ in range(self.config.num_robots)
        ]
        self._step_counter = 0
        self._prev_dyn_xy: Optional[Tuple[float, float]] = None
        self._dyn_vel_xy: Tuple[float, float] = (0.0, 0.0)
        self._prev_active_mask: Optional[np.ndarray] = None
        self.astar = GridAStarPlanner(
            AStarConfig(
                obstacle_inflation_cells=self.config.astar_inflation_cells,
                soft_inflation_cost=6.5,
                allow_diagonal=True,
                unknown_cost=1.35,
                heuristic_weight=1.40,
                max_expansions=self.config.astar_max_expansions,
                fallback_straight_if_capped=False,
            )
        )

    def reset_targets(self) -> None:
        self.current_targets = [None for _ in range(self.config.num_robots)]
        self.current_paths = [[] for _ in range(self.config.num_robots)]
        self._target_age = [0 for _ in range(self.config.num_robots)]
        self._blacklist = [[] for _ in range(self.config.num_robots)]
        self._step_counter = 0
        self._prev_dyn_xy = None
        self._dyn_vel_xy = (0.0, 0.0)
        self._prev_active_mask = None

    def release_robot_target(self, robot_idx: int, blacklist_current: bool = False) -> None:
        """Immediately release a faulted, teleop, stalled, or relay robot's reserved frontier target."""
        if 0 <= robot_idx < self.config.num_robots:
            if blacklist_current and self.current_targets[robot_idx] is not None:
                ct = self.current_targets[robot_idx]
                self._blacklist[robot_idx].append(
                    (float(ct[0]), float(ct[1]), self._step_counter + 60)
                )
                self._blacklist[robot_idx] = self._blacklist[robot_idx][-8:]
            self.current_targets[robot_idx] = None
            self.current_paths[robot_idx] = []
            self._target_age[robot_idx] = 0

    def update_dynamic_obstacle_estimate(
        self,
        dyn_xy: Optional[Tuple[float, float]],
        dt: float = 1.0 / 30.0,
    ) -> None:
        """Update estimated obstacle velocity (vx, vy) from observed center position."""
        if dyn_xy is None:
            return
        cx, cy = float(dyn_xy[0]), float(dyn_xy[1])
        if self._prev_dyn_xy is not None and dt > 1e-6:
            px, py = self._prev_dyn_xy
            inst_vx = (cx - px) / dt
            inst_vy = (cy - py) / dt
            alpha = 0.45
            self._dyn_vel_xy = (
                alpha * inst_vx + (1.0 - alpha) * self._dyn_vel_xy[0],
                alpha * inst_vy + (1.0 - alpha) * self._dyn_vel_xy[1],
            )
        self._prev_dyn_xy = (cx, cy)

    def predicted_obstacle_points(self, dt: float = 1.0 / 30.0) -> List[Tuple[float, float, float]]:
        """Return extrapolated future obstacle centers (x, y, cost_penalty) over lookahead horizon."""
        if self._prev_dyn_xy is None:
            return []
        px, py = self._prev_dyn_xy
        vx, vy = self._dyn_vel_xy
        pts: List[Tuple[float, float, float]] = []
        horizon = max(1, int(self.config.dynamic_lookahead_steps))
        for k in range(1, horizon + 1):
            t_ahead = k * dt
            nx = float(
                np.clip(px + vx * t_ahead, -self.config.arena_half_size_m, self.config.arena_half_size_m)
            )
            ny = float(
                np.clip(py + vy * t_ahead, -self.config.arena_half_size_m, self.config.arena_half_size_m)
            )
            decay = 1.0 / float(k)
            pts.append((nx, ny, 3.2 * decay))
        return pts

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi

    @staticmethod
    def _path_length_m(path_pts: List[Tuple[float, float]], fallback_dist: float) -> float:
        if len(path_pts) < 2:
            return max(fallback_dist, 0.05)
        total = 0.0
        for idx in range(1, len(path_pts)):
            dx = float(path_pts[idx][0]) - float(path_pts[idx - 1][0])
            dy = float(path_pts[idx][1]) - float(path_pts[idx - 1][1])
            total += math.hypot(dx, dy)
        return max(total, fallback_dist * 0.8, 0.05)

    @staticmethod
    def _target_still_has_unknown(
        masked_grid: np.ndarray,
        grid_obj,
        target_xy: np.ndarray,
        radius_cells: int = 3,
    ) -> bool:
        """Return True if there are still unexplored cells near the committed frontier target."""
        n = masked_grid.shape[0]
        rows, cols, valid = grid_obj.world_to_grid(target_xy.reshape(1, 2))
        if not bool(valid[0]):
            return False
        r, c = int(rows[0]), int(cols[0])
        r0, r1 = max(0, r - radius_cells), min(n, r + radius_cells + 1)
        c0, c1 = max(0, c - radius_cells), min(n, c + radius_cells + 1)
        return bool(np.any(masked_grid[r0:r1, c0:c1] == -1))

    def _find_frontier_candidates(
        self,
        grid_obj,
        late_stage: bool = False,
        no_go_zones: Optional[List[Dict[str, Any]]] = None,
        arena_half_limit_m: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return candidate frontier world points (M, 2) and information-gain weights (M,)."""
        masked_grid, _ = grid_obj.get_discovered_view()
        n = masked_grid.shape[0]
        free_mask = masked_grid == 0
        unknown_mask = masked_grid == -1
        occ_mask = masked_grid == 1

        adj_unknown = np.zeros_like(free_mask)
        adj_unknown[:-1, :] |= unknown_mask[1:, :]
        adj_unknown[1:, :] |= unknown_mask[:-1, :]
        adj_unknown[:, :-1] |= unknown_mask[:, 1:]
        adj_unknown[:, 1:] |= unknown_mask[:, :-1]

        frontier_mask = free_mask & adj_unknown

        # Restrict frontiers to inside the playable arena so outer void never spawns fake targets
        if arena_half_limit_m is not None and arena_half_limit_m > 0.5:
            res = float(grid_obj.config.resolution_m)
            ox = float(grid_obj.origin_xy[0])
            oy = float(grid_obj.origin_xy[1])
            coords_x = ox + (np.arange(n, dtype=np.float32) + 0.5) * res
            coords_y = oy + (np.arange(n, dtype=np.float32) + 0.5) * res
            in_x = np.abs(coords_x) <= arena_half_limit_m
            in_y = np.abs(coords_y) <= arena_half_limit_m
            frontier_mask &= np.outer(in_y, in_x)

        # Compute 3x3 occupied proximity mask vectorized
        padded_occ = np.pad(occ_mask, 1, mode="constant", constant_values=False)
        near_occ = (
            padded_occ[:-2, :-2] | padded_occ[:-2, 1:-1] | padded_occ[:-2, 2:]
            | padded_occ[1:-1, :-2] | padded_occ[1:-1, 1:-1] | padded_occ[1:-1, 2:]
            | padded_occ[2:, :-2] | padded_occ[2:, 1:-1] | padded_occ[2:, 2:]
        )

        clean_frontier = frontier_mask & (~near_occ)
        step = 1 if late_stage else max(1, int(self.config.frontier_subsample))
        sub_mask = np.zeros_like(clean_frontier)
        sub_mask[::step, ::step] = clean_frontier[::step, ::step]

        rows, cols = np.where(sub_mask)
        if len(rows) < 12:
            rows, cols = np.where(clean_frontier)
        # In late-stage sweep or when only wall-adjacent pockets remain, include wall-hugging frontiers
        if late_stage or len(rows) < 10:
            rows_all, cols_all = np.where(frontier_mask)
            if len(rows_all) > len(rows):
                rows, cols = rows_all, cols_all
        if len(rows) == 0:
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        # Cap candidates if huge to keep scoring ultra-fast
        if len(rows) > 450:
            stride = max(1, len(rows) // 450)
            rows = rows[::stride]
            cols = cols[::stride]

        # Vectorized window unknown-count via 2D integral image
        win = 4 if late_stage else 3
        u_int = np.pad(unknown_mask.astype(np.int32), ((1, 0), (1, 0)), mode="constant")
        u_int = u_int.cumsum(axis=0).cumsum(axis=1)
        r0 = np.clip(rows - win, 0, n)
        r1 = np.clip(rows + win + 1, 0, n)
        c0 = np.clip(cols - win, 0, n)
        c1 = np.clip(cols + win + 1, 0, n)
        unk_counts = u_int[r1, c1] - u_int[r0, c1] - u_int[r1, c0] + u_int[r0, c0]

        pts_xy = grid_obj.grid_to_world(rows, cols).astype(np.float32)
        gain_scale = self.config.late_stage_gain_boost if late_stage else 1.0
        gains = (1.0 + 0.35 * unk_counts.astype(np.float32)) * gain_scale

        # Slightly prefer wall-clear cells over wall-adjacent cells
        is_wall_adj = near_occ[rows, cols]
        gains = np.where(is_wall_adj, gains * 0.65, gains)

        if no_go_zones:
            keep = np.ones(len(pts_xy), dtype=bool)
            for ng in no_go_zones:
                ngx, ngy = float(ng["x"]), float(ng["y"])
                ngr = float(ng.get("radius_m", 1.8)) + 0.25
                d_ng = np.hypot(pts_xy[:, 0] - ngx, pts_xy[:, 1] - ngy)
                keep &= d_ng > ngr
            pts_xy = pts_xy[keep]
            gains = gains[keep]

        if len(pts_xy) == 0:
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        return pts_xy, gains

    def _compute_voronoi_weights(
        self,
        candidates_xy: np.ndarray,
        robot_idx: int,
        active_positions_xy: np.ndarray,
    ) -> np.ndarray:
        """Boost candidates closer to robot_idx than to other active robots (Voronoi partitioning)."""
        if len(candidates_xy) == 0 or len(active_positions_xy) <= 1:
            return np.ones((len(candidates_xy),), dtype=np.float32)

        r_pos = active_positions_xy[robot_idx]
        d_self = np.linalg.norm(candidates_xy - r_pos[None, :], axis=1) + 1e-3

        other_pos = np.delete(active_positions_xy, robot_idx, axis=0)
        diff = candidates_xy[:, None, :] - other_pos[None, :, :]
        d_others = np.linalg.norm(diff, axis=2)
        d_nearest_other = np.min(d_others, axis=1) + 1e-3

        ratio = d_nearest_other / d_self
        return np.clip(ratio, 0.30, 3.00).astype(np.float32)

    def _pick_diverse_top_k(
        self,
        order: np.ndarray,
        candidates_xy: np.ndarray,
        k: int,
        min_spread_m: float = 1.6,
    ) -> List[int]:
        """Pick up to k highest-scoring candidates spread spatially across different rooms/frontiers."""
        picked: List[int] = []
        for cand_i in order:
            ci = int(cand_i)
            cxy = candidates_xy[ci]
            if all(
                float(np.hypot(cxy[0] - candidates_xy[p][0], cxy[1] - candidates_xy[p][1])) >= min_spread_m
                for p in picked
            ):
                picked.append(ci)
                if len(picked) >= k:
                    break
        if not picked and len(order) > 0:
            picked.append(int(order[0]))
        return picked

    def _select_targets(
        self,
        grid_obj,
        poses: np.ndarray,
        active_mask: np.ndarray,
        force_replan: bool = False,
        per_robot_policies: Optional[List[str]] = None,
        no_go_zones: Optional[List[Dict[str, Any]]] = None,
        sector_biases: Optional[Dict[int, Tuple[float, float]]] = None,
        robot_range_factors: Optional[List[float]] = None,
        rl_stochastic: bool = False,
        rl_trace: Optional[List[Tuple[np.ndarray, int]]] = None,
        arena_half_limit_m: Optional[float] = None,
        effective_coverage_ratio: Optional[float] = None,
    ) -> List[Optional[np.ndarray]]:
        """Assign deconflicted frontier targets via Voronoi+A*, RL Neural Policy, or Greedy policy."""
        cov_ratio = (
            float(effective_coverage_ratio)
            if effective_coverage_ratio is not None
            else float(grid_obj.coverage_ratio())
        )
        late_stage = cov_ratio >= float(self.config.late_stage_coverage_threshold)
        masked_grid, _ = grid_obj.get_discovered_view()

        candidates_xy, info_gains = self._find_frontier_candidates(
            grid_obj,
            late_stage=late_stage,
            no_go_zones=no_go_zones,
            arena_half_limit_m=arena_half_limit_m,
        )
        chosen_targets: List[Optional[np.ndarray]] = [None for _ in range(self.config.num_robots)]
        reserved_targets: List[np.ndarray] = []
        reserved_waypoints: List[np.ndarray] = []

        for i in range(self.config.num_robots):
            if not active_mask[i]:
                self.current_targets[i] = None
                self.current_paths[i] = []
                self._target_age[i] = 0

        active_indices = [i for i in range(self.config.num_robots) if active_mask[i]]
        active_xy = poses[active_indices, :2] if active_indices else np.zeros((0, 2), dtype=np.float32)

        # First pass: check which active robots can keep their committed A* frontier path
        needs_replan: List[int] = []
        for idx in active_indices:
            pos = poses[idx, :2].astype(np.float32)
            cur_t = self.current_targets[idx]
            cur_path = self.current_paths[idx]
            self._target_age[idx] += 1

            while (
                cur_path
                and float(np.linalg.norm(pos - np.asarray(cur_path[0], dtype=np.float32).ravel()[:2]))
                < self.config.waypoint_reach_m
            ):
                cur_path.pop(0)

            still_useful = (
                cur_t is not None
                and self._target_still_has_unknown(masked_grid, grid_obj, cur_t, radius_cells=3)
            )
            within_age = self._target_age[idx] < max(15, int(self.config.replan_every_n_steps))
            keep_target = (
                not force_replan
                and not rl_stochastic
                and cur_t is not None
                and still_useful
                and within_age
                and float(np.linalg.norm(pos - cur_t)) > self.config.goal_tolerance_m
                and len(cur_path) > 0
            )
            if keep_target:
                chosen_targets[idx] = cur_t.copy()
                reserved_targets.append(cur_t.copy())
                reserved_waypoints.extend([np.asarray(wp, dtype=np.float32).ravel()[:2] for wp in cur_path[:4]])
            else:
                needs_replan.append(idx)

        if not needs_replan:
            return chosen_targets

        pred_pts = self.predicted_obstacle_points()
        if no_go_zones:
            for ng in no_go_zones:
                pred_pts.append((float(ng["x"]), float(ng["y"]), 15.0))

        prebuilt_astar = (
            self.astar.prepare_world_grid(grid_obj, extra_cost_world_pts=pred_pts)
            if self.config.use_astar
            else None
        )

        for idx in needs_replan:
            pos = poses[idx, :2].astype(np.float32)
            yaw = float(poses[idx, 2])
            pol = (
                per_robot_policies[idx]
                if (per_robot_policies is not None and idx < len(per_robot_policies))
                else self.policy_mode
            )

            if len(candidates_xy) == 0:
                self.current_targets[idx] = None
                self.current_paths[idx] = []
                self._target_age[idx] = 0
                continue

            euclid_dists = np.linalg.norm(candidates_xy - pos[None, :], axis=1)
            voronoi_w = np.ones((len(candidates_xy),), dtype=np.float32)
            if len(active_xy) > 1:
                a_pos = active_indices.index(idx)
                voronoi_w = self._compute_voronoi_weights(candidates_xy, a_pos, active_xy)

            if pol == "greedy":
                # True uncoordinated nearest-frontier greedy baseline (no Voronoi split or peer deconfliction)
                scores = 1.0 / (0.15 + euclid_dists)
            elif pol == "rl_policy":
                r_fac = (
                    float(robot_range_factors[idx])
                    if (robot_range_factors is not None and idx < len(robot_range_factors))
                    else 1.0
                )
                feats = build_frontier_features(
                    candidates_xy=candidates_xy,
                    info_gains=info_gains,
                    voronoi_w=voronoi_w,
                    robot_pos=pos,
                    robot_yaw=yaw,
                    reserved_targets=reserved_targets,
                    min_sep=self.config.min_target_separation_m,
                    arena_half=self.config.arena_half_size_m,
                    role_range_factor=r_fac,
                    late_stage=late_stage,
                )
                if rl_stochastic:
                    chosen_i, _, _ = self.rl_policy.select_action(feats, stochastic=True)
                    if rl_trace is not None:
                        rl_trace.append((feats, chosen_i))
                    goal_xy = candidates_xy[chosen_i].astype(np.float32)
                    self.current_paths[idx] = [(float(goal_xy[0]), float(goal_xy[1]))]
                    self.current_targets[idx] = goal_xy
                    self._target_age[idx] = 0
                    chosen_targets[idx] = goal_xy.copy()
                    reserved_targets.append(goal_xy.copy())
                    continue
                scores = self.rl_policy.score_candidates(feats)
            else:
                scores = (info_gains * voronoi_w) / (0.45 + euclid_dists)
                within_range = euclid_dists <= self.config.max_target_distance_m
                if np.any(within_range):
                    scores = np.where(within_range, scores, scores * 0.35)

                for rt in reserved_targets:
                    d_rt = np.linalg.norm(candidates_xy - rt[None, :], axis=1)
                    too_close = d_rt < self.config.min_target_separation_m
                    scores = np.where(too_close, scores * 0.04, scores)

                for rw in reserved_waypoints:
                    d_rw = np.linalg.norm(candidates_xy - rw[None, :], axis=1)
                    near_path = d_rw < self.config.deconflict_radius_m
                    scores = np.where(
                        near_path,
                        scores / (1.0 + self.config.deconflict_penalty),
                        scores,
                    )

            # Penalize recently stalled/failed target zones for this robot
            active_bl = [b for b in self._blacklist[idx] if b[2] > self._step_counter]
            self._blacklist[idx] = active_bl
            for bx, by, _ in active_bl:
                d_bl = np.hypot(candidates_xy[:, 0] - bx, candidates_xy[:, 1] - by)
                scores = np.where(d_bl < 2.2, scores * 0.02, scores)

            if sector_biases and idx in sector_biases:
                bx, by = sector_biases[idx]
                d_sec = np.linalg.norm(candidates_xy - np.array([[bx, by]], dtype=np.float32), axis=1)
                scores = scores * (1.0 + 3.5 / (1.0 + d_sec * 0.25))

            order = np.argsort(-scores)
            use_astar_here = self.config.use_astar
            cand_indices = self._pick_diverse_top_k(
                order,
                candidates_xy,
                k=5 if use_astar_here else 1,
                min_spread_m=1.6,
            )

            best_i = -1
            best_astar_score = -1.0
            best_world_path: List[Tuple[float, float]] = []

            for cand_i in cand_indices:
                cand_xy = candidates_xy[cand_i]
                raw_score = float(scores[cand_i])
                if raw_score <= 0.0:
                    continue

                if use_astar_here:
                    raw_path = self.astar.plan_world(
                        grid_obj,
                        (float(pos[0]), float(pos[1])),
                        (float(cand_xy[0]), float(cand_xy[1])),
                        prebuilt=prebuilt_astar,
                    )
                    if not raw_path:
                        # Unreachable (e.g. inside sealed enclosure) — skip it!
                        continue
                    w_path = [
                        (float(np.asarray(pt).ravel()[0]), float(np.asarray(pt).ravel()[1]))
                        for pt in raw_path
                    ]
                    nav_dist = self._path_length_m(w_path, float(euclid_dists[cand_i]))
                    detour_ratio = nav_dist / max(float(euclid_dists[cand_i]), 0.15)
                    detour_factor = 1.0 / (1.0 + 0.45 * max(0.0, detour_ratio - 1.0))
                    adj_score = raw_score * detour_factor
                else:
                    w_path = [(float(cand_xy[0]), float(cand_xy[1]))]
                    adj_score = raw_score

                if adj_score > best_astar_score:
                    best_astar_score = adj_score
                    best_i = cand_i
                    best_world_path = w_path

            if best_i < 0 or not best_world_path:
                self.current_targets[idx] = None
                self.current_paths[idx] = []
                self._target_age[idx] = 0
                continue

            goal_xy = candidates_xy[best_i].astype(np.float32)
            # Subsample dense grid cells into clean waypoints (~0.5m spacing)
            if len(best_world_path) >= 3:
                sampled_path = [best_world_path[k] for k in range(1, len(best_world_path), 2)]
                if sampled_path[-1] != best_world_path[-1]:
                    sampled_path.append(best_world_path[-1])
                self.current_paths[idx] = sampled_path
            elif len(best_world_path) == 2:
                self.current_paths[idx] = [best_world_path[1]]
            else:
                self.current_paths[idx] = [best_world_path[0]]

            self.current_targets[idx] = goal_xy
            self._target_age[idx] = 0
            chosen_targets[idx] = goal_xy.copy()
            reserved_targets.append(goal_xy.copy())
            reserved_waypoints.extend([np.asarray(wp, dtype=np.float32).ravel()[:2] for wp in self.current_paths[idx][:4]])

        return chosen_targets

    def _lookahead_waypoint(self, pos: np.ndarray, path: List[Tuple[float, float]]) -> np.ndarray:
        """Advance along A* path and return a smooth lookahead point ~1.0m ahead."""
        while (
            len(path) > 1
            and float(np.linalg.norm(pos - np.asarray(path[0], dtype=np.float32).ravel()[:2]))
            < self.config.waypoint_reach_m
        ):
            path.pop(0)
        look_d = float(self.config.waypoint_lookahead_m)
        for pt in path:
            wp = np.asarray(pt, dtype=np.float32).ravel()[:2]
            if float(np.linalg.norm(pos - wp)) >= look_d:
                return wp
        return np.asarray(path[-1], dtype=np.float32).ravel()[:2]

    def compute_commands(
        self,
        grid_obj,
        poses: np.ndarray,
        active_mask: Optional[np.ndarray] = None,
        dyn_obstacle_xy: Optional[Tuple[float, float]] = None,
        dt: float = 1.0 / 30.0,
        force_replan: bool = False,
        per_robot_policies: Optional[List[str]] = None,
        no_go_zones: Optional[List[Dict[str, Any]]] = None,
        sector_biases: Optional[Dict[int, Tuple[float, float]]] = None,
        robot_range_factors: Optional[List[float]] = None,
        rl_stochastic: bool = False,
        rl_trace: Optional[List[Tuple[np.ndarray, int]]] = None,
        arena_half_limit_m: Optional[float] = None,
        effective_coverage_ratio: Optional[float] = None,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """Compute (v_lin, w_ang) commands for all N robots with committed A* frontier following."""
        n_robots = self.config.num_robots
        if active_mask is None:
            active_mask = np.ones(n_robots, dtype=bool)
        else:
            active_mask = np.asarray(active_mask, dtype=bool).copy()

        dropout_detected = False
        if self._prev_active_mask is not None and len(self._prev_active_mask) == n_robots:
            dropped = self._prev_active_mask & (~active_mask)
            if np.any(dropped):
                dropout_detected = True
                for d_idx in np.where(dropped)[0]:
                    self.release_robot_target(int(d_idx))
        self._prev_active_mask = active_mask.copy()

        self.update_dynamic_obstacle_estimate(dyn_obstacle_xy, dt=dt)

        commands = np.zeros((n_robots, 2), dtype=np.float32)
        target_list: List[Optional[List[float]]] = [None for _ in range(n_robots)]
        steer_list: List[Optional[List[float]]] = [None for _ in range(n_robots)]

        cov_check = (
            float(effective_coverage_ratio)
            if effective_coverage_ratio is not None
            else float(grid_obj.coverage_ratio())
        )
        if cov_check >= float(self.config.complete_coverage_threshold):
            self.reset_targets()
            return commands, {
                "targets": target_list,
                "steer_waypoints": steer_list,
                "active_count": int(np.sum(active_mask)),
                "coverage_complete": True,
                "reallocated_on_dropout": dropout_detected,
            }

        self._step_counter += 1
        targets = self._select_targets(
            grid_obj,
            poses,
            active_mask,
            force_replan=bool(force_replan) or dropout_detected,
            per_robot_policies=per_robot_policies,
            no_go_zones=no_go_zones,
            sector_biases=sector_biases,
            robot_range_factors=robot_range_factors,
            rl_stochastic=rl_stochastic,
            rl_trace=rl_trace,
            arena_half_limit_m=arena_half_limit_m,
            effective_coverage_ratio=effective_coverage_ratio,
        )
        pred_pts = self.predicted_obstacle_points(dt=dt)

        for i in range(n_robots):
            if not active_mask[i]:
                continue

            px, py, yaw = float(poses[i, 0]), float(poses[i, 1]), float(poses[i, 2])
            pos = np.array([px, py], dtype=np.float32)

            if self.current_paths[i]:
                steer_goal = self._lookahead_waypoint(pos, self.current_paths[i])
            elif targets[i] is not None:
                steer_goal = targets[i]
            else:
                steer_goal = None

            if targets[i] is not None:
                target_list[i] = [float(targets[i][0]), float(targets[i][1])]
            elif steer_goal is not None:
                target_list[i] = [float(steer_goal[0]), float(steer_goal[1])]

            if steer_goal is not None:
                steer_list[i] = [float(steer_goal[0]), float(steer_goal[1])]
                to_goal = steer_goal - pos
                dist = float(np.linalg.norm(to_goal))
                desired_vec = (to_goal / dist) if dist > 1e-4 else np.zeros(2, dtype=np.float32)
            else:
                desired_vec = np.zeros(2, dtype=np.float32)

            repulsion = np.zeros(2, dtype=np.float32)
            for j in range(n_robots):
                if i == j or not active_mask[j]:
                    continue
                diff = pos - poses[j, :2]
                d = float(np.linalg.norm(diff))
                if 1e-4 < d < self.config.robot_repulsion_radius_m:
                    strength = self.config.robot_repulsion_gain * (
                        (1.0 / d) - (1.0 / self.config.robot_repulsion_radius_m)
                    )
                    repulsion += (diff / d) * min(strength, 1.5)

            for ox, oy, pen in pred_pts:
                diff = pos - np.array([ox, oy], dtype=np.float32)
                d = float(np.linalg.norm(diff))
                eff_rad = self.config.dynamic_avoid_radius_m
                if 1e-4 < d < eff_rad:
                    strength = (
                        self.config.dynamic_avoid_gain
                        * (pen / 3.2)
                        * ((1.0 / d) - (1.0 / eff_rad))
                    )
                    radial = diff / d
                    tang1 = np.array([-radial[1], radial[0]], dtype=np.float32)
                    tang2 = -tang1
                    tang = tang1 if float(np.dot(tang1, desired_vec)) >= float(np.dot(tang2, desired_vec)) else tang2
                    repulsion += (0.65 * radial + 0.55 * tang) * min(strength, 1.8)

            lim = self.config.arena_half_size_m
            margin = self.config.wall_margin_m
            if lim - abs(px) < margin:
                repulsion[0] += math.copysign(0.6, -px)
            if lim - abs(py) < margin:
                repulsion[1] += math.copysign(0.6, -py)

            cmd_vec = desired_vec + repulsion
            cmd_norm = float(np.linalg.norm(cmd_vec))
            if cmd_norm < 1e-4:
                commands[i, 0] = 0.0
                commands[i, 1] = 0.4 * self.config.max_angular_speed
                continue

            desired_yaw = math.atan2(float(cmd_vec[1]), float(cmd_vec[0]))
            yaw_err = self._wrap_angle(desired_yaw - yaw)

            w_cmd = float(
                np.clip(
                    2.4 * yaw_err,
                    -self.config.max_angular_speed,
                    self.config.max_angular_speed,
                )
            )
            align = max(0.0, math.cos(yaw_err))
            v_cmd = float(self.config.max_linear_speed * align * min(1.0, cmd_norm))

            commands[i, 0] = v_cmd
            commands[i, 1] = w_cmd

        return commands, {
            "targets": target_list,
            "steer_waypoints": steer_list,
            "active_count": int(np.sum(active_mask)),
            "coverage_complete": False,
            "reallocated_on_dropout": dropout_detected,
        }
