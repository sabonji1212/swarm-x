import argparse
import json
import os
import time
from typing import Dict, List, Optional

import numpy as np

from ai.frontier_swarm import FrontierRepulsionSwarm, SwarmPlannerConfig
from benchmarks.arena_scenarios import (
    dynamic_obstacle_center,
    get_static_boxes,
    simulate_scenario_rays,
)
from mapping.occupancy_grid_2d import (
    DiscoveredOccupancyGrid2D,
    GridConfig,
    SEMANTIC_DYNAMIC_OBSTACLE,
)


def run_fault_trial(
    mode: str,
    scenario: str = "open_multi_box",
    half_size_m: float = 4.0,
    resolution_m: float = 0.05,
    max_steps: int = 1200,
    target_coverage_pct: float = 99.5,
    fault_indices: Optional[List[int]] = None,
    recover_at_step: int = 180,
    seed: int = 42,
    save_interval_steps: int = 0,
    exports_dir: str = r"C:\isaacsim\swarm-x\exports",
) -> Dict[str, object]:
    """Run one 10-robot exploration trial with milestone step tracking and redundancy metrics."""
    rng = np.random.default_rng(seed)
    num_robots = 10
    fault_ids = sorted(fault_indices or [0, 2, 4, 6, 8])
    dt = 1.0 / 30.0

    grid = DiscoveredOccupancyGrid2D(
        GridConfig(half_size_m=half_size_m, resolution_m=resolution_m, max_range_m=3.0, ray_step_m=0.05),
        use_gpu="auto",
        expected_rays_per_step=num_robots * 72,
        seed=seed,
    )
    planner = FrontierRepulsionSwarm(
        SwarmPlannerConfig(
            num_robots=num_robots,
            arena_half_size_m=half_size_m,
            min_target_separation_m=1.00,
            max_target_distance_m=3.60,
            max_linear_speed=0.50,
            max_angular_speed=1.60,
            use_astar=True,
            complete_coverage_threshold=target_coverage_pct / 100.0,
        )
    )

    angles = np.linspace(0.0, 2.0 * np.pi, num_robots, endpoint=False)
    poses = np.zeros((num_robots, 3), dtype=np.float32)
    poses[:, 0] = -1.5 + 0.65 * np.cos(angles) + rng.normal(0.0, 0.03, size=num_robots)
    poses[:, 1] = 0.65 * np.sin(angles) + rng.normal(0.0, 0.03, size=num_robots)
    poses[:, 2] = angles

    active_mask = np.ones(num_robots, dtype=bool)
    steps_to_95: Optional[int] = None
    steps_to_99: Optional[int] = None
    steps_to_target: Optional[int] = None
    total_path_m = 0.0
    limit = half_size_m - 0.35

    t0 = time.perf_counter()
    final_step = 0

    for step in range(1, max_steps + 1):
        final_step = step
        grid.clear_dynamic_obstacles()
        dyn_xy = dynamic_obstacle_center(step, scenario=scenario)

        if mode == "permanent_fault":
            for idx in fault_ids:
                if 0 <= idx < num_robots:
                    active_mask[idx] = False
        elif mode == "fault_and_recover":
            if step < recover_at_step:
                for idx in fault_ids:
                    if 0 <= idx < num_robots:
                        active_mask[idx] = False
            else:
                active_mask[:] = True
        elif mode == "cascading_fault":
            # Stage 1 (step >= 50): first 3 rovers fault; Stage 2 (step >= 100): 2 more fault; recover at recover_at_step
            if step < recover_at_step:
                for idx in fault_ids[:3]:
                    if step >= 50 and 0 <= idx < num_robots:
                        active_mask[idx] = False
                for idx in fault_ids[3:]:
                    if step >= 100 and 0 <= idx < num_robots:
                        active_mask[idx] = False
            else:
                active_mask[:] = True

        scans = []
        for i in range(num_robots):
            if not active_mask[i]:
                continue
            rel_ang, dists, sems = simulate_scenario_rays(
                poses[i, :2],
                float(poses[i, 2]),
                dyn_center_xy=dyn_xy,
                scenario=scenario,
                half_size_m=half_size_m,
                num_rays=72,
            )
            scans.append(
                (
                    (float(poses[i, 0]), float(poses[i, 1])),
                    float(poses[i, 2]),
                    rel_ang,
                    dists,
                    sems,
                )
            )

        grid.update_from_rays_batch(scans)

        for sx, sy, shw, sem_code in get_static_boxes(scenario):
            grid.mark_box_occupied((sx, sy), shw, semantic_code=sem_code)
        grid.mark_box_occupied(dyn_xy, 0.25, semantic_code=SEMANTIC_DYNAMIC_OBSTACLE)

        cov_pct = grid.coverage_ratio() * 100.0
        if steps_to_95 is None and cov_pct >= 95.0:
            steps_to_95 = step
        if steps_to_99 is None and cov_pct >= 99.0:
            steps_to_99 = step

        if save_interval_steps > 0 and (step % save_interval_steps == 0):
            os.makedirs(exports_dir, exist_ok=True)
            base_snap = os.path.join(exports_dir, f"bench_{scenario}_{mode}_s{seed}_step_{step:04d}")
            grid.export_snapshot(base_snap)
            with open(f"{base_snap}.json", "r", encoding="utf-8") as sf:
                meta = json.load(sf)
            meta["step"] = step
            meta["scenario"] = scenario
            meta["mode"] = mode
            meta["seed"] = seed
            meta["coverage_pct"] = round(cov_pct, 2)
            with open(f"{base_snap}.json", "w", encoding="utf-8") as sf:
                json.dump(meta, sf, indent=2)

        if steps_to_target is None and cov_pct >= target_coverage_pct:
            steps_to_target = step

        commands, _ = planner.compute_commands(grid, poses, active_mask=active_mask)

        for i in range(num_robots):
            if not active_mask[i]:
                continue
            v_lin, w_ang = float(commands[i, 0]), float(commands[i, 1])
            yaw = float(poses[i, 2])
            nx = float(poses[i, 0]) + v_lin * np.cos(yaw) * dt
            ny = float(poses[i, 1]) + v_lin * np.sin(yaw) * dt
            nx_c = float(np.clip(nx, -limit, limit))
            ny_c = float(np.clip(ny, -limit, limit))
            total_path_m += float(np.hypot(nx_c - float(poses[i, 0]), ny_c - float(poses[i, 1])))
            poses[i, 0] = nx_c
            poses[i, 1] = ny_c
            poses[i, 2] = float((yaw + w_ang * dt + np.pi) % (2.0 * np.pi) - np.pi)

        if steps_to_target is not None:
            break

    elapsed_s = time.perf_counter() - t0
    discovered_cells = int(np.sum(grid.discovered_mask))
    total_hits = int(np.sum(grid.hit_counts))
    overlap_ratio = round(float(total_hits / max(1, discovered_cells)), 2)

    return {
        "scenario": scenario,
        "mode": mode,
        "seed": seed,
        "backend": grid._device,
        "grid_cells": f"{grid.config.num_cells}x{grid.config.num_cells}",
        "target_coverage_pct": target_coverage_pct,
        "final_step": final_step,
        "steps_to_95": steps_to_95,
        "steps_to_99": steps_to_99,
        "steps_to_target": steps_to_target,
        "final_coverage_pct": round(grid.coverage_ratio() * 100.0, 2),
        "active_robots_end": int(np.sum(active_mask)),
        "total_path_m": round(total_path_m, 2),
        "mean_revisit_hits": overlap_ratio,
        "elapsed_s": round(elapsed_s, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SWARM-X Multi-Scenario & Multi-Seed Fault Benchmark")
    parser.add_argument("--scenario", type=str, default="open_multi_box", choices=["open_multi_box", "rooms_and_chokes"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101])
    parser.add_argument("--target", type=float, default=99.5)
    parser.add_argument("--save-interval", type=int, default=0)
    args = parser.parse_args()

    modes = ["baseline", "permanent_fault", "fault_and_recover", "cascading_fault"]
    all_results: List[Dict[str, object]] = []

    print(
        f"\n=== SWARM-X Benchmark | scenario={args.scenario} | seeds={args.seeds} | target={args.target:.1f}% ==="
    )
    for mode in modes:
        mode_runs = [
            run_fault_trial(
                mode=mode,
                scenario=args.scenario,
                target_coverage_pct=args.target,
                seed=s,
                save_interval_steps=args.save_interval,
            )
            for s in args.seeds
        ]
        all_results.extend(mode_runs)
        steps_list = [r["steps_to_target"] for r in mode_runs if r["steps_to_target"] is not None]
        mean_steps = f"{np.mean(steps_list):.1f}" if steps_list else "N/A"
        std_steps = f"{np.std(steps_list):.1f}" if len(steps_list) > 1 else "0.0"
        mean_path = np.mean([r["total_path_m"] for r in mode_runs])
        mean_hits = np.mean([r["mean_revisit_hits"] for r in mode_runs])
        print(
            f"  {mode:18s} | backend={mode_runs[0]['backend']:4s} | "
            f"steps={mean_steps}±{std_steps} | path={mean_path:6.1f}m | revisit={mean_hits:4.2f}x"
        )

    out_dir = r"C:\isaacsim\swarm-x\exports"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "fault_tolerance_benchmark.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()