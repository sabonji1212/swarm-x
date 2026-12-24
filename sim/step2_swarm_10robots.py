import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = r"C:\isaacsim\swarm-x"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from isaacsim import SimulationApp  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SWARM-X 10-Robot Isaac Sim 6.2.0 Runner")
    parser.add_argument(
        "--scenario",
        type=str,
        default="rooms_and_chokes",
        choices=["open_multi_box", "rooms_and_chokes"],
    )
    parser.add_argument("--sim-rate", type=float, default=20.0)
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--half-size", type=float, default=4.0)
    parser.add_argument("--resolution", type=float, default=0.05)
    parser.add_argument("--comms-radius", type=float, default=2.5)
    parser.add_argument("--bridge-url", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--headless", action="store_true")
    return parser.parse_args()


ARGS = parse_args()
simulation_app = SimulationApp({"headless": bool(ARGS.headless)})

import omni.usd  # noqa: E402
from pxr import Gf, Vt  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.api.objects import DynamicCuboid, VisualCuboid  # noqa: E402
from isaacsim.util.debug_draw import _debug_draw  # noqa: E402

from ai.frontier_swarm import FrontierRepulsionSwarm, SwarmPlannerConfig  # noqa: E402
from benchmarks.arena_scenarios import (  # noqa: E402
    dynamic_obstacle_center,
    get_static_boxes,
    simulate_scenario_rays,
)
from mapping.occupancy_grid_2d import (  # noqa: E402
    DiscoveredOccupancyGrid2D,
    GridConfig,
    SEMANTIC_DYNAMIC_OBSTACLE,
)

COLOR_ACTIVE = np.array([0.22, 0.74, 0.97], dtype=np.float32)
COLOR_FAULT = np.array([0.98, 0.25, 0.35], dtype=np.float32)


def post_json(url: str, payload: Dict[str, object], timeout: float = 0.35) -> Optional[Dict[str, object]]:
    try:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None


def fetch_control_state(bridge_url: str) -> Optional[Dict[str, object]]:
    try:
        req = urllib.request.Request(f"{bridge_url.rstrip('/')}/api/state", method="GET")
        with urllib.request.urlopen(req, timeout=0.35) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else None
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None


def set_rover_color(rover_obj: DynamicCuboid, prim_path: str, rgb: np.ndarray) -> None:
    try:
        mat = rover_obj.get_applied_visual_material()
        if mat is not None:
            mat.set_color(rgb)
            return
    except Exception:
        pass
    try:
        stage = omni.usd.get_context().get_stage()
        if stage is not None:
            prim = stage.GetPrimAtPath(prim_path)
            if prim and prim.IsValid():
                attr = prim.GetAttribute("primvars:displayColor")
                if attr and attr.IsValid():
                    attr.Set(Vt.Vec3fArray([Gf.Vec3f(float(rgb[0]), float(rgb[1]), float(rgb[2]))]))
    except Exception:
        pass


def compute_peer_comms_stats(
    poses: np.ndarray,
    active_mask: np.ndarray,
    grid: DiscoveredOccupancyGrid2D,
    comms_radius_m: float,
) -> Tuple[int, float]:
    """Compute active peer links within comms_radius_m and mean rover coverage estimate."""
    active_ids = [i for i in range(len(active_mask)) if bool(active_mask[i])]
    links = 0
    for i_idx in range(len(active_ids)):
        i = active_ids[i_idx]
        for j_idx in range(i_idx + 1, len(active_ids)):
            j = active_ids[j_idx]
            d = math.hypot(float(poses[i, 0] - poses[j, 0]), float(poses[i, 1] - poses[j, 1]))
            if d <= comms_radius_m:
                links += 1

    global_cov_pct = float(grid.coverage_ratio()) * 100.0
    if not active_ids:
        return links, 0.0
    connectivity_factor = min(1.0, 0.72 + 0.04 * float(links))
    mean_rover_cov_pct = min(global_cov_pct, global_cov_pct * connectivity_factor)
    return links, round(mean_rover_cov_pct, 2)


def draw_obstacle_prediction_overlay(
    draw_iface,
    dyn_xy: Tuple[float, float],
    pred_pts: List[Tuple[float, float, float]],
    trail_pts: List[Tuple[float, float]],
    poses: np.ndarray,
    active_mask: np.ndarray,
    comms_radius_m: float,
) -> None:
    """Render dynamic-obstacle trail, predicted lookahead points, and active comms mesh links in Isaac Sim."""
    if draw_iface is None:
        return
    try:
        draw_iface.clear_lines()
        draw_iface.clear_points()

        z_plane = 0.28
        line_starts: List[Tuple[float, float, float]] = []
        line_ends: List[Tuple[float, float, float]] = []
        line_colors: List[Tuple[float, float, float, float]] = []
        line_widths: List[float] = []

        if len(trail_pts) >= 2:
            for k in range(len(trail_pts) - 1):
                line_starts.append((float(trail_pts[k][0]), float(trail_pts[k][1]), z_plane))
                line_ends.append((float(trail_pts[k + 1][0]), float(trail_pts[k + 1][1]), z_plane))
                line_colors.append((1.0, 0.65, 0.1, 0.85))
                line_widths.append(2.5)

        if pred_pts:
            chain = [(float(dyn_xy[0]), float(dyn_xy[1]), z_plane)] + [
                (float(px), float(py), z_plane) for (px, py, _) in pred_pts
            ]
            for k in range(len(chain) - 1):
                line_starts.append(chain[k])
                line_ends.append(chain[k + 1])
                line_colors.append((1.0, 0.25, 0.25, 0.95))
                line_widths.append(3.5)

            fut_pts = [(float(px), float(py), z_plane) for (px, py, _) in pred_pts]
            fut_colors = [(1.0, 0.85, 0.15, 0.95)] * len(fut_pts)
            fut_sizes = [10.0] * len(fut_pts)
            draw_iface.draw_points(fut_pts, fut_colors, fut_sizes)

        active_ids = [i for i in range(len(active_mask)) if bool(active_mask[i])]
        for i_idx in range(len(active_ids)):
            i = active_ids[i_idx]
            for j_idx in range(i_idx + 1, len(active_ids)):
                j = active_ids[j_idx]
                if math.hypot(float(poses[i, 0] - poses[j, 0]), float(poses[i, 1] - poses[j, 1])) <= comms_radius_m:
                    line_starts.append((float(poses[i, 0]), float(poses[i, 1]), 0.26))
                    line_ends.append((float(poses[j, 0]), float(poses[j, 1]), 0.26))
                    line_colors.append((0.22, 0.82, 0.98, 0.78))
                    line_widths.append(2.0)

        if line_starts:
            draw_iface.draw_lines(line_starts, line_ends, line_colors, line_widths)
    except Exception:
        pass


def build_arena_prims(
    world: World,
    scenario: str,
    half_size_m: float,
) -> Tuple[List[VisualCuboid], DynamicCuboid, List[DynamicCuboid]]:
    """Spawn rooms_and_chokes or open_multi_box walls, doorways, dynamic obstacle, and 10 rovers."""
    world.scene.add_default_ground_plane()
    wall_prims: List[VisualCuboid] = []

    wall_height = 0.65
    wall_z = wall_height * 0.5
    wall_thick = 0.16
    arena_span = 2.0 * half_size_m

    perimeter_specs = [
        ("/World/Arena/WallNorth", (0.0, half_size_m, wall_z), (arena_span + wall_thick, wall_thick, wall_height)),
        ("/World/Arena/WallSouth", (0.0, -half_size_m, wall_z), (arena_span + wall_thick, wall_thick, wall_height)),
        ("/World/Arena/WallEast", (half_size_m, 0.0, wall_z), (wall_thick, arena_span + wall_thick, wall_height)),
        ("/World/Arena/WallWest", (-half_size_m, 0.0, wall_z), (wall_thick, arena_span + wall_thick, wall_height)),
    ]
    for path, pos, scale in perimeter_specs:
        wall_prims.append(
            world.scene.add(
                VisualCuboid(
                    prim_path=path,
                    name=path.split("/")[-1],
                    position=np.array(pos, dtype=np.float32),
                    scale=np.array(scale, dtype=np.float32),
                    color=np.array([0.22, 0.28, 0.38], dtype=np.float32),
                )
            )
        )

    boxes = get_static_boxes(scenario)
    for idx, (bx, by, bhw, _) in enumerate(boxes):
        side = max(0.08, 2.0 * float(bhw))
        color = (
            np.array([0.85, 0.46, 0.14], dtype=np.float32)
            if scenario == "rooms_and_chokes"
            else np.array([0.75, 0.55, 0.20], dtype=np.float32)
        )
        wall_prims.append(
            world.scene.add(
                VisualCuboid(
                    prim_path=f"/World/Arena/ScenarioBox_{idx:02d}",
                    name=f"ScenarioBox_{idx:02d}",
                    position=np.array([float(bx), float(by), wall_z], dtype=np.float32),
                    scale=np.array([side, side, wall_height], dtype=np.float32),
                    color=color,
                )
            )
        )

    init_dyn_xy = dynamic_obstacle_center(0, scenario=scenario)
    dyn_prim = world.scene.add(
        DynamicCuboid(
            prim_path="/World/Arena/DynamicObstacle",
            name="DynamicObstacle",
            position=np.array([init_dyn_xy[0], init_dyn_xy[1], 0.25], dtype=np.float32),
            scale=np.array([0.50, 0.50, 0.50], dtype=np.float32),
            color=np.array([0.95, 0.25, 0.25], dtype=np.float32),
        )
    )

    num_robots = 10
    angles = np.linspace(0.0, 2.0 * np.pi, num_robots, endpoint=False)
    rovers: List[DynamicCuboid] = []
    for i in range(num_robots):
        rx = -1.5 + 0.65 * math.cos(float(angles[i]))
        ry = 0.65 * math.sin(float(angles[i]))
        rovers.append(
            world.scene.add(
                DynamicCuboid(
                    prim_path=f"/World/Swarm/Rover_{i:02d}",
                    name=f"Rover_{i:02d}",
                    position=np.array([rx, ry, 0.14], dtype=np.float32),
                    scale=np.array([0.28, 0.22, 0.18], dtype=np.float32),
                    color=COLOR_ACTIVE,
                )
            )
        )

    return wall_prims, dyn_prim, rovers


def unstuck_stalled_rovers(
    planner: FrontierRepulsionSwarm,
    poses: np.ndarray,
    active_mask: np.ndarray,
    checkpoint_xy: np.ndarray,
    step: int,
    check_interval: int = 25,
    min_progress_m: float = 0.12,
) -> None:
    """Clear stale targets/paths for active rovers that barely moved over check_interval steps."""
    if step % check_interval != 0:
        return
    for i in range(len(active_mask)):
        if not active_mask[i]:
            checkpoint_xy[i] = poses[i, :2]
            continue
        moved = float(np.linalg.norm(poses[i, :2] - checkpoint_xy[i]))
        if moved < min_progress_m and planner.current_targets[i] is not None:
            planner.current_targets[i] = None
            planner.current_paths[i] = []
        checkpoint_xy[i] = poses[i, :2]


def main() -> None:
    num_robots = 10
    dt = 1.0 / max(1.0, float(ARGS.sim_rate))
    half_size_m = float(ARGS.half_size)

    world = World(stage_units_in_meters=1.0, physics_dt=dt, rendering_dt=dt)
    _, dyn_prim, rovers = build_arena_prims(world, scenario=ARGS.scenario, half_size_m=half_size_m)
    world.reset()

    draw_iface = None
    if not ARGS.headless:
        try:
            draw_iface = _debug_draw.acquire_debug_draw_interface()
        except Exception:
            draw_iface = None

    grid = DiscoveredOccupancyGrid2D(
        GridConfig(
            half_size_m=half_size_m,
            resolution_m=float(ARGS.resolution),
            max_range_m=3.0,
            ray_step_m=0.05,
        ),
        use_gpu="auto",
        expected_rays_per_step=num_robots * 72,
        seed=42,
    )

    is_chokes = ARGS.scenario == "rooms_and_chokes"
    planner = FrontierRepulsionSwarm(
        SwarmPlannerConfig(
            num_robots=num_robots,
            arena_half_size_m=half_size_m,
            min_target_separation_m=0.90 if is_chokes else 1.00,
            max_target_distance_m=3.80 if is_chokes else 3.60,
            max_linear_speed=0.52,
            max_angular_speed=1.75,
            robot_repulsion_radius_m=0.52 if is_chokes else 0.70,
            robot_repulsion_gain=0.30 if is_chokes else 0.45,
            astar_inflation_cells=1 if is_chokes else 2,
            astar_max_expansions=4500 if is_chokes else 4000,
            waypoint_reach_m=0.36 if is_chokes else 0.28,
            use_astar=True,
        )
    )

    angles = np.linspace(0.0, 2.0 * np.pi, num_robots, endpoint=False)
    poses = np.zeros((num_robots, 3), dtype=np.float32)
    poses[:, 0] = -1.5 + 0.65 * np.cos(angles)
    poses[:, 1] = 0.65 * np.sin(angles)
    poses[:, 2] = angles

    checkpoint_xy = poses[:, :2].copy()
    active_mask = np.ones(num_robots, dtype=bool)
    prev_visual_active = np.ones(num_robots, dtype=bool)
    battery_pct = np.full(num_robots, 100.0, dtype=np.float32)
    dyn_trail: List[Tuple[float, float]] = []
    paused = False
    step = 0
    limit = half_size_m - 0.35

    print(f"[SWARM-X] Started Isaac Sim 6.2.0 runner | scenario={ARGS.scenario} | backend={grid._device}")

    while simulation_app.is_running() and step < int(ARGS.max_steps):
        loop_start = time.perf_counter()

        if paused or step == 0:
            remote_state = fetch_control_state(ARGS.bridge_url)
            if isinstance(remote_state, dict):
                if "running" in remote_state:
                    paused = not bool(remote_state["running"])
                elif "paused" in remote_state:
                    paused = bool(remote_state["paused"])
                remote_robots = remote_state.get("robots")
                if isinstance(remote_robots, list) and len(remote_robots) == num_robots:
                    for idx, r_info in enumerate(remote_robots):
                        if isinstance(r_info, dict) and "active" in r_info:
                            active_mask[idx] = bool(r_info["active"])

        for i in range(num_robots):
            if bool(active_mask[i]) != bool(prev_visual_active[i]):
                set_rover_color(
                    rovers[i],
                    f"/World/Swarm/Rover_{i:02d}",
                    COLOR_ACTIVE if active_mask[i] else COLOR_FAULT,
                )
                prev_visual_active[i] = bool(active_mask[i])

        if not paused:
            step += 1
            grid.clear_dynamic_obstacles()

            dyn_xy = dynamic_obstacle_center(step, scenario=ARGS.scenario)
            dyn_prim.set_world_pose(position=np.array([dyn_xy[0], dyn_xy[1], 0.25], dtype=np.float32))
            dyn_trail.append((float(dyn_xy[0]), float(dyn_xy[1])))
            dyn_trail = dyn_trail[-25:]

            scans = []
            for i in range(num_robots):
                if not active_mask[i]:
                    continue
                rel_ang, dists, sems = simulate_scenario_rays(
                    poses[i, :2],
                    float(poses[i, 2]),
                    dyn_center_xy=dyn_xy,
                    scenario=ARGS.scenario,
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
            for sx, sy, shw, sem_code in get_static_boxes(ARGS.scenario):
                grid.mark_box_occupied((sx, sy), shw, semantic_code=sem_code)
            grid.mark_box_occupied(dyn_xy, 0.25, semantic_code=SEMANTIC_DYNAMIC_OBSTACLE)

            unstuck_stalled_rovers(
                planner,
                poses,
                active_mask,
                checkpoint_xy,
                step=step,
                check_interval=25,
                min_progress_m=0.12,
            )

            commands, info = planner.compute_commands(
                grid,
                poses,
                active_mask=active_mask,
                dyn_obstacle_xy=dyn_xy,
                dt=dt,
            )
            targets = info.get("targets", [None] * num_robots)

            planner.update_dynamic_obstacle_estimate(dyn_xy, dt=dt)
            draw_obstacle_prediction_overlay(
                draw_iface,
                dyn_xy=(float(dyn_xy[0]), float(dyn_xy[1])),
                pred_pts=planner.predicted_obstacle_points(dt=dt),
                trail_pts=dyn_trail,
                poses=poses,
                active_mask=active_mask,
                comms_radius_m=float(ARGS.comms_radius),
            )

            zero_vel = np.zeros(3, dtype=np.float32)
            slip_ratios = np.zeros(num_robots, dtype=np.float32)
            stalled_flags = np.zeros(num_robots, dtype=bool)
            grid_occ_np = grid.grid.detach().cpu().numpy() if hasattr(grid.grid, "detach") else np.asarray(grid.grid)
            gh, gw = grid_occ_np.shape[:2]
            for i in range(num_robots):
                if not active_mask[i]:
                    try:
                        rovers[i].set_linear_velocity(zero_vel)
                        rovers[i].set_angular_velocity(zero_vel)
                    except Exception:
                        pass
                    rovers[i].set_world_pose(
                        position=np.array([float(poses[i, 0]), float(poses[i, 1]), 0.14], dtype=np.float32)
                    )
                    continue
                v_lin = float(commands[i, 0])
                w_ang = float(commands[i, 1])
                yaw = float(poses[i, 2])

                # PhysX rubble traction damping & wheel-slip model
                rc = grid.world_to_grid(float(poses[i, 0]), float(poses[i, 1]))
                r_drag = 0.0
                if rc is not None:
                    r0, c0 = rc
                    r_lo, r_hi = max(0, r0 - 2), min(gh, r0 + 3)
                    c_lo, c_hi = max(0, c0 - 2), min(gw, c0 + 3)
                    patch = grid_occ_np[r_lo:r_hi, c_lo:c_hi]
                    if patch.size > 0:
                        r_drag = float(np.mean(patch == 1))
                # Heavy Medic units (indices 6,7) experience stronger debris drag than agile Scouts
                class_drag_mult = 1.35 if i in (6, 7) else (0.85 if i in (0, 1, 2, 3) else 1.0)
                slip = min(0.55, r_drag * 1.45 * class_drag_mult + 0.04 * abs(w_ang))
                slip_ratios[i] = slip
                eff_v = v_lin * (1.0 - slip)
                if abs(v_lin) > 0.18 and abs(eff_v) < 0.07:
                    stalled_flags[i] = True

                nx = float(np.clip(float(poses[i, 0]) + eff_v * math.cos(yaw) * dt, -limit, limit))
                ny = float(np.clip(float(poses[i, 1]) + eff_v * math.sin(yaw) * dt, -limit, limit))
                nyaw = float((yaw + w_ang * (1.0 - 0.35 * slip) * dt + math.pi) % (2.0 * math.pi) - math.pi)
                poses[i, 0] = nx
                poses[i, 1] = ny
                poses[i, 2] = nyaw
                battery_pct[i] = max(0.0, float(battery_pct[i]) - (0.015 + 0.012 * slip) * abs(v_lin))

                rovers[i].set_world_pose(position=np.array([nx, ny, 0.14], dtype=np.float32))

            world.step(render=not bool(ARGS.headless))

            masked_grid, _ = grid.get_discovered_view()
            comms_links, mean_rover_cov_pct = compute_peer_comms_stats(
                poses,
                active_mask,
                grid,
                comms_radius_m=float(ARGS.comms_radius),
            )
            cov_pct = round(float(grid.coverage_ratio()) * 100.0, 2)

            robot_payload = []
            for i in range(num_robots):
                t_val = targets[i] if i < len(targets) else None
                robot_payload.append(
                    {
                        "id": i,
                        "name": f"Rover_{i:02d}",
                        "active": bool(active_mask[i]),
                        "battery_pct": round(float(battery_pct[i]), 1),
                        "x": round(float(poses[i, 0]), 3),
                        "y": round(float(poses[i, 1]), 3),
                        "yaw": round(float(poses[i, 2]), 3),
                        "v_lin": round(float(commands[i, 0]), 3) if active_mask[i] else 0.0,
                        "w_ang": round(float(commands[i, 1]), 3) if active_mask[i] else 0.0,
                        "wheel_slip": round(float(slip_ratios[i]), 3),
                        "stalled": bool(stalled_flags[i]),
                        "target": t_val,
                    }
                )

            telem_resp = post_json(
                f"{ARGS.bridge_url.rstrip('/')}/api/telemetry",
                {
                    "step": step,
                    "scenario": ARGS.scenario,
                    "coverage": cov_pct,
                    "mean_rover_coverage_pct": mean_rover_cov_pct,
                    "comms_links": comms_links,
                    "comms_radius_m": float(ARGS.comms_radius),
                    "device": grid._device,
                    "half_size_m": half_size_m,
                    "num_cells": int(masked_grid.shape[0]),
                    "grid": masked_grid.tolist(),
                    "robots": robot_payload,
                },
            )
            if isinstance(telem_resp, dict):
                if "running" in telem_resp:
                    paused = not bool(telem_resp["running"])
                resp_mask = telem_resp.get("active_mask")
                if isinstance(resp_mask, list) and len(resp_mask) == num_robots:
                    for idx, val in enumerate(resp_mask):
                        active_mask[idx] = bool(val)
                        if bool(active_mask[idx]) != bool(prev_visual_active[idx]):
                            set_rover_color(
                                rovers[idx],
                                f"/World/Swarm/Rover_{idx:02d}",
                                COLOR_ACTIVE if active_mask[idx] else COLOR_FAULT,
                            )
                            prev_visual_active[idx] = bool(active_mask[idx])
        else:
            zero_vel = np.zeros(3, dtype=np.float32)
            for i in range(num_robots):
                try:
                    rovers[i].set_linear_velocity(zero_vel)
                    rovers[i].set_angular_velocity(zero_vel)
                except Exception:
                    pass
            world.step(render=not bool(ARGS.headless))

        elapsed = time.perf_counter() - loop_start
        sleep_s = max(0.0, dt - elapsed)
        if sleep_s > 0.0:
            time.sleep(sleep_s)

    simulation_app.close()


if __name__ == "__main__":
    main()
