import numpy as np
from ai.frontier_swarm import FrontierRepulsionSwarm, SwarmPlannerConfig
from mapping.occupancy_grid_2d import (
    DiscoveredOccupancyGrid2D,
    GridConfig,
    SEMANTIC_STATIC_OBSTACLE,
    SEMANTIC_WALL,
)


def simulate_2d_rays(
    robot_xy: np.ndarray,
    yaw_rad: float,
    half_size_m: float = 4.0,
    obstacle_center_xy: np.ndarray = np.array([1.8, 0.0], dtype=np.float32),
    obstacle_half_w: float = 0.25,
    max_range_m: float = 3.0,
    num_rays: int = 36,
):
    """Simple raycaster against arena walls and central box obstacle for testing."""
    rel_angles = np.linspace(-np.pi, np.pi, num_rays, endpoint=False, dtype=np.float32)
    world_angles = rel_angles + yaw_rad
    dists = np.full(num_rays, max_range_m, dtype=np.float32)
    semantics = np.zeros(num_rays, dtype=np.uint8)

    rx, ry = float(robot_xy[0]), float(robot_xy[1])
    step = 0.05

    for idx, ang in enumerate(world_angles):
        dx, dy = float(np.cos(ang)), float(np.sin(ang))
        r = step
        while r <= max_range_m:
            px, py = rx + r * dx, ry + r * dy
            if abs(px) >= half_size_m or abs(py) >= half_size_m:
                dists[idx] = r
                semantics[idx] = SEMANTIC_WALL
                break
            if (
                abs(px - obstacle_center_xy[0]) <= obstacle_half_w
                and abs(py - obstacle_center_xy[1]) <= obstacle_half_w
            ):
                dists[idx] = r
                semantics[idx] = SEMANTIC_STATIC_OBSTACLE
                break
            r += step

    return rel_angles, dists, semantics


def main() -> None:
    num_robots = 10
    half_size_m = 4.0
    dt = 1.0 / 30.0

    grid = DiscoveredOccupancyGrid2D(
        GridConfig(half_size_m=half_size_m, resolution_m=0.10, max_range_m=3.0),
        use_gpu=True,
    )
    planner = FrontierRepulsionSwarm(
        SwarmPlannerConfig(
            num_robots=num_robots,
            arena_half_size_m=half_size_m,
            min_target_separation_m=0.90,
            max_linear_speed=0.45,
            max_angular_speed=1.40,
        )
    )

    # Spawn 10 robots in a clean ring around (-1.5, 0.0) inside [-3.5, 3.5]
    angles = np.linspace(0.0, 2.0 * np.pi, num_robots, endpoint=False)
    poses = np.zeros((num_robots, 3), dtype=np.float32)
    poses[:, 0] = -1.5 + 0.8 * np.cos(angles)
    poses[:, 1] = 0.8 * np.sin(angles)
    poses[:, 2] = angles

    for step in range(300):
        # 1. Update discovered grid from all 10 robots' sensors
        for i in range(num_robots):
            rel_ang, dists, sems = simulate_2d_rays(poses[i, :2], float(poses[i, 2]), half_size_m=half_size_m)
            grid.update_from_rays(
                robot_xy=(float(poses[i, 0]), float(poses[i, 1])),
                yaw_rad=float(poses[i, 2]),
                ray_angles_rel=rel_ang,
                ray_distances=dists,
                hit_semantics=sems,
            )

        # 2. Compute [v_lin, w_ang] for each robot from discovered frontiers + repulsion
        commands, info = planner.compute_commands(grid, poses)

        # 3. Advance unicycle poses and clamp inside arena bounds
        for i in range(num_robots):
            v_lin, w_ang = float(commands[i, 0]), float(commands[i, 1])
            yaw = float(poses[i, 2])
            nx = float(poses[i, 0]) + v_lin * np.cos(yaw) * dt
            ny = float(poses[i, 1]) + v_lin * np.sin(yaw) * dt
            poses[i, 0] = np.clip(nx, -3.7, 3.7)
            poses[i, 1] = np.clip(ny, -3.7, 3.7)
            poses[i, 2] = (yaw + w_ang * dt + np.pi) % (2.0 * np.pi) - np.pi

        if step % 60 == 0 or step == 299:
            active_targets = sum(1 for t in info["targets"] if t is not None)
            print(
                f"step={step:3d} | coverage={grid.coverage_ratio() * 100:5.1f}% | "
                f"assigned_targets={active_targets}/{num_robots} | "
                f"robot0_cmd=({commands[0, 0]:.2f} m/s, {commands[0, 1]:.2f} rad/s)"
            )

    npz_path, json_path = grid.export_snapshot(r"C:\isaacsim\swarm-x\exports\frontier_demo")
    print(f"Saved snapshot: {npz_path} and {json_path}")


if __name__ == "__main__":
    main()