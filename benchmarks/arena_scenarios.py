from typing import List, Tuple

import numpy as np

from mapping.occupancy_grid_2d import SEMANTIC_DYNAMIC_OBSTACLE, SEMANTIC_STATIC_OBSTACLE, SEMANTIC_WALL

# Tuple format: (x_center, y_center, half_width_m, semantic_code)
ObstacleBox = Tuple[float, float, float, int]


def dynamic_obstacle_center(step: int, scenario: str = "open_multi_box") -> Tuple[float, float]:
    """Oscillating obstacle trajectory tailored to the selected arena layout."""
    if scenario == "rooms_and_chokes":
        x = 0.0 + 0.65 * float(np.sin(0.025 * step))
        y = 0.0 + 0.65 * float(np.cos(0.025 * step))
        return (x, y)
    x = 0.6 + 1.1 * float(np.sin(0.03 * step))
    y = 1.6 * float(np.cos(0.02 * step))
    return (x, y)


def get_static_boxes(scenario: str = "open_multi_box") -> List[ObstacleBox]:
    """Return static wall/partition/obstacle boxes for the chosen scenario."""
    if scenario == "rooms_and_chokes":
        # Interior dividing walls with doorways/chokes in an 8m x 8m arena
        boxes: List[ObstacleBox] = []
        # Vertical divider at x = -0.5 with gap around y in [-0.7, 0.7]
        for y in np.linspace(-3.3, -1.0, 12):
            boxes.append((-0.5, float(y), 0.18, SEMANTIC_STATIC_OBSTACLE))
        for y in np.linspace(1.0, 3.3, 12):
            boxes.append((-0.5, float(y), 0.18, SEMANTIC_STATIC_OBSTACLE))

        # Horizontal divider at y = 1.2 with choke gap around x in [0.8, 2.0]
        for x in np.linspace(-0.2, 0.5, 4):
            boxes.append((float(x), 1.2, 0.18, SEMANTIC_STATIC_OBSTACLE))
        for x in np.linspace(2.3, 3.4, 6):
            boxes.append((float(x), 1.2, 0.18, SEMANTIC_STATIC_OBSTACLE))

        # Pocket obstacle in lower-right room
        boxes.append((1.8, -1.6, 0.28, SEMANTIC_STATIC_OBSTACLE))
        return boxes

    return [
        (-1.4, 1.5, 0.25, SEMANTIC_STATIC_OBSTACLE),
        (0.0, 0.2, 0.25, SEMANTIC_STATIC_OBSTACLE),
        (1.8, -0.4, 0.25, SEMANTIC_STATIC_OBSTACLE),
        (-1.2, -1.8, 0.25, SEMANTIC_STATIC_OBSTACLE),
    ]


def simulate_scenario_rays(
    robot_xy: np.ndarray,
    yaw_rad: float,
    dyn_center_xy: Tuple[float, float],
    scenario: str = "open_multi_box",
    dyn_half_w: float = 0.25,
    half_size_m: float = 4.0,
    max_range_m: float = 3.0,
    num_rays: int = 72,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cast 2D rays against perimeter walls, scenario boxes, and the dynamic obstacle."""
    rel_angles = np.linspace(-np.pi, np.pi, num_rays, endpoint=False, dtype=np.float32)
    world_angles = rel_angles + float(yaw_rad)
    dists = np.full(num_rays, max_range_m, dtype=np.float32)
    semantics = np.zeros(num_rays, dtype=np.uint8)

    rx, ry = float(robot_xy[0]), float(robot_xy[1])
    dx_c, dy_c = float(dyn_center_xy[0]), float(dyn_center_xy[1])
    static_boxes = get_static_boxes(scenario)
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
            if abs(px - dx_c) <= dyn_half_w and abs(py - dy_c) <= dyn_half_w:
                dists[idx] = r
                semantics[idx] = SEMANTIC_DYNAMIC_OBSTACLE
                break
            hit_static = False
            for sx, sy, shw, sem_code in static_boxes:
                if abs(px - sx) <= shw and abs(py - sy) <= shw:
                    dists[idx] = r
                    semantics[idx] = sem_code
                    hit_static = True
                    break
            if hit_static:
                break
            r += step

    return rel_angles, dists, semantics