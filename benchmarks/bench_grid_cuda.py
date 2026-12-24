import time
import numpy as np

from mapping.occupancy_grid_2d import (
    DiscoveredOccupancyGrid2D,
    GridConfig,
    SEMANTIC_STATIC_OBSTACLE,
    SEMANTIC_WALL,
)


def run_benchmark(
    use_gpu: bool,
    half_size_m: float = 4.0,
    resolution_m: float = 0.10,
    max_range_m: float = 3.0,
    num_rays: int = 36,
    num_robots: int = 10,
    steps: int = 100,
) -> dict:
    cfg = GridConfig(
        half_size_m=half_size_m,
        resolution_m=resolution_m,
        max_range_m=max_range_m,
    )
    grid = DiscoveredOccupancyGrid2D(cfg, use_gpu=use_gpu)

    rel_angles = np.linspace(-np.pi, np.pi, num_rays, endpoint=False, dtype=np.float32)
    dists = np.full(num_rays, max_range_m * 0.75, dtype=np.float32)
    dists[:: max(1, num_rays // 4)] = max_range_m * 0.45
    sems = np.zeros(num_rays, dtype=np.uint8)
    sems[:: max(1, num_rays // 4)] = SEMANTIC_WALL
    sems[1 :: max(1, num_rays // 2)] = SEMANTIC_STATIC_OBSTACLE

    angles = np.linspace(0.0, 2.0 * np.pi, num_robots, endpoint=False)
    poses = np.zeros((num_robots, 3), dtype=np.float32)
    poses[:, 0] = -0.2 * half_size_m + 0.15 * half_size_m * np.cos(angles)
    poses[:, 1] = 0.15 * half_size_m * np.sin(angles)
    poses[:, 2] = angles

    # Warmup
    for _ in range(3):
        scans = [
            ((float(poses[i, 0]), float(poses[i, 1])), float(poses[i, 2]), rel_angles, dists, sems)
            for i in range(num_robots)
        ]
        grid.update_from_rays_batch(scans)
    grid.get_discovered_view()

    if grid._torch is not None and grid._device == "cuda":
        grid._torch.cuda.synchronize()

    t0 = time.perf_counter()
    for s in range(steps):
        scans = [
            ((float(poses[i, 0]), float(poses[i, 1])), float(poses[i, 2]) + 0.05 * s, rel_angles, dists, sems)
            for i in range(num_robots)
        ]
        grid.update_from_rays_batch(scans)

    if grid._torch is not None and grid._device == "cuda":
        grid._torch.cuda.synchronize()

    elapsed = time.perf_counter() - t0
    return {
        "backend": grid._device.upper(),
        "grid_n": cfg.num_cells,
        "ms_per_step": (elapsed / steps) * 1000.0,
        "steps_per_sec": steps / elapsed,
    }


def main() -> None:
    scenarios = [
        ("8m arena | 0.10m | 36 rays", dict(half_size_m=4.0, resolution_m=0.10, max_range_m=3.0, num_rays=36, steps=100)),
        ("8m arena | 0.02m | 180 rays", dict(half_size_m=4.0, resolution_m=0.02, max_range_m=3.5, num_rays=180, steps=50)),
        ("20m arena | 0.05m | 360 rays", dict(half_size_m=10.0, resolution_m=0.05, max_range_m=6.0, num_rays=360, steps=50)),
    ]

    for label, kw in scenarios:
        cpu = run_benchmark(use_gpu=False, **kw)
        cuda = run_benchmark(use_gpu=True, **kw)
        ratio = cpu["ms_per_step"] / cuda["ms_per_step"] if cuda["ms_per_step"] > 0 else 0.0
        print(f"\n--- {label} ({cuda['grid_n']}x{cuda['grid_n']} cells, 10 robots) ---")
        print(f"  CPU : {cpu['ms_per_step']:6.2f} ms/step ({cpu['steps_per_sec']:5.1f} steps/s)")
        print(f"  CUDA: {cuda['ms_per_step']:6.2f} ms/step ({cuda['steps_per_sec']:5.1f} steps/s)")
        print(f"  CPU / CUDA speedup ratio: {ratio:.2f}x ({'CUDA faster' if ratio > 1.0 else 'CPU faster'})")


if __name__ == "__main__":
    main()