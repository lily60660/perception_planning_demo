from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import List, Sequence, Tuple

# Use a writable temp cache directory so matplotlib does not warn on systems
# where the default config path is read-only.
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "perception_planning_demo_matplotlib"),
)

from src.astar import astar_search
from src.grid_map import GridMap, build_grid_from_points, inflate_obstacles
from src.lidar_sim import LidarConfig, polar_to_points, simulate_laserscan
from src.visualize import plot_lidar_stage2
from src.world import create_demo_world

Point2D = Tuple[float, float]
GridIndex = Tuple[int, int]


def grid_path_to_world_path(grid_map: GridMap, path_in_grid: Sequence[GridIndex]) -> List[Point2D]:
    """Convert a grid-cell path into world-coordinate waypoints."""
    return [grid_map.grid_to_world(row, col) for row, col in path_in_grid]


def compute_path_length_m(path_in_world: Sequence[Point2D]) -> float:
    """Compute the path length in meters using consecutive waypoint distance."""
    if len(path_in_world) < 2:
        return 0.0

    total_length = 0.0
    for current_point, next_point in zip(path_in_world[:-1], path_in_world[1:]):
        total_length += math.hypot(next_point[0] - current_point[0], next_point[1] - current_point[1])
    return total_length


def main() -> None:
    world_bounds, start_world, goal_world, obstacles = create_demo_world()

    resolution = 0.2
    inflation_radius_m = 0.4
    robot_pose = (start_world[0], start_world[1], 0.0)

    lidar_config = LidarConfig(
        angle_min=-math.pi,
        angle_max=math.pi,
        angle_increment=math.radians(1.0),
        range_min=0.1,
        range_max=15.0,
        noise_std=0.0,
        robot_pose=robot_pose,
        ray_step=0.05,
    )

    angles, ranges, _ = simulate_laserscan(obstacles=obstacles, lidar_config=lidar_config)
    perceived_points = polar_to_points(
        angles=angles,
        ranges=ranges,
        robot_pose=robot_pose,
        range_max=lidar_config.range_max,
    )

    occupancy_grid = build_grid_from_points(
        points=perceived_points,
        world_bounds=world_bounds,
        resolution=resolution,
    )
    inflated_grid = inflate_obstacles(
        occupancy_grid,
        inflation_radius_m=inflation_radius_m,
        resolution=resolution,
    )

    grid_map = GridMap(world_bounds=world_bounds, resolution=resolution)
    start_grid = grid_map.world_to_grid(*start_world)
    goal_grid = grid_map.world_to_grid(*goal_world)

    path_in_grid = astar_search(inflated_grid, start_grid, goal_grid)
    path_in_world = grid_path_to_world_path(grid_map, path_in_grid)
    path_length_m = compute_path_length_m(path_in_world)

    output_path = Path(__file__).resolve().parent / "outputs" / "stage2_lidar_to_astar.png"
    plot_lidar_stage2(
        world_bounds=world_bounds,
        resolution=resolution,
        obstacles=obstacles,
        lidar_pose=robot_pose,
        angles=angles,
        ranges=ranges,
        range_max=lidar_config.range_max,
        hit_points=perceived_points,
        occupancy_grid=occupancy_grid,
        inflated_grid=inflated_grid,
        start_world=start_world,
        goal_world=goal_world,
        path_in_world=path_in_world,
        output_path=output_path,
    )

    path_found = bool(path_in_grid)
    print(f"lidar angle count: {len(angles)}")
    print(f"range_min / range_max: {lidar_config.range_min:.2f} / {lidar_config.range_max:.2f}")
    print(f"number of hit points: {len(perceived_points)}")
    print(f"grid shape: {occupancy_grid.shape}")
    print(f"path found: {'yes' if path_found else 'no'}")
    print(f"path length (m): {path_length_m:.2f}")
    print(f"output image path: {output_path}")

    if not path_found:
        print("No valid path found. Try adjusting the LiDAR sampling or obstacle inflation radius.")


if __name__ == "__main__":
    main()
