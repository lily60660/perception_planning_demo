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

import numpy as np

from src.astar import astar_search
from src.grid_map import (
    FREE,
    OCCUPIED,
    UNKNOWN,
    GridMap,
    build_trinary_grid_from_laserscan,
    inflate_obstacles,
    make_planning_grid_from_trinary,
)
from src.lidar_sim import LidarConfig, polar_to_points, simulate_laserscan
from src.visualize import plot_ray_tracing_stage4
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
    ray_step = 0.05
    treat_unknown_as_obstacle = False
    robot_pose = (start_world[0], start_world[1], 0.0)

    lidar_config = LidarConfig(
        angle_min=-math.pi,
        angle_max=math.pi,
        angle_increment=math.radians(1.0),
        range_min=0.1,
        range_max=15.0,
        noise_std=0.0,
        robot_pose=robot_pose,
        ray_step=ray_step,
    )

    angles, ranges, _ = simulate_laserscan(obstacles=obstacles, lidar_config=lidar_config)
    hit_points = polar_to_points(
        angles=angles,
        ranges=ranges,
        robot_pose=robot_pose,
        range_max=lidar_config.range_max,
    )

    trinary_grid = build_trinary_grid_from_laserscan(
        angles=angles,
        ranges=ranges,
        robot_pose=robot_pose,
        world_bounds=world_bounds,
        resolution=resolution,
        range_max=lidar_config.range_max,
        ray_step=ray_step,
    )

    planning_grid = make_planning_grid_from_trinary(
        trinary_grid,
        treat_unknown_as_obstacle=treat_unknown_as_obstacle,
    )
    inflated_planning_grid = inflate_obstacles(
        planning_grid,
        inflation_radius_m=inflation_radius_m,
        resolution=resolution,
    )

    grid_map = GridMap(world_bounds=world_bounds, resolution=resolution)
    start_grid = grid_map.world_to_grid(*start_world)
    goal_grid = grid_map.world_to_grid(*goal_world)

    path_in_grid = astar_search(inflated_planning_grid, start_grid, goal_grid)
    path_in_world = grid_path_to_world_path(grid_map, path_in_grid)
    path_length_m = compute_path_length_m(path_in_world)

    conservative_grid = make_planning_grid_from_trinary(
        trinary_grid,
        treat_unknown_as_obstacle=True,
    )
    inflated_conservative_grid = inflate_obstacles(
        conservative_grid,
        inflation_radius_m=inflation_radius_m,
        resolution=resolution,
    )
    conservative_path = astar_search(inflated_conservative_grid, start_grid, goal_grid)

    output_path = Path(__file__).resolve().parent / "outputs" / "stage4_ray_tracing_unknown_grid.png"
    plot_ray_tracing_stage4(
        world_bounds=world_bounds,
        resolution=resolution,
        obstacles=obstacles,
        lidar_pose=robot_pose,
        angles=angles,
        ranges=ranges,
        range_max=lidar_config.range_max,
        hit_points=hit_points,
        trinary_grid=trinary_grid,
        inflated_planning_grid=inflated_planning_grid,
        treat_unknown_as_obstacle=treat_unknown_as_obstacle,
        start_world=start_world,
        goal_world=goal_world,
        path_in_world=path_in_world,
        output_path=output_path,
    )

    unknown_count = int(np.count_nonzero(trinary_grid == UNKNOWN))
    free_count = int(np.count_nonzero(trinary_grid == FREE))
    occupied_count = int(np.count_nonzero(trinary_grid == OCCUPIED))
    path_found = bool(path_in_grid)

    print(f"lidar angle count: {len(angles)}")
    print(f"number of hit points: {len(hit_points)}")
    print(f"trinary grid shape: {trinary_grid.shape}")
    print(f"number of unknown cells: {unknown_count}")
    print(f"number of free cells: {free_count}")
    print(f"number of occupied cells: {occupied_count}")
    print(f"unknown strategy: treat_unknown_as_obstacle={treat_unknown_as_obstacle}")
    print(f"path found: {'yes' if path_found else 'no'}")
    print(f"path length (m): {path_length_m:.2f}")
    print(f"comparison conservative strategy (treat_unknown_as_obstacle=True): {'yes' if conservative_path else 'no'}")
    print(f"output image path: {output_path}")

    if not path_found:
        print("No valid path found. Try adjusting the unknown handling or obstacle inflation radius.")


if __name__ == "__main__":
    main()
