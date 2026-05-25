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

from src.astar import astar_search, astar_search_with_costmap
from src.grid_map import (
    FREE,
    OCCUPIED,
    UNKNOWN,
    GridMap,
    build_costmap_from_distance,
    build_trinary_grid_from_laserscan,
    compute_distance_field,
    inflate_obstacles,
    make_planning_grid_from_trinary,
    merge_trinary_grids,
)
from src.lidar_sim import LidarConfig, polar_to_points, simulate_laserscan
from src.visualize import plot_costmap_stage6
from src.world import create_demo_world

Point2D = Tuple[float, float]
Pose2D = Tuple[float, float, float]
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


def count_trinary_cells(trinary_grid: np.ndarray) -> Tuple[int, int, int]:
    """Return counts for unknown, free, and occupied cells."""
    unknown_count = int(np.count_nonzero(trinary_grid == UNKNOWN))
    free_count = int(np.count_nonzero(trinary_grid == FREE))
    occupied_count = int(np.count_nonzero(trinary_grid == OCCUPIED))
    return unknown_count, free_count, occupied_count


def create_demo_robot_poses() -> List[Pose2D]:
    """Reuse the same known trajectory as Stage 5 for a stable comparison."""
    return [
        (1.0, 1.0, 0.0),
        (2.8, 3.2, 0.3),
        (3.0, 7.0, 0.6),
        (6.8, 10.0, 0.5),
        (11.2, 11.2, 0.4),
        (14.0, 16.0, 0.3),
        (17.0, 17.0, 0.0),
    ]


def main() -> None:
    world_bounds, start_world, goal_world, obstacles = create_demo_world()

    resolution = 0.2
    ray_step = 0.05
    treat_unknown_as_obstacle = False
    hard_inflation_radius_m = 0.2
    cost_inflation_radius_m = 1.2
    lethal_radius_m = 0.2
    cost_weight = 10.0
    range_max = 15.0
    robot_poses = create_demo_robot_poses()

    grid_map = GridMap(world_bounds=world_bounds, resolution=resolution)
    global_trinary_grid = np.full(grid_map.shape, UNKNOWN, dtype=np.int8)

    for robot_pose in robot_poses:
        lidar_config = LidarConfig(
            angle_min=-math.pi,
            angle_max=math.pi,
            angle_increment=math.radians(1.0),
            range_min=0.1,
            range_max=range_max,
            noise_std=0.0,
            robot_pose=robot_pose,
            ray_step=ray_step,
        )

        angles, ranges, _ = simulate_laserscan(obstacles=obstacles, lidar_config=lidar_config)
        local_trinary_grid = build_trinary_grid_from_laserscan(
            angles=angles,
            ranges=ranges,
            robot_pose=robot_pose,
            world_bounds=world_bounds,
            resolution=resolution,
            range_max=range_max,
            ray_step=ray_step,
        )
        global_trinary_grid = merge_trinary_grids(global_trinary_grid, local_trinary_grid)

    binary_obstacle_grid = make_planning_grid_from_trinary(
        global_trinary_grid,
        treat_unknown_as_obstacle=treat_unknown_as_obstacle,
    )
    distance_field = compute_distance_field(binary_obstacle_grid, resolution=resolution)
    costmap = build_costmap_from_distance(
        distance_field,
        inflation_radius_m=cost_inflation_radius_m,
        lethal_radius_m=lethal_radius_m,
    )
    inflated_obstacle_grid = inflate_obstacles(
        binary_obstacle_grid,
        inflation_radius_m=hard_inflation_radius_m,
        resolution=resolution,
    )

    start_grid = grid_map.world_to_grid(*start_world)
    goal_grid = grid_map.world_to_grid(*goal_world)

    normal_path_in_grid = astar_search(inflated_obstacle_grid, start_grid, goal_grid)
    normal_path_in_world = grid_path_to_world_path(grid_map, normal_path_in_grid)
    normal_path_length_m = compute_path_length_m(normal_path_in_world)

    cost_aware_path_in_grid = astar_search_with_costmap(
        obstacle_grid=inflated_obstacle_grid,
        costmap=costmap,
        start=start_grid,
        goal=goal_grid,
        cost_weight=cost_weight,
    )
    cost_aware_path_in_world = grid_path_to_world_path(grid_map, cost_aware_path_in_grid)
    cost_aware_path_length_m = compute_path_length_m(cost_aware_path_in_world)

    output_path = Path(__file__).resolve().parent / "outputs" / "stage6_costmap_planning.png"
    plot_costmap_stage6(
        world_bounds=world_bounds,
        resolution=resolution,
        robot_poses=robot_poses,
        global_trinary_grid=global_trinary_grid,
        binary_obstacle_grid=binary_obstacle_grid,
        costmap=costmap,
        inflated_obstacle_grid=inflated_obstacle_grid,
        start_world=start_world,
        goal_world=goal_world,
        normal_path_in_world=normal_path_in_world,
        cost_aware_path_in_world=cost_aware_path_in_world,
        output_path=output_path,
    )

    unknown_count, free_count, occupied_count = count_trinary_cells(global_trinary_grid)
    print(f"final global unknown/free/occupied cell counts: {unknown_count}/{free_count}/{occupied_count}")
    print(f"costmap min/max: {float(np.min(costmap)):.2f} / {float(np.max(costmap)):.2f}")
    print(f"normal A* path found: {'yes' if normal_path_in_grid else 'no'}")
    print(f"normal A* path length (m): {normal_path_length_m:.2f}")
    print(f"cost-aware A* path found: {'yes' if cost_aware_path_in_grid else 'no'}")
    print(f"cost-aware A* path length (m): {cost_aware_path_length_m:.2f}")
    print(f"cost_weight: {cost_weight:.1f}")
    print(f"output image path: {output_path}")

    if not normal_path_in_grid or not cost_aware_path_in_grid:
        print("One of the planners did not find a path. Try adjusting inflation or cost parameters.")


if __name__ == "__main__":
    main()
