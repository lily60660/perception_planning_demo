from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

# Use a writable temp cache directory so matplotlib does not warn on systems
# where the default config path is read-only.
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "perception_planning_demo_matplotlib"),
)

from src.astar import astar_search
from src.clustering import cluster_points_euclidean, extract_obstacles_from_clusters
from src.grid_map import GridMap, build_grid_from_points, inflate_obstacles
from src.lidar_sim import LidarConfig, polar_to_points, simulate_laserscan
from src.visualize import plot_lidar_clustering_stage3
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


def print_obstacle_list(obstacles: Sequence[Dict[str, object]]) -> None:
    """Print the extracted obstacle summaries in a readable form."""
    print("obstacle list:")
    for obstacle in obstacles:
        obstacle_id = int(obstacle["id"])
        num_points = int(obstacle["num_points"])
        center_x = float(obstacle["center_x"])
        center_y = float(obstacle["center_y"])
        min_x = float(obstacle["min_x"])
        min_y = float(obstacle["min_y"])
        max_x = float(obstacle["max_x"])
        max_y = float(obstacle["max_y"])
        radius = float(obstacle["radius"])
        print(
            f"  - id={obstacle_id}, "
            f"num_points={num_points}, "
            f"center=({center_x:.2f}, {center_y:.2f}), "
            f"bbox=({min_x:.2f}, {min_y:.2f}) -> ({max_x:.2f}, {max_y:.2f}), "
            f"radius={radius:.2f}"
        )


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
    hit_points = polar_to_points(
        angles=angles,
        ranges=ranges,
        robot_pose=robot_pose,
        range_max=lidar_config.range_max,
    )

    clusters = cluster_points_euclidean(
        points=hit_points,
        distance_threshold=0.45,
        min_points=3,
    )
    perceived_obstacles = extract_obstacles_from_clusters(clusters)

    occupancy_grid = build_grid_from_points(
        points=hit_points,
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

    output_path = Path(__file__).resolve().parent / "outputs" / "stage3_lidar_clustering.png"
    plot_lidar_clustering_stage3(
        world_bounds=world_bounds,
        resolution=resolution,
        obstacles=obstacles,
        lidar_pose=robot_pose,
        hit_points=hit_points,
        clusters=clusters,
        perceived_obstacles=perceived_obstacles,
        occupancy_grid=occupancy_grid,
        inflated_grid=inflated_grid,
        start_world=start_world,
        goal_world=goal_world,
        path_in_world=path_in_world,
        output_path=output_path,
    )

    path_found = bool(path_in_grid)
    print(f"lidar angle count: {len(angles)}")
    print(f"number of hit points: {len(hit_points)}")
    print(f"number of clusters: {len(clusters)}")
    print_obstacle_list(perceived_obstacles)
    print(f"path found: {'yes' if path_found else 'no'}")
    print(f"path length (m): {path_length_m:.2f}")
    print(f"output image path: {output_path}")

    if not path_found:
        print("No valid path found. Try adjusting the clustering or obstacle inflation parameters.")


if __name__ == "__main__":
    main()
