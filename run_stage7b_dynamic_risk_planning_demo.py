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

import numpy as np

from src.astar import astar_search, astar_search_with_costmap
from src.dynamic_obstacles import (
    build_dynamic_risk_field,
    create_demo_dynamic_scene,
    evaluate_dynamic_obstacles,
    predict_linear_motion,
)
from src.evaluation import compute_grid_path_length_m
from src.grid_map import (
    UNKNOWN,
    GridMap,
    build_costmap_from_distance,
    build_trinary_grid_from_laserscan,
    compute_distance_field,
    inflate_obstacles,
    make_planning_grid_from_trinary,
    merge_trinary_grids,
)
from src.lidar_sim import LidarConfig, simulate_laserscan
from src.visualize import plot_dynamic_risk_planning_stage7b
from src.world import create_demo_world

Point2D = Tuple[float, float]
Pose2D = Tuple[float, float, float]
GridIndex = Tuple[int, int]


def create_demo_robot_poses() -> List[Pose2D]:
    """Reuse the same known trajectory as Stage 5/6 for stable comparison."""
    return [
        (1.0, 1.0, 0.0),
        (2.8, 3.2, 0.3),
        (3.0, 7.0, 0.6),
        (6.8, 10.0, 0.5),
        (11.2, 11.2, 0.4),
        (14.0, 16.0, 0.3),
        (17.0, 17.0, 0.0),
    ]


def grid_path_to_world_path(grid_map: GridMap, path_in_grid: Sequence[GridIndex]) -> List[Point2D]:
    """Convert a grid-cell path into world-coordinate waypoints."""
    return [grid_map.grid_to_world(row, col) for row, col in path_in_grid]


def _format_metric(value: float) -> str:
    if np.isinf(value):
        return "inf"
    return f"{float(value):.3f}"


def print_dynamic_risk_table(results: List[Dict[str, object]]) -> None:
    """Print a compact CPA/TCPA risk summary table."""
    print(
        f"{'id':>4}"
        f"{'name':>22}"
        f"{'curr_dist':>12}"
        f"{'cpa_dist':>11}"
        f"{'tcpa':>10}"
        f"{'clearance':>12}"
        f"{'risk':>10}"
        f"{'score':>8}"
    )
    for result in results:
        print(
            f"{int(result['id']):>4}"
            f"{str(result['name']):>22}"
            f"{_format_metric(float(result['current_distance'])):>12}"
            f"{_format_metric(float(result['cpa_distance'])):>11}"
            f"{_format_metric(float(result['tcpa'])):>10}"
            f"{_format_metric(float(result['clearance'])):>12}"
            f"{str(result['risk_level']):>10}"
            f"{float(result['risk_score']):>8.2f}"
        )


def main() -> None:
    world_bounds, start_world, goal_world, obstacles = create_demo_world()

    resolution = 0.2
    ray_step = 0.05
    treat_unknown_as_obstacle = False
    hard_inflation_radius_m = 0.2
    static_inflation_radius_m = 1.2
    lethal_radius_m = 0.2
    range_max = 15.0
    cost_weight = 10.0
    robot_poses = create_demo_robot_poses()

    safe_distance = 2.0
    warning_time = 15.0
    dynamic_risk_radius_m = 2.5
    dynamic_decay_radius_m = 8.5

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

    obstacle_grid = make_planning_grid_from_trinary(
        global_trinary_grid,
        treat_unknown_as_obstacle=treat_unknown_as_obstacle,
    )
    distance_field = compute_distance_field(obstacle_grid, resolution=resolution)
    static_costmap = build_costmap_from_distance(
        distance_field,
        inflation_radius_m=static_inflation_radius_m,
        lethal_radius_m=lethal_radius_m,
    )
    inflated_obstacle_grid = inflate_obstacles(
        obstacle_grid,
        inflation_radius_m=hard_inflation_radius_m,
        resolution=resolution,
    )

    ego, dynamic_obstacles, time_horizon, dt = create_demo_dynamic_scene()
    _, ego_trajectory = predict_linear_motion(ego, time_horizon=time_horizon, dt=dt)
    obstacle_trajectories = {
        int(obstacle.id): predict_linear_motion(obstacle, time_horizon=time_horizon, dt=dt)[1]
        for obstacle in dynamic_obstacles
    }
    dynamic_results = evaluate_dynamic_obstacles(
        ego=ego,
        obstacles=dynamic_obstacles,
        safe_distance=safe_distance,
        warning_time=warning_time,
    )
    dynamic_risk_field = build_dynamic_risk_field(
        dynamic_results=dynamic_results,
        obstacles=dynamic_obstacles,
        world_bounds=world_bounds,
        resolution=resolution,
        time_horizon=time_horizon,
        dt=dt,
        risk_radius_m=dynamic_risk_radius_m,
        decay_radius_m=dynamic_decay_radius_m,
    )
    combined_costmap = np.maximum(static_costmap, dynamic_risk_field)

    start_grid = grid_map.world_to_grid(*start_world)
    goal_grid = grid_map.world_to_grid(*goal_world)

    normal_path_in_grid = astar_search(inflated_obstacle_grid, start_grid, goal_grid)
    static_cost_aware_path_in_grid = astar_search_with_costmap(
        obstacle_grid=inflated_obstacle_grid,
        costmap=static_costmap,
        start=start_grid,
        goal=goal_grid,
        cost_weight=cost_weight,
    )
    dynamic_cost_aware_path_in_grid = astar_search_with_costmap(
        obstacle_grid=inflated_obstacle_grid,
        costmap=combined_costmap,
        start=start_grid,
        goal=goal_grid,
        cost_weight=cost_weight,
    )

    normal_path_in_world = grid_path_to_world_path(grid_map, normal_path_in_grid)
    static_cost_aware_path_in_world = grid_path_to_world_path(grid_map, static_cost_aware_path_in_grid)
    dynamic_cost_aware_path_in_world = grid_path_to_world_path(grid_map, dynamic_cost_aware_path_in_grid)

    normal_path_length_m = compute_grid_path_length_m(normal_path_in_grid, resolution)
    static_cost_aware_path_length_m = compute_grid_path_length_m(static_cost_aware_path_in_grid, resolution)
    dynamic_cost_aware_path_length_m = compute_grid_path_length_m(dynamic_cost_aware_path_in_grid, resolution)

    output_path = Path(__file__).resolve().parent / "outputs" / "stage7b_dynamic_risk_planning.png"
    plot_dynamic_risk_planning_stage7b(
        world_bounds=world_bounds,
        resolution=resolution,
        ego=ego,
        ego_trajectory=ego_trajectory,
        obstacles=dynamic_obstacles,
        obstacle_trajectories=obstacle_trajectories,
        evaluation_results=dynamic_results,
        dynamic_risk_field=dynamic_risk_field,
        static_costmap=static_costmap,
        combined_costmap=combined_costmap,
        inflated_obstacle_grid=inflated_obstacle_grid,
        start_world=start_world,
        goal_world=goal_world,
        normal_path_in_world=normal_path_in_world,
        static_cost_aware_path_in_world=static_cost_aware_path_in_world,
        dynamic_cost_aware_path_in_world=dynamic_cost_aware_path_in_world,
        output_path=output_path,
    )

    print(f"static costmap min/max: {float(np.min(static_costmap)):.2f} / {float(np.max(static_costmap)):.2f}")
    print(f"dynamic risk field min/max: {float(np.min(dynamic_risk_field)):.2f} / {float(np.max(dynamic_risk_field)):.2f}")
    print(f"combined costmap min/max: {float(np.min(combined_costmap)):.2f} / {float(np.max(combined_costmap)):.2f}")
    print("dynamic obstacle risk assessment:")
    print_dynamic_risk_table(dynamic_results)
    print(f"normal A* path found: {'yes' if normal_path_in_grid else 'no'}")
    print(f"normal A* path length (m): {normal_path_length_m:.3f}")
    print(f"static cost-aware A* path found: {'yes' if static_cost_aware_path_in_grid else 'no'}")
    print(f"static cost-aware A* path length (m): {static_cost_aware_path_length_m:.3f}")
    print(f"dynamic cost-aware A* path found: {'yes' if dynamic_cost_aware_path_in_grid else 'no'}")
    print(f"dynamic cost-aware A* path length (m): {dynamic_cost_aware_path_length_m:.3f}")
    print(f"output image path: {output_path}")

    if not normal_path_in_grid or not static_cost_aware_path_in_grid or not dynamic_cost_aware_path_in_grid:
        print("At least one planner did not find a path. Try adjusting dynamic risk radii or cost weight.")


if __name__ == "__main__":
    main()
