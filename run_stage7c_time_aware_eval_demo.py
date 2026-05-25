from __future__ import annotations

import csv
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
    DynamicObstacle,
    build_dynamic_risk_field,
    create_demo_dynamic_scene,
    evaluate_dynamic_obstacles,
    predict_linear_motion,
)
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
from src.trajectory_eval import (
    compute_world_path_length_m,
    evaluate_path_dynamic_risk,
    path_grid_to_world,
    time_parameterize_path,
)
from src.visualize import plot_time_aware_eval_stage7c
from src.world import create_demo_world

Pose2D = Tuple[float, float, float]

CSV_FIELDNAMES = [
    "method",
    "path_found",
    "path_length_m",
    "path_duration_s",
    "min_dynamic_distance_m",
    "min_clearance_m",
    "time_at_min_clearance_s",
    "obstacle_id_at_min_clearance",
    "num_clearance_violations",
    "num_warning_violations",
    "mean_clearance_m",
]


def create_demo_robot_poses() -> List[Pose2D]:
    """Reuse the same known trajectory as Stage 5/6/7B for stable comparison."""
    return [
        (1.0, 1.0, 0.0),
        (2.8, 3.2, 0.3),
        (3.0, 7.0, 0.6),
        (6.8, 10.0, 0.5),
        (11.2, 11.2, 0.4),
        (14.0, 16.0, 0.3),
        (17.0, 17.0, 0.0),
    ]


def _format_metric(value: object, precision: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if np.isinf(float(value)):
            return "inf"
        return f"{float(value):.{precision}f}"
    return str(value)


def print_dynamic_obstacle_summary(dynamic_obstacles: Sequence[DynamicObstacle]) -> None:
    """Print a concise summary of dynamic obstacle states."""
    print("dynamic obstacle list summary:")
    for obstacle in dynamic_obstacles:
        print(
            "  "
            f"id={obstacle.id}, name={obstacle.name}, "
            f"pos=({obstacle.x:.2f}, {obstacle.y:.2f}) m, "
            f"vel=({obstacle.vx:.2f}, {obstacle.vy:.2f}) m/s, "
            f"radius={obstacle.radius:.2f} m"
        )


def print_time_aware_metrics_table(rows: Sequence[Dict[str, object]]) -> None:
    """Print a compact table of dynamic safety metrics."""
    print(
        f"{'method':<16}"
        f"{'found':>8}"
        f"{'length':>10}"
        f"{'duration':>11}"
        f"{'min_clear':>12}"
        f"{'t_min':>10}"
        f"{'obs_id':>8}"
        f"{'collision_pts':>15}"
        f"{'warning_pts':>13}"
    )
    for row in rows:
        print(
            f"{str(row['method']):<16}"
            f"{_format_metric(row['path_found'], precision=0):>8}"
            f"{_format_metric(row['path_length_m']):>10}"
            f"{_format_metric(row['path_duration_s']):>11}"
            f"{_format_metric(row['min_clearance_m']):>12}"
            f"{_format_metric(row['time_at_min_clearance_s']):>10}"
            f"{_format_metric(row['obstacle_id_at_min_clearance'], precision=0):>8}"
            f"{_format_metric(row['num_clearance_violations'], precision=0):>15}"
            f"{_format_metric(row['num_warning_violations'], precision=0):>13}"
        )


def write_metrics_csv(rows: Sequence[Dict[str, object]], output_path: Path) -> None:
    """Write Stage 7C time-aware metrics to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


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
    ego_speed_mps = 1.5
    warning_clearance_m = 1.0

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

    planning_specs = [
        {
            "method": "normal",
            "label": "Normal A*",
            "color": "black",
            "path_in_grid": astar_search(inflated_obstacle_grid, start_grid, goal_grid),
        },
        {
            "method": "static_cost",
            "label": "Static Cost-Aware",
            "color": "goldenrod",
            "path_in_grid": astar_search_with_costmap(
                obstacle_grid=inflated_obstacle_grid,
                costmap=static_costmap,
                start=start_grid,
                goal=goal_grid,
                cost_weight=cost_weight,
            ),
        },
        {
            "method": "dynamic_cost",
            "label": "Dynamic Cost-Aware",
            "color": "deepskyblue",
            "path_in_grid": astar_search_with_costmap(
                obstacle_grid=inflated_obstacle_grid,
                costmap=combined_costmap,
                start=start_grid,
                goal=goal_grid,
                cost_weight=cost_weight,
            ),
        },
    ]

    output_rows: List[Dict[str, object]] = []
    path_evaluations: List[Dict[str, object]] = []

    for spec in planning_specs:
        path_in_grid = spec["path_in_grid"]
        world_path = path_grid_to_world(path_in_grid, grid_map=grid_map)
        times, ego_traj = time_parameterize_path(world_path, ego_speed_mps=ego_speed_mps)
        dynamic_metrics, per_obstacle_results = evaluate_path_dynamic_risk(
            ego_traj=ego_traj,
            times=times,
            ego_radius=ego.radius,
            dynamic_obstacles=dynamic_obstacles,
            warning_clearance_m=warning_clearance_m,
        )

        path_found = bool(path_in_grid)
        path_length_m = None if not path_found else compute_world_path_length_m(world_path)
        row = {
            "method": spec["method"],
            "path_found": path_found,
            "path_length_m": path_length_m,
            "path_duration_s": dynamic_metrics["path_duration_s"],
            "min_dynamic_distance_m": dynamic_metrics["min_dynamic_distance_m"],
            "min_clearance_m": dynamic_metrics["min_clearance_m"],
            "time_at_min_clearance_s": dynamic_metrics["time_at_min_clearance_s"],
            "obstacle_id_at_min_clearance": dynamic_metrics["obstacle_id_at_min_clearance"],
            "num_clearance_violations": dynamic_metrics["num_clearance_violations"],
            "num_warning_violations": dynamic_metrics["num_warning_violations"],
            "mean_clearance_m": dynamic_metrics["mean_clearance_m"],
        }
        output_rows.append(row)
        path_evaluations.append(
            {
                "method": spec["method"],
                "label": spec["label"],
                "color": spec["color"],
                "world_path": world_path,
                "times": times,
                "ego_traj": ego_traj,
                "metrics": dynamic_metrics,
                "per_obstacle_results": per_obstacle_results,
            }
        )

    output_dir = Path(__file__).resolve().parent / "outputs"
    csv_output_path = output_dir / "stage7c_time_aware_metrics.csv"
    image_output_path = output_dir / "stage7c_time_aware_eval.png"

    write_metrics_csv(output_rows, csv_output_path)
    plot_time_aware_eval_stage7c(
        world_bounds=world_bounds,
        start_world=start_world,
        goal_world=goal_world,
        dynamic_obstacles=dynamic_obstacles,
        obstacle_trajectories=obstacle_trajectories,
        path_evaluations=path_evaluations,
        output_path=image_output_path,
    )

    print(f"ego_speed_mps: {ego_speed_mps:.2f}")
    print_dynamic_obstacle_summary(dynamic_obstacles)
    print("time-aware dynamic safety metrics:")
    print_time_aware_metrics_table(output_rows)
    print(f"output csv path: {csv_output_path}")
    print(f"output image path: {image_output_path}")


if __name__ == "__main__":
    main()
