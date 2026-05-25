from __future__ import annotations

import csv
import math
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Use a writable temp cache directory so matplotlib does not warn on systems
# where the default config path is read-only.
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "perception_planning_demo_matplotlib"),
)

import numpy as np

from src.astar import astar_search, astar_search_with_costmap
from src.evaluation import count_trinary_cells, evaluate_path_safety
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
from src.visualize import plot_weight_sweep_metrics, plot_weight_sweep_paths
from src.world import create_demo_world

Point2D = Tuple[float, float]
Pose2D = Tuple[float, float, float]
GridIndex = Tuple[int, int]

CSV_FIELDNAMES = [
    "method",
    "cost_weight",
    "path_found",
    "path_length_m",
    "min_obstacle_distance_m",
    "mean_obstacle_distance_m",
    "mean_cost",
    "max_cost",
    "total_risk_cost",
    "num_points",
]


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


def metrics_to_row(
    method: str,
    cost_weight: Optional[float],
    metrics: Dict[str, object],
) -> Dict[str, object]:
    """Convert planner metrics into a CSV-friendly row."""
    return {
        "method": method,
        "cost_weight": cost_weight,
        "path_found": bool(metrics["path_found"]),
        "path_length_m": metrics["path_length_m"],
        "min_obstacle_distance_m": metrics["min_obstacle_distance_m"],
        "mean_obstacle_distance_m": metrics["mean_obstacle_distance_m"],
        "mean_cost": metrics["mean_cost"],
        "max_cost": metrics["max_cost"],
        "total_risk_cost": metrics["total_risk_cost"],
        "num_points": int(metrics["num_points"]),
    }


def write_metrics_csv(rows: Sequence[Dict[str, object]], output_path: Path) -> None:
    """Write planner metrics into a simple CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _format_metric_value(value: object, precision: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{precision}f}"
    return str(value)


def print_metrics_table(rows: Sequence[Dict[str, object]]) -> None:
    """Print a compact terminal comparison table."""
    print(
        f"{'method':<12}"
        f"{'weight':>8}"
        f"{'found':>8}"
        f"{'length':>10}"
        f"{'min_dist':>11}"
        f"{'mean_dist':>11}"
        f"{'mean_cost':>11}"
        f"{'max_cost':>10}"
        f"{'total_risk':>12}"
        f"{'points':>8}"
    )
    for row in rows:
        weight_text = "-" if row["cost_weight"] is None else f"{float(row['cost_weight']):.1f}"
        print(
            f"{str(row['method']):<12}"
            f"{weight_text:>8}"
            f"{_format_metric_value(row['path_found'], precision=0):>8}"
            f"{_format_metric_value(row['path_length_m']):>10}"
            f"{_format_metric_value(row['min_obstacle_distance_m']):>11}"
            f"{_format_metric_value(row['mean_obstacle_distance_m']):>11}"
            f"{_format_metric_value(row['mean_cost']):>11}"
            f"{_format_metric_value(row['max_cost']):>10}"
            f"{_format_metric_value(row['total_risk_cost']):>12}"
            f"{_format_metric_value(row['num_points'], precision=0):>8}"
        )


def main() -> None:
    world_bounds, start_world, goal_world, obstacles = create_demo_world()

    resolution = 0.2
    ray_step = 0.05
    treat_unknown_as_obstacle = False
    hard_inflation_radius_m = 0.2
    cost_inflation_radius_m = 1.2
    lethal_radius_m = 0.2
    range_max = 15.0
    cost_weights = [0.0, 2.0, 5.0, 10.0, 20.0]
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
    normal_metrics = evaluate_path_safety(
        normal_path_in_grid,
        distance_field=distance_field,
        costmap=costmap,
        resolution=resolution,
    )

    rows: List[Dict[str, object]] = [metrics_to_row("normal", None, normal_metrics)]
    sweep_metric_rows: List[Dict[str, object]] = []
    cost_aware_paths_by_weight: List[Tuple[float, Sequence[Point2D]]] = []

    for cost_weight in cost_weights:
        path_in_grid = astar_search_with_costmap(
            obstacle_grid=inflated_obstacle_grid,
            costmap=costmap,
            start=start_grid,
            goal=goal_grid,
            cost_weight=cost_weight,
        )
        path_in_world = grid_path_to_world_path(grid_map, path_in_grid)
        path_metrics = evaluate_path_safety(
            path_in_grid,
            distance_field=distance_field,
            costmap=costmap,
            resolution=resolution,
        )

        metric_row = metrics_to_row("cost-aware", cost_weight, path_metrics)
        rows.append(metric_row)
        sweep_metric_rows.append(metric_row)
        cost_aware_paths_by_weight.append((cost_weight, path_in_world))

    output_dir = Path(__file__).resolve().parent / "outputs"
    csv_output_path = output_dir / "stage6_weight_sweep_metrics.csv"
    paths_image_output_path = output_dir / "stage6_weight_sweep_paths.png"
    metrics_image_output_path = output_dir / "stage6_weight_sweep_metrics.png"

    write_metrics_csv(rows, csv_output_path)
    plot_weight_sweep_paths(
        world_bounds=world_bounds,
        resolution=resolution,
        binary_obstacle_grid=binary_obstacle_grid,
        costmap=costmap,
        start_world=start_world,
        goal_world=goal_world,
        normal_path_in_world=normal_path_in_world,
        cost_aware_paths_by_weight=cost_aware_paths_by_weight,
        output_path=paths_image_output_path,
    )
    plot_weight_sweep_metrics(
        normal_metrics=normal_metrics,
        sweep_metrics=sweep_metric_rows,
        output_path=metrics_image_output_path,
    )

    unknown_count, free_count, occupied_count = count_trinary_cells(global_trinary_grid)
    print(f"final global unknown/free/occupied cell counts: {unknown_count}/{free_count}/{occupied_count}")
    print(f"costmap min/max: {float(np.min(costmap)):.2f} / {float(np.max(costmap)):.2f}")
    print("normal A* metrics:")
    print(
        "  "
        f"path_found={_format_metric_value(normal_metrics['path_found'], precision=0)}, "
        f"path_length_m={_format_metric_value(normal_metrics['path_length_m'])}, "
        f"min_obstacle_distance_m={_format_metric_value(normal_metrics['min_obstacle_distance_m'])}, "
        f"mean_obstacle_distance_m={_format_metric_value(normal_metrics['mean_obstacle_distance_m'])}, "
        f"mean_cost={_format_metric_value(normal_metrics['mean_cost'])}, "
        f"max_cost={_format_metric_value(normal_metrics['max_cost'])}, "
        f"total_risk_cost={_format_metric_value(normal_metrics['total_risk_cost'])}"
    )
    print("weight sweep metrics:")
    print_metrics_table(rows)
    print(f"output csv path: {csv_output_path}")
    print(f"output image path: {paths_image_output_path}")
    print(f"output image path: {metrics_image_output_path}")

    if not bool(normal_metrics["path_found"]) or not all(bool(row["path_found"]) for row in sweep_metric_rows):
        print("At least one planner did not find a path. The CSV still records the available results.")


if __name__ == "__main__":
    main()
