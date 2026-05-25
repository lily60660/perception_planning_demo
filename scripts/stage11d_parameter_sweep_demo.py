from __future__ import annotations

import csv
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Sequence

# Use a writable temp cache directory so matplotlib does not warn on systems
# where the default config path is read-only.
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "perception_planning_demo_matplotlib"),
)

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.astar import astar_search, astar_search_with_costmap  # noqa: E402
from src.pointcloud_processing import (  # noqa: E402
    compute_bounding_boxes,
    crop_roi,
    euclidean_cluster,
    segment_water_or_ground,
    voxel_downsample,
)
from src.pointcloud_to_grid import (  # noqa: E402
    build_occupancy_grid_from_bboxes,
    build_planning_layers,
    compute_path_metrics,
    load_object_bboxes_csv,
    select_start_goal,
)


CSV_FIELDS = [
    "experiment_type",
    "inflation_radius",
    "cost_weight",
    "actual_goal_x",
    "actual_goal_y",
    "goal_was_fallback",
    "normal_success",
    "cost_aware_success",
    "normal_path_length",
    "cost_aware_path_length",
    "normal_min_obstacle_distance",
    "cost_aware_min_obstacle_distance",
    "normal_total_risk",
    "cost_aware_total_risk",
    "voxel_size",
    "cluster_tolerance",
    "raw_points",
    "roi_points",
    "downsampled_points",
    "obstacle_candidate_points",
    "cluster_count",
    "bbox_count",
    "largest_cluster_size",
    "smallest_cluster_size",
]


def _blank_row(experiment_type: str) -> Dict[str, object]:
    return {field: "" for field in CSV_FIELDS} | {"experiment_type": experiment_type}


def run_planning_sweep(
    object_list_path: Path,
    inflation_radius_list: Sequence[float],
    cost_weight_list: Sequence[float],
) -> List[Dict[str, object]]:
    bboxes = load_object_bboxes_csv(object_list_path)
    world_bounds = (-2.0, 20.0, -10.0, 10.0)
    resolution = 0.1
    costmap_radius = 1.8
    lethal_radius = 0.2
    start = (0.0, -8.0)
    default_goal = (18.0, 8.0)
    fallback_goal = (18.0, 7.2)

    rows: List[Dict[str, object]] = []
    for inflation_radius in inflation_radius_list:
        grid_map, occupancy_grid = build_occupancy_grid_from_bboxes(
            bboxes=bboxes,
            world_bounds=world_bounds,
            resolution=resolution,
        )
        inflated_grid, distance_field, costmap = build_planning_layers(
            occupancy_grid=occupancy_grid,
            resolution=resolution,
            inflation_radius=inflation_radius,
            costmap_radius=costmap_radius,
            lethal_radius=lethal_radius,
        )

        try:
            selection = select_start_goal(
                start=start,
                default_goal=default_goal,
                fallback_goal=fallback_goal,
                grid_map=grid_map,
                occupancy_grid=occupancy_grid,
                inflated_grid=inflated_grid,
            )
            start_grid = grid_map.world_to_grid(*selection.start)
            goal_grid = grid_map.world_to_grid(*selection.goal)
        except ValueError:
            selection = None
            start_grid = None
            goal_grid = None

        for cost_weight in cost_weight_list:
            row = _blank_row("planning_sweep")
            row["inflation_radius"] = inflation_radius
            row["cost_weight"] = cost_weight

            if selection is None or start_grid is None or goal_grid is None:
                row["goal_was_fallback"] = ""
                row["normal_success"] = False
                row["cost_aware_success"] = False
                rows.append(row)
                continue

            normal_path_grid = astar_search(inflated_grid, start_grid, goal_grid)
            cost_aware_path_grid = astar_search_with_costmap(
                obstacle_grid=inflated_grid,
                costmap=costmap,
                start=start_grid,
                goal=goal_grid,
                cost_weight=cost_weight,
            )
            normal_metrics = compute_path_metrics(
                planner_name="normal_astar",
                path_in_grid=normal_path_grid,
                grid_map=grid_map,
                distance_field=distance_field,
                costmap=costmap,
                selection=selection,
                resolution=resolution,
                inflation_radius=inflation_radius,
                cost_weight=cost_weight,
            )
            cost_aware_metrics = compute_path_metrics(
                planner_name="cost_aware_astar",
                path_in_grid=cost_aware_path_grid,
                grid_map=grid_map,
                distance_field=distance_field,
                costmap=costmap,
                selection=selection,
                resolution=resolution,
                inflation_radius=inflation_radius,
                cost_weight=cost_weight,
            )

            row["actual_goal_x"] = selection.goal[0]
            row["actual_goal_y"] = selection.goal[1]
            row["goal_was_fallback"] = selection.goal_was_fallback
            row["normal_success"] = normal_metrics.success
            row["cost_aware_success"] = cost_aware_metrics.success
            row["normal_path_length"] = _optional_float(normal_metrics.path_length)
            row["cost_aware_path_length"] = _optional_float(cost_aware_metrics.path_length)
            row["normal_min_obstacle_distance"] = _optional_float(normal_metrics.min_obstacle_distance)
            row["cost_aware_min_obstacle_distance"] = _optional_float(cost_aware_metrics.min_obstacle_distance)
            row["normal_total_risk"] = _optional_float(normal_metrics.total_risk_cost)
            row["cost_aware_total_risk"] = _optional_float(cost_aware_metrics.total_risk_cost)
            rows.append(row)

    return rows


def run_perception_sweep(
    pointcloud_path: Path,
    voxel_size_list: Sequence[float],
    cluster_tolerance_list: Sequence[float],
) -> List[Dict[str, object]]:
    if not pointcloud_path.exists():
        raise FileNotFoundError(f"Missing Stage 11A input: {pointcloud_path}")

    data = np.load(pointcloud_path, allow_pickle=False)
    points = np.asarray(data["points"], dtype=float)
    _ = json.loads(str(data["scene_config"]))

    x_range = (-1.0, 20.0)
    y_range = (-10.0, 10.0)
    z_range = (-0.5, 3.0)
    water_z = 0.0
    z_threshold = 0.15
    min_cluster_size = 20
    max_cluster_size = 5000

    rows: List[Dict[str, object]] = []
    roi_points = crop_roi(points, x_range=x_range, y_range=y_range, z_range=z_range)
    for voxel_size in voxel_size_list:
        downsampled_points = voxel_downsample(roi_points, voxel_size=voxel_size)
        _, obstacle_points = segment_water_or_ground(
            downsampled_points,
            water_z=water_z,
            z_threshold=z_threshold,
        )

        for cluster_tolerance in cluster_tolerance_list:
            clusters = euclidean_cluster(
                obstacle_points,
                cluster_tolerance=cluster_tolerance,
                min_cluster_size=min_cluster_size,
                max_cluster_size=max_cluster_size,
            )
            bboxes = compute_bounding_boxes(clusters)
            cluster_sizes = [cluster.shape[0] for cluster in clusters]

            row = _blank_row("perception_sweep")
            row["voxel_size"] = voxel_size
            row["cluster_tolerance"] = cluster_tolerance
            row["raw_points"] = points.shape[0]
            row["roi_points"] = roi_points.shape[0]
            row["downsampled_points"] = downsampled_points.shape[0]
            row["obstacle_candidate_points"] = obstacle_points.shape[0]
            row["cluster_count"] = len(clusters)
            row["bbox_count"] = len(bboxes)
            row["largest_cluster_size"] = max(cluster_sizes) if cluster_sizes else 0
            row["smallest_cluster_size"] = min(cluster_sizes) if cluster_sizes else 0
            rows.append(row)

    return rows


def _optional_float(value: float | None) -> float | str:
    if value is None:
        return ""
    return float(value)


def _as_float(row: Dict[str, object], key: str) -> float:
    value = row[key]
    if value == "":
        return math.nan
    return float(value)


def plot_planning_sweep(rows: Sequence[Dict[str, object]], output_path: Path) -> None:
    planning_rows = [row for row in rows if row["experiment_type"] == "planning_sweep"]
    inflation_values = sorted({float(row["inflation_radius"]) for row in planning_rows})
    cost_weight_values = sorted({float(row["cost_weight"]) for row in planning_rows})

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    metrics = [
        ("cost_aware_path_length", "Cost-Aware Path Length [m]"),
        ("cost_aware_min_obstacle_distance", "Cost-Aware Min Obstacle Distance [m]"),
        ("cost_aware_total_risk", "Cost-Aware Total Risk Cost"),
        ("normal_path_length", "Normal A* Path Length [m]"),
    ]

    for ax, (metric_key, title) in zip(axes.ravel(), metrics):
        for cost_weight in cost_weight_values:
            y_values = []
            for inflation_radius in inflation_values:
                matched = [
                    row
                    for row in planning_rows
                    if float(row["inflation_radius"]) == inflation_radius
                    and float(row["cost_weight"]) == cost_weight
                ]
                y_values.append(_as_float(matched[0], metric_key) if matched else math.nan)
            ax.plot(inflation_values, y_values, marker="o", label=f"cost_weight={cost_weight:g}")

        ax.set_title(title)
        ax.set_xlabel("inflation_radius [m]")
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)

    axes[0, 0].set_ylabel("length")
    axes[0, 1].set_ylabel("distance")
    axes[1, 0].set_ylabel("risk")
    axes[1, 1].set_ylabel("length")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Stage 11D Planning Parameter Sweep")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_perception_sweep(rows: Sequence[Dict[str, object]], output_path: Path) -> None:
    perception_rows = [row for row in rows if row["experiment_type"] == "perception_sweep"]
    voxel_values = sorted({float(row["voxel_size"]) for row in perception_rows})
    tolerance_values = sorted({float(row["cluster_tolerance"]) for row in perception_rows})

    cluster_grid = np.full((len(tolerance_values), len(voxel_values)), np.nan, dtype=float)
    for row in perception_rows:
        voxel_index = voxel_values.index(float(row["voxel_size"]))
        tolerance_index = tolerance_values.index(float(row["cluster_tolerance"]))
        cluster_grid[tolerance_index, voxel_index] = float(row["cluster_count"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    image = axes[0].imshow(cluster_grid, origin="lower", cmap="viridis", aspect="auto")
    axes[0].set_xticks(range(len(voxel_values)), [f"{value:.2f}" for value in voxel_values])
    axes[0].set_yticks(range(len(tolerance_values)), [f"{value:.2f}" for value in tolerance_values])
    axes[0].set_xlabel("voxel_size [m]")
    axes[0].set_ylabel("cluster_tolerance [m]")
    axes[0].set_title("Cluster Count")
    fig.colorbar(image, ax=axes[0], fraction=0.046, pad=0.04)

    downsample_by_voxel = []
    for voxel_size in voxel_values:
        matched = [row for row in perception_rows if float(row["voxel_size"]) == voxel_size]
        downsample_by_voxel.append(float(matched[0]["downsampled_points"]) if matched else math.nan)
    axes[1].plot(voxel_values, downsample_by_voxel, marker="o", color="#386cb0")
    axes[1].set_xlabel("voxel_size [m]")
    axes[1].set_ylabel("downsampled_points")
    axes[1].set_title("Downsampled Points vs Voxel Size")
    axes[1].grid(True, linestyle="--", linewidth=0.5, alpha=0.35)

    fig.suptitle("Stage 11D Perception Parameter Sweep")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_rows_csv(rows: Sequence[Dict[str, object]], output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def recommend_planning_row(rows: Sequence[Dict[str, object]]) -> Dict[str, object] | None:
    candidates = [
        row
        for row in rows
        if row["experiment_type"] == "planning_sweep" and str(row["cost_aware_success"]) == "True"
    ]
    if not candidates:
        return None

    baseline_lengths = [
        _as_float(row, "normal_path_length")
        for row in candidates
        if not math.isnan(_as_float(row, "normal_path_length"))
    ]
    baseline_length = min(baseline_lengths) if baseline_lengths else math.inf

    def score(row: Dict[str, object]) -> float:
        path_length = _as_float(row, "cost_aware_path_length")
        min_distance = _as_float(row, "cost_aware_min_obstacle_distance")
        total_risk = _as_float(row, "cost_aware_total_risk")
        length_penalty = max(0.0, path_length - 1.15 * baseline_length) * 10.0
        return total_risk - 6.0 * min_distance + length_penalty

    return min(candidates, key=score)


def _count_true(rows: Sequence[Dict[str, object]], key: str) -> int:
    return sum(1 for row in rows if str(row.get(key)) == "True")


def main() -> None:
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    object_list_path = output_dir / "stage11b_object_list.csv"
    pointcloud_path = output_dir / "stage11a_synthetic_pointcloud.npz"
    metrics_path = output_dir / "stage11d_parameter_sweep_metrics.csv"
    planning_image_path = output_dir / "stage11d_inflation_costweight_sweep.png"
    perception_image_path = output_dir / "stage11d_perception_param_sweep.png"

    inflation_radius_list = [0.2, 0.3, 0.4, 0.5, 0.7]
    cost_weight_list = [0.0, 2.0, 5.0, 8.0, 12.0]
    voxel_size_list = [0.08, 0.12, 0.18, 0.25]
    cluster_tolerance_list = [0.30, 0.45, 0.60, 0.80]

    planning_rows = run_planning_sweep(
        object_list_path=object_list_path,
        inflation_radius_list=inflation_radius_list,
        cost_weight_list=cost_weight_list,
    )
    perception_rows = run_perception_sweep(
        pointcloud_path=pointcloud_path,
        voxel_size_list=voxel_size_list,
        cluster_tolerance_list=cluster_tolerance_list,
    )
    all_rows = planning_rows + perception_rows

    save_rows_csv(all_rows, metrics_path)
    plot_planning_sweep(planning_rows, planning_image_path)
    plot_perception_sweep(perception_rows, perception_image_path)

    planning_count = len(planning_rows)
    planning_success_count = _count_true(planning_rows, "cost_aware_success")
    perception_count = len(perception_rows)
    fallback_count = _count_true(planning_rows, "goal_was_fallback")
    normal_fail_count = planning_count - _count_true(planning_rows, "normal_success")
    cost_aware_fail_count = planning_count - _count_true(planning_rows, "cost_aware_success")
    recommended = recommend_planning_row(planning_rows)

    print("Stage 11D parameter sweep summary")
    print(f"planning sweep experiments: {planning_count}")
    print(f"planning cost-aware successes: {planning_success_count}")
    print(f"perception sweep experiments: {perception_count}")
    print(f"goal fallback cases: {fallback_count}")
    print(f"normal A* failures: {normal_fail_count}")
    print(f"cost-aware A* failures: {cost_aware_fail_count}")
    if recommended is not None:
        print("recommended planning parameters:")
        print(
            f"  inflation_radius={recommended['inflation_radius']} "
            f"cost_weight={recommended['cost_weight']} "
            f"path_length={float(recommended['cost_aware_path_length']):.3f} "
            f"min_dist={float(recommended['cost_aware_min_obstacle_distance']):.3f} "
            f"total_risk={float(recommended['cost_aware_total_risk']):.3f} "
            f"goal_was_fallback={recommended['goal_was_fallback']}"
        )
    print(f"saved csv path: {metrics_path}")
    print(f"saved image path: {planning_image_path}")
    print(f"saved image path: {perception_image_path}")
    print("Stage 11D finished")


if __name__ == "__main__":
    main()
