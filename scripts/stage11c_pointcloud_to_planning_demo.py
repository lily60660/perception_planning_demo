from __future__ import annotations

import csv
import os
import sys
import tempfile
from pathlib import Path
from typing import Sequence

# Use a writable temp cache directory so matplotlib does not warn on systems
# where the default config path is read-only.
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "perception_planning_demo_matplotlib"),
)

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.astar import astar_search, astar_search_with_costmap  # noqa: E402
from src.pointcloud_to_grid import (  # noqa: E402
    ObjectBBox3D,
    PathMetrics,
    build_occupancy_grid_from_bboxes,
    build_planning_layers,
    compute_path_metrics,
    grid_path_to_world_path,
    load_object_bboxes_csv,
    path_metrics_to_csv_row,
    select_start_goal,
)


def _plot_grid(
    ax: object,
    grid: np.ndarray,
    world_bounds: tuple[float, float, float, float],
    title: str,
    cmap: str = "gray_r",
) -> None:
    min_x, max_x, min_y, max_y = world_bounds
    ax.imshow(
        grid,
        origin="lower",
        extent=(min_x, max_x, min_y, max_y),
        cmap=cmap,
        interpolation="nearest",
        vmin=0.0,
    )
    ax.set_title(title)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal", adjustable="box")


def _draw_bboxes(ax: object, bboxes: Sequence[ObjectBBox3D]) -> None:
    for bbox in bboxes:
        rect = patches.Rectangle(
            (bbox.min_x, bbox.min_y),
            bbox.size_x,
            bbox.size_y,
            linewidth=1.2,
            edgecolor="#d95f02",
            facecolor="none",
        )
        ax.add_patch(rect)
        ax.text(bbox.center_x, bbox.center_y, str(bbox.id), ha="center", va="center", fontsize=8)


def _draw_start_goal(ax: object, start: tuple[float, float], goal: tuple[float, float]) -> None:
    ax.scatter([start[0]], [start[1]], c="#2c7fb8", marker="o", s=70, edgecolors="black", label="start")
    ax.scatter([goal[0]], [goal[1]], c="#f03b20", marker="X", s=95, edgecolors="black", label="actual goal")


def _draw_path(
    ax: object,
    path_world: Sequence[tuple[float, float]],
    color: str,
    label: str,
    linewidth: float,
) -> None:
    if not path_world:
        return
    path_array = np.asarray(path_world, dtype=float)
    ax.plot(path_array[:, 0], path_array[:, 1], color=color, linewidth=linewidth, label=label)


def plot_stage11c_result(
    bboxes: Sequence[ObjectBBox3D],
    occupancy_grid: np.ndarray,
    inflated_grid: np.ndarray,
    costmap: np.ndarray,
    normal_path_world: Sequence[tuple[float, float]],
    cost_aware_path_world: Sequence[tuple[float, float]],
    start: tuple[float, float],
    goal: tuple[float, float],
    goal_was_fallback: bool,
    world_bounds: tuple[float, float, float, float],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    flat_axes = axes.ravel()

    _plot_grid(flat_axes[0], occupancy_grid, world_bounds, "BBox Footprint Occupancy Grid")
    _draw_bboxes(flat_axes[0], bboxes)
    _draw_start_goal(flat_axes[0], start, goal)

    _plot_grid(flat_axes[1], inflated_grid, world_bounds, "Inflated Occupancy Grid")
    _draw_bboxes(flat_axes[1], bboxes)
    _draw_start_goal(flat_axes[1], start, goal)

    _plot_grid(flat_axes[2], costmap, world_bounds, "Distance-Based Costmap", cmap="magma")
    _draw_bboxes(flat_axes[2], bboxes)
    _draw_start_goal(flat_axes[2], start, goal)

    _plot_grid(flat_axes[3], inflated_grid, world_bounds, "A* Path Comparison")
    _draw_bboxes(flat_axes[3], bboxes)
    _draw_path(flat_axes[3], normal_path_world, "#1b9e77", "normal A*", 2.0)
    _draw_path(flat_axes[3], cost_aware_path_world, "#386cb0", "cost-aware A*", 2.2)
    _draw_start_goal(flat_axes[3], start, goal)

    for ax in flat_axes:
        ax.set_xlim(world_bounds[0], world_bounds[1])
        ax.set_ylim(world_bounds[2], world_bounds[3])
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.25)

    subtitle = "fallback goal used" if goal_was_fallback else "default goal used"
    fig.suptitle(f"Stage 11C PointCloud BBox to Planning Map ({subtitle})")
    flat_axes[3].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_metrics_csv(metrics: Sequence[PathMetrics], output_path: Path) -> None:
    fieldnames = [
        "planner_name",
        "success",
        "path_length",
        "min_obstacle_distance",
        "mean_cost",
        "total_risk_cost",
        "num_waypoints",
        "actual_start_x",
        "actual_start_y",
        "actual_goal_x",
        "actual_goal_y",
        "goal_was_fallback",
        "resolution",
        "inflation_radius",
        "cost_weight",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for metric in metrics:
            writer.writerow(path_metrics_to_csv_row(metric))


def _format_optional(value: float | None) -> str:
    if value is None:
        return "None"
    return f"{value:.3f}"


def main() -> None:
    object_list_path = PROJECT_ROOT / "outputs" / "stage11b_object_list.csv"
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    planning_image_path = output_dir / "stage11c_pointcloud_to_planning_map.png"
    metrics_csv_path = output_dir / "stage11c_planning_metrics.csv"

    world_bounds = (-2.0, 20.0, -10.0, 10.0)
    resolution = 0.1
    inflation_radius = 0.5
    costmap_radius = 1.8
    lethal_radius = 0.2
    cost_weight = 8.0
    start = (0.0, -8.0)
    default_goal = (18.0, 8.0)
    fallback_goal = (18.0, 7.2)

    bboxes = load_object_bboxes_csv(object_list_path)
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

    selection = select_start_goal(
        start=start,
        default_goal=default_goal,
        fallback_goal=fallback_goal,
        grid_map=grid_map,
        occupancy_grid=occupancy_grid,
        inflated_grid=inflated_grid,
    )

    for warning in selection.warnings:
        print(warning)

    start_grid = grid_map.world_to_grid(*selection.start)
    goal_grid = grid_map.world_to_grid(*selection.goal)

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

    normal_path_world = grid_path_to_world_path(grid_map, normal_path_grid)
    cost_aware_path_world = grid_path_to_world_path(grid_map, cost_aware_path_grid)

    plot_stage11c_result(
        bboxes=bboxes,
        occupancy_grid=occupancy_grid,
        inflated_grid=inflated_grid,
        costmap=costmap,
        normal_path_world=normal_path_world,
        cost_aware_path_world=cost_aware_path_world,
        start=selection.start,
        goal=selection.goal,
        goal_was_fallback=selection.goal_was_fallback,
        world_bounds=world_bounds,
        output_path=planning_image_path,
    )
    save_metrics_csv([normal_metrics, cost_aware_metrics], metrics_csv_path)

    print("Stage 11C pointcloud to planning demo summary")
    print(f"object count: {len(bboxes)}")
    print(f"grid size: {grid_map.shape[1]} x {grid_map.shape[0]}")
    print(f"resolution: {resolution}")
    print(f"inflation_radius: {inflation_radius}")
    print(f"default goal valid: {selection.default_goal_status.valid_for_planning}")
    print(f"actual goal: ({selection.goal[0]:.2f}, {selection.goal[1]:.2f})")
    print(f"goal_was_fallback: {selection.goal_was_fallback}")
    print(
        "normal A*: "
        f"success={normal_metrics.success} "
        f"path_length={_format_optional(normal_metrics.path_length)}"
    )
    print(
        "cost-aware A*: "
        f"success={cost_aware_metrics.success} "
        f"path_length={_format_optional(cost_aware_metrics.path_length)} "
        f"min_dist={_format_optional(cost_aware_metrics.min_obstacle_distance)} "
        f"total_cost={_format_optional(cost_aware_metrics.total_risk_cost)}"
    )
    print(f"saved image path: {planning_image_path}")
    print(f"saved csv path: {metrics_csv_path}")
    print("Stage 11C finished")


if __name__ == "__main__":
    main()
