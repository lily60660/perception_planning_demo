from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from src.grid_map import (
    GridMap,
    build_costmap_from_distance,
    compute_distance_field,
    inflate_obstacles,
)

Point2D = Tuple[float, float]
GridIndex = Tuple[int, int]
WorldBounds = Tuple[float, float, float, float]


@dataclass(frozen=True)
class ObjectBBox3D:
    id: int
    point_count: int
    center_x: float
    center_y: float
    center_z: float
    min_x: float
    min_y: float
    min_z: float
    max_x: float
    max_y: float
    max_z: float
    size_x: float
    size_y: float
    size_z: float


@dataclass(frozen=True)
class PointValidity:
    name: str
    point: Point2D
    in_bounds: bool
    grid_index: GridIndex | None
    on_occupied: bool
    on_inflated: bool

    @property
    def valid_for_planning(self) -> bool:
        return self.in_bounds and not self.on_occupied and not self.on_inflated


@dataclass(frozen=True)
class StartGoalSelection:
    start: Point2D
    goal: Point2D
    default_goal: Point2D
    fallback_goal: Point2D
    goal_was_fallback: bool
    start_status: PointValidity
    default_goal_status: PointValidity
    actual_goal_status: PointValidity
    warnings: Tuple[str, ...]


@dataclass(frozen=True)
class PathMetrics:
    planner_name: str
    success: bool
    path_length: float | None
    min_obstacle_distance: float | None
    mean_cost: float | None
    total_risk_cost: float | None
    num_waypoints: int
    actual_start_x: float
    actual_start_y: float
    actual_goal_x: float
    actual_goal_y: float
    goal_was_fallback: bool
    resolution: float
    inflation_radius: float
    cost_weight: float


def load_object_bboxes_csv(csv_path: Path) -> List[ObjectBBox3D]:
    """Load Stage 11B bbox CSV rows into typed objects."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing Stage 11B object list: {csv_path}")

    bboxes: List[ObjectBBox3D] = []
    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            bboxes.append(
                ObjectBBox3D(
                    id=int(row["id"]),
                    point_count=int(row["point_count"]),
                    center_x=float(row["center_x"]),
                    center_y=float(row["center_y"]),
                    center_z=float(row["center_z"]),
                    min_x=float(row["min_x"]),
                    min_y=float(row["min_y"]),
                    min_z=float(row["min_z"]),
                    max_x=float(row["max_x"]),
                    max_y=float(row["max_y"]),
                    max_z=float(row["max_z"]),
                    size_x=float(row["size_x"]),
                    size_y=float(row["size_y"]),
                    size_z=float(row["size_z"]),
                )
            )
    return bboxes


def build_occupancy_grid_from_bboxes(
    bboxes: Sequence[ObjectBBox3D],
    world_bounds: WorldBounds,
    resolution: float,
) -> Tuple[GridMap, np.ndarray]:
    """Project 3D bbox x-y footprints into a 2D binary occupancy grid."""
    grid_map = GridMap(world_bounds=world_bounds, resolution=resolution)
    occupancy_grid = np.zeros(grid_map.shape, dtype=np.uint8)

    row_indices = np.arange(grid_map.height)
    col_indices = np.arange(grid_map.width)
    cell_center_x = grid_map.min_x + (col_indices + 0.5) * resolution
    cell_center_y = grid_map.min_y + (row_indices + 0.5) * resolution
    x_mesh, y_mesh = np.meshgrid(cell_center_x, cell_center_y)

    for bbox in bboxes:
        footprint_mask = (
            (x_mesh >= bbox.min_x)
            & (x_mesh <= bbox.max_x)
            & (y_mesh >= bbox.min_y)
            & (y_mesh <= bbox.max_y)
        )
        occupancy_grid[footprint_mask] = 1

    return grid_map, occupancy_grid


def build_planning_layers(
    occupancy_grid: np.ndarray,
    resolution: float,
    inflation_radius: float,
    costmap_radius: float,
    lethal_radius: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build inflated obstacle grid, distance field, and soft costmap."""
    inflated_grid = inflate_obstacles(
        occupancy_grid,
        inflation_radius_m=inflation_radius,
        resolution=resolution,
    )
    distance_field = compute_distance_field(occupancy_grid, resolution=resolution)
    costmap = build_costmap_from_distance(
        distance_field,
        inflation_radius_m=costmap_radius,
        lethal_radius_m=lethal_radius,
    )
    return inflated_grid, distance_field, costmap


def check_point_validity(
    name: str,
    point: Point2D,
    grid_map: GridMap,
    occupancy_grid: np.ndarray,
    inflated_grid: np.ndarray,
) -> PointValidity:
    """Check whether a world point is inside the map and not blocked."""
    if not grid_map.is_world_point_inside(point[0], point[1]):
        return PointValidity(
            name=name,
            point=point,
            in_bounds=False,
            grid_index=None,
            on_occupied=False,
            on_inflated=False,
        )

    grid_index = grid_map.world_to_grid(point[0], point[1])
    return PointValidity(
        name=name,
        point=point,
        in_bounds=True,
        grid_index=grid_index,
        on_occupied=bool(occupancy_grid[grid_index] == 1),
        on_inflated=bool(inflated_grid[grid_index] == 1),
    )


def _warnings_for_status(status: PointValidity) -> List[str]:
    warnings: List[str] = []
    if not status.in_bounds:
        warnings.append(f"WARNING: {status.name} {status.point} is outside the grid bounds.")
    if status.on_occupied:
        warnings.append(f"WARNING: {status.name} {status.point} is on an occupied cell.")
    if status.on_inflated:
        warnings.append(f"WARNING: {status.name} {status.point} is on an inflated obstacle cell.")
    return warnings


def select_start_goal(
    start: Point2D,
    default_goal: Point2D,
    fallback_goal: Point2D,
    grid_map: GridMap,
    occupancy_grid: np.ndarray,
    inflated_grid: np.ndarray,
) -> StartGoalSelection:
    """
    Validate start/default goal and fall back when the default goal is blocked.

    The fallback is used whenever the default goal is outside the map, occupied,
    or inside the inflated safety area.
    """
    start_status = check_point_validity("start", start, grid_map, occupancy_grid, inflated_grid)
    default_goal_status = check_point_validity(
        "default_goal",
        default_goal,
        grid_map,
        occupancy_grid,
        inflated_grid,
    )

    warnings = _warnings_for_status(start_status)
    warnings.extend(_warnings_for_status(default_goal_status))

    goal_was_fallback = not default_goal_status.valid_for_planning
    actual_goal = fallback_goal if goal_was_fallback else default_goal
    actual_goal_status = check_point_validity(
        "fallback_goal" if goal_was_fallback else "actual_goal",
        actual_goal,
        grid_map,
        occupancy_grid,
        inflated_grid,
    )

    if goal_was_fallback:
        warnings.append(
            f"WARNING: default_goal {default_goal} is invalid for planning; using fallback_goal {fallback_goal}."
        )
        warnings.extend(_warnings_for_status(actual_goal_status))

    if goal_was_fallback and not actual_goal_status.valid_for_planning:
        raise ValueError(
            f"fallback_goal {fallback_goal} is invalid. "
            "Move the goal farther from the inflated obstacle region."
        )
    if not start_status.valid_for_planning:
        raise ValueError(f"start {start} is invalid for planning. Move it away from obstacles or map bounds.")

    return StartGoalSelection(
        start=start,
        goal=actual_goal,
        default_goal=default_goal,
        fallback_goal=fallback_goal,
        goal_was_fallback=goal_was_fallback,
        start_status=start_status,
        default_goal_status=default_goal_status,
        actual_goal_status=actual_goal_status,
        warnings=tuple(warnings),
    )


def grid_path_to_world_path(grid_map: GridMap, path_in_grid: Sequence[GridIndex]) -> List[Point2D]:
    return [grid_map.grid_to_world(row, col) for row, col in path_in_grid]


def compute_world_path_length(path_in_world: Sequence[Point2D]) -> float | None:
    if not path_in_world:
        return None
    if len(path_in_world) == 1:
        return 0.0

    length = 0.0
    for previous, current in zip(path_in_world[:-1], path_in_world[1:]):
        length += math.hypot(current[0] - previous[0], current[1] - previous[1])
    return float(length)


def compute_path_metrics(
    planner_name: str,
    path_in_grid: Sequence[GridIndex],
    grid_map: GridMap,
    distance_field: np.ndarray,
    costmap: np.ndarray,
    selection: StartGoalSelection,
    resolution: float,
    inflation_radius: float,
    cost_weight: float,
) -> PathMetrics:
    """Compute CSV-friendly metrics for a planned grid path."""
    success = bool(path_in_grid)
    path_in_world = grid_path_to_world_path(grid_map, path_in_grid) if success else []
    path_length = compute_world_path_length(path_in_world) if success else None

    if success:
        rows = np.asarray([cell[0] for cell in path_in_grid], dtype=int)
        cols = np.asarray([cell[1] for cell in path_in_grid], dtype=int)
        path_distances = distance_field[rows, cols]
        path_costs = costmap[rows, cols]
        finite_distances = path_distances[np.isfinite(path_distances)]
        min_obstacle_distance = float(np.min(finite_distances)) if finite_distances.size else None
        mean_cost = float(np.mean(path_costs))
        total_risk_cost = float(np.sum(path_costs))
    else:
        min_obstacle_distance = None
        mean_cost = None
        total_risk_cost = None

    return PathMetrics(
        planner_name=planner_name,
        success=success,
        path_length=path_length,
        min_obstacle_distance=min_obstacle_distance,
        mean_cost=mean_cost,
        total_risk_cost=total_risk_cost,
        num_waypoints=len(path_in_grid),
        actual_start_x=selection.start[0],
        actual_start_y=selection.start[1],
        actual_goal_x=selection.goal[0],
        actual_goal_y=selection.goal[1],
        goal_was_fallback=selection.goal_was_fallback,
        resolution=resolution,
        inflation_radius=inflation_radius,
        cost_weight=cost_weight,
    )


def path_metrics_to_csv_row(metrics: PathMetrics) -> Dict[str, object]:
    return asdict(metrics)
