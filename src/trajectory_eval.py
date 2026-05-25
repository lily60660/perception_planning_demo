from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from src.dynamic_obstacles import DynamicObstacle
from src.grid_map import GridMap
from src.world import WorldBounds

GridIndex = Tuple[int, int]
MetricValue = Union[bool, int, float, None, np.ndarray]


def path_grid_to_world(
    path: Sequence[GridIndex],
    grid_map: Optional[GridMap] = None,
    world_bounds: Optional[WorldBounds] = None,
    resolution: Optional[float] = None,
) -> np.ndarray:
    """
    Convert a grid path into world coordinates using the existing GridMap logic.
    """
    if not path:
        return np.zeros((0, 2), dtype=float)

    if grid_map is None:
        if world_bounds is None or resolution is None:
            raise ValueError("Provide either grid_map or both world_bounds and resolution")
        grid_map = GridMap(world_bounds=world_bounds, resolution=resolution)

    world_points = [grid_map.grid_to_world(row, col) for row, col in path]
    return np.asarray(world_points, dtype=float)


def compute_world_path_length_m(world_path: np.ndarray) -> float:
    """Compute the total Euclidean arc length of a world-coordinate path."""
    world_path = np.asarray(world_path, dtype=float)
    if world_path.shape[0] < 2:
        return 0.0

    segment_lengths = np.linalg.norm(np.diff(world_path, axis=0), axis=1)
    return float(np.sum(segment_lengths))


def time_parameterize_path(
    world_path: np.ndarray,
    ego_speed_mps: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Assign timestamps to a path under a constant-speed assumption.
    """
    if ego_speed_mps <= 0.0:
        raise ValueError("ego_speed_mps must be positive")

    world_path = np.asarray(world_path, dtype=float)
    if world_path.size == 0:
        return np.zeros((0,), dtype=float), np.zeros((0, 2), dtype=float)
    if world_path.ndim != 2 or world_path.shape[1] != 2:
        raise ValueError("world_path must have shape [N, 2]")

    if world_path.shape[0] == 1:
        return np.array([0.0], dtype=float), world_path.copy()

    segment_lengths = np.linalg.norm(np.diff(world_path, axis=0), axis=1)
    cumulative_length = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    times = cumulative_length / float(ego_speed_mps)
    return times.astype(float), world_path.copy()


def evaluate_path_dynamic_risk(
    ego_traj: np.ndarray,
    times: np.ndarray,
    ego_radius: float,
    dynamic_obstacles: Sequence[DynamicObstacle],
    warning_clearance_m: float = 1.0,
) -> Tuple[Dict[str, MetricValue], List[Dict[str, MetricValue]]]:
    """
    Evaluate time-aligned dynamic-obstacle clearance along a planned ego path.
    """
    if ego_radius < 0.0:
        raise ValueError("ego_radius must be non-negative")
    if warning_clearance_m < 0.0:
        raise ValueError("warning_clearance_m must be non-negative")

    ego_traj = np.asarray(ego_traj, dtype=float)
    times = np.asarray(times, dtype=float)

    if ego_traj.size == 0 or times.size == 0:
        empty_metrics: Dict[str, MetricValue] = {
            "path_found": False,
            "min_dynamic_distance_m": None,
            "min_clearance_m": None,
            "time_at_min_clearance_s": None,
            "obstacle_id_at_min_clearance": None,
            "num_clearance_violations": 0,
            "num_warning_violations": 0,
            "mean_clearance_m": None,
            "path_duration_s": None,
            "ego_position_at_min_clearance": None,
            "obstacle_position_at_min_clearance": None,
        }
        return empty_metrics, []

    if ego_traj.ndim != 2 or ego_traj.shape[1] != 2:
        raise ValueError("ego_traj must have shape [N, 2]")
    if times.ndim != 1 or times.shape[0] != ego_traj.shape[0]:
        raise ValueError("times must have shape [N] and align with ego_traj")

    path_duration_s = float(times[-1]) if times.size > 0 else 0.0

    if not dynamic_obstacles:
        empty_obstacle_metrics: Dict[str, MetricValue] = {
            "path_found": True,
            "min_dynamic_distance_m": float(np.inf),
            "min_clearance_m": float(np.inf),
            "time_at_min_clearance_s": 0.0,
            "obstacle_id_at_min_clearance": None,
            "num_clearance_violations": 0,
            "num_warning_violations": 0,
            "mean_clearance_m": float(np.inf),
            "path_duration_s": path_duration_s,
            "ego_position_at_min_clearance": ego_traj[0].copy(),
            "obstacle_position_at_min_clearance": None,
        }
        return empty_obstacle_metrics, []

    per_obstacle_results: List[Dict[str, MetricValue]] = []
    distance_series = []
    clearance_series = []
    obstacle_position_series = []

    for obstacle in dynamic_obstacles:
        obstacle_positions = np.column_stack(
            (
                float(obstacle.x) + float(obstacle.vx) * times,
                float(obstacle.y) + float(obstacle.vy) * times,
            )
        )
        relative_vectors = ego_traj - obstacle_positions
        distances = np.linalg.norm(relative_vectors, axis=1)
        clearances = distances - float(ego_radius) - float(obstacle.radius)
        min_index = int(np.argmin(clearances))

        per_obstacle_results.append(
            {
                "id": int(obstacle.id),
                "name": obstacle.name,
                "min_distance_m": float(np.min(distances)),
                "min_clearance_m": float(clearances[min_index]),
                "time_at_min_clearance_s": float(times[min_index]),
                "num_clearance_violations": int(np.count_nonzero(clearances < 0.0)),
                "num_warning_violations": int(np.count_nonzero(clearances < warning_clearance_m)),
                "ego_position_at_min_clearance": ego_traj[min_index].copy(),
                "obstacle_position_at_min_clearance": obstacle_positions[min_index].copy(),
            }
        )

        distance_series.append(distances)
        clearance_series.append(clearances)
        obstacle_position_series.append(obstacle_positions)

    distance_matrix = np.asarray(distance_series, dtype=float)
    clearance_matrix = np.asarray(clearance_series, dtype=float)
    per_time_min_clearance = np.min(clearance_matrix, axis=0)
    per_time_min_distance = np.min(distance_matrix, axis=0)

    obstacle_index_at_min_clearance, time_index_at_min_clearance = np.unravel_index(
        int(np.argmin(clearance_matrix)),
        clearance_matrix.shape,
    )
    obstacle_at_min_clearance = dynamic_obstacles[int(obstacle_index_at_min_clearance)]
    min_obstacle_positions = obstacle_position_series[int(obstacle_index_at_min_clearance)]

    metrics: Dict[str, MetricValue] = {
        "path_found": True,
        "min_dynamic_distance_m": float(np.min(per_time_min_distance)),
        "min_clearance_m": float(clearance_matrix[obstacle_index_at_min_clearance, time_index_at_min_clearance]),
        "time_at_min_clearance_s": float(times[time_index_at_min_clearance]),
        "obstacle_id_at_min_clearance": int(obstacle_at_min_clearance.id),
        "num_clearance_violations": int(np.count_nonzero(per_time_min_clearance < 0.0)),
        "num_warning_violations": int(np.count_nonzero(per_time_min_clearance < warning_clearance_m)),
        "mean_clearance_m": float(np.mean(per_time_min_clearance)),
        "path_duration_s": path_duration_s,
        "ego_position_at_min_clearance": ego_traj[time_index_at_min_clearance].copy(),
        "obstacle_position_at_min_clearance": min_obstacle_positions[time_index_at_min_clearance].copy(),
    }
    return metrics, per_obstacle_results
