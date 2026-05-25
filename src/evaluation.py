from __future__ import annotations

from typing import Dict, Sequence, Tuple, Union

import numpy as np

from src.grid_map import FREE, OCCUPIED, UNKNOWN

GridIndex = Tuple[int, int]
MetricValue = Union[bool, int, float, None]


def count_trinary_cells(trinary_grid: np.ndarray) -> Tuple[int, int, int]:
    """Return counts for unknown, free, and occupied cells."""
    unknown_count = int(np.count_nonzero(trinary_grid == UNKNOWN))
    free_count = int(np.count_nonzero(trinary_grid == FREE))
    occupied_count = int(np.count_nonzero(trinary_grid == OCCUPIED))
    return unknown_count, free_count, occupied_count


def compute_grid_path_length_m(
    path: Sequence[GridIndex],
    resolution: float,
) -> float:
    """Compute path length directly from grid indices in meters."""
    if resolution <= 0.0:
        raise ValueError("resolution must be positive")
    if len(path) < 2:
        return 0.0

    path_cells = np.asarray(path, dtype=float)
    deltas = np.diff(path_cells, axis=0)
    step_lengths_in_cells = np.hypot(deltas[:, 0], deltas[:, 1])
    return float(np.sum(step_lengths_in_cells) * resolution)


def evaluate_path_safety(
    path: Sequence[GridIndex],
    distance_field: np.ndarray,
    costmap: np.ndarray,
    resolution: float,
) -> Dict[str, MetricValue]:
    """
    Evaluate safety-related metrics for a grid path.

    If the path is empty, metrics are returned as None so callers can safely
    serialize or print the result without crashing.
    """
    if resolution <= 0.0:
        raise ValueError("resolution must be positive")
    if distance_field.shape != costmap.shape:
        raise ValueError("distance_field and costmap must have the same shape")

    if not path:
        return {
            "path_found": False,
            "path_length_m": None,
            "min_obstacle_distance_m": None,
            "mean_obstacle_distance_m": None,
            "mean_cost": None,
            "max_cost": None,
            "total_risk_cost": None,
            "num_points": 0,
        }

    path_cells = np.asarray(path, dtype=int)
    if path_cells.ndim != 2 or path_cells.shape[1] != 2:
        raise ValueError("path must be a sequence of (row, col) grid indices")

    num_rows, num_cols = distance_field.shape
    rows = path_cells[:, 0]
    cols = path_cells[:, 1]
    if np.any(rows < 0) or np.any(rows >= num_rows) or np.any(cols < 0) or np.any(cols >= num_cols):
        raise ValueError("path contains cells outside the map bounds")

    path_distances = distance_field[rows, cols].astype(float)
    path_costs = costmap[rows, cols].astype(float)

    return {
        "path_found": True,
        "path_length_m": compute_grid_path_length_m(path, resolution),
        "min_obstacle_distance_m": float(np.min(path_distances)),
        "mean_obstacle_distance_m": float(np.mean(path_distances)),
        "mean_cost": float(np.mean(path_costs)),
        "max_cost": float(np.max(path_costs)),
        "total_risk_cost": float(np.sum(path_costs)),
        "num_points": int(path_cells.shape[0]),
    }
