from __future__ import annotations

from typing import Dict

import numpy as np

from src.grid_map import FREE, OCCUPIED, UNKNOWN


def _safe_ratio(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 1.0
    return float(numerator) / float(denominator)


def evaluate_mapping_quality(
    estimated_global_grid: np.ndarray,
    reference_global_grid: np.ndarray,
) -> Dict[str, float | int]:
    """
    Compare a trinary map against a reference trinary map.

    This is a compact teaching metric, not a full SLAM benchmark.
    """
    estimated_global_grid = np.asarray(estimated_global_grid)
    reference_global_grid = np.asarray(reference_global_grid)

    if estimated_global_grid.shape != reference_global_grid.shape:
        raise ValueError("estimated_global_grid and reference_global_grid must have the same shape")

    estimated_occupied = estimated_global_grid == OCCUPIED
    reference_occupied = reference_global_grid == OCCUPIED
    occupied_intersection = int(np.count_nonzero(estimated_occupied & reference_occupied))
    occupied_union = int(np.count_nonzero(estimated_occupied | reference_occupied))
    occupied_predicted = int(np.count_nonzero(estimated_occupied))
    occupied_reference = int(np.count_nonzero(reference_occupied))

    estimated_free = estimated_global_grid == FREE
    reference_free = reference_global_grid == FREE
    free_intersection = int(np.count_nonzero(estimated_free & reference_free))
    free_union = int(np.count_nonzero(estimated_free | reference_free))

    return {
        "occupied_iou": _safe_ratio(occupied_intersection, occupied_union),
        "free_iou": _safe_ratio(free_intersection, free_union),
        "occupied_precision": _safe_ratio(occupied_intersection, occupied_predicted),
        "occupied_recall": _safe_ratio(occupied_intersection, occupied_reference),
        "unknown_count": int(np.count_nonzero(estimated_global_grid == UNKNOWN)),
        "free_count": int(np.count_nonzero(estimated_global_grid == FREE)),
        "occupied_count": int(np.count_nonzero(estimated_global_grid == OCCUPIED)),
    }
