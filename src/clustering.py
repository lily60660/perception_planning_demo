from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np


def cluster_points_euclidean(
    points: np.ndarray,
    distance_threshold: float = 0.45,
    min_points: int = 3,
) -> List[np.ndarray]:
    """
    Group 2D points using simple Euclidean connectivity clustering.

    Two points belong to the same cluster when they are connected through
    neighboring points whose pairwise distance is below the threshold.
    """
    if distance_threshold <= 0.0:
        raise ValueError("distance_threshold must be positive")
    if min_points <= 0:
        raise ValueError("min_points must be positive")

    point_array = np.asarray(points, dtype=float)
    if point_array.size == 0:
        return []
    if point_array.ndim != 2 or point_array.shape[1] != 2:
        raise ValueError("points must have shape N x 2")

    pairwise_distances = np.linalg.norm(
        point_array[:, np.newaxis, :] - point_array[np.newaxis, :, :],
        axis=2,
    )
    neighbor_matrix = pairwise_distances <= distance_threshold

    visited = np.zeros(point_array.shape[0], dtype=bool)
    clusters: List[np.ndarray] = []

    for start_index in range(point_array.shape[0]):
        if visited[start_index]:
            continue

        stack = [start_index]
        cluster_indices: List[int] = []
        visited[start_index] = True

        while stack:
            current_index = stack.pop()
            cluster_indices.append(current_index)

            neighbor_indices = np.flatnonzero(neighbor_matrix[current_index])
            for neighbor_index in neighbor_indices:
                if visited[neighbor_index]:
                    continue

                visited[neighbor_index] = True
                stack.append(int(neighbor_index))

        if len(cluster_indices) >= min_points:
            clusters.append(point_array[np.array(cluster_indices, dtype=int)])

    return clusters


def extract_obstacles_from_clusters(clusters: Sequence[np.ndarray]) -> List[Dict[str, object]]:
    """
    Summarize each cluster as a lightweight obstacle description.

    These obstacle descriptions only represent the currently visible LiDAR
    boundary, not the full hidden geometry of the object.
    """
    obstacles: List[Dict[str, object]] = []

    for obstacle_id, cluster in enumerate(clusters):
        if cluster.size == 0:
            continue

        point_array = np.asarray(cluster, dtype=float)
        center = np.mean(point_array, axis=0)
        min_corner = np.min(point_array, axis=0)
        max_corner = np.max(point_array, axis=0)
        radius = float(np.max(np.linalg.norm(point_array - center, axis=1)))

        obstacle: Dict[str, object] = {
            "id": obstacle_id,
            "num_points": int(point_array.shape[0]),
            "center_x": float(center[0]),
            "center_y": float(center[1]),
            "min_x": float(min_corner[0]),
            "min_y": float(min_corner[1]),
            "max_x": float(max_corner[0]),
            "max_y": float(max_corner[1]),
            "radius": radius,
        }
        obstacles.append(obstacle)

    return obstacles
