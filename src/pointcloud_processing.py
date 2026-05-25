from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

Range3D = Tuple[float, float]


@dataclass(frozen=True)
class BoundingBox3D:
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


def crop_roi(
    points: np.ndarray,
    x_range: Range3D = (-1.0, 20.0),
    y_range: Range3D = (-10.0, 10.0),
    z_range: Range3D = (-0.5, 3.0),
) -> np.ndarray:
    """Crop points to a rectangular 3D region of interest."""
    if points.size == 0:
        return points.reshape(0, 3)

    mask = (
        (points[:, 0] >= x_range[0])
        & (points[:, 0] <= x_range[1])
        & (points[:, 1] >= y_range[0])
        & (points[:, 1] <= y_range[1])
        & (points[:, 2] >= z_range[0])
        & (points[:, 2] <= z_range[1])
    )
    return points[mask]


def voxel_downsample(points: np.ndarray, voxel_size: float = 0.15) -> np.ndarray:
    """
    Downsample a point cloud by averaging points inside each voxel.

    This simple numpy implementation keeps geometric centers stable enough for
    teaching while avoiding heavier point-cloud libraries.
    """
    if points.size == 0:
        return points.reshape(0, 3)
    if voxel_size <= 0.0:
        raise ValueError("voxel_size must be positive")

    voxel_indices = np.floor(points / voxel_size).astype(np.int64)
    unique_voxels, inverse_indices = np.unique(voxel_indices, axis=0, return_inverse=True)
    downsampled = np.zeros((unique_voxels.shape[0], 3), dtype=float)
    np.add.at(downsampled, inverse_indices, points)
    counts = np.bincount(inverse_indices)
    downsampled /= counts[:, None]
    return downsampled.astype(points.dtype, copy=False)


def segment_water_or_ground(
    points: np.ndarray,
    water_z: float = 0.0,
    z_threshold: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split points with a teaching height threshold.

    Points near water_z are treated as water/ground. Points clearly above that
    plane become obstacle candidates. Points below the band are ignored.
    """
    if points.size == 0:
        empty = points.reshape(0, 3)
        return empty, empty

    ground_mask = np.abs(points[:, 2] - water_z) <= z_threshold
    obstacle_mask = points[:, 2] > water_z + z_threshold
    return points[ground_mask], points[obstacle_mask]


def euclidean_cluster(
    points: np.ndarray,
    cluster_tolerance: float = 0.45,
    min_cluster_size: int = 20,
    max_cluster_size: int = 5000,
) -> List[np.ndarray]:
    """
    Cluster points by Euclidean connected components.

    Uses scipy.spatial.cKDTree when available. If scipy is absent, falls back to
    a grid-hash neighbor search that checks only adjacent tolerance-sized cells.
    """
    if points.size == 0:
        return []
    if cluster_tolerance <= 0.0:
        raise ValueError("cluster_tolerance must be positive")
    if min_cluster_size < 1:
        raise ValueError("min_cluster_size must be at least 1")
    if max_cluster_size < min_cluster_size:
        raise ValueError("max_cluster_size must be greater than or equal to min_cluster_size")

    try:
        return _euclidean_cluster_with_ckdtree(
            points=points,
            cluster_tolerance=cluster_tolerance,
            min_cluster_size=min_cluster_size,
            max_cluster_size=max_cluster_size,
        )
    except ImportError:
        return _euclidean_cluster_with_grid_hash(
            points=points,
            cluster_tolerance=cluster_tolerance,
            min_cluster_size=min_cluster_size,
            max_cluster_size=max_cluster_size,
        )


def _filter_cluster_indices(
    clusters: Iterable[List[int]],
    min_cluster_size: int,
    max_cluster_size: int,
) -> List[np.ndarray]:
    filtered_clusters = []
    for cluster_indices in clusters:
        cluster_size = len(cluster_indices)
        if min_cluster_size <= cluster_size <= max_cluster_size:
            filtered_clusters.append(np.asarray(cluster_indices, dtype=int))
    filtered_clusters.sort(key=lambda indices: int(indices[0]) if indices.size else -1)
    return filtered_clusters


def _euclidean_cluster_with_ckdtree(
    points: np.ndarray,
    cluster_tolerance: float,
    min_cluster_size: int,
    max_cluster_size: int,
) -> List[np.ndarray]:
    from scipy.spatial import cKDTree

    tree = cKDTree(points)
    visited = np.zeros(points.shape[0], dtype=bool)
    clusters: List[List[int]] = []

    for start_index in range(points.shape[0]):
        if visited[start_index]:
            continue

        queue: deque[int] = deque([start_index])
        visited[start_index] = True
        cluster_indices: List[int] = []

        while queue:
            current_index = queue.popleft()
            cluster_indices.append(current_index)
            neighbor_indices = tree.query_ball_point(points[current_index], cluster_tolerance)
            for neighbor_index in neighbor_indices:
                if not visited[neighbor_index]:
                    visited[neighbor_index] = True
                    queue.append(int(neighbor_index))

        clusters.append(cluster_indices)

    index_clusters = _filter_cluster_indices(clusters, min_cluster_size, max_cluster_size)
    return [points[indices] for indices in index_clusters]


def _grid_neighbor_offsets() -> Sequence[Tuple[int, int, int]]:
    return [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
    ]


def _euclidean_cluster_with_grid_hash(
    points: np.ndarray,
    cluster_tolerance: float,
    min_cluster_size: int,
    max_cluster_size: int,
) -> List[np.ndarray]:
    cell_size = cluster_tolerance
    cell_indices = np.floor(points / cell_size).astype(np.int64)
    grid: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)
    for point_index, cell in enumerate(cell_indices):
        grid[tuple(int(value) for value in cell)].append(point_index)

    visited = np.zeros(points.shape[0], dtype=bool)
    clusters: List[List[int]] = []
    neighbor_offsets = _grid_neighbor_offsets()

    for start_index in range(points.shape[0]):
        if visited[start_index]:
            continue

        queue: deque[int] = deque([start_index])
        visited[start_index] = True
        cluster_indices: List[int] = []

        while queue:
            current_index = queue.popleft()
            cluster_indices.append(current_index)
            base_cell = tuple(int(value) for value in cell_indices[current_index])

            for offset in neighbor_offsets:
                neighbor_cell = (
                    base_cell[0] + offset[0],
                    base_cell[1] + offset[1],
                    base_cell[2] + offset[2],
                )
                for neighbor_index in grid.get(neighbor_cell, []):
                    if visited[neighbor_index]:
                        continue
                    distance = np.linalg.norm(points[neighbor_index] - points[current_index])
                    if distance <= cluster_tolerance:
                        visited[neighbor_index] = True
                        queue.append(neighbor_index)

        clusters.append(cluster_indices)

    index_clusters = _filter_cluster_indices(clusters, min_cluster_size, max_cluster_size)
    return [points[indices] for indices in index_clusters]


def compute_bounding_box(cluster_id: int, points: np.ndarray) -> BoundingBox3D:
    """Compute an axis-aligned 3D bounding box for one cluster."""
    if points.size == 0:
        raise ValueError("cluster points must not be empty")

    min_xyz = np.min(points, axis=0)
    max_xyz = np.max(points, axis=0)
    center_xyz = (min_xyz + max_xyz) / 2.0
    size_xyz = max_xyz - min_xyz

    return BoundingBox3D(
        id=cluster_id,
        point_count=int(points.shape[0]),
        center_x=float(center_xyz[0]),
        center_y=float(center_xyz[1]),
        center_z=float(center_xyz[2]),
        min_x=float(min_xyz[0]),
        min_y=float(min_xyz[1]),
        min_z=float(min_xyz[2]),
        max_x=float(max_xyz[0]),
        max_y=float(max_xyz[1]),
        max_z=float(max_xyz[2]),
        size_x=float(size_xyz[0]),
        size_y=float(size_xyz[1]),
        size_z=float(size_xyz[2]),
    )


def compute_bounding_boxes(clusters: Sequence[np.ndarray]) -> List[BoundingBox3D]:
    """Compute numbered axis-aligned 3D bounding boxes for all clusters."""
    return [compute_bounding_box(cluster_id=index, points=cluster) for index, cluster in enumerate(clusters)]


def bbox_to_csv_row(bbox: BoundingBox3D) -> Dict[str, object]:
    return {
        "id": bbox.id,
        "point_count": bbox.point_count,
        "center_x": bbox.center_x,
        "center_y": bbox.center_y,
        "center_z": bbox.center_z,
        "min_x": bbox.min_x,
        "min_y": bbox.min_y,
        "min_z": bbox.min_z,
        "max_x": bbox.max_x,
        "max_y": bbox.max_y,
        "max_z": bbox.max_z,
        "size_x": bbox.size_x,
        "size_y": bbox.size_y,
        "size_z": bbox.size_z,
    }
