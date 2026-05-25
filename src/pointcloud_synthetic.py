from __future__ import annotations

import json
from typing import Dict, Iterable, List, Mapping, Tuple

import numpy as np

LabelId = int

LABEL_NAMES: Dict[LabelId, str] = {
    0: "water_or_ground",
    1: "box_obstacle",
    2: "cylinder_obstacle",
    3: "wall_or_bank",
    4: "random_noise",
    5: "outlier",
}


def _as_points_with_label(points: np.ndarray, label: LabelId) -> Tuple[np.ndarray, np.ndarray]:
    labels = np.full(points.shape[0], label, dtype=np.int16)
    return points.astype(float, copy=False), labels


def _apply_distance_sparsity(
    points: np.ndarray,
    rng: np.random.Generator,
    min_keep_prob: float = 0.28,
    max_distance_m: float = 24.0,
) -> np.ndarray:
    """
    Keep nearby points more often than far points.

    This is not a physical LiDAR model; it simply gives the synthetic cloud the
    common teaching property that distant geometry looks thinner.
    """
    distance = np.linalg.norm(points[:, :2], axis=1)
    keep_prob = 1.0 - 0.72 * np.clip(distance / max_distance_m, 0.0, 1.0)
    keep_prob = np.maximum(keep_prob, min_keep_prob)
    keep_mask = rng.random(points.shape[0]) < keep_prob
    return points[keep_mask]


def _add_z_noise(points: np.ndarray, rng: np.random.Generator, std: float) -> np.ndarray:
    noisy_points = points.copy()
    noisy_points[:, 2] += rng.normal(0.0, std, size=points.shape[0])
    return noisy_points


def _sample_water_or_ground(
    rng: np.random.Generator,
    x_range: Tuple[float, float],
    y_range: Tuple[float, float],
    spacing: float,
    z_noise_std: float,
) -> np.ndarray:
    xs = np.arange(x_range[0], x_range[1] + spacing, spacing)
    ys = np.arange(y_range[0], y_range[1] + spacing, spacing)
    grid_x, grid_y = np.meshgrid(xs, ys)
    points = np.column_stack(
        (
            grid_x.ravel(),
            grid_y.ravel(),
            rng.normal(0.0, z_noise_std, size=grid_x.size),
        )
    )
    xy_jitter = rng.normal(0.0, spacing * 0.12, size=(points.shape[0], 2))
    points[:, :2] += xy_jitter
    return points


def _sample_box_visible_surfaces(
    rng: np.random.Generator,
    center: Tuple[float, float],
    size: Tuple[float, float, float],
    spacing: float,
    z_noise_std: float,
) -> np.ndarray:
    center_x, center_y = center
    size_x, size_y, size_z = size
    min_x = center_x - size_x / 2.0
    max_x = center_x + size_x / 2.0
    min_y = center_y - size_y / 2.0
    max_y = center_y + size_y / 2.0
    min_z = 0.0
    max_z = size_z

    xs = np.arange(min_x, max_x + spacing, spacing)
    ys = np.arange(min_y, max_y + spacing, spacing)
    zs = np.arange(min_z, max_z + spacing, spacing)

    surfaces: List[np.ndarray] = []

    grid_y, grid_z = np.meshgrid(ys, zs)
    surfaces.append(np.column_stack((np.full(grid_y.size, min_x), grid_y.ravel(), grid_z.ravel())))
    surfaces.append(np.column_stack((np.full(grid_y.size, max_x), grid_y.ravel(), grid_z.ravel())))

    grid_x, grid_z = np.meshgrid(xs, zs)
    surfaces.append(np.column_stack((grid_x.ravel(), np.full(grid_x.size, min_y), grid_z.ravel())))
    surfaces.append(np.column_stack((grid_x.ravel(), np.full(grid_x.size, max_y), grid_z.ravel())))

    grid_x, grid_y = np.meshgrid(xs, ys)
    surfaces.append(np.column_stack((grid_x.ravel(), grid_y.ravel(), np.full(grid_x.size, max_z))))

    points = np.vstack(surfaces)
    points[:, :2] += rng.normal(0.0, spacing * 0.04, size=(points.shape[0], 2))
    return _add_z_noise(points, rng, z_noise_std)


def _sample_cylinder_visible_surface(
    rng: np.random.Generator,
    center: Tuple[float, float],
    radius: float,
    height: float,
    angle_count: int,
    z_count: int,
    z_noise_std: float,
) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * np.pi, angle_count, endpoint=False)
    zs = np.linspace(0.0, height, z_count)
    angle_grid, z_grid = np.meshgrid(angles, zs)

    radius_noise = rng.normal(0.0, radius * 0.015, size=angle_grid.size)
    noisy_radius = radius + radius_noise
    side_points = np.column_stack(
        (
            center[0] + noisy_radius * np.cos(angle_grid.ravel()),
            center[1] + noisy_radius * np.sin(angle_grid.ravel()),
            z_grid.ravel(),
        )
    )

    cap_angles = rng.uniform(0.0, 2.0 * np.pi, size=angle_count * 2)
    cap_radii = radius * np.sqrt(rng.uniform(0.0, 1.0, size=angle_count * 2))
    cap_points = np.column_stack(
        (
            center[0] + cap_radii * np.cos(cap_angles),
            center[1] + cap_radii * np.sin(cap_angles),
            np.full(cap_angles.shape[0], height),
        )
    )

    points = np.vstack((side_points, cap_points))
    return _add_z_noise(points, rng, z_noise_std)


def _sample_wall_or_bank(
    rng: np.random.Generator,
    x_range: Tuple[float, float],
    y: float,
    height: float,
    spacing_x: float,
    spacing_z: float,
    z_noise_std: float,
) -> np.ndarray:
    xs = np.arange(x_range[0], x_range[1] + spacing_x, spacing_x)
    zs = np.arange(0.0, height + spacing_z, spacing_z)
    grid_x, grid_z = np.meshgrid(xs, zs)
    points = np.column_stack((grid_x.ravel(), np.full(grid_x.size, y), grid_z.ravel()))
    points[:, 1] += rng.normal(0.0, 0.035, size=points.shape[0])
    return _add_z_noise(points, rng, z_noise_std)


def _sample_uniform_points(
    rng: np.random.Generator,
    count: int,
    x_range: Tuple[float, float],
    y_range: Tuple[float, float],
    z_range: Tuple[float, float],
) -> np.ndarray:
    return np.column_stack(
        (
            rng.uniform(x_range[0], x_range[1], size=count),
            rng.uniform(y_range[0], y_range[1], size=count),
            rng.uniform(z_range[0], z_range[1], size=count),
        )
    )


def _clip_to_world(points: np.ndarray, world_bounds: Mapping[str, Tuple[float, float]]) -> np.ndarray:
    x_min, x_max = world_bounds["x"]
    y_min, y_max = world_bounds["y"]
    z_min, z_max = world_bounds["z"]
    mask = (
        (points[:, 0] >= x_min)
        & (points[:, 0] <= x_max)
        & (points[:, 1] >= y_min)
        & (points[:, 1] <= y_max)
        & (points[:, 2] >= z_min)
        & (points[:, 2] <= z_max)
    )
    return points[mask]


def build_stage11a_scene_config(random_seed: int = 1101) -> Dict[str, object]:
    """Return a JSON-serializable config for the Stage 11A synthetic scene."""
    return {
        "stage": "11A",
        "description": "Synthetic 3D pointcloud source for USV/mobile-robot mapping lessons.",
        "random_seed": random_seed,
        "world_bounds": {
            "x": (-2.0, 20.0),
            "y": (-10.0, 10.0),
            "z": (-0.5, 3.0),
        },
        "start_xy": (0.0, -8.0),
        "goal_xy": (18.0, 8.0),
        "water_or_ground": {
            "spacing_m": 0.42,
            "z_noise_std_m": 0.018,
        },
        "boxes": [
            {"center": (5.0, -3.2), "size": (2.0, 1.5, 1.1), "spacing_m": 0.12},
            {"center": (11.5, 2.4), "size": (2.5, 1.8, 1.4), "spacing_m": 0.14},
        ],
        "cylinders": [
            {"center": (14.5, -4.8), "radius_m": 0.65, "height_m": 1.5},
        ],
        "walls_or_banks": [
            {"x_range": (2.0, 19.0), "y": 8.6, "height_m": 1.8},
        ],
        "random_noise_count": 180,
        "outlier_count": 28,
        "z_noise_std_m": 0.025,
    }


def generate_synthetic_pointcloud(
    config: Mapping[str, object] | None = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[LabelId, str], str]:
    """
    Generate a deterministic Stage 11A synthetic point cloud.

    Returns:
        points: float array with shape (N, 3)
        labels: int array with shape (N,)
        label_names: mapping from label id to teaching label name
        scene_config_json: JSON string saved into the npz for reproducibility
    """
    scene_config: Dict[str, object] = dict(config or build_stage11a_scene_config())
    rng = np.random.default_rng(int(scene_config["random_seed"]))
    world_bounds = scene_config["world_bounds"]
    if not isinstance(world_bounds, Mapping):
        raise TypeError("scene_config['world_bounds'] must be a mapping")

    points_and_labels: List[Tuple[np.ndarray, np.ndarray]] = []

    ground_config = scene_config["water_or_ground"]
    if not isinstance(ground_config, Mapping):
        raise TypeError("scene_config['water_or_ground'] must be a mapping")
    ground_points = _sample_water_or_ground(
        rng=rng,
        x_range=world_bounds["x"],
        y_range=world_bounds["y"],
        spacing=float(ground_config["spacing_m"]),
        z_noise_std=float(ground_config["z_noise_std_m"]),
    )
    ground_points = _apply_distance_sparsity(ground_points, rng=rng, min_keep_prob=0.22)
    points_and_labels.append(_as_points_with_label(ground_points, 0))

    for box_config in scene_config["boxes"]:
        box_points = _sample_box_visible_surfaces(
            rng=rng,
            center=box_config["center"],
            size=box_config["size"],
            spacing=float(box_config["spacing_m"]),
            z_noise_std=float(scene_config["z_noise_std_m"]),
        )
        box_points = _apply_distance_sparsity(box_points, rng=rng, min_keep_prob=0.34)
        points_and_labels.append(_as_points_with_label(box_points, 1))

    for cylinder_config in scene_config["cylinders"]:
        cylinder_points = _sample_cylinder_visible_surface(
            rng=rng,
            center=cylinder_config["center"],
            radius=float(cylinder_config["radius_m"]),
            height=float(cylinder_config["height_m"]),
            angle_count=72,
            z_count=22,
            z_noise_std=float(scene_config["z_noise_std_m"]),
        )
        cylinder_points = _apply_distance_sparsity(cylinder_points, rng=rng, min_keep_prob=0.35)
        points_and_labels.append(_as_points_with_label(cylinder_points, 2))

    for wall_config in scene_config["walls_or_banks"]:
        wall_points = _sample_wall_or_bank(
            rng=rng,
            x_range=wall_config["x_range"],
            y=float(wall_config["y"]),
            height=float(wall_config["height_m"]),
            spacing_x=0.16,
            spacing_z=0.12,
            z_noise_std=float(scene_config["z_noise_std_m"]),
        )
        wall_points = _apply_distance_sparsity(wall_points, rng=rng, min_keep_prob=0.26)
        points_and_labels.append(_as_points_with_label(wall_points, 3))

    random_noise_points = _sample_uniform_points(
        rng=rng,
        count=int(scene_config["random_noise_count"]),
        x_range=world_bounds["x"],
        y_range=world_bounds["y"],
        z_range=(-0.08, 0.35),
    )
    points_and_labels.append(_as_points_with_label(random_noise_points, 4))

    outlier_points = _sample_uniform_points(
        rng=rng,
        count=int(scene_config["outlier_count"]),
        x_range=world_bounds["x"],
        y_range=world_bounds["y"],
        z_range=world_bounds["z"],
    )
    points_and_labels.append(_as_points_with_label(outlier_points, 5))

    points = np.vstack([item[0] for item in points_and_labels])
    labels = np.concatenate([item[1] for item in points_and_labels])

    clipped_points = _clip_to_world(points, world_bounds)
    keep_mask = (
        (points[:, 0] >= world_bounds["x"][0])
        & (points[:, 0] <= world_bounds["x"][1])
        & (points[:, 1] >= world_bounds["y"][0])
        & (points[:, 1] <= world_bounds["y"][1])
        & (points[:, 2] >= world_bounds["z"][0])
        & (points[:, 2] <= world_bounds["z"][1])
    )
    points = clipped_points
    labels = labels[keep_mask]

    shuffle_indices = rng.permutation(points.shape[0])
    points = points[shuffle_indices].astype(np.float32)
    labels = labels[shuffle_indices].astype(np.int16)

    scene_config_json = json.dumps(scene_config, ensure_ascii=True, sort_keys=True)
    return points, labels, LABEL_NAMES.copy(), scene_config_json


def count_labels(labels: Iterable[int]) -> Dict[int, int]:
    """Return a stable label-count dictionary containing every known label id."""
    label_array = np.asarray(list(labels), dtype=int)
    return {label_id: int(np.sum(label_array == label_id)) for label_id in LABEL_NAMES}
