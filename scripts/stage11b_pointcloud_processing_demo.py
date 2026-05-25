from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, Sequence, Tuple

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

from src.pointcloud_processing import (  # noqa: E402
    BoundingBox3D,
    bbox_to_csv_row,
    compute_bounding_boxes,
    crop_roi,
    euclidean_cluster,
    segment_water_or_ground,
    voxel_downsample,
)


def load_stage11a_pointcloud(input_path: Path) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    if not input_path.exists():
        raise FileNotFoundError(
            f"Missing Stage 11A input: {input_path}. Run scripts/stage11a_synthetic_pointcloud_demo.py first."
        )

    data = np.load(input_path, allow_pickle=False)
    points = np.asarray(data["points"], dtype=float)
    labels = np.asarray(data["labels"], dtype=int)
    scene_config = json.loads(str(data["scene_config"]))
    return points, labels, scene_config


def _plot_bev_points(
    ax: object,
    points: np.ndarray,
    title: str,
    color: str = "#2b8cbe",
    size: float = 4.0,
    alpha: float = 0.55,
) -> None:
    if points.size:
        ax.scatter(points[:, 0], points[:, 1], c=color, s=size, alpha=alpha, linewidths=0.0)
    ax.set_title(title)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)


def plot_processing_overview(
    raw_points: np.ndarray,
    roi_points: np.ndarray,
    downsampled_points: np.ndarray,
    obstacle_points: np.ndarray,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    flat_axes = axes.ravel()

    _plot_bev_points(flat_axes[0], raw_points, f"Raw BEV (N={raw_points.shape[0]})", "#4d4d4d", 3.5, 0.45)
    _plot_bev_points(flat_axes[1], roi_points, f"ROI Cropped BEV (N={roi_points.shape[0]})", "#1b9e77", 4.0, 0.50)
    _plot_bev_points(
        flat_axes[2],
        downsampled_points,
        f"Voxel Downsampled BEV (N={downsampled_points.shape[0]})",
        "#386cb0",
        5.0,
        0.58,
    )
    _plot_bev_points(
        flat_axes[3],
        obstacle_points,
        f"Obstacle Candidate BEV (N={obstacle_points.shape[0]})",
        "#d95f02",
        6.0,
        0.68,
    )

    for ax in flat_axes:
        ax.set_xlim(-2.0, 20.5)
        ax.set_ylim(-10.5, 10.5)

    fig.suptitle("Stage 11B PointCloud Preprocessing")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _cluster_color(index: int) -> Tuple[float, float, float, float]:
    colormap = plt.get_cmap("tab20")
    return colormap(index % 20)


def plot_clusters_with_bbox(
    clusters: Sequence[np.ndarray],
    bboxes: Sequence[BoundingBox3D],
    scene_config: Dict[str, object],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 7))

    for index, cluster in enumerate(clusters):
        color = _cluster_color(index)
        ax.scatter(cluster[:, 0], cluster[:, 1], c=[color], s=8, alpha=0.72, linewidths=0.0)

    for bbox in bboxes:
        color = _cluster_color(bbox.id)
        rect = patches.Rectangle(
            (bbox.min_x, bbox.min_y),
            bbox.size_x,
            bbox.size_y,
            linewidth=1.6,
            edgecolor=color,
            facecolor="none",
        )
        ax.add_patch(rect)
        ax.text(
            bbox.center_x,
            bbox.center_y,
            str(bbox.id),
            fontsize=10,
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": color, "alpha": 0.78},
        )

    start_x, start_y = scene_config.get("start_xy", (0.0, -8.0))
    goal_x, goal_y = scene_config.get("goal_xy", (18.0, 8.0))
    ax.scatter([start_x], [start_y], c="#2c7fb8", marker="o", s=90, edgecolors="black", label="start")
    ax.scatter([goal_x], [goal_y], c="#f03b20", marker="X", s=120, edgecolors="black", label="goal")
    ax.text(start_x + 0.25, start_y + 0.25, "start", fontsize=10)
    ax.text(goal_x + 0.25, goal_y + 0.25, "goal", fontsize=10)

    ax.set_xlim(-2.0, 20.5)
    ax.set_ylim(-10.5, 10.5)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)
    ax.set_title(f"Stage 11B Euclidean Clusters and 3D BBox BEV (clusters={len(clusters)})")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_bboxes_csv(bboxes: Sequence[BoundingBox3D], output_path: Path) -> None:
    fieldnames = [
        "id",
        "point_count",
        "center_x",
        "center_y",
        "center_z",
        "min_x",
        "min_y",
        "min_z",
        "max_x",
        "max_y",
        "max_z",
        "size_x",
        "size_y",
        "size_z",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for bbox in bboxes:
            writer.writerow(bbox_to_csv_row(bbox))


def main() -> None:
    input_path = PROJECT_ROOT / "outputs" / "stage11a_synthetic_pointcloud.npz"
    points, labels, scene_config = load_stage11a_pointcloud(input_path)

    x_range = (-1.0, 20.0)
    y_range = (-10.0, 10.0)
    z_range = (-0.5, 3.0)
    voxel_size = 0.15
    water_z = 0.0
    z_threshold = 0.15
    cluster_tolerance = 0.45
    min_cluster_size = 20
    max_cluster_size = 5000

    roi_points = crop_roi(points, x_range=x_range, y_range=y_range, z_range=z_range)
    downsampled_points = voxel_downsample(roi_points, voxel_size=voxel_size)
    ground_points, obstacle_points = segment_water_or_ground(
        downsampled_points,
        water_z=water_z,
        z_threshold=z_threshold,
    )
    clusters = euclidean_cluster(
        obstacle_points,
        cluster_tolerance=cluster_tolerance,
        min_cluster_size=min_cluster_size,
        max_cluster_size=max_cluster_size,
    )
    bboxes = compute_bounding_boxes(clusters)

    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    processing_image_path = output_dir / "stage11b_pointcloud_processing.png"
    clusters_image_path = output_dir / "stage11b_clusters_bbox.png"
    object_list_path = output_dir / "stage11b_object_list.csv"

    plot_processing_overview(
        raw_points=points,
        roi_points=roi_points,
        downsampled_points=downsampled_points,
        obstacle_points=obstacle_points,
        output_path=processing_image_path,
    )
    plot_clusters_with_bbox(
        clusters=clusters,
        bboxes=bboxes,
        scene_config=scene_config,
        output_path=clusters_image_path,
    )
    save_bboxes_csv(bboxes, object_list_path)

    keep_ratio = downsampled_points.shape[0] / max(roi_points.shape[0], 1)
    print("Stage 11B pointcloud processing demo summary")
    print(f"raw points: {points.shape[0]}")
    print(f"ROI points: {roi_points.shape[0]}")
    print(f"downsampled points: {downsampled_points.shape[0]}")
    print(f"downsample keep ratio: {keep_ratio:.3f}")
    print(f"ground points: {ground_points.shape[0]}")
    print(f"obstacle candidate points: {obstacle_points.shape[0]}")
    print(f"cluster count: {len(clusters)}")
    print("bbox summary:")
    for bbox in bboxes:
        print(
            f"  id={bbox.id} points={bbox.point_count} "
            f"center=({bbox.center_x:.2f}, {bbox.center_y:.2f}, {bbox.center_z:.2f}) "
            f"size=({bbox.size_x:.2f}, {bbox.size_y:.2f}, {bbox.size_z:.2f})"
        )
    print(f"saved image path: {processing_image_path}")
    print(f"saved image path: {clusters_image_path}")
    print(f"saved csv path: {object_list_path}")
    print("Stage 11B finished")


if __name__ == "__main__":
    main()
