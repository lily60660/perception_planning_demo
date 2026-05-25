from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, Tuple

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

from src.pointcloud_synthetic import (  # noqa: E402
    count_labels,
    generate_synthetic_pointcloud,
)


LABEL_STYLES: Dict[int, Dict[str, object]] = {
    0: {"color": "#54a6c8", "marker": ".", "size": 5, "alpha": 0.42},
    1: {"color": "#d95f02", "marker": "s", "size": 8, "alpha": 0.78},
    2: {"color": "#1b9e77", "marker": "^", "size": 10, "alpha": 0.82},
    3: {"color": "#7570b3", "marker": "|", "size": 18, "alpha": 0.80},
    4: {"color": "#666666", "marker": "x", "size": 9, "alpha": 0.45},
    5: {"color": "#e7298a", "marker": "*", "size": 20, "alpha": 0.85},
}


def _style_for_label(label_id: int) -> Dict[str, object]:
    return LABEL_STYLES.get(label_id, {"color": "black", "marker": ".", "size": 6, "alpha": 0.6})


def _set_3d_axes_equal(ax: object, world_bounds: Dict[str, Tuple[float, float]]) -> None:
    x_min, x_max = world_bounds["x"]
    y_min, y_max = world_bounds["y"]
    z_min, z_max = world_bounds["z"]
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_zlim(z_min, z_max)
    ax.set_box_aspect((x_max - x_min, y_max - y_min, z_max - z_min))


def plot_pointcloud_3d(
    points: np.ndarray,
    labels: np.ndarray,
    label_names: Dict[int, str],
    scene_config: Dict[str, object],
    output_path: Path,
) -> None:
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    for label_id, label_name in label_names.items():
        mask = labels == label_id
        if not np.any(mask):
            continue
        style = _style_for_label(label_id)
        label_points = points[mask]
        ax.scatter(
            label_points[:, 0],
            label_points[:, 1],
            label_points[:, 2],
            c=str(style["color"]),
            marker=str(style["marker"]),
            s=float(style["size"]),
            alpha=float(style["alpha"]),
            linewidths=0.4,
            label=f"{label_id}: {label_name}",
        )

    ax.set_title(f"Stage 11A Synthetic 3D PointCloud (N={points.shape[0]})")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    _set_3d_axes_equal(ax, scene_config["world_bounds"])
    ax.view_init(elev=24, azim=-62)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_pointcloud_bev(
    points: np.ndarray,
    labels: np.ndarray,
    label_names: Dict[int, str],
    scene_config: Dict[str, object],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 7))

    for label_id, label_name in label_names.items():
        mask = labels == label_id
        if not np.any(mask):
            continue
        style = _style_for_label(label_id)
        label_points = points[mask]
        ax.scatter(
            label_points[:, 0],
            label_points[:, 1],
            c=str(style["color"]),
            marker=str(style["marker"]),
            s=float(style["size"]) * 1.25,
            alpha=float(style["alpha"]),
            linewidths=0.4,
            label=f"{label_id}: {label_name}",
        )

    start_x, start_y = scene_config["start_xy"]
    goal_x, goal_y = scene_config["goal_xy"]
    ax.scatter([start_x], [start_y], c="#2c7fb8", marker="o", s=90, edgecolors="black", label="start")
    ax.scatter([goal_x], [goal_y], c="#f03b20", marker="X", s=120, edgecolors="black", label="goal")
    ax.text(start_x + 0.25, start_y + 0.25, "start", fontsize=10)
    ax.text(goal_x + 0.25, goal_y + 0.25, "goal", fontsize=10)

    world_bounds = scene_config["world_bounds"]
    ax.set_xlim(world_bounds["x"])
    ax.set_ylim(world_bounds["y"])
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)
    ax.set_title(f"Stage 11A BEV Projection (N={points.shape[0]})")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    points, labels, label_names, scene_config_json = generate_synthetic_pointcloud()
    scene_config = json.loads(scene_config_json)

    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    npz_path = output_dir / "stage11a_synthetic_pointcloud.npz"
    image_3d_path = output_dir / "stage11a_synthetic_pointcloud_3d.png"
    image_bev_path = output_dir / "stage11a_synthetic_pointcloud_bev.png"

    label_name_array = np.asarray(
        [label_names[label_id] for label_id in sorted(label_names)],
        dtype="<U32",
    )
    np.savez_compressed(
        npz_path,
        points=points,
        labels=labels,
        label_names=label_name_array,
        scene_config=np.asarray(scene_config_json),
    )

    plot_pointcloud_3d(
        points=points,
        labels=labels,
        label_names=label_names,
        scene_config=scene_config,
        output_path=image_3d_path,
    )
    plot_pointcloud_bev(
        points=points,
        labels=labels,
        label_names=label_names,
        scene_config=scene_config,
        output_path=image_bev_path,
    )

    print("Stage 11A synthetic pointcloud demo summary")
    print(f"total points: {points.shape[0]}")
    print("label counts:")
    for label_id, count in count_labels(labels).items():
        print(f"  {label_id}: {label_names[label_id]} = {count}")
    print(f"saved npz path: {npz_path}")
    print(f"saved image path: {image_3d_path}")
    print(f"saved image path: {image_bev_path}")
    print("Stage 11A finished")


if __name__ == "__main__":
    main()
