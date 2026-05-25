from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle

from src.dynamic_obstacles import DynamicObstacle, EgoVessel
from src.world import CircleObstacle, RectangleObstacle, WorldBounds

Point2D = Tuple[float, float]
Obstacle = Union[CircleObstacle, RectangleObstacle]


def _draw_world_obstacles(ax: plt.Axes, obstacles: Sequence[Obstacle], fill_alpha: float = 0.4) -> None:
    circle_label_used = False
    rectangle_label_used = False

    for obstacle in obstacles:
        if isinstance(obstacle, CircleObstacle):
            label = "Circle obstacle" if not circle_label_used else None
            patch = Circle(
                (obstacle.center_x, obstacle.center_y),
                obstacle.radius,
                facecolor="tab:red",
                edgecolor="black",
                alpha=fill_alpha,
                label=label,
            )
            circle_label_used = True
        elif isinstance(obstacle, RectangleObstacle):
            label = "Rectangle obstacle" if not rectangle_label_used else None
            patch = Rectangle(
                (obstacle.min_x, obstacle.min_y),
                obstacle.max_x - obstacle.min_x,
                obstacle.max_y - obstacle.min_y,
                facecolor="tab:orange",
                edgecolor="black",
                alpha=fill_alpha,
                label=label,
            )
            rectangle_label_used = True
        else:
            continue

        ax.add_patch(patch)


def _plot_path(ax: plt.Axes, path_in_world: Sequence[Point2D]) -> None:
    if not path_in_world:
        return

    path_x = [point[0] for point in path_in_world]
    path_y = [point[1] for point in path_in_world]
    ax.plot(path_x, path_y, color="tab:blue", linewidth=2.0, label="A* path")


def _grid_extent(world_bounds: WorldBounds, grid: np.ndarray, resolution: float) -> Tuple[float, float, float, float]:
    min_x, _, min_y, _ = world_bounds
    return (
        min_x,
        min_x + grid.shape[1] * resolution,
        min_y,
        min_y + grid.shape[0] * resolution,
    )


def _occupied_cell_centers(
    occupancy_grid: np.ndarray,
    world_bounds: WorldBounds,
    resolution: float,
) -> Tuple[np.ndarray, np.ndarray]:
    occupied_rows, occupied_cols = np.nonzero(occupancy_grid)
    if occupied_rows.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    min_x, _, min_y, _ = world_bounds
    occupied_x = min_x + (occupied_cols + 0.5) * resolution
    occupied_y = min_y + (occupied_rows + 0.5) * resolution
    return occupied_x, occupied_y


def _cluster_colors(cluster_count: int) -> List[Tuple[float, float, float, float]]:
    color_map = plt.get_cmap("tab10")
    return [color_map(index % 10) for index in range(cluster_count)]


def _draw_obstacle_bounding_boxes(
    ax: plt.Axes,
    obstacles: Sequence[Dict[str, object]],
    colors: Sequence[Tuple[float, float, float, float]],
    show_centers: bool = False,
    box_label_prefix: str = "Cluster",
) -> None:
    for obstacle, color in zip(obstacles, colors):
        min_x = float(obstacle["min_x"])
        min_y = float(obstacle["min_y"])
        max_x = float(obstacle["max_x"])
        max_y = float(obstacle["max_y"])
        center_x = float(obstacle["center_x"])
        center_y = float(obstacle["center_y"])
        obstacle_id = int(obstacle["id"])

        rectangle = Rectangle(
            (min_x, min_y),
            max_x - min_x,
            max_y - min_y,
            fill=False,
            edgecolor=color,
            linewidth=2.0,
            linestyle="--",
            label=f"{box_label_prefix} {obstacle_id} bbox",
        )
        ax.add_patch(rectangle)

        if show_centers:
            ax.scatter(
                center_x,
                center_y,
                color=color,
                marker="x",
                s=60,
                linewidths=2.0,
                label=f"{box_label_prefix} {obstacle_id} center",
                zorder=4,
            )


def visualize_demo(
    world_bounds: WorldBounds,
    resolution: float,
    obstacles: List[Obstacle],
    occupancy_grid: np.ndarray,
    inflated_grid: np.ndarray,
    start_world: Point2D,
    goal_world: Point2D,
    path_in_world: Sequence[Point2D],
    output_path: Path,
) -> None:
    """Save a two-panel figure showing raw obstacles and inflated-grid planning."""
    min_x, max_x, min_y, max_y = world_bounds

    figure, axes = plt.subplots(1, 2, figsize=(14, 6))

    world_ax = axes[0]
    _draw_world_obstacles(world_ax, obstacles)
    _plot_path(world_ax, path_in_world)
    world_ax.scatter(start_world[0], start_world[1], color="green", s=80, label="Start", zorder=3)
    world_ax.scatter(goal_world[0], goal_world[1], color="purple", s=80, label="Goal", zorder=3)
    world_ax.set_xlim(min_x, max_x)
    world_ax.set_ylim(min_y, max_y)
    world_ax.set_aspect("equal")
    world_ax.grid(True, linestyle="--", alpha=0.3)
    world_ax.set_title("Continuous World and Original Obstacles")
    world_ax.set_xlabel("x [m]")
    world_ax.set_ylabel("y [m]")
    world_ax.legend(loc="upper left")

    grid_extent = _grid_extent(world_bounds, inflated_grid, resolution)

    grid_ax = axes[1]
    grid_ax.imshow(
        inflated_grid,
        origin="lower",
        extent=grid_extent,
        cmap="Greys",
        interpolation="nearest",
        alpha=0.85,
    )
    _plot_path(grid_ax, path_in_world)
    grid_ax.scatter(start_world[0], start_world[1], color="green", s=80, label="Start", zorder=3)
    grid_ax.scatter(goal_world[0], goal_world[1], color="purple", s=80, label="Goal", zorder=3)
    grid_ax.contour(
        occupancy_grid,
        levels=[0.5],
        colors=["tab:red"],
        linewidths=1.0,
        origin="lower",
        extent=grid_extent,
    )
    grid_ax.set_xlim(min_x, max_x)
    grid_ax.set_ylim(min_y, max_y)
    grid_ax.set_aspect("equal")
    grid_ax.set_title("Inflated Occupancy Grid and A* Path")
    grid_ax.set_xlabel("x [m]")
    grid_ax.set_ylabel("y [m]")
    grid_ax.legend(loc="upper left")

    figure.suptitle("Stage 1: Grid Map + Obstacle Inflation + A* Planning", fontsize=14)
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_lidar_stage2(
    world_bounds: WorldBounds,
    resolution: float,
    obstacles: List[Obstacle],
    lidar_pose: Tuple[float, float, float],
    angles: np.ndarray,
    ranges: np.ndarray,
    range_max: float,
    hit_points: np.ndarray,
    occupancy_grid: np.ndarray,
    inflated_grid: np.ndarray,
    start_world: Point2D,
    goal_world: Point2D,
    path_in_world: Sequence[Point2D],
    output_path: Path,
) -> None:
    """Visualize LiDAR perception, grid generation, inflation, and A* planning."""
    min_x, max_x, min_y, max_y = world_bounds
    lidar_x, lidar_y, lidar_yaw = lidar_pose

    figure, axes = plt.subplots(1, 2, figsize=(15, 6.5))

    left_ax = axes[0]
    _draw_world_obstacles(left_ax, obstacles)

    ray_stride = max(1, len(angles) // 30)
    ray_label_used = False
    for relative_angle, measured_range in zip(angles[::ray_stride], ranges[::ray_stride]):
        ray_length = min(float(measured_range), range_max)
        world_angle = lidar_yaw + float(relative_angle)
        ray_end_x = lidar_x + ray_length * np.cos(world_angle)
        ray_end_y = lidar_y + ray_length * np.sin(world_angle)
        left_ax.plot(
            [lidar_x, ray_end_x],
            [lidar_y, ray_end_y],
            color="tab:cyan",
            alpha=0.28,
            linewidth=0.8,
            label="Sampled LiDAR rays" if not ray_label_used else None,
        )
        ray_label_used = True

    if hit_points.size > 0:
        left_ax.scatter(
            hit_points[:, 0],
            hit_points[:, 1],
            s=12,
            color="black",
            alpha=0.75,
            label="LiDAR hit points",
            zorder=3,
        )

    left_ax.scatter(lidar_x, lidar_y, marker="^", color="tab:blue", s=90, label="LiDAR pose", zorder=4)
    left_ax.scatter(start_world[0], start_world[1], color="green", s=80, label="Start", zorder=4)
    left_ax.scatter(goal_world[0], goal_world[1], color="purple", s=80, label="Goal", zorder=4)
    left_ax.set_xlim(min_x, max_x)
    left_ax.set_ylim(min_y, max_y)
    left_ax.set_aspect("equal")
    left_ax.grid(True, linestyle="--", alpha=0.3)
    left_ax.set_title("Stage 2: Simulated 2D LiDAR in Continuous World")
    left_ax.set_xlabel("x [m]")
    left_ax.set_ylabel("y [m]")
    left_ax.legend(loc="upper left")

    right_ax = axes[1]
    grid_extent = _grid_extent(world_bounds, inflated_grid, resolution)
    right_ax.imshow(
        inflated_grid,
        origin="lower",
        extent=grid_extent,
        cmap="Greys",
        interpolation="nearest",
        alpha=0.85,
    )

    occupied_x, occupied_y = _occupied_cell_centers(occupancy_grid, world_bounds, resolution)
    if occupied_x.size > 0:
        right_ax.scatter(
            occupied_x,
            occupied_y,
            color="tab:red",
            s=12,
            marker="s",
            label="Perceived occupied cells",
            zorder=3,
        )

    _plot_path(right_ax, path_in_world)
    right_ax.scatter(start_world[0], start_world[1], color="green", s=80, label="Start", zorder=4)
    right_ax.scatter(goal_world[0], goal_world[1], color="purple", s=80, label="Goal", zorder=4)
    right_ax.scatter(lidar_x, lidar_y, marker="^", color="tab:blue", s=90, label="LiDAR pose", zorder=4)
    right_ax.set_xlim(min_x, max_x)
    right_ax.set_ylim(min_y, max_y)
    right_ax.set_aspect("equal")
    right_ax.set_title("Perceived Grid, Obstacle Inflation, and A* Path")
    right_ax.set_xlabel("x [m]")
    right_ax.set_ylabel("y [m]")

    inflated_patch = Patch(facecolor="0.55", alpha=0.85, label="Inflated obstacle cells")
    legend_handles = [
        inflated_patch,
        Line2D([], [], color="tab:blue", linewidth=2.0, label="A* path"),
        Line2D([], [], color="tab:red", marker="s", linestyle="None", markersize=6, label="Perceived occupied cells"),
        Line2D([], [], color="green", marker="o", linestyle="None", markersize=8, label="Start"),
        Line2D([], [], color="purple", marker="o", linestyle="None", markersize=8, label="Goal"),
        Line2D([], [], color="tab:blue", marker="^", linestyle="None", markersize=8, label="LiDAR pose"),
    ]
    right_ax.legend(handles=legend_handles, loc="upper left")

    figure.suptitle("Stage 2: LiDAR Range Scan to Grid-Based Planning", fontsize=14)
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_lidar_clustering_stage3(
    world_bounds: WorldBounds,
    resolution: float,
    obstacles: List[Obstacle],
    lidar_pose: Tuple[float, float, float],
    hit_points: np.ndarray,
    clusters: Sequence[np.ndarray],
    perceived_obstacles: Sequence[Dict[str, object]],
    occupancy_grid: np.ndarray,
    inflated_grid: np.ndarray,
    start_world: Point2D,
    goal_world: Point2D,
    path_in_world: Sequence[Point2D],
    output_path: Path,
) -> None:
    """Visualize LiDAR point clustering, obstacle extraction, and A* planning."""
    min_x, max_x, min_y, max_y = world_bounds
    lidar_x, lidar_y, _ = lidar_pose
    cluster_colors = _cluster_colors(len(clusters))

    figure, axes = plt.subplots(1, 2, figsize=(15.5, 6.5))

    left_ax = axes[0]
    _draw_world_obstacles(left_ax, obstacles)
    if hit_points.size > 0:
        left_ax.scatter(
            hit_points[:, 0],
            hit_points[:, 1],
            color="0.65",
            s=10,
            alpha=0.45,
            label="All LiDAR hit points",
            zorder=2,
        )

    for cluster_index, (cluster_points, color) in enumerate(zip(clusters, cluster_colors)):
        left_ax.scatter(
            cluster_points[:, 0],
            cluster_points[:, 1],
            color=color,
            s=18,
            label=f"Cluster {cluster_index}",
            zorder=3,
        )

    _draw_obstacle_bounding_boxes(
        left_ax,
        perceived_obstacles,
        cluster_colors,
        show_centers=True,
        box_label_prefix="Cluster",
    )
    left_ax.scatter(lidar_x, lidar_y, marker="^", color="tab:blue", s=90, label="LiDAR pose", zorder=5)
    left_ax.scatter(start_world[0], start_world[1], color="green", s=80, label="Start", zorder=5)
    left_ax.scatter(goal_world[0], goal_world[1], color="purple", s=80, label="Goal", zorder=5)
    left_ax.set_xlim(min_x, max_x)
    left_ax.set_ylim(min_y, max_y)
    left_ax.set_aspect("equal")
    left_ax.grid(True, linestyle="--", alpha=0.3)
    left_ax.set_title("Stage 3: LiDAR Hit Point Clustering")
    left_ax.set_xlabel("x [m]")
    left_ax.set_ylabel("y [m]")
    left_ax.legend(loc="upper left", fontsize=9)

    right_ax = axes[1]
    grid_extent = _grid_extent(world_bounds, inflated_grid, resolution)
    right_ax.imshow(
        inflated_grid,
        origin="lower",
        extent=grid_extent,
        cmap="Greys",
        interpolation="nearest",
        alpha=0.85,
    )

    occupied_x, occupied_y = _occupied_cell_centers(occupancy_grid, world_bounds, resolution)
    if occupied_x.size > 0:
        right_ax.scatter(
            occupied_x,
            occupied_y,
            color="tab:red",
            s=12,
            marker="s",
            alpha=0.9,
            label="Perceived occupied cells",
            zorder=3,
        )

    _draw_obstacle_bounding_boxes(
        right_ax,
        perceived_obstacles,
        cluster_colors,
        show_centers=False,
        box_label_prefix="Cluster",
    )
    _plot_path(right_ax, path_in_world)
    right_ax.scatter(start_world[0], start_world[1], color="green", s=80, label="Start", zorder=5)
    right_ax.scatter(goal_world[0], goal_world[1], color="purple", s=80, label="Goal", zorder=5)
    right_ax.scatter(lidar_x, lidar_y, marker="^", color="tab:blue", s=90, label="LiDAR pose", zorder=5)
    right_ax.set_xlim(min_x, max_x)
    right_ax.set_ylim(min_y, max_y)
    right_ax.set_aspect("equal")
    right_ax.set_title("Perceived Grid, Cluster BBoxes, and A* Path")
    right_ax.set_xlabel("x [m]")
    right_ax.set_ylabel("y [m]")

    inflated_patch = Patch(facecolor="0.55", alpha=0.85, label="Inflated obstacle cells")
    bbox_handle = Line2D([], [], color="black", linestyle="--", linewidth=2.0, label="Cluster bounding boxes")
    legend_handles = [
        inflated_patch,
        Line2D([], [], color="tab:red", marker="s", linestyle="None", markersize=6, label="Perceived occupied cells"),
        bbox_handle,
        Line2D([], [], color="tab:blue", linewidth=2.0, label="A* path"),
        Line2D([], [], color="green", marker="o", linestyle="None", markersize=8, label="Start"),
        Line2D([], [], color="purple", marker="o", linestyle="None", markersize=8, label="Goal"),
        Line2D([], [], color="tab:blue", marker="^", linestyle="None", markersize=8, label="LiDAR pose"),
    ]
    right_ax.legend(handles=legend_handles, loc="upper left")

    figure.suptitle("Stage 3: LiDAR Clustering to Structured Obstacles", fontsize=14)
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_ray_tracing_stage4(
    world_bounds: WorldBounds,
    resolution: float,
    obstacles: List[Obstacle],
    lidar_pose: Tuple[float, float, float],
    angles: np.ndarray,
    ranges: np.ndarray,
    range_max: float,
    hit_points: np.ndarray,
    trinary_grid: np.ndarray,
    inflated_planning_grid: np.ndarray,
    treat_unknown_as_obstacle: bool,
    start_world: Point2D,
    goal_world: Point2D,
    path_in_world: Sequence[Point2D],
    output_path: Path,
) -> None:
    """Visualize ray tracing, trinary occupancy mapping, and A* planning."""
    min_x, max_x, min_y, max_y = world_bounds
    lidar_x, lidar_y, lidar_yaw = lidar_pose

    figure, axes = plt.subplots(1, 3, figsize=(19, 6.2))

    left_ax = axes[0]
    _draw_world_obstacles(left_ax, obstacles)

    ray_stride = max(1, len(angles) // 30)
    ray_label_used = False
    for relative_angle, measured_range in zip(angles[::ray_stride], ranges[::ray_stride]):
        ray_length = min(float(measured_range), range_max)
        world_angle = lidar_yaw + float(relative_angle)
        ray_end_x = lidar_x + ray_length * np.cos(world_angle)
        ray_end_y = lidar_y + ray_length * np.sin(world_angle)
        left_ax.plot(
            [lidar_x, ray_end_x],
            [lidar_y, ray_end_y],
            color="tab:cyan",
            alpha=0.28,
            linewidth=0.8,
            label="Sampled LiDAR rays" if not ray_label_used else None,
        )
        ray_label_used = True

    if hit_points.size > 0:
        left_ax.scatter(
            hit_points[:, 0],
            hit_points[:, 1],
            s=12,
            color="black",
            alpha=0.75,
            label="LiDAR hit points",
            zorder=3,
        )

    left_ax.scatter(lidar_x, lidar_y, marker="^", color="tab:blue", s=90, label="LiDAR pose", zorder=4)
    left_ax.scatter(start_world[0], start_world[1], color="green", s=80, label="Start", zorder=4)
    left_ax.scatter(goal_world[0], goal_world[1], color="purple", s=80, label="Goal", zorder=4)
    left_ax.set_xlim(min_x, max_x)
    left_ax.set_ylim(min_y, max_y)
    left_ax.set_aspect("equal")
    left_ax.grid(True, linestyle="--", alpha=0.3)
    left_ax.set_title("Stage 4: LiDAR Rays and Hit Points")
    left_ax.set_xlabel("x [m]")
    left_ax.set_ylabel("y [m]")
    left_ax.legend(loc="upper left", fontsize=9)

    middle_ax = axes[1]
    trinary_extent = _grid_extent(world_bounds, trinary_grid, resolution)
    trinary_display = trinary_grid + 1
    trinary_cmap = ListedColormap(["#d9d9d9", "#ffffff", "#111111"])
    middle_ax.imshow(
        trinary_display,
        origin="lower",
        extent=trinary_extent,
        cmap=trinary_cmap,
        interpolation="nearest",
        vmin=0,
        vmax=2,
    )
    middle_ax.scatter(lidar_x, lidar_y, marker="^", color="tab:blue", s=90, label="LiDAR pose", zorder=4)
    middle_ax.set_xlim(min_x, max_x)
    middle_ax.set_ylim(min_y, max_y)
    middle_ax.set_aspect("equal")
    middle_ax.set_title("Trinary Grid: Unknown / Free / Occupied")
    middle_ax.set_xlabel("x [m]")
    middle_ax.set_ylabel("y [m]")
    middle_ax.legend(
        handles=[
            Patch(facecolor="#d9d9d9", edgecolor="black", label="Unknown"),
            Patch(facecolor="#ffffff", edgecolor="black", label="Free"),
            Patch(facecolor="#111111", edgecolor="black", label="Occupied"),
            Line2D([], [], color="tab:blue", marker="^", linestyle="None", markersize=8, label="LiDAR pose"),
        ],
        loc="upper left",
        fontsize=9,
    )

    right_ax = axes[2]
    planning_extent = _grid_extent(world_bounds, inflated_planning_grid, resolution)
    right_ax.imshow(
        inflated_planning_grid,
        origin="lower",
        extent=planning_extent,
        cmap="Greys",
        interpolation="nearest",
        alpha=0.85,
    )
    _plot_path(right_ax, path_in_world)
    right_ax.scatter(start_world[0], start_world[1], color="green", s=80, label="Start", zorder=4)
    right_ax.scatter(goal_world[0], goal_world[1], color="purple", s=80, label="Goal", zorder=4)
    right_ax.scatter(lidar_x, lidar_y, marker="^", color="tab:blue", s=90, label="LiDAR pose", zorder=4)
    right_ax.set_xlim(min_x, max_x)
    right_ax.set_ylim(min_y, max_y)
    right_ax.set_aspect("equal")
    right_ax.set_title(
        f"Inflated Planning Grid and A* Path\n"
        f"treat_unknown_as_obstacle={treat_unknown_as_obstacle}"
    )
    right_ax.set_xlabel("x [m]")
    right_ax.set_ylabel("y [m]")
    right_ax.legend(
        handles=[
            Patch(facecolor="0.55", edgecolor="black", alpha=0.85, label="Inflated obstacle cells"),
            Line2D([], [], color="tab:blue", linewidth=2.0, label="A* path"),
            Line2D([], [], color="green", marker="o", linestyle="None", markersize=8, label="Start"),
            Line2D([], [], color="purple", marker="o", linestyle="None", markersize=8, label="Goal"),
            Line2D([], [], color="tab:blue", marker="^", linestyle="None", markersize=8, label="LiDAR pose"),
        ],
        loc="upper left",
        fontsize=9,
    )

    figure.suptitle("Stage 4: Ray Tracing to Trinary Occupancy Mapping", fontsize=14)
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_multiframe_mapping_stage5(
    world_bounds: WorldBounds,
    resolution: float,
    obstacles: List[Obstacle],
    scan_frames: Sequence[Tuple[Tuple[float, float, float], np.ndarray, np.ndarray, np.ndarray]],
    range_max: float,
    global_trinary_grid: np.ndarray,
    inflated_planning_grid: np.ndarray,
    treat_unknown_as_obstacle: bool,
    start_world: Point2D,
    goal_world: Point2D,
    path_in_world: Sequence[Point2D],
    output_path: Path,
) -> None:
    """Visualize multi-frame LiDAR mapping and planning on the fused map."""
    min_x, max_x, min_y, max_y = world_bounds
    pose_colors = _cluster_colors(len(scan_frames))

    figure, axes = plt.subplots(1, 3, figsize=(19.5, 6.3))

    left_ax = axes[0]
    _draw_world_obstacles(left_ax, obstacles)

    for frame_index, (scan_frame, color) in enumerate(zip(scan_frames, pose_colors)):
        robot_pose, angles, ranges, hit_points = scan_frame
        robot_x, robot_y, robot_yaw = robot_pose

        ray_stride = max(1, len(angles) // 18)
        ray_label = "Sampled LiDAR rays" if frame_index == 0 else None
        for relative_angle, measured_range in zip(angles[::ray_stride], ranges[::ray_stride]):
            ray_length = min(float(measured_range), range_max)
            world_angle = robot_yaw + float(relative_angle)
            ray_end_x = robot_x + ray_length * np.cos(world_angle)
            ray_end_y = robot_y + ray_length * np.sin(world_angle)
            left_ax.plot(
                [robot_x, ray_end_x],
                [robot_y, ray_end_y],
                color=color,
                alpha=0.12,
                linewidth=0.7,
                label=ray_label,
            )
            ray_label = None

        if hit_points.size > 0:
            left_ax.scatter(
                hit_points[:, 0],
                hit_points[:, 1],
                color=color,
                s=6,
                alpha=0.25,
                zorder=2,
            )

        left_ax.scatter(
            robot_x,
            robot_y,
            marker="^",
            color=color,
            s=85,
            label=f"Pose {frame_index}",
            zorder=4,
        )
        left_ax.annotate(
            str(frame_index),
            (robot_x, robot_y),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=8,
            color="black",
        )

    left_ax.scatter(start_world[0], start_world[1], color="green", s=80, label="Start", zorder=5)
    left_ax.scatter(goal_world[0], goal_world[1], color="purple", s=80, label="Goal", zorder=5)
    left_ax.set_xlim(min_x, max_x)
    left_ax.set_ylim(min_y, max_y)
    left_ax.set_aspect("equal")
    left_ax.grid(True, linestyle="--", alpha=0.3)
    left_ax.set_title("Stage 5: Multiple Robot Poses and LiDAR Coverage")
    left_ax.set_xlabel("x [m]")
    left_ax.set_ylabel("y [m]")
    left_ax.legend(loc="upper left", fontsize=8)

    middle_ax = axes[1]
    trinary_extent = _grid_extent(world_bounds, global_trinary_grid, resolution)
    trinary_display = global_trinary_grid + 1
    trinary_cmap = ListedColormap(["#d9d9d9", "#ffffff", "#111111"])
    middle_ax.imshow(
        trinary_display,
        origin="lower",
        extent=trinary_extent,
        cmap=trinary_cmap,
        interpolation="nearest",
        vmin=0,
        vmax=2,
    )

    for frame_index, (scan_frame, color) in enumerate(zip(scan_frames, pose_colors)):
        robot_pose, _, _, _ = scan_frame
        robot_x, robot_y, _ = robot_pose
        middle_ax.scatter(robot_x, robot_y, marker="^", color=color, s=85, zorder=4)
        middle_ax.annotate(
            str(frame_index),
            (robot_x, robot_y),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=8,
            color="black",
        )

    middle_ax.set_xlim(min_x, max_x)
    middle_ax.set_ylim(min_y, max_y)
    middle_ax.set_aspect("equal")
    middle_ax.set_title("Fused Global Trinary Grid")
    middle_ax.set_xlabel("x [m]")
    middle_ax.set_ylabel("y [m]")
    middle_ax.legend(
        handles=[
            Patch(facecolor="#d9d9d9", edgecolor="black", label="Unknown"),
            Patch(facecolor="#ffffff", edgecolor="black", label="Free"),
            Patch(facecolor="#111111", edgecolor="black", label="Occupied"),
            Line2D([], [], color="tab:blue", marker="^", linestyle="None", markersize=8, label="Robot poses"),
        ],
        loc="upper left",
        fontsize=9,
    )

    right_ax = axes[2]
    planning_extent = _grid_extent(world_bounds, inflated_planning_grid, resolution)
    right_ax.imshow(
        inflated_planning_grid,
        origin="lower",
        extent=planning_extent,
        cmap="Greys",
        interpolation="nearest",
        alpha=0.85,
    )
    _plot_path(right_ax, path_in_world)
    right_ax.scatter(start_world[0], start_world[1], color="green", s=80, label="Start", zorder=4)
    right_ax.scatter(goal_world[0], goal_world[1], color="purple", s=80, label="Goal", zorder=4)
    right_ax.set_xlim(min_x, max_x)
    right_ax.set_ylim(min_y, max_y)
    right_ax.set_aspect("equal")
    right_ax.set_title(
        f"Planning on Fused Map\n"
        f"treat_unknown_as_obstacle={treat_unknown_as_obstacle}"
    )
    right_ax.set_xlabel("x [m]")
    right_ax.set_ylabel("y [m]")
    right_ax.legend(
        handles=[
            Patch(facecolor="0.55", edgecolor="black", alpha=0.85, label="Inflated obstacle cells"),
            Line2D([], [], color="tab:blue", linewidth=2.0, label="A* path"),
            Line2D([], [], color="green", marker="o", linestyle="None", markersize=8, label="Start"),
            Line2D([], [], color="purple", marker="o", linestyle="None", markersize=8, label="Goal"),
        ],
        loc="upper left",
        fontsize=9,
    )

    figure.suptitle("Stage 5: Multi-Frame LiDAR Mapping and Planning", fontsize=14)
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_costmap_stage6(
    world_bounds: WorldBounds,
    resolution: float,
    robot_poses: Sequence[Tuple[float, float, float]],
    global_trinary_grid: np.ndarray,
    binary_obstacle_grid: np.ndarray,
    costmap: np.ndarray,
    inflated_obstacle_grid: np.ndarray,
    start_world: Point2D,
    goal_world: Point2D,
    normal_path_in_world: Sequence[Point2D],
    cost_aware_path_in_world: Sequence[Point2D],
    output_path: Path,
) -> None:
    """Visualize the fused map, risk costmap, and path comparison."""
    min_x, max_x, min_y, max_y = world_bounds
    pose_colors = _cluster_colors(len(robot_poses))

    figure, axes = plt.subplots(1, 3, figsize=(19.5, 6.3))

    left_ax = axes[0]
    trinary_extent = _grid_extent(world_bounds, global_trinary_grid, resolution)
    trinary_display = global_trinary_grid + 1
    trinary_cmap = ListedColormap(["#d9d9d9", "#ffffff", "#111111"])
    left_ax.imshow(
        trinary_display,
        origin="lower",
        extent=trinary_extent,
        cmap=trinary_cmap,
        interpolation="nearest",
        vmin=0,
        vmax=2,
    )
    for pose_index, (robot_pose, color) in enumerate(zip(robot_poses, pose_colors)):
        robot_x, robot_y, _ = robot_pose
        left_ax.scatter(robot_x, robot_y, marker="^", color=color, s=85, zorder=4)
        left_ax.annotate(
            str(pose_index),
            (robot_x, robot_y),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=8,
            color="black",
        )
    left_ax.scatter(start_world[0], start_world[1], color="green", s=80, zorder=5)
    left_ax.scatter(goal_world[0], goal_world[1], color="purple", s=80, zorder=5)
    left_ax.set_xlim(min_x, max_x)
    left_ax.set_ylim(min_y, max_y)
    left_ax.set_aspect("equal")
    left_ax.set_title("Fused Global Trinary Grid")
    left_ax.set_xlabel("x [m]")
    left_ax.set_ylabel("y [m]")
    left_ax.legend(
        handles=[
            Patch(facecolor="#d9d9d9", edgecolor="black", label="Unknown"),
            Patch(facecolor="#ffffff", edgecolor="black", label="Free"),
            Patch(facecolor="#111111", edgecolor="black", label="Occupied"),
            Line2D([], [], color="tab:blue", marker="^", linestyle="None", markersize=8, label="Robot poses"),
            Line2D([], [], color="green", marker="o", linestyle="None", markersize=8, label="Start"),
            Line2D([], [], color="purple", marker="o", linestyle="None", markersize=8, label="Goal"),
        ],
        loc="upper left",
        fontsize=9,
    )

    middle_ax = axes[1]
    cost_extent = _grid_extent(world_bounds, costmap, resolution)
    heatmap = middle_ax.imshow(
        costmap,
        origin="lower",
        extent=cost_extent,
        cmap="inferno",
        interpolation="nearest",
        vmin=0.0,
        vmax=1.0,
    )
    occupied_x, occupied_y = _occupied_cell_centers(binary_obstacle_grid, world_bounds, resolution)
    if occupied_x.size > 0:
        middle_ax.scatter(
            occupied_x,
            occupied_y,
            color="cyan",
            s=8,
            marker="s",
            alpha=0.65,
            label="Obstacle cells",
            zorder=3,
        )
    middle_ax.scatter(start_world[0], start_world[1], color="green", s=80, label="Start", zorder=4)
    middle_ax.scatter(goal_world[0], goal_world[1], color="purple", s=80, label="Goal", zorder=4)
    middle_ax.set_xlim(min_x, max_x)
    middle_ax.set_ylim(min_y, max_y)
    middle_ax.set_aspect("equal")
    middle_ax.set_title("Distance-Based Costmap")
    middle_ax.set_xlabel("x [m]")
    middle_ax.set_ylabel("y [m]")
    middle_ax.legend(loc="upper left", fontsize=9)
    figure.colorbar(heatmap, ax=middle_ax, fraction=0.046, pad=0.04, label="Risk cost")

    right_ax = axes[2]
    planning_extent = _grid_extent(world_bounds, inflated_obstacle_grid, resolution)
    right_ax.imshow(
        inflated_obstacle_grid,
        origin="lower",
        extent=planning_extent,
        cmap="Greys",
        interpolation="nearest",
        alpha=0.85,
    )
    if normal_path_in_world:
        path_x = [point[0] for point in normal_path_in_world]
        path_y = [point[1] for point in normal_path_in_world]
        right_ax.plot(path_x, path_y, color="tab:blue", linewidth=2.0, label="Normal A* path")
    if cost_aware_path_in_world:
        path_x = [point[0] for point in cost_aware_path_in_world]
        path_y = [point[1] for point in cost_aware_path_in_world]
        right_ax.plot(
            path_x,
            path_y,
            color="gold",
            linewidth=2.4,
            linestyle="--",
            label="Cost-aware A* path",
        )
    right_ax.scatter(start_world[0], start_world[1], color="green", s=80, label="Start", zorder=4)
    right_ax.scatter(goal_world[0], goal_world[1], color="purple", s=80, label="Goal", zorder=4)
    right_ax.set_xlim(min_x, max_x)
    right_ax.set_ylim(min_y, max_y)
    right_ax.set_aspect("equal")
    right_ax.set_title("Path Comparison on Obstacle Grid")
    right_ax.set_xlabel("x [m]")
    right_ax.set_ylabel("y [m]")
    right_ax.legend(loc="upper left", fontsize=9)

    figure.suptitle("Stage 6: Costmap-Based Planning", fontsize=14)
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_weight_sweep_paths(
    world_bounds: WorldBounds,
    resolution: float,
    binary_obstacle_grid: np.ndarray,
    costmap: np.ndarray,
    start_world: Point2D,
    goal_world: Point2D,
    normal_path_in_world: Sequence[Point2D],
    cost_aware_paths_by_weight: Sequence[Tuple[float, Sequence[Point2D]]],
    output_path: Path,
) -> None:
    """Overlay normal A* and weight-sweep paths on top of the costmap."""
    min_x, max_x, min_y, max_y = world_bounds
    figure, ax = plt.subplots(figsize=(10.5, 8.2))

    cost_extent = _grid_extent(world_bounds, costmap, resolution)
    heatmap = ax.imshow(
        costmap,
        origin="lower",
        extent=cost_extent,
        cmap="inferno",
        interpolation="nearest",
        vmin=0.0,
        vmax=1.0,
        alpha=0.92,
    )
    occupied_x, occupied_y = _occupied_cell_centers(binary_obstacle_grid, world_bounds, resolution)
    if occupied_x.size > 0:
        ax.scatter(
            occupied_x,
            occupied_y,
            color="white",
            edgecolors="black",
            linewidths=0.2,
            s=18,
            marker="s",
            alpha=0.85,
            label="Obstacle cells",
            zorder=3,
        )

    if normal_path_in_world:
        normal_x = [point[0] for point in normal_path_in_world]
        normal_y = [point[1] for point in normal_path_in_world]
        ax.plot(
            normal_x,
            normal_y,
            color="black",
            linewidth=2.6,
            label="Normal A*",
            zorder=5,
        )

    path_colors = _cluster_colors(max(len(cost_aware_paths_by_weight), 1))
    for color, (cost_weight, path_in_world) in zip(path_colors, cost_aware_paths_by_weight):
        if not path_in_world:
            continue

        path_x = [point[0] for point in path_in_world]
        path_y = [point[1] for point in path_in_world]
        ax.plot(
            path_x,
            path_y,
            color=color,
            linewidth=2.0,
            linestyle="--",
            label=f"Cost-aware w={cost_weight:.1f}",
            zorder=6,
        )

    ax.scatter(start_world[0], start_world[1], color="lime", edgecolors="black", s=95, label="Start", zorder=7)
    ax.scatter(goal_world[0], goal_world[1], color="cyan", edgecolors="black", s=95, label="Goal", zorder=7)
    ax.set_xlim(min_x, max_x)
    ax.set_ylim(min_y, max_y)
    ax.set_aspect("equal")
    ax.set_title("Stage 6.5: Path Comparison Across Cost Weights")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(loc="upper left", fontsize=9)
    figure.colorbar(heatmap, ax=ax, fraction=0.046, pad=0.04, label="Risk cost")
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_weight_sweep_metrics(
    normal_metrics: Dict[str, object],
    sweep_metrics: Sequence[Dict[str, object]],
    output_path: Path,
) -> None:
    """Plot how planning metrics change as the cost weight increases."""
    weights = np.asarray([float(row["cost_weight"]) for row in sweep_metrics], dtype=float)
    metric_specs = [
        ("path_length_m", "Path Length [m]", "tab:blue"),
        ("min_obstacle_distance_m", "Min Obstacle Distance [m]", "tab:green"),
        ("mean_cost", "Mean Risk Cost", "tab:orange"),
        ("total_risk_cost", "Total Risk Cost", "tab:red"),
    ]

    figure, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))
    flat_axes = axes.ravel()

    for ax, (metric_key, title, color) in zip(flat_axes, metric_specs):
        values = np.asarray(
            [
                np.nan if row.get(metric_key) is None else float(row[metric_key])
                for row in sweep_metrics
            ],
            dtype=float,
        )
        ax.plot(
            weights,
            values,
            color=color,
            marker="o",
            linewidth=2.0,
            label="Cost-aware A*",
        )

        normal_value = normal_metrics.get(metric_key)
        if normal_value is not None:
            ax.axhline(
                float(normal_value),
                color="black",
                linestyle="--",
                linewidth=1.6,
                label="Normal A*",
            )

        ax.set_title(title)
        ax.set_xlabel("cost_weight")
        ax.set_ylabel(title)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=9)

    figure.suptitle("Stage 6.5: Metrics vs Cost Weight", fontsize=14)
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_dynamic_cpa_stage7a(
    ego: EgoVessel,
    ego_trajectory: np.ndarray,
    obstacles: Sequence[DynamicObstacle],
    obstacle_trajectories: Dict[int, np.ndarray],
    evaluation_results: Sequence[Dict[str, object]],
    time_horizon: float,
    safe_distance: float,
    output_path: Path,
) -> None:
    """Visualize dynamic-obstacle motion prediction and CPA/TCPA risk summary."""
    risk_colors = {
        "high": "tab:red",
        "medium": "tab:orange",
        "low": "tab:blue",
    }

    result_by_id = {int(result["id"]): result for result in evaluation_results}
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(16.5, 7.2),
        gridspec_kw={"width_ratios": [2.25, 1.0]},
    )

    left_ax = axes[0]
    left_ax.plot(
        ego_trajectory[:, 0],
        ego_trajectory[:, 1],
        color="black",
        linewidth=2.4,
        linestyle="-",
        label="Ego predicted trajectory",
        zorder=4,
    )
    left_ax.add_patch(
        Circle(
            (ego.x, ego.y),
            ego.radius,
            facecolor="green",
            edgecolor="black",
            alpha=0.35,
            zorder=6,
        )
    )
    left_ax.scatter(ego.x, ego.y, color="green", edgecolors="black", s=95, zorder=7)
    left_ax.quiver(
        ego.x,
        ego.y,
        ego.vx,
        ego.vy,
        angles="xy",
        scale_units="xy",
        scale=1.0,
        color="green",
        width=0.004,
        zorder=7,
    )
    left_ax.annotate(
        "Ego",
        (ego.x, ego.y),
        textcoords="offset points",
        xytext=(6, 6),
        fontsize=10,
        weight="bold",
    )

    all_points = [ego_trajectory]

    for obstacle in obstacles:
        result = result_by_id[int(obstacle.id)]
        risk_level = str(result["risk_level"])
        risk_color = risk_colors.get(risk_level, "tab:gray")
        obstacle_trajectory = obstacle_trajectories[int(obstacle.id)]
        all_points.append(obstacle_trajectory)

        left_ax.plot(
            obstacle_trajectory[:, 0],
            obstacle_trajectory[:, 1],
            color=risk_color,
            linewidth=2.0,
            linestyle="--",
            alpha=0.95,
            zorder=3,
        )
        left_ax.add_patch(
            Circle(
                (obstacle.x, obstacle.y),
                obstacle.radius,
                facecolor=risk_color,
                edgecolor="black",
                alpha=0.28,
                zorder=5,
            )
        )
        left_ax.scatter(
            obstacle.x,
            obstacle.y,
            color=risk_color,
            edgecolors="black",
            s=85,
            zorder=6,
        )
        left_ax.quiver(
            obstacle.x,
            obstacle.y,
            obstacle.vx,
            obstacle.vy,
            angles="xy",
            scale_units="xy",
            scale=1.0,
            color=risk_color,
            width=0.0038,
            zorder=6,
        )

        annotation_text = f"#{obstacle.id} {risk_level}"
        if obstacle.name:
            annotation_text = f"#{obstacle.id} {obstacle.name}\n{risk_level}"
        left_ax.annotate(
            annotation_text,
            (obstacle.x, obstacle.y),
            textcoords="offset points",
            xytext=(8, 8),
            fontsize=9,
            color=risk_color,
            weight="bold",
        )

        tcpa = float(result["tcpa"])
        if np.isfinite(tcpa) and 0.0 <= tcpa <= time_horizon:
            ego_cpa_point = np.asarray(result["ego_cpa_point"], dtype=float)
            obstacle_cpa_point = np.asarray(result["obstacle_cpa_point"], dtype=float)
            all_points.append(np.vstack((ego_cpa_point, obstacle_cpa_point)))

            left_ax.scatter(
                ego_cpa_point[0],
                ego_cpa_point[1],
                color="black",
                marker="x",
                s=70,
                linewidths=2.0,
                zorder=8,
            )
            left_ax.scatter(
                obstacle_cpa_point[0],
                obstacle_cpa_point[1],
                color=risk_color,
                marker="x",
                s=70,
                linewidths=2.0,
                zorder=8,
            )
            left_ax.plot(
                [ego_cpa_point[0], obstacle_cpa_point[0]],
                [ego_cpa_point[1], obstacle_cpa_point[1]],
                color=risk_color,
                linestyle=":",
                linewidth=1.5,
                alpha=0.9,
                zorder=7,
            )

    stacked_points = np.vstack(all_points)
    min_x = float(np.min(stacked_points[:, 0]) - safe_distance - 1.5)
    max_x = float(np.max(stacked_points[:, 0]) + safe_distance + 1.5)
    min_y = float(np.min(stacked_points[:, 1]) - safe_distance - 1.5)
    max_y = float(np.max(stacked_points[:, 1]) + safe_distance + 1.5)

    left_ax.set_xlim(min_x, max_x)
    left_ax.set_ylim(min_y, max_y)
    left_ax.set_aspect("equal")
    left_ax.grid(True, linestyle="--", alpha=0.25)
    left_ax.set_title("Predicted Motion and CPA Points")
    left_ax.set_xlabel("x [m]")
    left_ax.set_ylabel("y [m]")
    left_ax.legend(
        handles=[
            Line2D([], [], color="black", linewidth=2.4, label="Ego trajectory"),
            Line2D([], [], color="green", marker="o", linestyle="None", markersize=8, label="Ego position"),
            Line2D([], [], color="tab:red", linewidth=2.0, linestyle="--", label="High-risk target"),
            Line2D([], [], color="tab:orange", linewidth=2.0, linestyle="--", label="Medium-risk target"),
            Line2D([], [], color="tab:blue", linewidth=2.0, linestyle="--", label="Low-risk target"),
            Line2D([], [], color="black", marker="x", linestyle="None", markersize=8, label="CPA point"),
        ],
        loc="upper left",
        fontsize=9,
    )

    right_ax = axes[1]
    labels = []
    scores = []
    colors = []
    for result in evaluation_results:
        labels.append(f"#{int(result['id'])} {str(result['risk_level'])}")
        scores.append(float(result["risk_score"]))
        colors.append(risk_colors.get(str(result["risk_level"]), "tab:gray"))

    y_positions = np.arange(len(evaluation_results))
    right_ax.barh(y_positions, scores, color=colors, edgecolor="black", alpha=0.85)
    right_ax.set_xlim(0.0, 1.1)
    right_ax.set_yticks(y_positions)
    right_ax.set_yticklabels(labels)
    right_ax.invert_yaxis()
    right_ax.set_xlabel("risk_score")
    right_ax.set_title("CPA/TCPA Risk Summary")
    right_ax.grid(True, axis="x", linestyle="--", alpha=0.25)

    for y_position, result in zip(y_positions, evaluation_results):
        tcpa_text = "inf" if not np.isfinite(float(result["tcpa"])) else f"{float(result['tcpa']):.2f}s"
        detail_text = (
            f"CPA={float(result['cpa_distance']):.2f} m\n"
            f"TCPA={tcpa_text}\n"
            f"Clr={float(result['clearance']):.2f} m"
        )
        right_ax.text(
            min(float(result["risk_score"]) + 0.03, 1.02),
            y_position,
            detail_text,
            va="center",
            fontsize=8.5,
        )

    figure.suptitle(
        f"Stage 7A: Dynamic Obstacle CPA/TCPA Risk Assessment (horizon={time_horizon:.1f}s)",
        fontsize=14,
    )
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_dynamic_risk_planning_stage7b(
    world_bounds: WorldBounds,
    resolution: float,
    ego: EgoVessel,
    ego_trajectory: np.ndarray,
    obstacles: Sequence[DynamicObstacle],
    obstacle_trajectories: Dict[int, np.ndarray],
    evaluation_results: Sequence[Dict[str, object]],
    dynamic_risk_field: np.ndarray,
    static_costmap: np.ndarray,
    combined_costmap: np.ndarray,
    inflated_obstacle_grid: np.ndarray,
    start_world: Point2D,
    goal_world: Point2D,
    normal_path_in_world: Sequence[Point2D],
    static_cost_aware_path_in_world: Sequence[Point2D],
    dynamic_cost_aware_path_in_world: Sequence[Point2D],
    output_path: Path,
) -> None:
    """Visualize dynamic risk projection, combined costmap, and path comparison."""
    risk_colors = {
        "high": "tab:red",
        "medium": "tab:orange",
        "low": "tab:blue",
    }
    result_by_id = {int(result["id"]): result for result in evaluation_results}

    figure, axes = plt.subplots(2, 2, figsize=(17.0, 13.2))
    motion_ax, risk_ax, combined_ax, path_ax = axes.ravel()

    motion_ax.plot(
        ego_trajectory[:, 0],
        ego_trajectory[:, 1],
        color="black",
        linewidth=2.4,
        label="Ego trajectory",
        zorder=4,
    )
    motion_ax.add_patch(
        Circle(
            (ego.x, ego.y),
            ego.radius,
            facecolor="green",
            edgecolor="black",
            alpha=0.35,
            zorder=6,
        )
    )
    motion_ax.scatter(ego.x, ego.y, color="green", edgecolors="black", s=90, zorder=7)
    motion_ax.quiver(
        ego.x,
        ego.y,
        ego.vx,
        ego.vy,
        angles="xy",
        scale_units="xy",
        scale=1.0,
        color="green",
        width=0.004,
        zorder=7,
    )

    all_motion_points = [ego_trajectory]
    for obstacle in obstacles:
        result = result_by_id[int(obstacle.id)]
        risk_level = str(result["risk_level"])
        risk_color = risk_colors.get(risk_level, "tab:gray")
        obstacle_trajectory = obstacle_trajectories[int(obstacle.id)]
        all_motion_points.append(obstacle_trajectory)

        motion_ax.plot(
            obstacle_trajectory[:, 0],
            obstacle_trajectory[:, 1],
            color=risk_color,
            linewidth=2.0,
            linestyle="--",
            zorder=3,
        )
        motion_ax.add_patch(
            Circle(
                (obstacle.x, obstacle.y),
                obstacle.radius,
                facecolor=risk_color,
                edgecolor="black",
                alpha=0.28,
                zorder=5,
            )
        )
        motion_ax.scatter(
            obstacle.x,
            obstacle.y,
            color=risk_color,
            edgecolors="black",
            s=82,
            zorder=6,
        )
        motion_ax.quiver(
            obstacle.x,
            obstacle.y,
            obstacle.vx,
            obstacle.vy,
            angles="xy",
            scale_units="xy",
            scale=1.0,
            color=risk_color,
            width=0.0038,
            zorder=6,
        )
        motion_ax.annotate(
            f"#{obstacle.id} {risk_level}",
            (obstacle.x, obstacle.y),
            textcoords="offset points",
            xytext=(7, 7),
            fontsize=9,
            color=risk_color,
            weight="bold",
        )

        tcpa = float(result["tcpa"])
        if np.isfinite(tcpa) and tcpa >= 0.0:
            ego_cpa_point = np.asarray(result["ego_cpa_point"], dtype=float)
            obstacle_cpa_point = np.asarray(result["obstacle_cpa_point"], dtype=float)
            all_motion_points.append(np.vstack((ego_cpa_point, obstacle_cpa_point)))

            motion_ax.scatter(
                ego_cpa_point[0],
                ego_cpa_point[1],
                color="black",
                marker="x",
                s=68,
                linewidths=2.0,
                zorder=8,
            )
            motion_ax.scatter(
                obstacle_cpa_point[0],
                obstacle_cpa_point[1],
                color=risk_color,
                marker="x",
                s=68,
                linewidths=2.0,
                zorder=8,
            )
            motion_ax.plot(
                [ego_cpa_point[0], obstacle_cpa_point[0]],
                [ego_cpa_point[1], obstacle_cpa_point[1]],
                color=risk_color,
                linestyle=":",
                linewidth=1.4,
                alpha=0.9,
                zorder=7,
            )

    stacked_motion_points = np.vstack(all_motion_points)
    min_x = float(np.min(stacked_motion_points[:, 0]) - 2.0)
    max_x = float(np.max(stacked_motion_points[:, 0]) + 2.0)
    min_y = float(np.min(stacked_motion_points[:, 1]) - 2.0)
    max_y = float(np.max(stacked_motion_points[:, 1]) + 2.0)
    motion_ax.scatter(start_world[0], start_world[1], color="lime", edgecolors="black", s=82, label="Start", zorder=7)
    motion_ax.scatter(goal_world[0], goal_world[1], color="cyan", edgecolors="black", s=82, label="Goal", zorder=7)
    motion_ax.set_xlim(min_x, max_x)
    motion_ax.set_ylim(min_y, max_y)
    motion_ax.set_aspect("equal")
    motion_ax.grid(True, linestyle="--", alpha=0.25)
    motion_ax.set_title("Dynamic Obstacle Prediction and CPA")
    motion_ax.set_xlabel("x [m]")
    motion_ax.set_ylabel("y [m]")
    motion_ax.legend(
        handles=[
            Line2D([], [], color="black", linewidth=2.4, label="Ego trajectory"),
            Line2D([], [], color="green", marker="o", linestyle="None", markersize=8, label="Ego vessel"),
            Line2D([], [], color="tab:red", linewidth=2.0, linestyle="--", label="High-risk trajectory"),
            Line2D([], [], color="tab:orange", linewidth=2.0, linestyle="--", label="Medium-risk trajectory"),
            Line2D([], [], color="tab:blue", linewidth=2.0, linestyle="--", label="Low-risk trajectory"),
            Line2D([], [], color="black", marker="x", linestyle="None", markersize=8, label="CPA point"),
            Line2D([], [], color="lime", marker="o", linestyle="None", markersize=8, label="Start"),
            Line2D([], [], color="cyan", marker="o", linestyle="None", markersize=8, label="Goal"),
        ],
        loc="upper left",
        fontsize=8.5,
    )

    risk_extent = _grid_extent(world_bounds, dynamic_risk_field, resolution)
    risk_heatmap = risk_ax.imshow(
        dynamic_risk_field,
        origin="lower",
        extent=risk_extent,
        cmap="inferno",
        interpolation="nearest",
        vmin=0.0,
        vmax=1.0,
    )
    for obstacle in obstacles:
        result = result_by_id[int(obstacle.id)]
        risk_color = risk_colors.get(str(result["risk_level"]), "tab:gray")
        obstacle_trajectory = obstacle_trajectories[int(obstacle.id)]
        risk_ax.plot(
            obstacle_trajectory[:, 0],
            obstacle_trajectory[:, 1],
            color=risk_color,
            linewidth=1.8,
            linestyle="--",
            zorder=4,
        )
        risk_ax.scatter(obstacle.x, obstacle.y, color=risk_color, edgecolors="black", s=62, zorder=5)
    risk_ax.scatter(start_world[0], start_world[1], color="lime", edgecolors="black", s=80, zorder=5)
    risk_ax.scatter(goal_world[0], goal_world[1], color="cyan", edgecolors="black", s=80, zorder=5)
    risk_ax.set_xlim(world_bounds[0], world_bounds[1])
    risk_ax.set_ylim(world_bounds[2], world_bounds[3])
    risk_ax.set_aspect("equal")
    risk_ax.set_title("Dynamic Risk Field")
    risk_ax.set_xlabel("x [m]")
    risk_ax.set_ylabel("y [m]")
    figure.colorbar(risk_heatmap, ax=risk_ax, fraction=0.046, pad=0.04, label="Dynamic risk")

    combined_extent = _grid_extent(world_bounds, combined_costmap, resolution)
    combined_heatmap = combined_ax.imshow(
        combined_costmap,
        origin="lower",
        extent=combined_extent,
        cmap="inferno",
        interpolation="nearest",
        vmin=0.0,
        vmax=1.0,
    )
    combined_ax.contour(
        static_costmap,
        levels=[0.3],
        colors=["white"],
        linewidths=0.8,
        origin="lower",
        extent=combined_extent,
        alpha=0.85,
    )
    occupied_x, occupied_y = _occupied_cell_centers(inflated_obstacle_grid, world_bounds, resolution)
    if occupied_x.size > 0:
        combined_ax.scatter(
            occupied_x,
            occupied_y,
            color="white",
            edgecolors="black",
            linewidths=0.15,
            s=10,
            marker="s",
            alpha=0.75,
            zorder=4,
        )
    for obstacle in obstacles:
        obstacle_trajectory = obstacle_trajectories[int(obstacle.id)]
        combined_ax.plot(
            obstacle_trajectory[:, 0],
            obstacle_trajectory[:, 1],
            color="cyan",
            linewidth=1.1,
            linestyle="--",
            alpha=0.9,
            zorder=5,
        )
    combined_ax.scatter(start_world[0], start_world[1], color="lime", edgecolors="black", s=80, zorder=6)
    combined_ax.scatter(goal_world[0], goal_world[1], color="cyan", edgecolors="black", s=80, zorder=6)
    combined_ax.set_xlim(world_bounds[0], world_bounds[1])
    combined_ax.set_ylim(world_bounds[2], world_bounds[3])
    combined_ax.set_aspect("equal")
    combined_ax.set_title("Static + Dynamic Combined Costmap")
    combined_ax.set_xlabel("x [m]")
    combined_ax.set_ylabel("y [m]")
    figure.colorbar(combined_heatmap, ax=combined_ax, fraction=0.046, pad=0.04, label="Combined cost")

    path_heatmap = path_ax.imshow(
        combined_costmap,
        origin="lower",
        extent=combined_extent,
        cmap="inferno",
        interpolation="nearest",
        vmin=0.0,
        vmax=1.0,
        alpha=0.72,
    )
    path_ax.contour(
        inflated_obstacle_grid,
        levels=[0.5],
        colors=["white"],
        linewidths=1.0,
        origin="lower",
        extent=combined_extent,
    )
    if normal_path_in_world:
        path_ax.plot(
            [point[0] for point in normal_path_in_world],
            [point[1] for point in normal_path_in_world],
            color="black",
            linewidth=2.0,
            label="Normal A*",
            zorder=6,
        )
    if static_cost_aware_path_in_world:
        path_ax.plot(
            [point[0] for point in static_cost_aware_path_in_world],
            [point[1] for point in static_cost_aware_path_in_world],
            color="gold",
            linewidth=2.2,
            linestyle="--",
            label="Static cost-aware A*",
            zorder=7,
        )
    if dynamic_cost_aware_path_in_world:
        path_ax.plot(
            [point[0] for point in dynamic_cost_aware_path_in_world],
            [point[1] for point in dynamic_cost_aware_path_in_world],
            color="deepskyblue",
            linewidth=2.3,
            linestyle="-.",
            label="Dynamic cost-aware A*",
            zorder=8,
        )
    path_ax.scatter(start_world[0], start_world[1], color="lime", edgecolors="black", s=82, label="Start", zorder=9)
    path_ax.scatter(goal_world[0], goal_world[1], color="cyan", edgecolors="black", s=82, label="Goal", zorder=9)
    path_ax.set_xlim(world_bounds[0], world_bounds[1])
    path_ax.set_ylim(world_bounds[2], world_bounds[3])
    path_ax.set_aspect("equal")
    path_ax.set_title("Path Comparison on Combined Costmap")
    path_ax.set_xlabel("x [m]")
    path_ax.set_ylabel("y [m]")
    path_ax.legend(loc="upper left", fontsize=8.5)
    figure.colorbar(path_heatmap, ax=path_ax, fraction=0.046, pad=0.04, label="Combined cost")

    figure.suptitle("Stage 7B: Dynamic Risk Projection into Cost-Aware Planning", fontsize=14)
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_time_aware_eval_stage7c(
    world_bounds: WorldBounds,
    start_world: Point2D,
    goal_world: Point2D,
    dynamic_obstacles: Sequence[DynamicObstacle],
    obstacle_trajectories: Dict[int, np.ndarray],
    path_evaluations: Sequence[Dict[str, object]],
    output_path: Path,
) -> None:
    """Visualize time-aware dynamic safety metrics for multiple planned paths."""
    figure, axes = plt.subplots(1, 3, figsize=(18.5, 6.4))
    path_ax, clearance_ax, violation_ax = axes

    obstacle_colors = _cluster_colors(max(len(dynamic_obstacles), 1))
    for obstacle, color in zip(dynamic_obstacles, obstacle_colors):
        obstacle_trajectory = obstacle_trajectories[int(obstacle.id)]
        path_ax.plot(
            obstacle_trajectory[:, 0],
            obstacle_trajectory[:, 1],
            color=color,
            linewidth=1.8,
            linestyle="--",
            label=f"Obs #{obstacle.id} traj",
            zorder=2,
        )
        path_ax.scatter(
            obstacle.x,
            obstacle.y,
            color=color,
            edgecolors="black",
            s=60,
            zorder=3,
        )
        path_ax.annotate(
            f"#{obstacle.id}",
            (obstacle.x, obstacle.y),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=9,
            color="black",
        )

    labels = []
    min_clearances = []
    clearance_violations = []
    warning_violations = []

    for evaluation in path_evaluations:
        label = str(evaluation["label"])
        color = str(evaluation["color"])
        world_path = np.asarray(evaluation["world_path"], dtype=float)
        metrics = evaluation["metrics"]

        labels.append(label)
        min_clearance = metrics.get("min_clearance_m")
        min_clearances.append(np.nan if min_clearance is None else float(min_clearance))
        clearance_violations.append(int(metrics.get("num_clearance_violations", 0)))
        warning_violations.append(int(metrics.get("num_warning_violations", 0)))

        if world_path.size > 0:
            path_ax.plot(
                world_path[:, 0],
                world_path[:, 1],
                color=color,
                linewidth=2.3,
                label=label,
                zorder=4,
            )

        ego_min_point = metrics.get("ego_position_at_min_clearance")
        obstacle_min_point = metrics.get("obstacle_position_at_min_clearance")
        if ego_min_point is not None:
            ego_min_point = np.asarray(ego_min_point, dtype=float)
            path_ax.scatter(
                ego_min_point[0],
                ego_min_point[1],
                color=color,
                marker="x",
                s=88,
                linewidths=2.0,
                zorder=6,
            )
        if ego_min_point is not None and obstacle_min_point is not None:
            obstacle_min_point = np.asarray(obstacle_min_point, dtype=float)
            path_ax.scatter(
                obstacle_min_point[0],
                obstacle_min_point[1],
                color=color,
                marker="o",
                s=35,
                edgecolors="black",
                zorder=6,
            )
            path_ax.plot(
                [ego_min_point[0], obstacle_min_point[0]],
                [ego_min_point[1], obstacle_min_point[1]],
                color=color,
                linestyle=":",
                linewidth=1.4,
                alpha=0.9,
                zorder=5,
            )

    path_ax.scatter(start_world[0], start_world[1], color="lime", edgecolors="black", s=80, label="Start", zorder=7)
    path_ax.scatter(goal_world[0], goal_world[1], color="cyan", edgecolors="black", s=80, label="Goal", zorder=7)
    path_ax.set_xlim(world_bounds[0], world_bounds[1])
    path_ax.set_ylim(world_bounds[2], world_bounds[3])
    path_ax.set_aspect("equal")
    path_ax.grid(True, linestyle="--", alpha=0.25)
    path_ax.set_title("Paths and Time-Aligned Dynamic Trajectories")
    path_ax.set_xlabel("x [m]")
    path_ax.set_ylabel("y [m]")
    path_ax.legend(loc="upper left", fontsize=8.2)

    x_positions = np.arange(len(labels))
    clearance_ax.bar(x_positions, min_clearances, color=[str(evaluation["color"]) for evaluation in path_evaluations], edgecolor="black", alpha=0.88)
    clearance_ax.axhline(0.0, color="red", linestyle="--", linewidth=1.2, label="Clearance = 0")
    clearance_ax.set_xticks(x_positions)
    clearance_ax.set_xticklabels(labels, rotation=12)
    clearance_ax.set_ylabel("min_clearance_m")
    clearance_ax.set_title("Minimum Clearance Comparison")
    clearance_ax.grid(True, axis="y", linestyle="--", alpha=0.25)
    clearance_ax.legend(loc="best", fontsize=8.5)

    bar_width = 0.34
    violation_ax.bar(
        x_positions - bar_width / 2.0,
        clearance_violations,
        width=bar_width,
        color="tab:red",
        edgecolor="black",
        alpha=0.85,
        label="collision violations",
    )
    violation_ax.bar(
        x_positions + bar_width / 2.0,
        warning_violations,
        width=bar_width,
        color="tab:orange",
        edgecolor="black",
        alpha=0.85,
        label="warning violations",
    )
    violation_ax.set_xticks(x_positions)
    violation_ax.set_xticklabels(labels, rotation=12)
    violation_ax.set_ylabel("count")
    violation_ax.set_title("Violation Count Comparison")
    violation_ax.grid(True, axis="y", linestyle="--", alpha=0.25)
    violation_ax.legend(loc="best", fontsize=8.5)

    figure.suptitle("Stage 7C: Time-Aware Dynamic Safety Evaluation", fontsize=14)
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_localization_stage8a(
    times_imu: np.ndarray,
    true_pos: np.ndarray,
    gnss_times: np.ndarray,
    gnss_pos: np.ndarray,
    dr_pos: np.ndarray,
    dr_errors: np.ndarray,
    gnss_errors: np.ndarray,
    imu_acc: np.ndarray,
    output_path: Path,
) -> None:
    """Visualize Stage 8A localization truth, measurements, and dead reckoning."""
    times_imu = np.asarray(times_imu, dtype=float)
    true_pos = np.asarray(true_pos, dtype=float)
    gnss_times = np.asarray(gnss_times, dtype=float)
    gnss_pos = np.asarray(gnss_pos, dtype=float)
    dr_pos = np.asarray(dr_pos, dtype=float)
    dr_errors = np.asarray(dr_errors, dtype=float)
    gnss_errors = np.asarray(gnss_errors, dtype=float)
    imu_acc = np.asarray(imu_acc, dtype=float)

    figure, axes = plt.subplots(1, 3, figsize=(18.5, 6.2))
    traj_ax, error_ax, sensor_ax = axes

    traj_ax.plot(
        true_pos[:, 0],
        true_pos[:, 1],
        color="black",
        linewidth=2.2,
        label="True trajectory",
        zorder=3,
    )
    traj_ax.plot(
        dr_pos[:, 0],
        dr_pos[:, 1],
        color="tab:blue",
        linewidth=2.0,
        linestyle="--",
        label="IMU dead reckoning",
        zorder=2,
    )
    if gnss_pos.size > 0:
        traj_ax.scatter(
            gnss_pos[:, 0],
            gnss_pos[:, 1],
            color="tab:orange",
            edgecolors="black",
            linewidths=0.35,
            s=34,
            alpha=0.85,
            label="Noisy GNSS",
            zorder=4,
        )

    traj_ax.scatter(
        true_pos[0, 0],
        true_pos[0, 1],
        color="lime",
        edgecolors="black",
        s=90,
        label="Start",
        zorder=5,
    )
    traj_ax.scatter(
        true_pos[-1, 0],
        true_pos[-1, 1],
        color="red",
        edgecolors="black",
        s=90,
        label="End",
        zorder=5,
    )
    traj_ax.set_aspect("equal")
    traj_ax.grid(True, linestyle="--", alpha=0.25)
    traj_ax.set_title("Trajectory Comparison")
    traj_ax.set_xlabel("x [m]")
    traj_ax.set_ylabel("y [m]")
    traj_ax.legend(loc="best", fontsize=8.8)

    error_ax.plot(
        times_imu,
        dr_errors,
        color="tab:blue",
        linewidth=2.0,
        label="DR position error",
    )
    if gnss_times.size > 0 and gnss_errors.size == gnss_times.size:
        error_ax.scatter(
            gnss_times,
            gnss_errors,
            color="tab:orange",
            edgecolors="black",
            linewidths=0.35,
            s=28,
            alpha=0.85,
            label="GNSS observation error",
        )
    error_ax.grid(True, linestyle="--", alpha=0.25)
    error_ax.set_title("Position Error Over Time")
    error_ax.set_xlabel("time [s]")
    error_ax.set_ylabel("error [m]")
    error_ax.legend(loc="best", fontsize=8.8)

    sensor_ax.plot(
        times_imu,
        imu_acc[:, 0],
        color="tab:green",
        linewidth=1.6,
        label="IMU ax",
    )
    sensor_ax.plot(
        times_imu,
        imu_acc[:, 1],
        color="tab:purple",
        linewidth=1.6,
        label="IMU ay",
    )
    sensor_ax.grid(True, linestyle="--", alpha=0.25)
    sensor_ax.set_title("Simulated IMU Acceleration")
    sensor_ax.set_xlabel("time [s]")
    sensor_ax.set_ylabel("acceleration [m/s^2]")
    sensor_ax.legend(loc="best", fontsize=8.8)

    figure.suptitle("Stage 8A: Simulated GNSS / IMU and Dead Reckoning Baseline", fontsize=14)
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_localization_stage8b(
    times_imu: np.ndarray,
    true_pos: np.ndarray,
    true_vel: np.ndarray,
    gnss_times: np.ndarray,
    gnss_pos: np.ndarray,
    dr_pos: np.ndarray,
    ekf_pos: np.ndarray,
    ekf_vel: np.ndarray,
    dr_errors: np.ndarray,
    ekf_errors: np.ndarray,
    gnss_errors: np.ndarray,
    update_flags: np.ndarray,
    output_path: Path,
) -> None:
    """Visualize Stage 8B GNSS + IMU EKF localization fusion."""
    times_imu = np.asarray(times_imu, dtype=float)
    true_pos = np.asarray(true_pos, dtype=float)
    true_vel = np.asarray(true_vel, dtype=float)
    gnss_times = np.asarray(gnss_times, dtype=float)
    gnss_pos = np.asarray(gnss_pos, dtype=float)
    dr_pos = np.asarray(dr_pos, dtype=float)
    ekf_pos = np.asarray(ekf_pos, dtype=float)
    ekf_vel = np.asarray(ekf_vel, dtype=float)
    dr_errors = np.asarray(dr_errors, dtype=float)
    ekf_errors = np.asarray(ekf_errors, dtype=float)
    gnss_errors = np.asarray(gnss_errors, dtype=float)
    update_flags = np.asarray(update_flags, dtype=bool)

    figure, axes = plt.subplots(1, 3, figsize=(19.5, 6.2))
    traj_ax, error_ax, velocity_ax = axes

    traj_ax.plot(
        true_pos[:, 0],
        true_pos[:, 1],
        color="black",
        linewidth=2.4,
        label="True trajectory",
        zorder=4,
    )
    traj_ax.plot(
        dr_pos[:, 0],
        dr_pos[:, 1],
        color="tab:blue",
        linewidth=1.9,
        linestyle="--",
        label="IMU dead reckoning",
        zorder=2,
    )
    traj_ax.plot(
        ekf_pos[:, 0],
        ekf_pos[:, 1],
        color="tab:green",
        linewidth=2.1,
        label="EKF fused trajectory",
        zorder=3,
    )
    if gnss_pos.size > 0:
        traj_ax.scatter(
            gnss_pos[:, 0],
            gnss_pos[:, 1],
            color="tab:orange",
            edgecolors="black",
            linewidths=0.35,
            s=34,
            alpha=0.82,
            label="Noisy GNSS",
            zorder=5,
        )

    traj_ax.scatter(
        true_pos[0, 0],
        true_pos[0, 1],
        color="lime",
        edgecolors="black",
        s=90,
        label="Start",
        zorder=6,
    )
    traj_ax.scatter(
        true_pos[-1, 0],
        true_pos[-1, 1],
        color="red",
        edgecolors="black",
        s=90,
        label="End",
        zorder=6,
    )
    traj_ax.set_aspect("equal")
    traj_ax.grid(True, linestyle="--", alpha=0.25)
    traj_ax.set_title("Trajectory Comparison")
    traj_ax.set_xlabel("x [m]")
    traj_ax.set_ylabel("y [m]")
    traj_ax.legend(loc="best", fontsize=8.3)

    error_ax.plot(
        times_imu,
        dr_errors,
        color="tab:blue",
        linewidth=1.9,
        linestyle="--",
        label="DR position error",
    )
    error_ax.plot(
        times_imu,
        ekf_errors,
        color="tab:green",
        linewidth=2.0,
        label="EKF position error",
    )
    if gnss_times.size > 0 and gnss_errors.size == gnss_times.size:
        error_ax.scatter(
            gnss_times,
            gnss_errors,
            color="tab:orange",
            edgecolors="black",
            linewidths=0.35,
            s=28,
            alpha=0.85,
            label="GNSS observation error",
            zorder=4,
        )
    if update_flags.size == times_imu.size:
        update_times = times_imu[update_flags]
        if update_times.size > 0:
            update_label_used = False
            for update_time in update_times:
                error_ax.axvline(
                    update_time,
                    color="0.3",
                    linewidth=0.55,
                    alpha=0.12,
                    label="GNSS update" if not update_label_used else None,
                )
                update_label_used = True
    error_ax.grid(True, linestyle="--", alpha=0.25)
    error_ax.set_title("Position Error Over Time")
    error_ax.set_xlabel("time [s]")
    error_ax.set_ylabel("error [m]")
    error_ax.legend(loc="best", fontsize=8.3)

    velocity_ax.plot(
        times_imu,
        true_vel[:, 0],
        color="black",
        linewidth=1.8,
        label="True vx",
    )
    velocity_ax.plot(
        times_imu,
        ekf_vel[:, 0],
        color="tab:green",
        linewidth=1.7,
        linestyle="--",
        label="EKF vx",
    )
    velocity_ax.plot(
        times_imu,
        true_vel[:, 1],
        color="tab:purple",
        linewidth=1.8,
        label="True vy",
    )
    velocity_ax.plot(
        times_imu,
        ekf_vel[:, 1],
        color="tab:red",
        linewidth=1.7,
        linestyle="--",
        label="EKF vy",
    )
    if update_flags.size == times_imu.size:
        update_times = times_imu[update_flags]
        if update_times.size > 0:
            ymin, ymax = velocity_ax.get_ylim()
            velocity_ax.scatter(
                update_times,
                np.full(update_times.shape, ymin + 0.04 * (ymax - ymin)),
                color="tab:orange",
                marker="|",
                s=90,
                linewidths=1.4,
                alpha=0.85,
                label="GNSS updates",
            )
    velocity_ax.grid(True, linestyle="--", alpha=0.25)
    velocity_ax.set_title("Velocity Estimate and Updates")
    velocity_ax.set_xlabel("time [s]")
    velocity_ax.set_ylabel("velocity [m/s]")
    velocity_ax.legend(loc="best", fontsize=8.3)

    figure.suptitle("Stage 8B: GNSS + IMU EKF Localization Fusion", fontsize=14)
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _annotate_heatmap(ax: plt.Axes, values: np.ndarray) -> None:
    for row_index in range(values.shape[0]):
        for col_index in range(values.shape[1]):
            ax.text(
                col_index,
                row_index,
                f"{values[row_index, col_index]:.2f}",
                ha="center",
                va="center",
                color="white" if values[row_index, col_index] > np.nanmean(values) else "black",
                fontsize=8,
            )


def plot_ekf_tuning_stage8c(
    process_noise_stds: np.ndarray,
    gnss_noise_stds: np.ndarray,
    rmse_grid: np.ndarray,
    final_error_grid: np.ndarray,
    smoothness_grid: np.ndarray,
    output_path: Path,
) -> None:
    """Visualize Stage 8C EKF Q/R tuning metrics as heatmaps."""
    process_noise_stds = np.asarray(process_noise_stds, dtype=float)
    gnss_noise_stds = np.asarray(gnss_noise_stds, dtype=float)
    rmse_grid = np.asarray(rmse_grid, dtype=float)
    final_error_grid = np.asarray(final_error_grid, dtype=float)
    smoothness_grid = np.asarray(smoothness_grid, dtype=float)

    figure, axes = plt.subplots(1, 3, figsize=(18.8, 5.8))
    heatmap_specs = [
        (rmse_grid, "EKF RMSE [m]", "viridis"),
        (final_error_grid, "EKF Final Error [m]", "magma"),
        (smoothness_grid, "Mean Accel-Like Smoothness", "cividis"),
    ]

    for ax, (values, title, cmap_name) in zip(axes, heatmap_specs):
        image = ax.imshow(values, origin="lower", cmap=cmap_name, aspect="auto")
        ax.set_title(title)
        ax.set_xlabel("gnss_noise_std")
        ax.set_ylabel("process_noise_std")
        ax.set_xticks(np.arange(gnss_noise_stds.shape[0]))
        ax.set_xticklabels([f"{value:.2f}" for value in gnss_noise_stds])
        ax.set_yticks(np.arange(process_noise_stds.shape[0]))
        ax.set_yticklabels([f"{value:.2f}" for value in process_noise_stds])
        _annotate_heatmap(ax, values)
        figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    figure.suptitle("Stage 8C: EKF Q/R Parameter Tuning", fontsize=14)
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_stage8c_best_trajectory(
    true_pos: np.ndarray,
    gnss_pos: np.ndarray,
    dr_pos: np.ndarray,
    default_ekf_pos: np.ndarray,
    best_ekf_pos: np.ndarray,
    default_label: str,
    best_label: str,
    output_path: Path,
) -> None:
    """Plot the Stage 8B default EKF and the best Stage 8C RMSE EKF."""
    true_pos = np.asarray(true_pos, dtype=float)
    gnss_pos = np.asarray(gnss_pos, dtype=float)
    dr_pos = np.asarray(dr_pos, dtype=float)
    default_ekf_pos = np.asarray(default_ekf_pos, dtype=float)
    best_ekf_pos = np.asarray(best_ekf_pos, dtype=float)

    figure, ax = plt.subplots(figsize=(10.6, 7.2))
    ax.plot(
        true_pos[:, 0],
        true_pos[:, 1],
        color="black",
        linewidth=2.4,
        label="True trajectory",
        zorder=5,
    )
    ax.plot(
        dr_pos[:, 0],
        dr_pos[:, 1],
        color="tab:blue",
        linewidth=1.8,
        linestyle="--",
        label="IMU dead reckoning",
        zorder=2,
    )
    ax.plot(
        default_ekf_pos[:, 0],
        default_ekf_pos[:, 1],
        color="tab:green",
        linewidth=2.0,
        label=default_label,
        zorder=3,
    )
    ax.plot(
        best_ekf_pos[:, 0],
        best_ekf_pos[:, 1],
        color="tab:red",
        linewidth=2.0,
        linestyle="-.",
        label=best_label,
        zorder=4,
    )
    if gnss_pos.size > 0:
        ax.scatter(
            gnss_pos[:, 0],
            gnss_pos[:, 1],
            color="tab:orange",
            edgecolors="black",
            linewidths=0.35,
            s=34,
            alpha=0.82,
            label="Noisy GNSS",
            zorder=6,
        )

    ax.scatter(true_pos[0, 0], true_pos[0, 1], color="lime", edgecolors="black", s=90, label="Start", zorder=7)
    ax.scatter(true_pos[-1, 0], true_pos[-1, 1], color="red", edgecolors="black", s=90, label="End", zorder=7)
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.set_title("Stage 8C: Best RMSE EKF vs Default EKF")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(loc="best", fontsize=8.8)
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_ekf_bias_stage8d(
    times_imu: np.ndarray,
    true_pos: np.ndarray,
    gnss_times: np.ndarray,
    gnss_pos: np.ndarray,
    dr_pos: np.ndarray,
    original_ekf_pos: np.ndarray,
    bias_ekf_pos: np.ndarray,
    dr_errors: np.ndarray,
    original_ekf_errors: np.ndarray,
    bias_ekf_errors: np.ndarray,
    gnss_errors: np.ndarray,
    bias_est: np.ndarray,
    true_bias: np.ndarray,
    update_flags: np.ndarray,
    output_path: Path,
) -> None:
    """Visualize Stage 8D GNSS + IMU EKF with accelerometer bias estimation."""
    times_imu = np.asarray(times_imu, dtype=float)
    true_pos = np.asarray(true_pos, dtype=float)
    gnss_times = np.asarray(gnss_times, dtype=float)
    gnss_pos = np.asarray(gnss_pos, dtype=float)
    dr_pos = np.asarray(dr_pos, dtype=float)
    original_ekf_pos = np.asarray(original_ekf_pos, dtype=float)
    bias_ekf_pos = np.asarray(bias_ekf_pos, dtype=float)
    dr_errors = np.asarray(dr_errors, dtype=float)
    original_ekf_errors = np.asarray(original_ekf_errors, dtype=float)
    bias_ekf_errors = np.asarray(bias_ekf_errors, dtype=float)
    gnss_errors = np.asarray(gnss_errors, dtype=float)
    bias_est = np.asarray(bias_est, dtype=float)
    true_bias = np.asarray(true_bias, dtype=float).reshape(-1)
    update_flags = np.asarray(update_flags, dtype=bool)

    figure, axes = plt.subplots(1, 3, figsize=(20.2, 6.2))
    traj_ax, error_ax, bias_ax = axes

    traj_ax.plot(true_pos[:, 0], true_pos[:, 1], color="black", linewidth=2.4, label="True trajectory", zorder=5)
    traj_ax.plot(
        dr_pos[:, 0],
        dr_pos[:, 1],
        color="tab:blue",
        linewidth=1.8,
        linestyle="--",
        label="IMU dead reckoning",
        zorder=2,
    )
    traj_ax.plot(
        original_ekf_pos[:, 0],
        original_ekf_pos[:, 1],
        color="tab:green",
        linewidth=2.0,
        label="Original EKF [px,py,vx,vy]",
        zorder=3,
    )
    traj_ax.plot(
        bias_ekf_pos[:, 0],
        bias_ekf_pos[:, 1],
        color="tab:red",
        linewidth=2.0,
        linestyle="-.",
        label="Bias-aware EKF",
        zorder=4,
    )
    if gnss_pos.size > 0:
        traj_ax.scatter(
            gnss_pos[:, 0],
            gnss_pos[:, 1],
            color="tab:orange",
            edgecolors="black",
            linewidths=0.35,
            s=34,
            alpha=0.82,
            label="Noisy GNSS",
            zorder=6,
        )
    traj_ax.scatter(true_pos[0, 0], true_pos[0, 1], color="lime", edgecolors="black", s=90, label="Start", zorder=7)
    traj_ax.scatter(true_pos[-1, 0], true_pos[-1, 1], color="red", edgecolors="black", s=90, label="End", zorder=7)
    traj_ax.set_aspect("equal")
    traj_ax.grid(True, linestyle="--", alpha=0.25)
    traj_ax.set_title("Trajectory Comparison")
    traj_ax.set_xlabel("x [m]")
    traj_ax.set_ylabel("y [m]")
    traj_ax.legend(loc="best", fontsize=8.1)

    error_ax.plot(times_imu, dr_errors, color="tab:blue", linewidth=1.8, linestyle="--", label="DR error")
    error_ax.plot(
        times_imu,
        original_ekf_errors,
        color="tab:green",
        linewidth=1.9,
        label="Original EKF error",
    )
    error_ax.plot(
        times_imu,
        bias_ekf_errors,
        color="tab:red",
        linewidth=1.9,
        linestyle="-.",
        label="Bias-aware EKF error",
    )
    if gnss_times.size > 0 and gnss_errors.size == gnss_times.size:
        error_ax.scatter(
            gnss_times,
            gnss_errors,
            color="tab:orange",
            edgecolors="black",
            linewidths=0.35,
            s=28,
            alpha=0.85,
            label="GNSS observation error",
            zorder=4,
        )
    error_ax.grid(True, linestyle="--", alpha=0.25)
    error_ax.set_title("Position Error Over Time")
    error_ax.set_xlabel("time [s]")
    error_ax.set_ylabel("error [m]")
    error_ax.legend(loc="best", fontsize=8.1)

    bias_ax.plot(times_imu, bias_est[:, 0], color="tab:red", linewidth=1.9, label="estimated bax")
    bias_ax.plot(times_imu, bias_est[:, 1], color="tab:purple", linewidth=1.9, label="estimated bay")
    if true_bias.shape == (2,):
        bias_ax.axhline(true_bias[0], color="tab:red", linestyle="--", linewidth=1.4, alpha=0.75, label="true bax")
        bias_ax.axhline(
            true_bias[1],
            color="tab:purple",
            linestyle="--",
            linewidth=1.4,
            alpha=0.75,
            label="true bay",
        )
    if update_flags.size == times_imu.size:
        update_times = times_imu[update_flags]
        update_label_used = False
        for update_time in update_times:
            bias_ax.axvline(
                update_time,
                color="0.3",
                linewidth=0.55,
                alpha=0.12,
                label="GNSS update" if not update_label_used else None,
            )
            update_label_used = True
    bias_ax.grid(True, linestyle="--", alpha=0.25)
    bias_ax.set_title("Accelerometer Bias Estimate")
    bias_ax.set_xlabel("time [s]")
    bias_ax.set_ylabel("bias [m/s^2]")
    bias_ax.legend(loc="best", fontsize=8.1)

    figure.suptitle("Stage 8D: GNSS + IMU EKF with Accelerometer Bias Estimation", fontsize=14)
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_pose_error_mapping_stage9(
    world_bounds: WorldBounds,
    resolution: float,
    map_results: Sequence[Dict[str, object]],
    start_world: Point2D,
    goal_world: Point2D,
    output_path: Path,
) -> None:
    """Plot fused trinary maps built from different pose sources."""
    min_x, max_x, min_y, max_y = world_bounds
    figure, axes = plt.subplots(1, len(map_results), figsize=(4.4 * len(map_results), 5.4), squeeze=False)
    trinary_cmap = ListedColormap(["#d9d9d9", "#ffffff", "#111111"])

    for ax, result in zip(axes.ravel(), map_results):
        grid = np.asarray(result["global_trinary_grid"], dtype=np.int8)
        estimated_poses = result.get("estimated_poses", [])
        title = str(result["display_name"])
        metrics = result.get("mapping_metrics", {})
        occupied_iou = float(metrics.get("occupied_iou", 0.0)) if isinstance(metrics, dict) else 0.0

        ax.imshow(
            grid + 1,
            origin="lower",
            extent=_grid_extent(world_bounds, grid, resolution),
            cmap=trinary_cmap,
            interpolation="nearest",
            vmin=0,
            vmax=2,
        )
        for pose_index, pose in enumerate(estimated_poses):
            pose_x, pose_y, _ = pose
            ax.scatter(pose_x, pose_y, marker="^", color="tab:blue", s=40, zorder=4)
            ax.annotate(str(pose_index), (pose_x, pose_y), textcoords="offset points", xytext=(3, 3), fontsize=7)
        ax.scatter(start_world[0], start_world[1], color="green", edgecolors="black", s=60, zorder=5)
        ax.scatter(goal_world[0], goal_world[1], color="purple", edgecolors="black", s=60, zorder=5)
        ax.set_xlim(min_x, max_x)
        ax.set_ylim(min_y, max_y)
        ax.set_aspect("equal")
        ax.set_title(f"{title}\noccupied IoU={occupied_iou:.2f}", fontsize=10)
        ax.set_xlabel("x [m]")
        ax.grid(True, linestyle="--", alpha=0.2)

    axes.ravel()[0].set_ylabel("y [m]")
    legend_handles = [
        Patch(facecolor="#d9d9d9", edgecolor="black", label="Unknown"),
        Patch(facecolor="#ffffff", edgecolor="black", label="Free"),
        Patch(facecolor="#111111", edgecolor="black", label="Occupied"),
        Line2D([], [], color="tab:blue", marker="^", linestyle="None", markersize=7, label="Estimated poses"),
        Line2D([], [], color="green", marker="o", linestyle="None", markersize=7, label="Start"),
        Line2D([], [], color="purple", marker="o", linestyle="None", markersize=7, label="Goal"),
    ]
    figure.legend(handles=legend_handles, loc="lower center", ncol=6, fontsize=9)
    figure.suptitle("Stage 9: Pose Error Impact on Multi-Frame Trinary Mapping", fontsize=14)
    figure.tight_layout(rect=(0.0, 0.08, 1.0, 0.94))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_pose_error_planning_stage9(
    world_bounds: WorldBounds,
    resolution: float,
    reference_global_grid: np.ndarray,
    map_results: Sequence[Dict[str, object]],
    start_world: Point2D,
    goal_world: Point2D,
    output_path: Path,
) -> None:
    """Plot A* paths planned on maps built from different pose sources."""
    min_x, max_x, min_y, max_y = world_bounds
    figure, ax = plt.subplots(figsize=(10.8, 8.0))
    trinary_cmap = ListedColormap(["#d9d9d9", "#ffffff", "#111111"])

    ax.imshow(
        np.asarray(reference_global_grid, dtype=np.int8) + 1,
        origin="lower",
        extent=_grid_extent(world_bounds, reference_global_grid, resolution),
        cmap=trinary_cmap,
        interpolation="nearest",
        vmin=0,
        vmax=2,
        alpha=0.82,
    )

    colors = {
        "true_pose": "black",
        "gnss_pose": "tab:orange",
        "dr_pose": "tab:red",
        "ekf_pose": "tab:green",
        "bias_ekf_pose": "tab:blue",
    }
    linestyles = {
        "true_pose": "-",
        "gnss_pose": "--",
        "dr_pose": ":",
        "ekf_pose": "-.",
        "bias_ekf_pose": "-",
    }

    for result in map_results:
        pose_source = str(result["pose_source"])
        path = np.asarray(result.get("path_in_world", np.zeros((0, 2))), dtype=float)
        planning_metrics = result.get("planning_metrics", {})
        mapping_metrics = result.get("mapping_metrics", {})
        path_length = None
        occupied_iou = None
        path_found = False
        if isinstance(planning_metrics, dict):
            path_found = bool(planning_metrics.get("path_found", False))
            path_length = planning_metrics.get("path_length_m")
        if isinstance(mapping_metrics, dict):
            occupied_iou = mapping_metrics.get("occupied_iou")

        label = str(result["display_name"])
        if path_length is not None and occupied_iou is not None:
            label = f"{label}: L={float(path_length):.1f}m, IoU={float(occupied_iou):.2f}"
        elif not path_found:
            label = f"{label}: no path"

        if path_found and path.shape[0] > 0:
            ax.plot(
                path[:, 0],
                path[:, 1],
                color=colors.get(pose_source, "tab:gray"),
                linestyle=linestyles.get(pose_source, "-"),
                linewidth=2.2,
                label=label,
                zorder=4,
            )
        else:
            ax.plot([], [], color=colors.get(pose_source, "tab:gray"), label=label)

    ax.scatter(start_world[0], start_world[1], color="green", edgecolors="black", s=85, label="Start", zorder=5)
    ax.scatter(goal_world[0], goal_world[1], color="purple", edgecolors="black", s=85, label="Goal", zorder=5)
    ax.set_xlim(min_x, max_x)
    ax.set_ylim(min_y, max_y)
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.set_title("Stage 9: A* Paths Planned on Pose-Dependent Maps")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(loc="best", fontsize=8.2)
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
