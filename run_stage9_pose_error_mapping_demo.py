from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

# Use a writable temp cache directory so matplotlib does not warn on systems
# where the default config path is read-only.
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "perception_planning_demo_matplotlib"),
)

import numpy as np

from src.astar import astar_search
from src.grid_map import (
    UNKNOWN,
    GridMap,
    build_trinary_grid_from_laserscan,
    compute_distance_field,
    inflate_obstacles,
    make_planning_grid_from_trinary,
    merge_trinary_grids,
)
from src.lidar_sim import LidarConfig, simulate_laserscan
from src.mapping_eval import evaluate_mapping_quality
from src.trajectory_eval import compute_world_path_length_m, path_grid_to_world
from src.visualize import plot_pose_error_mapping_stage9, plot_pose_error_planning_stage9
from src.world import create_demo_world

Pose2D = Tuple[float, float, float]


def create_stage9_true_poses() -> List[Pose2D]:
    """Reuse the Stage 5 teaching trajectory for multi-frame mapping."""
    return [
        (1.0, 1.0, 0.0),
        (2.8, 3.2, 0.3),
        (3.0, 7.0, 0.6),
        (6.8, 10.0, 0.5),
        (11.2, 11.2, 0.4),
        (14.0, 16.0, 0.3),
        (17.0, 17.0, 0.0),
    ]


def _add_xy_errors(true_poses: Sequence[Pose2D], xy_errors: np.ndarray) -> List[Pose2D]:
    estimated_poses: List[Pose2D] = []
    for pose, error in zip(true_poses, xy_errors):
        pose_x, pose_y, pose_yaw = pose
        estimated_poses.append((float(pose_x + error[0]), float(pose_y + error[1]), float(pose_yaw)))
    return estimated_poses


def create_pose_sources(true_poses: Sequence[Pose2D]) -> Dict[str, Dict[str, object]]:
    """
    Create deterministic pose-source variants with increasing localization error.

    Yaw stays true in this teaching stage so that the effect of x/y pose error is isolated.
    """
    true_xy = np.asarray([(pose[0], pose[1]) for pose in true_poses], dtype=float)
    rng = np.random.default_rng(90)

    gnss_errors = rng.normal(loc=0.0, scale=0.8, size=true_xy.shape)
    pose_indices = np.arange(len(true_poses), dtype=float)
    dr_errors = np.column_stack(
        (
            0.18 * pose_indices + 0.055 * pose_indices**2,
            -0.14 * pose_indices - 0.035 * pose_indices**2,
        )
    )
    ekf_errors = rng.normal(loc=0.0, scale=0.20, size=true_xy.shape)
    ekf_errors += np.column_stack((0.04 * pose_indices, -0.025 * pose_indices))
    bias_ekf_errors = rng.normal(loc=0.0, scale=0.06, size=true_xy.shape)
    bias_ekf_errors += np.column_stack((0.008 * pose_indices, -0.005 * pose_indices))

    return {
        "true_pose": {
            "display_name": "true_pose",
            "estimated_poses": list(true_poses),
        },
        "gnss_pose": {
            "display_name": "gnss_pose",
            "estimated_poses": _add_xy_errors(true_poses, gnss_errors),
        },
        "dr_pose": {
            "display_name": "dr_pose",
            "estimated_poses": _add_xy_errors(true_poses, dr_errors),
        },
        "ekf_pose": {
            "display_name": "ekf_pose",
            "estimated_poses": _add_xy_errors(true_poses, ekf_errors),
        },
        "bias_ekf_pose": {
            "display_name": "bias_ekf_pose",
            "estimated_poses": _add_xy_errors(true_poses, bias_ekf_errors),
        },
    }


def _build_map_with_pose_source(
    true_poses: Sequence[Pose2D],
    estimated_poses: Sequence[Pose2D],
    obstacles: Sequence[object],
    world_bounds: Tuple[float, float, float, float],
    resolution: float,
    ray_step: float,
    range_max: float,
) -> np.ndarray:
    grid_map = GridMap(world_bounds=world_bounds, resolution=resolution)
    global_trinary_grid = np.full(grid_map.shape, UNKNOWN, dtype=np.int8)

    for frame_index, (true_pose, estimated_pose) in enumerate(zip(true_poses, estimated_poses)):
        lidar_config = LidarConfig(
            angle_min=-math.pi,
            angle_max=math.pi,
            angle_increment=math.radians(1.0),
            range_min=0.1,
            range_max=range_max,
            noise_std=0.0,
            robot_pose=true_pose,
            ray_step=ray_step,
            random_seed=100 + frame_index,
        )
        angles, ranges, _ = simulate_laserscan(obstacles=obstacles, lidar_config=lidar_config)
        local_trinary_grid = build_trinary_grid_from_laserscan(
            angles=angles,
            ranges=ranges,
            robot_pose=estimated_pose,
            world_bounds=world_bounds,
            resolution=resolution,
            range_max=range_max,
            ray_step=ray_step,
        )
        global_trinary_grid = merge_trinary_grids(global_trinary_grid, local_trinary_grid)

    return global_trinary_grid


def _compute_min_obstacle_distance(path_in_grid: Sequence[Tuple[int, int]], distance_field: np.ndarray) -> float | None:
    if not path_in_grid:
        return None
    rows = np.asarray([cell[0] for cell in path_in_grid], dtype=int)
    cols = np.asarray([cell[1] for cell in path_in_grid], dtype=int)
    return float(np.min(distance_field[rows, cols]))


def _plan_on_map(
    global_trinary_grid: np.ndarray,
    grid_map: GridMap,
    start_world: Tuple[float, float],
    goal_world: Tuple[float, float],
    inflation_radius_m: float,
    resolution: float,
) -> Dict[str, object]:
    planning_grid = make_planning_grid_from_trinary(global_trinary_grid, treat_unknown_as_obstacle=False)
    inflated_grid = inflate_obstacles(
        planning_grid,
        inflation_radius_m=inflation_radius_m,
        resolution=resolution,
    )
    distance_field = compute_distance_field(planning_grid, resolution=resolution)

    start_grid = grid_map.world_to_grid(*start_world)
    goal_grid = grid_map.world_to_grid(*goal_world)
    path_in_grid = astar_search(inflated_grid, start_grid, goal_grid)
    path_in_world = path_grid_to_world(path_in_grid, grid_map=grid_map)
    path_length_m = compute_world_path_length_m(path_in_world)

    return {
        "planning_grid": planning_grid,
        "inflated_grid": inflated_grid,
        "path_in_grid": path_in_grid,
        "path_in_world": path_in_world,
        "planning_metrics": {
            "path_found": bool(path_in_grid),
            "path_length_m": path_length_m,
            "min_obstacle_distance_m": _compute_min_obstacle_distance(path_in_grid, distance_field),
        },
    }


def _format_optional_float(value: object, precision: int = 3) -> str:
    if value is None:
        return "None"
    return f"{float(value):.{precision}f}"


def main() -> None:
    world_bounds, start_world, goal_world, obstacles = create_demo_world()
    true_poses = create_stage9_true_poses()
    pose_sources = create_pose_sources(true_poses)

    resolution = 0.2
    ray_step = 0.05
    range_max = 15.0
    inflation_radius_m = 0.4

    grid_map = GridMap(world_bounds=world_bounds, resolution=resolution)
    reference_grid = _build_map_with_pose_source(
        true_poses=true_poses,
        estimated_poses=pose_sources["true_pose"]["estimated_poses"],
        obstacles=obstacles,
        world_bounds=world_bounds,
        resolution=resolution,
        ray_step=ray_step,
        range_max=range_max,
    )

    map_results: List[Dict[str, object]] = []
    for pose_source, source_config in pose_sources.items():
        estimated_poses = source_config["estimated_poses"]
        global_trinary_grid = reference_grid.copy()
        if pose_source != "true_pose":
            global_trinary_grid = _build_map_with_pose_source(
                true_poses=true_poses,
                estimated_poses=estimated_poses,
                obstacles=obstacles,
                world_bounds=world_bounds,
                resolution=resolution,
                ray_step=ray_step,
                range_max=range_max,
            )

        mapping_metrics = evaluate_mapping_quality(global_trinary_grid, reference_grid)
        planning_result = _plan_on_map(
            global_trinary_grid=global_trinary_grid,
            grid_map=grid_map,
            start_world=start_world,
            goal_world=goal_world,
            inflation_radius_m=inflation_radius_m,
            resolution=resolution,
        )

        result = {
            "pose_source": pose_source,
            "display_name": source_config["display_name"],
            "estimated_poses": estimated_poses,
            "global_trinary_grid": global_trinary_grid,
            "mapping_metrics": mapping_metrics,
            **planning_result,
        }
        map_results.append(result)

    maps_output_path = Path("outputs/stage9_pose_error_maps.png")
    planning_output_path = Path("outputs/stage9_pose_error_planning.png")
    plot_pose_error_mapping_stage9(
        world_bounds=world_bounds,
        resolution=resolution,
        map_results=map_results,
        start_world=start_world,
        goal_world=goal_world,
        output_path=maps_output_path,
    )
    plot_pose_error_planning_stage9(
        world_bounds=world_bounds,
        resolution=resolution,
        reference_global_grid=reference_grid,
        map_results=map_results,
        start_world=start_world,
        goal_world=goal_world,
        output_path=planning_output_path,
    )

    print("Stage 9 pose error mapping and planning demo summary")
    print("pose sources: " + ", ".join(result["pose_source"] for result in map_results))
    for result in map_results:
        pose_source = str(result["pose_source"])
        mapping_metrics = result["mapping_metrics"]
        planning_metrics = result["planning_metrics"]
        print(f"{pose_source} mapping metrics:")
        print(f"  occupied_iou: {mapping_metrics['occupied_iou']:.3f}")
        print(f"  occupied_precision: {mapping_metrics['occupied_precision']:.3f}")
        print(f"  occupied_recall: {mapping_metrics['occupied_recall']:.3f}")
        print(f"  unknown_count: {mapping_metrics['unknown_count']}")
        print(f"  free_count: {mapping_metrics['free_count']}")
        print(f"  occupied_count: {mapping_metrics['occupied_count']}")
        print(f"{pose_source} planning metrics:")
        print(f"  path_found: {planning_metrics['path_found']}")
        print(f"  path_length_m: {planning_metrics['path_length_m']:.3f}")
        print(f"  min_obstacle_distance_m: {_format_optional_float(planning_metrics['min_obstacle_distance_m'])}")

    print(f"output image path: {maps_output_path}")
    print(f"output image path: {planning_output_path}")


if __name__ == "__main__":
    main()
