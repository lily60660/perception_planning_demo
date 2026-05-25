from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from src.world import CircleObstacle, Obstacle, RectangleObstacle

Pose2D = Tuple[float, float, float]
Point2D = Tuple[float, float]


@dataclass(frozen=True)
class LidarConfig:
    angle_min: float = -math.pi
    angle_max: float = math.pi
    angle_increment: float = math.radians(1.0)
    range_min: float = 0.1
    range_max: float = 15.0
    noise_std: float = 0.0
    robot_pose: Pose2D = (1.0, 1.0, 0.0)
    ray_step: float = 0.05
    random_seed: int = 7


def _point_inside_obstacle(x: float, y: float, obstacle: Obstacle) -> bool:
    if isinstance(obstacle, CircleObstacle):
        return (x - obstacle.center_x) ** 2 + (y - obstacle.center_y) ** 2 <= obstacle.radius**2

    if isinstance(obstacle, RectangleObstacle):
        return obstacle.min_x <= x <= obstacle.max_x and obstacle.min_y <= y <= obstacle.max_y

    raise TypeError(f"Unsupported obstacle type: {type(obstacle)!r}")


def _point_hits_any_obstacle(x: float, y: float, obstacles: Sequence[Obstacle]) -> bool:
    return any(_point_inside_obstacle(x, y, obstacle) for obstacle in obstacles)


def simulate_laserscan(
    obstacles: Sequence[Obstacle],
    lidar_config: LidarConfig,
) -> Tuple[np.ndarray, np.ndarray, List[Point2D]]:
    """
    Simulate a simple 2D LaserScan by sampling points along each ray.

    For every ray we march from range_min to range_max with a fixed step and
    stop at the first obstacle hit.
    """
    if lidar_config.angle_increment <= 0.0:
        raise ValueError("angle_increment must be positive")
    if lidar_config.range_min <= 0.0 or lidar_config.range_max <= lidar_config.range_min:
        raise ValueError("LiDAR range limits are invalid")
    if lidar_config.ray_step <= 0.0:
        raise ValueError("ray_step must be positive")

    robot_x, robot_y, robot_yaw = lidar_config.robot_pose
    angles = np.arange(
        lidar_config.angle_min,
        lidar_config.angle_max + 0.5 * lidar_config.angle_increment,
        lidar_config.angle_increment,
        dtype=float,
    )
    ranges = np.full(angles.shape, lidar_config.range_max, dtype=float)
    hit_points: List[Point2D] = []

    noise_generator = np.random.default_rng(lidar_config.random_seed)
    sample_distances = np.arange(
        lidar_config.range_min,
        lidar_config.range_max + 0.5 * lidar_config.ray_step,
        lidar_config.ray_step,
        dtype=float,
    )

    for ray_index, relative_angle in enumerate(angles):
        world_angle = robot_yaw + relative_angle
        cos_theta = math.cos(world_angle)
        sin_theta = math.sin(world_angle)

        for sample_distance in sample_distances:
            sample_x = robot_x + sample_distance * cos_theta
            sample_y = robot_y + sample_distance * sin_theta

            if not _point_hits_any_obstacle(sample_x, sample_y, obstacles):
                continue

            measured_range = sample_distance
            if lidar_config.noise_std > 0.0:
                measured_range += float(noise_generator.normal(loc=0.0, scale=lidar_config.noise_std))

            measured_range = float(
                np.clip(
                    measured_range,
                    lidar_config.range_min,
                    lidar_config.range_max - 1e-6,
                )
            )

            hit_x = robot_x + measured_range * cos_theta
            hit_y = robot_y + measured_range * sin_theta

            ranges[ray_index] = measured_range
            hit_points.append((hit_x, hit_y))
            break

    return angles, ranges, hit_points


def polar_to_points(
    angles: np.ndarray,
    ranges: np.ndarray,
    robot_pose: Pose2D,
    range_max: float,
) -> np.ndarray:
    """Convert LaserScan polar measurements into world-frame Cartesian points."""
    if angles.shape != ranges.shape:
        raise ValueError("angles and ranges must have the same shape")

    valid_mask = ranges < range_max
    if not np.any(valid_mask):
        return np.empty((0, 2), dtype=float)

    valid_angles = angles[valid_mask]
    valid_ranges = ranges[valid_mask]

    local_x = valid_ranges * np.cos(valid_angles)
    local_y = valid_ranges * np.sin(valid_angles)

    robot_x, robot_y, robot_yaw = robot_pose
    cos_yaw = math.cos(robot_yaw)
    sin_yaw = math.sin(robot_yaw)

    world_x = robot_x + cos_yaw * local_x - sin_yaw * local_y
    world_y = robot_y + sin_yaw * local_x + cos_yaw * local_y

    return np.column_stack((world_x, world_y))
