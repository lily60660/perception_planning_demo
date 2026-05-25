from __future__ import annotations

from typing import Dict

import numpy as np


def sample_true_pos_at_gnss_times(
    times_imu: np.ndarray,
    true_pos: np.ndarray,
    gnss_times: np.ndarray,
) -> np.ndarray:
    """
    Interpolate true positions at GNSS timestamps for observation-error metrics.
    """
    times_imu = np.asarray(times_imu, dtype=float)
    true_pos = np.asarray(true_pos, dtype=float)
    gnss_times = np.asarray(gnss_times, dtype=float)

    if times_imu.ndim != 1:
        raise ValueError("times_imu must have shape [N]")
    if true_pos.ndim != 2 or true_pos.shape != (times_imu.shape[0], 2):
        raise ValueError("true_pos must have shape [N, 2] aligned with times_imu")
    if gnss_times.ndim != 1:
        raise ValueError("gnss_times must have shape [M]")
    if times_imu.shape[0] == 0:
        return np.zeros((gnss_times.shape[0], 2), dtype=float)

    true_x = np.interp(gnss_times, times_imu, true_pos[:, 0])
    true_y = np.interp(gnss_times, times_imu, true_pos[:, 1])
    return np.column_stack((true_x, true_y))


def compute_position_errors(estimated_pos: np.ndarray, true_pos: np.ndarray) -> Dict[str, float]:
    """
    Compute Euclidean position-error summary statistics in meters.
    """
    estimated_pos = np.asarray(estimated_pos, dtype=float)
    true_pos = np.asarray(true_pos, dtype=float)

    if estimated_pos.ndim != 2 or estimated_pos.shape[1] != 2:
        raise ValueError("estimated_pos must have shape [N, 2]")
    if true_pos.ndim != 2 or true_pos.shape != estimated_pos.shape:
        raise ValueError("true_pos must have the same shape as estimated_pos")

    if estimated_pos.shape[0] == 0:
        return {
            "mean_error_m": 0.0,
            "max_error_m": 0.0,
            "final_error_m": 0.0,
            "rmse_m": 0.0,
        }

    errors = np.linalg.norm(estimated_pos - true_pos, axis=1)
    return {
        "mean_error_m": float(np.mean(errors)),
        "max_error_m": float(np.max(errors)),
        "final_error_m": float(errors[-1]),
        "rmse_m": float(np.sqrt(np.mean(errors**2))),
    }


def compute_velocity_errors(estimated_vel: np.ndarray, true_vel: np.ndarray) -> Dict[str, float]:
    """
    Compute Euclidean velocity-error summary statistics in m/s.
    """
    estimated_vel = np.asarray(estimated_vel, dtype=float)
    true_vel = np.asarray(true_vel, dtype=float)

    if estimated_vel.ndim != 2 or estimated_vel.shape[1] != 2:
        raise ValueError("estimated_vel must have shape [N, 2]")
    if true_vel.ndim != 2 or true_vel.shape != estimated_vel.shape:
        raise ValueError("true_vel must have the same shape as estimated_vel")

    if estimated_vel.shape[0] == 0:
        return {
            "velocity_mean_error_mps": 0.0,
            "velocity_rmse_mps": 0.0,
        }

    errors = np.linalg.norm(estimated_vel - true_vel, axis=1)
    return {
        "velocity_mean_error_mps": float(np.mean(errors)),
        "velocity_rmse_mps": float(np.sqrt(np.mean(errors**2))),
    }


def compute_trajectory_smoothness(estimated_pos: np.ndarray, times: np.ndarray) -> Dict[str, float]:
    """
    Compute a simple acceleration-like trajectory smoothness metric.

    This is not a strict physical acceleration estimate. It measures how much
    the discrete position-derived velocity changes over time, which is useful
    for comparing visual jitter across EKF tuning settings.
    """
    estimated_pos = np.asarray(estimated_pos, dtype=float)
    times = np.asarray(times, dtype=float)

    if estimated_pos.ndim != 2 or estimated_pos.shape[1] != 2:
        raise ValueError("estimated_pos must have shape [N, 2]")
    if times.ndim != 1 or times.shape[0] != estimated_pos.shape[0]:
        raise ValueError("times must have shape [N] aligned with estimated_pos")
    if estimated_pos.shape[0] < 3:
        return {
            "mean_step_accel_like": 0.0,
            "max_step_accel_like": 0.0,
        }

    step_dt = np.diff(times)
    if np.any(step_dt <= 0.0):
        raise ValueError("times must be strictly increasing")

    step_velocity = np.diff(estimated_pos, axis=0) / step_dt[:, np.newaxis]
    velocity_dt = times[2:] - times[1:-1]
    accel_like = np.diff(step_velocity, axis=0) / velocity_dt[:, np.newaxis]
    accel_like_norm = np.linalg.norm(accel_like, axis=1)

    return {
        "mean_step_accel_like": float(np.mean(accel_like_norm)),
        "max_step_accel_like": float(np.max(accel_like_norm)),
    }
