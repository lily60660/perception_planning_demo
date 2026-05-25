from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class LocalizationSimConfig:
    total_time_s: float = 40.0
    imu_rate_hz: float = 50.0
    gnss_rate_hz: float = 1.0
    gnss_position_noise_std_m: float = 0.8
    imu_accel_noise_std_mps2: float = 0.08
    imu_accel_bias_mps2: Tuple[float, float] = (0.02, -0.015)
    seed: int = 42


def _validate_config(config: LocalizationSimConfig) -> None:
    if config.total_time_s <= 0.0:
        raise ValueError("total_time_s must be positive")
    if config.imu_rate_hz <= 0.0:
        raise ValueError("imu_rate_hz must be positive")
    if config.gnss_rate_hz <= 0.0:
        raise ValueError("gnss_rate_hz must be positive")
    if config.gnss_position_noise_std_m < 0.0:
        raise ValueError("gnss_position_noise_std_m must be non-negative")
    if config.imu_accel_noise_std_mps2 < 0.0:
        raise ValueError("imu_accel_noise_std_mps2 must be non-negative")
    if len(config.imu_accel_bias_mps2) != 2:
        raise ValueError("imu_accel_bias_mps2 must contain exactly two values")


def _make_rng(config: LocalizationSimConfig, offset: int) -> np.random.Generator:
    return np.random.default_rng(int(config.seed) + int(offset))


def generate_true_trajectory(
    config: LocalizationSimConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a smooth 2D teaching trajectory for a surface vessel.

    The vessel moves mostly forward while gently oscillating laterally:
    x(t) = 1.2 * t
    y(t) = 2.0 * sin(0.15 * t)
    """
    _validate_config(config)

    dt = 1.0 / float(config.imu_rate_hz)
    times_imu = np.arange(0.0, float(config.total_time_s) + 0.5 * dt, dt, dtype=float)

    x = 1.2 * times_imu
    y = 2.0 * np.sin(0.15 * times_imu)

    vx = np.full_like(times_imu, 1.2, dtype=float)
    vy = 0.3 * np.cos(0.15 * times_imu)

    ax = np.zeros_like(times_imu, dtype=float)
    ay = -0.045 * np.sin(0.15 * times_imu)

    true_pos = np.column_stack((x, y))
    true_vel = np.column_stack((vx, vy))
    true_acc = np.column_stack((ax, ay))
    return times_imu, true_pos, true_vel, true_acc


def simulate_imu(true_acc: np.ndarray, config: LocalizationSimConfig) -> np.ndarray:
    """
    Simulate world-frame accelerometer measurements with fixed bias and noise.
    """
    _validate_config(config)

    true_acc = np.asarray(true_acc, dtype=float)
    if true_acc.ndim != 2 or true_acc.shape[1] != 2:
        raise ValueError("true_acc must have shape [N, 2]")

    bias = np.asarray(config.imu_accel_bias_mps2, dtype=float).reshape(1, 2)
    noise = _make_rng(config, offset=1).normal(
        loc=0.0,
        scale=float(config.imu_accel_noise_std_mps2),
        size=true_acc.shape,
    )
    return true_acc + bias + noise


def simulate_gnss(
    times_imu: np.ndarray,
    true_pos: np.ndarray,
    config: LocalizationSimConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate low-rate GNSS position observations by subsampling the true path.
    """
    _validate_config(config)

    times_imu = np.asarray(times_imu, dtype=float)
    true_pos = np.asarray(true_pos, dtype=float)

    if times_imu.ndim != 1:
        raise ValueError("times_imu must have shape [N]")
    if true_pos.ndim != 2 or true_pos.shape[1] != 2 or true_pos.shape[0] != times_imu.shape[0]:
        raise ValueError("true_pos must have shape [N, 2] aligned with times_imu")

    gnss_dt = 1.0 / float(config.gnss_rate_hz)
    gnss_times = np.arange(0.0, float(config.total_time_s) + 0.5 * gnss_dt, gnss_dt, dtype=float)
    gnss_times = gnss_times[gnss_times <= times_imu[-1] + 1e-9]

    gnss_x = np.interp(gnss_times, times_imu, true_pos[:, 0])
    gnss_y = np.interp(gnss_times, times_imu, true_pos[:, 1])
    gnss_true_pos = np.column_stack((gnss_x, gnss_y))

    noise = _make_rng(config, offset=2).normal(
        loc=0.0,
        scale=float(config.gnss_position_noise_std_m),
        size=gnss_true_pos.shape,
    )
    gnss_pos = gnss_true_pos + noise
    return gnss_times, gnss_pos


def dead_reckoning_from_imu(
    times_imu: np.ndarray,
    imu_acc: np.ndarray,
    init_pos: np.ndarray,
    init_vel: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Integrate IMU acceleration with a simple dead-reckoning baseline.

    This teaching baseline assumes:
    - acceleration is already expressed in the world frame
    - initial position and velocity are known
    - no bias estimation or correction is applied
    """
    times_imu = np.asarray(times_imu, dtype=float)
    imu_acc = np.asarray(imu_acc, dtype=float)
    init_pos = np.asarray(init_pos, dtype=float)
    init_vel = np.asarray(init_vel, dtype=float)

    if times_imu.ndim != 1:
        raise ValueError("times_imu must have shape [N]")
    if imu_acc.ndim != 2 or imu_acc.shape != (times_imu.shape[0], 2):
        raise ValueError("imu_acc must have shape [N, 2] aligned with times_imu")
    if init_pos.shape != (2,):
        raise ValueError("init_pos must have shape [2]")
    if init_vel.shape != (2,):
        raise ValueError("init_vel must have shape [2]")

    dr_pos = np.zeros_like(imu_acc, dtype=float)
    dr_vel = np.zeros_like(imu_acc, dtype=float)
    dr_pos[0] = init_pos
    dr_vel[0] = init_vel

    for index in range(1, times_imu.shape[0]):
        dt = float(times_imu[index] - times_imu[index - 1])
        if dt <= 0.0:
            raise ValueError("times_imu must be strictly increasing")

        dr_vel[index] = dr_vel[index - 1] + imu_acc[index - 1] * dt
        dr_pos[index] = dr_pos[index - 1] + dr_vel[index] * dt

    return dr_pos, dr_vel
