from __future__ import annotations

import os
import tempfile
from pathlib import Path

# Use a writable temp cache directory so matplotlib does not warn on systems
# where the default config path is read-only.
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "perception_planning_demo_matplotlib"),
)

import numpy as np

from src.localization_ekf import run_ekf_fusion
from src.localization_eval import compute_position_errors, sample_true_pos_at_gnss_times
from src.localization_sim import (
    LocalizationSimConfig,
    dead_reckoning_from_imu,
    generate_true_trajectory,
    simulate_gnss,
    simulate_imu,
)
from src.visualize import plot_localization_stage8b


def _format_vector_xy(values: tuple[float, float], precision: int = 3) -> str:
    return f"({values[0]:.{precision}f}, {values[1]:.{precision}f})"


def _print_metrics(prefix: str, metrics: dict[str, float]) -> None:
    print(f"{prefix} mean error [m]: {metrics['mean_error_m']:.3f}")
    print(f"{prefix} final error [m]: {metrics['final_error_m']:.3f}")
    print(f"{prefix} RMSE [m]: {metrics['rmse_m']:.3f}")


def main() -> None:
    config = LocalizationSimConfig()
    process_noise_std = 0.15
    gnss_noise_std = config.gnss_position_noise_std_m

    times_imu, true_pos, true_vel, true_acc = generate_true_trajectory(config)
    imu_acc = simulate_imu(true_acc, config)
    gnss_times, gnss_pos = simulate_gnss(times_imu, true_pos, config)

    dr_pos, _ = dead_reckoning_from_imu(
        times_imu=times_imu,
        imu_acc=imu_acc,
        init_pos=true_pos[0],
        init_vel=true_vel[0],
    )

    if gnss_pos.shape[0] == 0:
        raise RuntimeError("simulate_gnss returned no observations")

    initial_state = np.array(
        [
            gnss_pos[0, 0],
            gnss_pos[0, 1],
            true_vel[0, 0],
            true_vel[0, 1],
        ],
        dtype=float,
    )
    initial_covariance = np.diag([1.0, 1.0, 1.0, 1.0])

    ekf_states, ekf_pos, ekf_vel, update_flags = run_ekf_fusion(
        times_imu=times_imu,
        imu_acc=imu_acc,
        gnss_times=gnss_times,
        gnss_pos=gnss_pos,
        initial_state=initial_state,
        process_noise_std=process_noise_std,
        gnss_noise_std=gnss_noise_std,
        initial_covariance=initial_covariance,
    )
    del ekf_states

    dr_metrics = compute_position_errors(dr_pos, true_pos)
    ekf_metrics = compute_position_errors(ekf_pos, true_pos)

    gnss_true_pos = sample_true_pos_at_gnss_times(times_imu, true_pos, gnss_times)
    gnss_metrics = compute_position_errors(gnss_pos, gnss_true_pos)

    dr_errors = np.linalg.norm(dr_pos - true_pos, axis=1)
    ekf_errors = np.linalg.norm(ekf_pos - true_pos, axis=1)
    gnss_errors = np.linalg.norm(gnss_pos - gnss_true_pos, axis=1)

    output_path = Path("outputs/stage8b_ekf_localization_demo.png")
    plot_localization_stage8b(
        times_imu=times_imu,
        true_pos=true_pos,
        true_vel=true_vel,
        gnss_times=gnss_times,
        gnss_pos=gnss_pos,
        dr_pos=dr_pos,
        ekf_pos=ekf_pos,
        ekf_vel=ekf_vel,
        dr_errors=dr_errors,
        ekf_errors=ekf_errors,
        gnss_errors=gnss_errors,
        update_flags=update_flags,
        output_path=output_path,
    )

    print("Stage 8B GNSS + IMU EKF localization demo summary")
    print(f"total_time_s: {config.total_time_s:.1f}")
    print(f"imu_rate_hz: {config.imu_rate_hz:.1f}")
    print(f"gnss_rate_hz: {config.gnss_rate_hz:.1f}")
    print(f"GNSS samples count: {gnss_times.shape[0]}")
    print(f"IMU samples count: {times_imu.shape[0]}")
    print(f"process_noise_std: {process_noise_std:.3f}")
    print(f"gnss_noise_std: {gnss_noise_std:.3f}")
    print(f"GNSS noise std [m]: {config.gnss_position_noise_std_m:.3f}")
    print(f"IMU noise std [m/s^2]: {config.imu_accel_noise_std_mps2:.3f}")
    print(f"IMU bias [m/s^2]: {_format_vector_xy(config.imu_accel_bias_mps2)}")
    _print_metrics("dead reckoning", dr_metrics)
    print(f"GNSS observation mean error [m]: {gnss_metrics['mean_error_m']:.3f}")
    print(f"GNSS observation RMSE [m]: {gnss_metrics['rmse_m']:.3f}")
    _print_metrics("EKF", ekf_metrics)
    print(f"number of GNSS updates: {int(np.count_nonzero(update_flags))}")
    print(f"output image path: {output_path}")


if __name__ == "__main__":
    main()
