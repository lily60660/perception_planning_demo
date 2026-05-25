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
from src.localization_ekf_bias import run_bias_ekf_fusion
from src.localization_eval import compute_position_errors, sample_true_pos_at_gnss_times
from src.localization_sim import (
    LocalizationSimConfig,
    dead_reckoning_from_imu,
    generate_true_trajectory,
    simulate_gnss,
    simulate_imu,
)
from src.visualize import plot_ekf_bias_stage8d


def _format_array_xy(values: np.ndarray | tuple[float, float], precision: int = 4) -> str:
    array = np.asarray(values, dtype=float).reshape(-1)
    return f"({array[0]:.{precision}f}, {array[1]:.{precision}f})"


def _print_metrics(prefix: str, metrics: dict[str, float]) -> None:
    print(f"{prefix} RMSE [m]: {metrics['rmse_m']:.3f}")
    print(f"{prefix} final error [m]: {metrics['final_error_m']:.3f}")


def main() -> None:
    config = LocalizationSimConfig()

    original_process_noise_std = 0.60
    original_gnss_noise_std = config.gnss_position_noise_std_m
    accel_process_noise_std = 0.30
    bias_process_noise_std = 0.003
    bias_gnss_noise_std = config.gnss_position_noise_std_m

    times_imu, true_pos, true_vel, true_acc = generate_true_trajectory(config)
    imu_acc = simulate_imu(true_acc, config)
    gnss_times, gnss_pos = simulate_gnss(times_imu, true_pos, config)
    if gnss_pos.shape[0] == 0:
        raise RuntimeError("simulate_gnss returned no observations")

    dr_pos, _ = dead_reckoning_from_imu(
        times_imu=times_imu,
        imu_acc=imu_acc,
        init_pos=true_pos[0],
        init_vel=true_vel[0],
    )

    original_initial_state = np.array(
        [
            gnss_pos[0, 0],
            gnss_pos[0, 1],
            true_vel[0, 0],
            true_vel[0, 1],
        ],
        dtype=float,
    )
    original_initial_covariance = np.diag([1.0, 1.0, 1.0, 1.0])
    _, original_ekf_pos, _, _ = run_ekf_fusion(
        times_imu=times_imu,
        imu_acc=imu_acc,
        gnss_times=gnss_times,
        gnss_pos=gnss_pos,
        initial_state=original_initial_state,
        process_noise_std=original_process_noise_std,
        gnss_noise_std=original_gnss_noise_std,
        initial_covariance=original_initial_covariance,
    )

    bias_initial_state = np.array(
        [
            gnss_pos[0, 0],
            gnss_pos[0, 1],
            true_vel[0, 0],
            true_vel[0, 1],
            0.0,
            0.0,
        ],
        dtype=float,
    )
    bias_initial_covariance = np.diag([1.0, 1.0, 1.0, 1.0, 0.1, 0.1])
    _, bias_ekf_pos, _, bias_est, update_flags = run_bias_ekf_fusion(
        times_imu=times_imu,
        imu_acc=imu_acc,
        gnss_times=gnss_times,
        gnss_pos=gnss_pos,
        initial_state=bias_initial_state,
        accel_process_noise_std=accel_process_noise_std,
        bias_process_noise_std=bias_process_noise_std,
        gnss_noise_std=bias_gnss_noise_std,
        initial_covariance=bias_initial_covariance,
    )

    gnss_true_pos = sample_true_pos_at_gnss_times(times_imu, true_pos, gnss_times)
    dr_metrics = compute_position_errors(dr_pos, true_pos)
    original_ekf_metrics = compute_position_errors(original_ekf_pos, true_pos)
    bias_ekf_metrics = compute_position_errors(bias_ekf_pos, true_pos)
    gnss_metrics = compute_position_errors(gnss_pos, gnss_true_pos)

    dr_errors = np.linalg.norm(dr_pos - true_pos, axis=1)
    original_ekf_errors = np.linalg.norm(original_ekf_pos - true_pos, axis=1)
    bias_ekf_errors = np.linalg.norm(bias_ekf_pos - true_pos, axis=1)
    gnss_errors = np.linalg.norm(gnss_pos - gnss_true_pos, axis=1)

    true_bias = np.asarray(config.imu_accel_bias_mps2, dtype=float)
    final_bias_est = bias_est[-1]
    bias_error = final_bias_est - true_bias

    output_path = Path("outputs/stage8d_ekf_bias_demo.png")
    plot_ekf_bias_stage8d(
        times_imu=times_imu,
        true_pos=true_pos,
        gnss_times=gnss_times,
        gnss_pos=gnss_pos,
        dr_pos=dr_pos,
        original_ekf_pos=original_ekf_pos,
        bias_ekf_pos=bias_ekf_pos,
        dr_errors=dr_errors,
        original_ekf_errors=original_ekf_errors,
        bias_ekf_errors=bias_ekf_errors,
        gnss_errors=gnss_errors,
        bias_est=bias_est,
        true_bias=true_bias,
        update_flags=update_flags,
        output_path=output_path,
    )

    print("Stage 8D GNSS + IMU EKF bias estimation demo summary")
    print(f"true IMU bias [m/s^2]: {_format_array_xy(true_bias)}")
    print(f"final estimated bias [m/s^2]: {_format_array_xy(final_bias_est)}")
    print(f"bias estimation error [m/s^2]: {_format_array_xy(bias_error)}")
    print(f"original EKF process_noise_std: {original_process_noise_std:.3f}")
    print(f"original EKF gnss_noise_std: {original_gnss_noise_std:.3f}")
    print(f"bias-aware EKF accel_process_noise_std: {accel_process_noise_std:.3f}")
    print(f"bias-aware EKF bias_process_noise_std: {bias_process_noise_std:.3f}")
    print(f"bias-aware EKF gnss_noise_std: {bias_gnss_noise_std:.3f}")
    _print_metrics("dead reckoning", dr_metrics)
    print(f"GNSS observation RMSE [m]: {gnss_metrics['rmse_m']:.3f}")
    _print_metrics("original EKF", original_ekf_metrics)
    _print_metrics("bias-aware EKF", bias_ekf_metrics)
    print(f"number of GNSS updates: {int(np.count_nonzero(update_flags))}")
    print(f"output image path: {output_path}")


if __name__ == "__main__":
    main()
