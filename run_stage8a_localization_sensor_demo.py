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

from src.localization_eval import compute_position_errors
from src.localization_sim import (
    LocalizationSimConfig,
    dead_reckoning_from_imu,
    generate_true_trajectory,
    simulate_gnss,
    simulate_imu,
)
from src.visualize import plot_localization_stage8a


def _interpolate_positions_at_times(
    reference_times: np.ndarray,
    reference_positions: np.ndarray,
    query_times: np.ndarray,
) -> np.ndarray:
    reference_times = np.asarray(reference_times, dtype=float)
    reference_positions = np.asarray(reference_positions, dtype=float)
    query_times = np.asarray(query_times, dtype=float)

    interp_x = np.interp(query_times, reference_times, reference_positions[:, 0])
    interp_y = np.interp(query_times, reference_times, reference_positions[:, 1])
    return np.column_stack((interp_x, interp_y))


def _format_vector_xy(values: tuple[float, float], precision: int = 3) -> str:
    return f"({values[0]:.{precision}f}, {values[1]:.{precision}f})"


def main() -> None:
    config = LocalizationSimConfig()

    times_imu, true_pos, true_vel, true_acc = generate_true_trajectory(config)
    imu_acc = simulate_imu(true_acc, config)
    gnss_times, gnss_pos = simulate_gnss(times_imu, true_pos, config)
    dr_pos, _ = dead_reckoning_from_imu(
        times_imu=times_imu,
        imu_acc=imu_acc,
        init_pos=true_pos[0],
        init_vel=true_vel[0],
    )

    dr_metrics = compute_position_errors(dr_pos, true_pos)
    dr_errors = np.linalg.norm(dr_pos - true_pos, axis=1)

    gnss_true_pos = _interpolate_positions_at_times(times_imu, true_pos, gnss_times)
    gnss_errors = np.linalg.norm(gnss_pos - gnss_true_pos, axis=1)

    output_path = Path("outputs/stage8a_localization_sensor_demo.png")
    plot_localization_stage8a(
        times_imu=times_imu,
        true_pos=true_pos,
        gnss_times=gnss_times,
        gnss_pos=gnss_pos,
        dr_pos=dr_pos,
        dr_errors=dr_errors,
        gnss_errors=gnss_errors,
        imu_acc=imu_acc,
        output_path=output_path,
    )

    print("Stage 8A localization sensor demo summary")
    print(f"total_time_s: {config.total_time_s:.1f}")
    print(f"imu_rate_hz: {config.imu_rate_hz:.1f}")
    print(f"gnss_rate_hz: {config.gnss_rate_hz:.1f}")
    print(f"GNSS samples count: {gnss_times.shape[0]}")
    print(f"IMU samples count: {times_imu.shape[0]}")
    print(f"GNSS noise std [m]: {config.gnss_position_noise_std_m:.3f}")
    print(f"IMU noise std [m/s^2]: {config.imu_accel_noise_std_mps2:.3f}")
    print(f"IMU bias [m/s^2]: {_format_vector_xy(config.imu_accel_bias_mps2)}")
    print(f"dead reckoning mean error [m]: {dr_metrics['mean_error_m']:.3f}")
    print(f"dead reckoning max error [m]: {dr_metrics['max_error_m']:.3f}")
    print(f"dead reckoning final error [m]: {dr_metrics['final_error_m']:.3f}")
    print(f"dead reckoning RMSE [m]: {dr_metrics['rmse_m']:.3f}")
    print(f"output image path: {output_path}")


if __name__ == "__main__":
    main()
