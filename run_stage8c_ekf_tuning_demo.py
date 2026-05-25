from __future__ import annotations

import csv
import os
import tempfile
from pathlib import Path
from typing import Dict, List

# Use a writable temp cache directory so matplotlib does not warn on systems
# where the default config path is read-only.
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "perception_planning_demo_matplotlib"),
)

import numpy as np

from src.localization_ekf import run_ekf_fusion
from src.localization_eval import (
    compute_position_errors,
    compute_trajectory_smoothness,
    compute_velocity_errors,
    sample_true_pos_at_gnss_times,
)
from src.localization_sim import (
    LocalizationSimConfig,
    dead_reckoning_from_imu,
    generate_true_trajectory,
    simulate_gnss,
    simulate_imu,
)
from src.visualize import plot_ekf_tuning_stage8c, plot_stage8c_best_trajectory


def _run_single_ekf(
    times_imu: np.ndarray,
    imu_acc: np.ndarray,
    gnss_times: np.ndarray,
    gnss_pos: np.ndarray,
    true_pos: np.ndarray,
    true_vel: np.ndarray,
    initial_state: np.ndarray,
    initial_covariance: np.ndarray,
    process_noise_std: float,
    gnss_noise_std: float,
) -> Dict[str, object]:
    _, ekf_pos, ekf_vel, update_flags = run_ekf_fusion(
        times_imu=times_imu,
        imu_acc=imu_acc,
        gnss_times=gnss_times,
        gnss_pos=gnss_pos,
        initial_state=initial_state,
        process_noise_std=process_noise_std,
        gnss_noise_std=gnss_noise_std,
        initial_covariance=initial_covariance,
    )

    position_metrics = compute_position_errors(ekf_pos, true_pos)
    smoothness_metrics = compute_trajectory_smoothness(ekf_pos, times_imu)
    velocity_metrics = compute_velocity_errors(ekf_vel, true_vel)

    row: Dict[str, object] = {
        "process_noise_std": float(process_noise_std),
        "gnss_noise_std": float(gnss_noise_std),
        "ekf_mean_error_m": position_metrics["mean_error_m"],
        "ekf_final_error_m": position_metrics["final_error_m"],
        "ekf_rmse_m": position_metrics["rmse_m"],
        "ekf_max_error_m": position_metrics["max_error_m"],
        "mean_step_accel_like": smoothness_metrics["mean_step_accel_like"],
        "max_step_accel_like": smoothness_metrics["max_step_accel_like"],
        "velocity_rmse_mps": velocity_metrics["velocity_rmse_mps"],
        "velocity_mean_error_mps": velocity_metrics["velocity_mean_error_mps"],
        "num_gnss_updates": int(np.count_nonzero(update_flags)),
        "ekf_pos": ekf_pos,
    }
    return row


def _write_metrics_csv(rows: List[Dict[str, object]], output_path: Path) -> None:
    fieldnames = [
        "process_noise_std",
        "gnss_noise_std",
        "ekf_mean_error_m",
        "ekf_final_error_m",
        "ekf_rmse_m",
        "ekf_max_error_m",
        "mean_step_accel_like",
        "max_step_accel_like",
        "velocity_rmse_mps",
        "velocity_mean_error_mps",
        "num_gnss_updates",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})


def _format_row(row: Dict[str, object], metric_name: str) -> str:
    return (
        f"Q={float(row['process_noise_std']):.2f}, "
        f"R={float(row['gnss_noise_std']):.2f}, "
        f"{metric_name}={float(row[metric_name]):.3f}"
    )


def main() -> None:
    config = LocalizationSimConfig()
    process_noise_stds = np.array([0.05, 0.10, 0.15, 0.30, 0.60], dtype=float)
    gnss_noise_stds = np.array([0.40, 0.80, 1.20, 2.00], dtype=float)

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
    dr_metrics = compute_position_errors(dr_pos, true_pos)

    gnss_true_pos = sample_true_pos_at_gnss_times(times_imu, true_pos, gnss_times)
    gnss_metrics = compute_position_errors(gnss_pos, gnss_true_pos)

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

    rows: List[Dict[str, object]] = []
    rmse_grid = np.zeros((process_noise_stds.shape[0], gnss_noise_stds.shape[0]), dtype=float)
    final_error_grid = np.zeros_like(rmse_grid)
    smoothness_grid = np.zeros_like(rmse_grid)

    default_row: Dict[str, object] | None = None
    for process_index, process_noise_std in enumerate(process_noise_stds):
        for gnss_index, gnss_noise_std in enumerate(gnss_noise_stds):
            row = _run_single_ekf(
                times_imu=times_imu,
                imu_acc=imu_acc,
                gnss_times=gnss_times,
                gnss_pos=gnss_pos,
                true_pos=true_pos,
                true_vel=true_vel,
                initial_state=initial_state,
                initial_covariance=initial_covariance,
                process_noise_std=float(process_noise_std),
                gnss_noise_std=float(gnss_noise_std),
            )
            rows.append(row)
            rmse_grid[process_index, gnss_index] = float(row["ekf_rmse_m"])
            final_error_grid[process_index, gnss_index] = float(row["ekf_final_error_m"])
            smoothness_grid[process_index, gnss_index] = float(row["mean_step_accel_like"])

            if np.isclose(process_noise_std, 0.15) and np.isclose(gnss_noise_std, config.gnss_position_noise_std_m):
                default_row = row

    best_rmse_row = min(rows, key=lambda row: float(row["ekf_rmse_m"]))
    best_final_row = min(rows, key=lambda row: float(row["ekf_final_error_m"]))
    best_smoothness_row = min(rows, key=lambda row: float(row["mean_step_accel_like"]))
    if default_row is None:
        default_row = best_rmse_row

    metrics_output_path = Path("outputs/stage8c_ekf_tuning_metrics.csv")
    heatmap_output_path = Path("outputs/stage8c_ekf_tuning_heatmap.png")
    trajectory_output_path = Path("outputs/stage8c_best_ekf_trajectory.png")

    _write_metrics_csv(rows, metrics_output_path)
    plot_ekf_tuning_stage8c(
        process_noise_stds=process_noise_stds,
        gnss_noise_stds=gnss_noise_stds,
        rmse_grid=rmse_grid,
        final_error_grid=final_error_grid,
        smoothness_grid=smoothness_grid,
        output_path=heatmap_output_path,
    )
    plot_stage8c_best_trajectory(
        true_pos=true_pos,
        gnss_pos=gnss_pos,
        dr_pos=dr_pos,
        default_ekf_pos=np.asarray(default_row["ekf_pos"], dtype=float),
        best_ekf_pos=np.asarray(best_rmse_row["ekf_pos"], dtype=float),
        default_label="Stage 8B default EKF Q=0.15 R=0.80",
        best_label=(
            f"Best RMSE EKF Q={float(best_rmse_row['process_noise_std']):.2f} "
            f"R={float(best_rmse_row['gnss_noise_std']):.2f}"
        ),
        output_path=trajectory_output_path,
    )

    print("Stage 8C EKF Q/R tuning demo summary")
    print(f"dead reckoning RMSE [m]: {dr_metrics['rmse_m']:.3f}")
    print(f"dead reckoning final error [m]: {dr_metrics['final_error_m']:.3f}")
    print(f"GNSS observation RMSE [m]: {gnss_metrics['rmse_m']:.3f}")
    print(f"best by EKF RMSE: {_format_row(best_rmse_row, 'ekf_rmse_m')}")
    print(f"best by final_error: {_format_row(best_final_row, 'ekf_final_error_m')}")
    print(f"best by smoothness: {_format_row(best_smoothness_row, 'mean_step_accel_like')}")
    print(f"metrics CSV path: {metrics_output_path}")
    print(f"heatmap image path: {heatmap_output_path}")
    print(f"best trajectory image path: {trajectory_output_path}")


if __name__ == "__main__":
    main()
