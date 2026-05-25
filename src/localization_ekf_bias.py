from __future__ import annotations

from typing import Tuple

import numpy as np


class GNSSIMUBiasEKF:
    """
    Minimal 2D GNSS + IMU EKF with accelerometer bias estimation.

    State: [px, py, vx, vy, bax, bay]
    Control: measured world-frame acceleration [ax_meas, ay_meas]
    Measurement: GNSS position [px, py]
    """

    def __init__(
        self,
        initial_state: np.ndarray,
        initial_covariance: np.ndarray,
        accel_process_noise_std: float,
        bias_process_noise_std: float,
        gnss_noise_std: float,
    ) -> None:
        self.x = np.asarray(initial_state, dtype=float).reshape(-1)
        self.P = np.asarray(initial_covariance, dtype=float)

        if self.x.shape != (6,):
            raise ValueError("initial_state must have shape [6]")
        if self.P.shape != (6, 6):
            raise ValueError("initial_covariance must have shape [6, 6]")
        if accel_process_noise_std < 0.0:
            raise ValueError("accel_process_noise_std must be non-negative")
        if bias_process_noise_std < 0.0:
            raise ValueError("bias_process_noise_std must be non-negative")
        if gnss_noise_std < 0.0:
            raise ValueError("gnss_noise_std must be non-negative")

        self.accel_process_noise_std = float(accel_process_noise_std)
        self.bias_process_noise_std = float(bias_process_noise_std)
        self.R = np.eye(2, dtype=float) * float(gnss_noise_std) ** 2

    def predict(self, accel_meas: np.ndarray, dt: float) -> np.ndarray:
        accel_meas = np.asarray(accel_meas, dtype=float).reshape(-1)
        dt = float(dt)

        if accel_meas.shape != (2,):
            raise ValueError("accel_meas must have shape [2]")
        if dt < 0.0:
            raise ValueError("dt must be non-negative")

        corrected_accel = accel_meas - self.x[4:6]

        self.x[0] = self.x[0] + self.x[2] * dt + 0.5 * corrected_accel[0] * dt * dt
        self.x[1] = self.x[1] + self.x[3] * dt + 0.5 * corrected_accel[1] * dt * dt
        self.x[2] = self.x[2] + corrected_accel[0] * dt
        self.x[3] = self.x[3] + corrected_accel[1] * dt

        F = np.eye(6, dtype=float)
        F[0, 2] = dt
        F[1, 3] = dt
        F[0, 4] = -0.5 * dt * dt
        F[1, 5] = -0.5 * dt * dt
        F[2, 4] = -dt
        F[3, 5] = -dt

        accel_noise_jacobian = np.array(
            [
                [0.5 * dt * dt, 0.0],
                [0.0, 0.5 * dt * dt],
                [dt, 0.0],
                [0.0, dt],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            dtype=float,
        )
        bias_noise_jacobian = np.array(
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [dt, 0.0],
                [0.0, dt],
            ],
            dtype=float,
        )
        accel_noise_cov = np.eye(2, dtype=float) * self.accel_process_noise_std**2
        bias_noise_cov = np.eye(2, dtype=float) * self.bias_process_noise_std**2
        Q = accel_noise_jacobian @ accel_noise_cov @ accel_noise_jacobian.T
        Q += bias_noise_jacobian @ bias_noise_cov @ bias_noise_jacobian.T

        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)
        return self.get_state()

    def update_gnss(self, gnss_pos: np.ndarray) -> np.ndarray:
        gnss_pos = np.asarray(gnss_pos, dtype=float).reshape(-1)
        if gnss_pos.shape != (2,):
            raise ValueError("gnss_pos must have shape [2]")

        H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=float,
        )
        I = np.eye(6, dtype=float)

        innovation = gnss_pos - H @ self.x
        innovation_covariance = H @ self.P @ H.T + self.R
        kalman_gain = self.P @ H.T @ np.linalg.inv(innovation_covariance)

        self.x = self.x + kalman_gain @ innovation
        self.P = (I - kalman_gain @ H) @ self.P
        self.P = 0.5 * (self.P + self.P.T)
        return self.get_state()

    def get_state(self) -> np.ndarray:
        return self.x.copy()


def _validate_bias_fusion_inputs(
    times_imu: np.ndarray,
    imu_acc: np.ndarray,
    gnss_times: np.ndarray,
    gnss_pos: np.ndarray,
    initial_state: np.ndarray,
) -> None:
    if times_imu.ndim != 1:
        raise ValueError("times_imu must have shape [N]")
    if times_imu.shape[0] == 0:
        raise ValueError("times_imu must not be empty")
    if np.any(np.diff(times_imu) <= 0.0):
        raise ValueError("times_imu must be strictly increasing")
    if imu_acc.ndim != 2 or imu_acc.shape != (times_imu.shape[0], 2):
        raise ValueError("imu_acc must have shape [N, 2] aligned with times_imu")
    if gnss_times.ndim != 1:
        raise ValueError("gnss_times must have shape [M]")
    if np.any(np.diff(gnss_times) < 0.0):
        raise ValueError("gnss_times must be sorted")
    if gnss_pos.ndim != 2 or gnss_pos.shape != (gnss_times.shape[0], 2):
        raise ValueError("gnss_pos must have shape [M, 2] aligned with gnss_times")
    if initial_state.shape != (6,):
        raise ValueError("initial_state must have shape [6]")


def run_bias_ekf_fusion(
    times_imu: np.ndarray,
    imu_acc: np.ndarray,
    gnss_times: np.ndarray,
    gnss_pos: np.ndarray,
    initial_state: np.ndarray,
    accel_process_noise_std: float,
    bias_process_noise_std: float,
    gnss_noise_std: float,
    initial_covariance: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Run high-rate IMU prediction and low-rate GNSS updates with bias state.
    """
    times_imu = np.asarray(times_imu, dtype=float)
    imu_acc = np.asarray(imu_acc, dtype=float)
    gnss_times = np.asarray(gnss_times, dtype=float)
    gnss_pos = np.asarray(gnss_pos, dtype=float)
    initial_state = np.asarray(initial_state, dtype=float).reshape(-1)

    _validate_bias_fusion_inputs(times_imu, imu_acc, gnss_times, gnss_pos, initial_state)

    if initial_covariance is None:
        initial_covariance = np.diag([1.0, 1.0, 1.0, 1.0, 0.1, 0.1])
    else:
        initial_covariance = np.asarray(initial_covariance, dtype=float)

    ekf = GNSSIMUBiasEKF(
        initial_state=initial_state,
        initial_covariance=initial_covariance,
        accel_process_noise_std=float(accel_process_noise_std),
        bias_process_noise_std=float(bias_process_noise_std),
        gnss_noise_std=float(gnss_noise_std),
    )

    states = np.zeros((times_imu.shape[0], 6), dtype=float)
    update_flags = np.zeros(times_imu.shape[0], dtype=bool)

    imu_dt = np.diff(times_imu)
    match_tolerance = 0.5 * float(np.min(imu_dt)) + 1e-9 if imu_dt.size > 0 else 1e-9
    gnss_index = 0

    for index, current_time in enumerate(times_imu):
        if index == 0:
            ekf.predict(accel_meas=imu_acc[0], dt=0.0)
        else:
            dt = float(times_imu[index] - times_imu[index - 1])
            ekf.predict(accel_meas=imu_acc[index - 1], dt=dt)

        while gnss_index < gnss_times.shape[0] and gnss_times[gnss_index] <= current_time + match_tolerance:
            ekf.update_gnss(gnss_pos[gnss_index])
            update_flags[index] = True
            gnss_index += 1

        states[index] = ekf.get_state()

    pos = states[:, 0:2]
    vel = states[:, 2:4]
    bias_est = states[:, 4:6]
    return states, pos, vel, bias_est, update_flags
