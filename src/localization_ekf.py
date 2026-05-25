from __future__ import annotations

from typing import Tuple

import numpy as np


class GNSSIMUEKF:
    """
    Minimal 2D GNSS + IMU Kalman filter for teaching.

    State: [px, py, vx, vy]
    Control: world-frame acceleration [ax, ay]
    Measurement: GNSS position [px, py]
    """

    def __init__(
        self,
        initial_state: np.ndarray,
        initial_covariance: np.ndarray,
        process_noise: float | np.ndarray,
        gnss_noise: float | np.ndarray,
    ) -> None:
        self.x = np.asarray(initial_state, dtype=float).reshape(-1)
        self.P = np.asarray(initial_covariance, dtype=float)

        if self.x.shape != (4,):
            raise ValueError("initial_state must have shape [4]")
        if self.P.shape != (4, 4):
            raise ValueError("initial_covariance must have shape [4, 4]")

        self._fixed_process_covariance: np.ndarray | None = None
        self._process_accel_covariance: np.ndarray | None = None
        self._set_process_noise(process_noise)
        self.R = self._make_measurement_covariance(gnss_noise)

    def _set_process_noise(self, process_noise: float | np.ndarray) -> None:
        process_noise_array = np.asarray(process_noise, dtype=float)

        if process_noise_array.ndim == 0:
            if float(process_noise_array) < 0.0:
                raise ValueError("process_noise must be non-negative")
            self._process_accel_covariance = np.eye(2, dtype=float) * float(process_noise_array) ** 2
            return

        if process_noise_array.shape == (2,):
            if np.any(process_noise_array < 0.0):
                raise ValueError("process_noise standard deviations must be non-negative")
            self._process_accel_covariance = np.diag(process_noise_array**2)
            return

        if process_noise_array.shape == (4, 4):
            self._fixed_process_covariance = process_noise_array
            return

        raise ValueError("process_noise must be a scalar std, [2] accel std vector, or [4, 4] covariance")

    @staticmethod
    def _make_measurement_covariance(gnss_noise: float | np.ndarray) -> np.ndarray:
        gnss_noise_array = np.asarray(gnss_noise, dtype=float)

        if gnss_noise_array.ndim == 0:
            if float(gnss_noise_array) < 0.0:
                raise ValueError("gnss_noise must be non-negative")
            return np.eye(2, dtype=float) * float(gnss_noise_array) ** 2

        if gnss_noise_array.shape == (2,):
            if np.any(gnss_noise_array < 0.0):
                raise ValueError("gnss_noise standard deviations must be non-negative")
            return np.diag(gnss_noise_array**2)

        if gnss_noise_array.shape == (2, 2):
            return gnss_noise_array

        raise ValueError("gnss_noise must be a scalar std, [2] std vector, or [2, 2] covariance")

    def predict(self, accel: np.ndarray, dt: float) -> np.ndarray:
        accel = np.asarray(accel, dtype=float).reshape(-1)
        dt = float(dt)

        if accel.shape != (2,):
            raise ValueError("accel must have shape [2]")
        if dt < 0.0:
            raise ValueError("dt must be non-negative")

        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        B = np.array(
            [
                [0.5 * dt * dt, 0.0],
                [0.0, 0.5 * dt * dt],
                [dt, 0.0],
                [0.0, dt],
            ],
            dtype=float,
        )

        if self._fixed_process_covariance is not None:
            Q = self._fixed_process_covariance
        else:
            if self._process_accel_covariance is None:
                raise RuntimeError("process noise was not initialized")
            Q = B @ self._process_accel_covariance @ B.T

        self.x = F @ self.x + B @ accel
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)
        return self.get_state()

    def update_gnss(self, gnss_pos: np.ndarray) -> np.ndarray:
        gnss_pos = np.asarray(gnss_pos, dtype=float).reshape(-1)
        if gnss_pos.shape != (2,):
            raise ValueError("gnss_pos must have shape [2]")

        H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=float,
        )
        I = np.eye(4, dtype=float)

        innovation = gnss_pos - H @ self.x
        innovation_covariance = H @ self.P @ H.T + self.R
        kalman_gain = self.P @ H.T @ np.linalg.inv(innovation_covariance)

        self.x = self.x + kalman_gain @ innovation
        self.P = (I - kalman_gain @ H) @ self.P
        self.P = 0.5 * (self.P + self.P.T)
        return self.get_state()

    def get_state(self) -> np.ndarray:
        return self.x.copy()


def _validate_fusion_inputs(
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
    if initial_state.shape != (4,):
        raise ValueError("initial_state must have shape [4]")


def run_ekf_fusion(
    times_imu: np.ndarray,
    imu_acc: np.ndarray,
    gnss_times: np.ndarray,
    gnss_pos: np.ndarray,
    initial_state: np.ndarray,
    process_noise_std: float,
    gnss_noise_std: float,
    initial_covariance: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Run high-rate IMU prediction and low-rate GNSS position updates.

    Returned states are aligned with times_imu and include any GNSS update
    assigned to that IMU timestamp.
    """
    times_imu = np.asarray(times_imu, dtype=float)
    imu_acc = np.asarray(imu_acc, dtype=float)
    gnss_times = np.asarray(gnss_times, dtype=float)
    gnss_pos = np.asarray(gnss_pos, dtype=float)
    initial_state = np.asarray(initial_state, dtype=float).reshape(-1)

    _validate_fusion_inputs(times_imu, imu_acc, gnss_times, gnss_pos, initial_state)

    if initial_covariance is None:
        initial_covariance = np.diag([1.0, 1.0, 1.0, 1.0])
    else:
        initial_covariance = np.asarray(initial_covariance, dtype=float)

    ekf = GNSSIMUEKF(
        initial_state=initial_state,
        initial_covariance=initial_covariance,
        process_noise=float(process_noise_std),
        gnss_noise=float(gnss_noise_std),
    )

    ekf_states = np.zeros((times_imu.shape[0], 4), dtype=float)
    update_flags = np.zeros(times_imu.shape[0], dtype=bool)

    imu_dt = np.diff(times_imu)
    match_tolerance = 0.5 * float(np.min(imu_dt)) + 1e-9 if imu_dt.size > 0 else 1e-9
    gnss_index = 0

    for index, current_time in enumerate(times_imu):
        if index == 0:
            ekf.predict(accel=imu_acc[0], dt=0.0)
        else:
            dt = float(times_imu[index] - times_imu[index - 1])
            ekf.predict(accel=imu_acc[index - 1], dt=dt)

        while gnss_index < gnss_times.shape[0] and gnss_times[gnss_index] <= current_time + match_tolerance:
            ekf.update_gnss(gnss_pos[gnss_index])
            update_flags[index] = True
            gnss_index += 1

        ekf_states[index] = ekf.get_state()

    ekf_pos = ekf_states[:, 0:2]
    ekf_vel = ekf_states[:, 2:4]
    return ekf_states, ekf_pos, ekf_vel, update_flags
