from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np

from src.grid_map import GridMap
from src.world import WorldBounds


@dataclass
class DynamicObstacle:
    id: int
    x: float
    y: float
    vx: float
    vy: float
    radius: float
    name: str = ""


@dataclass
class EgoVessel:
    x: float
    y: float
    vx: float
    vy: float
    radius: float


DynamicState = Union[DynamicObstacle, EgoVessel]


def create_demo_dynamic_scene() -> Tuple[EgoVessel, List[DynamicObstacle], float, float]:
    """
    Create a small dynamic-obstacle scene for CPA/TCPA teaching demos.

    The scene includes:
    - one crossing vessel with high risk
    - one same-direction vessel moving away with low risk
    - one approaching vessel with moderate CPA risk
    """
    ego = EgoVessel(
        x=0.0,
        y=0.0,
        vx=1.5,
        vy=0.0,
        radius=0.8,
    )
    obstacles = [
        DynamicObstacle(
            id=1,
            x=8.0,
            y=6.0,
            vx=0.0,
            vy=-1.0,
            radius=0.7,
            name="crossing_target",
        ),
        DynamicObstacle(
            id=2,
            x=12.0,
            y=-4.0,
            vx=2.0,
            vy=0.2,
            radius=0.7,
            name="same_course_away",
        ),
        DynamicObstacle(
            id=3,
            x=14.0,
            y=3.5,
            vx=-0.8,
            vy=-0.1,
            radius=0.9,
            name="offset_approach",
        ),
    ]
    time_horizon = 20.0
    dt = 0.5
    return ego, obstacles, time_horizon, dt


def predict_linear_motion(
    obj: DynamicState,
    time_horizon: float,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Predict future motion with a constant-velocity linear model.

    trajectory has shape [N, 2], where each row is [x, y].
    """
    if time_horizon < 0.0:
        raise ValueError("time_horizon must be non-negative")
    if dt <= 0.0:
        raise ValueError("dt must be positive")

    times = np.arange(0.0, time_horizon + 0.5 * dt, dt, dtype=float)
    trajectory_x = float(obj.x) + float(obj.vx) * times
    trajectory_y = float(obj.y) + float(obj.vy) * times
    trajectory = np.column_stack((trajectory_x, trajectory_y))
    return times, trajectory


def compute_cpa_tcpa(
    ego: EgoVessel,
    obstacle: DynamicObstacle,
) -> Dict[str, Union[float, np.ndarray]]:
    """
    Compute current distance, CPA distance, TCPA, and CPA points.

    TCPA may be negative if the closest-approach instant is already in the past.
    """
    ego_position = np.array([ego.x, ego.y], dtype=float)
    ego_velocity = np.array([ego.vx, ego.vy], dtype=float)
    obstacle_position = np.array([obstacle.x, obstacle.y], dtype=float)
    obstacle_velocity = np.array([obstacle.vx, obstacle.vy], dtype=float)

    relative_position = obstacle_position - ego_position
    relative_velocity = obstacle_velocity - ego_velocity

    current_distance = float(np.linalg.norm(relative_position))
    relative_speed_sq = float(np.dot(relative_velocity, relative_velocity))

    if relative_speed_sq < 1e-9:
        tcpa = float(np.inf)
        cpa_distance = current_distance
        ego_cpa_point = ego_position.copy()
        obstacle_cpa_point = obstacle_position.copy()
    else:
        tcpa = -float(np.dot(relative_position, relative_velocity)) / relative_speed_sq
        ego_cpa_point = ego_position + ego_velocity * tcpa
        obstacle_cpa_point = obstacle_position + obstacle_velocity * tcpa
        cpa_distance = float(np.linalg.norm(obstacle_cpa_point - ego_cpa_point))

    clearance = cpa_distance - float(ego.radius) - float(obstacle.radius)

    return {
        "current_distance": current_distance,
        "cpa_distance": cpa_distance,
        "tcpa": tcpa,
        "clearance": clearance,
        "ego_cpa_point": ego_cpa_point,
        "obstacle_cpa_point": obstacle_cpa_point,
    }


def classify_collision_risk(
    cpa_distance: float,
    tcpa: float,
    safe_distance: float,
    warning_time: float,
) -> Tuple[str, float]:
    """Classify collision risk from CPA/TCPA using a simple rule set."""
    if safe_distance <= 0.0:
        raise ValueError("safe_distance must be positive")
    if warning_time <= 0.0:
        raise ValueError("warning_time must be positive")

    if not np.isfinite(tcpa) or tcpa < 0.0:
        return "low", 0.1

    if cpa_distance < safe_distance and 0.0 <= tcpa <= warning_time:
        return "high", 1.0

    if cpa_distance < 1.5 * safe_distance and 0.0 <= tcpa <= 1.5 * warning_time:
        return "medium", 0.5

    return "low", 0.1


def evaluate_dynamic_obstacles(
    ego: EgoVessel,
    obstacles: Sequence[DynamicObstacle],
    safe_distance: float,
    warning_time: float,
) -> List[Dict[str, Union[int, float, str, np.ndarray]]]:
    """Evaluate all dynamic obstacles and summarize their CPA/TCPA risk."""
    results: List[Dict[str, Union[int, float, str, np.ndarray]]] = []

    for obstacle in obstacles:
        cpa_result = compute_cpa_tcpa(ego, obstacle)
        risk_level, risk_score = classify_collision_risk(
            cpa_distance=float(cpa_result["cpa_distance"]),
            tcpa=float(cpa_result["tcpa"]),
            safe_distance=safe_distance,
            warning_time=warning_time,
        )
        results.append(
            {
                "id": int(obstacle.id),
                "name": obstacle.name,
                "current_distance": float(cpa_result["current_distance"]),
                "cpa_distance": float(cpa_result["cpa_distance"]),
                "tcpa": float(cpa_result["tcpa"]),
                "clearance": float(cpa_result["clearance"]),
                "risk_level": risk_level,
                "risk_score": float(risk_score),
                "ego_cpa_point": cpa_result["ego_cpa_point"],
                "obstacle_cpa_point": cpa_result["obstacle_cpa_point"],
            }
        )

    return results


def build_dynamic_risk_field(
    dynamic_results: Sequence[Dict[str, Union[int, float, str, np.ndarray]]],
    obstacles: Sequence[DynamicObstacle],
    world_bounds: WorldBounds,
    resolution: float,
    time_horizon: float,
    dt: float,
    risk_radius_m: float = 2.5,
    decay_radius_m: float = 4.0,
) -> np.ndarray:
    """
    Project predicted dynamic-obstacle motion into a 2D teaching-style risk field.

    This is a simplified spatial projection of future obstacle occupancy. It is
    not a full time-parameterized collision checker.
    """
    if resolution <= 0.0:
        raise ValueError("resolution must be positive")
    if risk_radius_m < 0.0:
        raise ValueError("risk_radius_m must be non-negative")
    if decay_radius_m <= 0.0:
        raise ValueError("decay_radius_m must be positive")
    if decay_radius_m < risk_radius_m:
        raise ValueError("decay_radius_m must be at least risk_radius_m")

    grid_map = GridMap(world_bounds=world_bounds, resolution=resolution)
    dynamic_risk_field = np.zeros(grid_map.shape, dtype=float)

    row_indices = np.arange(grid_map.height, dtype=float)
    col_indices = np.arange(grid_map.width, dtype=float)
    cell_center_x = grid_map.min_x + (col_indices + 0.5) * grid_map.resolution
    cell_center_y = grid_map.min_y + (row_indices + 0.5) * grid_map.resolution
    x_mesh, y_mesh = np.meshgrid(cell_center_x, cell_center_y)

    result_by_id = {int(result["id"]): result for result in dynamic_results}
    decay_span = max(decay_radius_m - risk_radius_m, 1e-9)

    for obstacle in obstacles:
        result = result_by_id.get(int(obstacle.id))
        if result is None:
            continue

        base_score = float(result["risk_score"])
        _, trajectory = predict_linear_motion(
            obstacle,
            time_horizon=time_horizon,
            dt=dt,
        )

        for trajectory_x, trajectory_y in trajectory:
            distance = np.hypot(x_mesh - float(trajectory_x), y_mesh - float(trajectory_y))
            local_risk = np.zeros_like(dynamic_risk_field)

            core_mask = distance <= risk_radius_m
            transition_mask = (distance > risk_radius_m) & (distance < decay_radius_m)

            local_risk[core_mask] = base_score
            local_risk[transition_mask] = (
                base_score
                * (1.0 - (distance[transition_mask] - risk_radius_m) / decay_span)
            )
            dynamic_risk_field = np.maximum(dynamic_risk_field, local_risk)

    return np.clip(dynamic_risk_field, 0.0, 1.0)
