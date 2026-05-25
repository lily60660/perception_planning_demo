from __future__ import annotations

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

from src.dynamic_obstacles import (
    create_demo_dynamic_scene,
    evaluate_dynamic_obstacles,
    predict_linear_motion,
)
from src.visualize import plot_dynamic_cpa_stage7a


def _format_metric(value: float) -> str:
    if np.isinf(value):
        return "inf"
    return f"{float(value):.3f}"


def print_dynamic_risk_table(results: List[Dict[str, object]]) -> None:
    """Print a compact CPA/TCPA risk summary table."""
    print(
        f"{'id':>4}"
        f"{'name':>22}"
        f"{'curr_dist':>12}"
        f"{'cpa_dist':>11}"
        f"{'tcpa':>10}"
        f"{'clearance':>12}"
        f"{'risk':>10}"
        f"{'score':>8}"
    )
    for result in results:
        print(
            f"{int(result['id']):>4}"
            f"{str(result['name']):>22}"
            f"{_format_metric(float(result['current_distance'])):>12}"
            f"{_format_metric(float(result['cpa_distance'])):>11}"
            f"{_format_metric(float(result['tcpa'])):>10}"
            f"{_format_metric(float(result['clearance'])):>12}"
            f"{str(result['risk_level']):>10}"
            f"{float(result['risk_score']):>8.2f}"
        )


def main() -> None:
    ego, obstacles, time_horizon, dt = create_demo_dynamic_scene()
    safe_distance = 2.0
    warning_time = 15.0

    _, ego_trajectory = predict_linear_motion(ego, time_horizon=time_horizon, dt=dt)
    obstacle_trajectories = {
        int(obstacle.id): predict_linear_motion(obstacle, time_horizon=time_horizon, dt=dt)[1]
        for obstacle in obstacles
    }
    results = evaluate_dynamic_obstacles(
        ego=ego,
        obstacles=obstacles,
        safe_distance=safe_distance,
        warning_time=warning_time,
    )

    output_path = Path(__file__).resolve().parent / "outputs" / "stage7a_dynamic_cpa.png"
    plot_dynamic_cpa_stage7a(
        ego=ego,
        ego_trajectory=ego_trajectory,
        obstacles=obstacles,
        obstacle_trajectories=obstacle_trajectories,
        evaluation_results=results,
        time_horizon=time_horizon,
        safe_distance=safe_distance,
        output_path=output_path,
    )

    print(
        "ego state: "
        f"x={ego.x:.2f} m, y={ego.y:.2f} m, "
        f"vx={ego.vx:.2f} m/s, vy={ego.vy:.2f} m/s, "
        f"radius={ego.radius:.2f} m"
    )
    print(f"time_horizon: {time_horizon:.1f} s")
    print(f"dt: {dt:.1f} s")
    print(f"safe_distance: {safe_distance:.2f} m")
    print(f"warning_time: {warning_time:.2f} s")
    print("dynamic obstacle risk assessment:")
    print_dynamic_risk_table(results)
    print(f"output image path: {output_path}")


if __name__ == "__main__":
    main()
