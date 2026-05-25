from __future__ import annotations

import subprocess
import sys
from pathlib import Path


STAGES = [
    (
        "Stage 1: static grid map + A*",
        "run_demo.py",
        ["outputs/stage1_astar_grid_map.png"],
    ),
    (
        "Stage 5: multi-frame LiDAR mapping",
        "run_stage5_multiframe_mapping_demo.py",
        ["outputs/stage5_multiframe_mapping.png"],
    ),
    (
        "Stage 7B: dynamic risk planning",
        "run_stage7b_dynamic_risk_planning_demo.py",
        ["outputs/stage7b_dynamic_risk_planning.png"],
    ),
    (
        "Stage 8D: GNSS + IMU bias-aware EKF",
        "run_stage8d_ekf_bias_demo.py",
        ["outputs/stage8d_ekf_bias_demo.png"],
    ),
    (
        "Stage 9: pose error impact on mapping",
        "run_stage9_pose_error_mapping_demo.py",
        [
            "outputs/stage9_pose_error_maps.png",
            "outputs/stage9_pose_error_planning.png",
        ],
    ),
]


def main() -> int:
    repo_root = Path(__file__).resolve().parent

    print("Running minimal perception_planning_demo showcase")
    for stage_name, script_name, output_paths in STAGES:
        print(f"\n== {stage_name} ==")
        result = subprocess.run(
            [sys.executable, script_name],
            cwd=repo_root,
            check=False,
            text=True,
        )
        if result.returncode != 0:
            print(f"FAILED: {script_name} exited with code {result.returncode}")
            return result.returncode

        print(f"OK: {script_name}")
        for output_path in output_paths:
            print(f"  output: {output_path}")

    print("\nMinimal showcase completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
