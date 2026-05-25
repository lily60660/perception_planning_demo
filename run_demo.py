from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import List, Sequence, Tuple

# Use a writable temp cache directory so matplotlib does not warn on systems
# where the default config path is read-only.
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "perception_planning_demo_matplotlib"),
)

from src.astar import astar_search
from src.grid_map import GridMap, inflate_obstacles
from src.visualize import visualize_demo
from src.world import create_demo_world

Point2D = Tuple[float, float]
GridIndex = Tuple[int, int]


def grid_path_to_world_path(grid_map: GridMap, path_in_grid: Sequence[GridIndex]) -> List[Point2D]:
    """Convert a grid-cell path into world-coordinate waypoints."""
    return [grid_map.grid_to_world(row, col) for row, col in path_in_grid]


def compute_path_length_m(path_in_world: Sequence[Point2D]) -> float:
    """Compute the path length in meters using consecutive waypoint distance."""
    if len(path_in_world) < 2:
        return 0.0

    total_length = 0.0
    for current_point, next_point in zip(path_in_world[:-1], path_in_world[1:]):
        total_length += math.hypot(next_point[0] - current_point[0], next_point[1] - current_point[1])
    return total_length


def main() -> None:
    world_bounds, start_world, goal_world, obstacles = create_demo_world()

    resolution = 0.2
    inflation_radius_m = 0.4

    grid_map = GridMap(world_bounds=world_bounds, resolution=resolution)
    occupancy_grid = grid_map.build_occupancy_grid(obstacles)
    inflated_grid = inflate_obstacles(
        occupancy_grid,
        inflation_radius_m=inflation_radius_m,
        resolution=resolution,
    )

    start_grid = grid_map.world_to_grid(*start_world)
    goal_grid = grid_map.world_to_grid(*goal_world)

    path_in_grid = astar_search(inflated_grid, start_grid, goal_grid)
    path_in_world = grid_path_to_world_path(grid_map, path_in_grid)
    path_length_m = compute_path_length_m(path_in_world)

    output_path = Path(__file__).resolve().parent / "outputs" / "stage1_astar_grid_map.png"

    visualize_demo(
        world_bounds=world_bounds,
        resolution=resolution,
        obstacles=obstacles,
        occupancy_grid=occupancy_grid,
        inflated_grid=inflated_grid,
        start_world=start_world,
        goal_world=goal_world,
        path_in_world=path_in_world,
        output_path=output_path,
    )

    min_x, max_x, min_y, max_y = world_bounds
    world_width = max_x - min_x
    world_height = max_y - min_y
    path_found = bool(path_in_grid)

    print(f"world size: {world_width:.1f}m x {world_height:.1f}m")
    print(f"resolution: {resolution:.2f} m/grid")
    print(f"grid shape: {occupancy_grid.shape}")
    print(f"start grid: {start_grid}")
    print(f"goal grid: {goal_grid}")
    print(f"whether path found: {'yes' if path_found else 'no'}")
    print(f"path length (m): {path_length_m:.2f}")
    print(f"output image path: {output_path}")

    if not path_found:
        print("No valid path found. Please check obstacle layout or inflation radius.")


if __name__ == "__main__":
    main()
