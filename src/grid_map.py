from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from src.world import CircleObstacle, Obstacle, RectangleObstacle, WorldBounds

GridIndex = Tuple[int, int]
UNKNOWN = -1
FREE = 0
OCCUPIED = 1


@dataclass
class GridMap:
    world_bounds: WorldBounds
    resolution: float

    def __post_init__(self) -> None:
        if self.resolution <= 0.0:
            raise ValueError("resolution must be positive")

        min_x, max_x, min_y, max_y = self.world_bounds
        if max_x <= min_x or max_y <= min_y:
            raise ValueError("world bounds are invalid")

        self.min_x = min_x
        self.max_x = max_x
        self.min_y = min_y
        self.max_y = max_y

        self.width = int(np.ceil((self.max_x - self.min_x) / self.resolution))
        self.height = int(np.ceil((self.max_y - self.min_y) / self.resolution))

    @property
    def shape(self) -> Tuple[int, int]:
        return self.height, self.width

    def is_in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.height and 0 <= col < self.width

    def is_world_point_inside(self, x: float, y: float) -> bool:
        return self.min_x <= x < self.max_x and self.min_y <= y < self.max_y

    def world_to_grid(self, x: float, y: float) -> GridIndex:
        """Convert a world point into a grid cell index (row, col)."""
        if not self.is_world_point_inside(x, y):
            raise ValueError(f"Point ({x}, {y}) is outside the world bounds.")

        col = min(int((x - self.min_x) / self.resolution), self.width - 1)
        row = min(int((y - self.min_y) / self.resolution), self.height - 1)
        return row, col

    def grid_to_world(self, row: int, col: int) -> Tuple[float, float]:
        """Convert a grid cell index into the center point of that cell."""
        if not self.is_in_bounds(row, col):
            raise ValueError(f"Grid index ({row}, {col}) is outside the map.")

        x = self.min_x + (col + 0.5) * self.resolution
        y = self.min_y + (row + 0.5) * self.resolution
        return x, y

    def build_occupancy_grid(self, obstacles: List[Obstacle]) -> np.ndarray:
        """Rasterize world obstacles into a binary occupancy grid."""
        row_indices = np.arange(self.height)
        col_indices = np.arange(self.width)

        cell_center_x = self.min_x + (col_indices + 0.5) * self.resolution
        cell_center_y = self.min_y + (row_indices + 0.5) * self.resolution
        x_mesh, y_mesh = np.meshgrid(cell_center_x, cell_center_y)

        occupancy_grid = np.zeros(self.shape, dtype=np.uint8)

        for obstacle in obstacles:
            if isinstance(obstacle, CircleObstacle):
                obstacle_mask = (
                    (x_mesh - obstacle.center_x) ** 2 + (y_mesh - obstacle.center_y) ** 2
                    <= obstacle.radius**2
                )
            elif isinstance(obstacle, RectangleObstacle):
                obstacle_mask = (
                    (x_mesh >= obstacle.min_x)
                    & (x_mesh <= obstacle.max_x)
                    & (y_mesh >= obstacle.min_y)
                    & (y_mesh <= obstacle.max_y)
                )
            else:
                raise TypeError(f"Unsupported obstacle type: {type(obstacle)!r}")

            occupancy_grid[obstacle_mask] = 1

        return occupancy_grid


def build_grid_from_points(
    points: np.ndarray,
    world_bounds: WorldBounds,
    resolution: float,
) -> np.ndarray:
    """Build a binary occupancy grid from perceived obstacle points."""
    grid_map = GridMap(world_bounds=world_bounds, resolution=resolution)
    occupancy_grid = np.zeros(grid_map.shape, dtype=np.uint8)

    if points.size == 0:
        return occupancy_grid

    point_array = np.asarray(points, dtype=float)
    for point_x, point_y in point_array:
        if not grid_map.is_world_point_inside(float(point_x), float(point_y)):
            continue

        row, col = grid_map.world_to_grid(float(point_x), float(point_y))
        occupancy_grid[row, col] = 1

    return occupancy_grid


def build_trinary_grid_from_laserscan(
    angles: np.ndarray,
    ranges: np.ndarray,
    robot_pose: Tuple[float, float, float],
    world_bounds: WorldBounds,
    resolution: float,
    range_max: float,
    ray_step: float = 0.05,
) -> np.ndarray:
    """
    Build a trinary occupancy grid from LaserScan rays using simple ray tracing.

    UNKNOWN: not observed by any ray
    FREE: traversed by a ray without a hit
    OCCUPIED: the terminal hit point of a ray
    """
    if angles.shape != ranges.shape:
        raise ValueError("angles and ranges must have the same shape")
    if ray_step <= 0.0:
        raise ValueError("ray_step must be positive")

    grid_map = GridMap(world_bounds=world_bounds, resolution=resolution)
    trinary_grid = np.full(grid_map.shape, UNKNOWN, dtype=np.int8)

    robot_x, robot_y, robot_yaw = robot_pose

    for relative_angle, measured_range in zip(angles, ranges):
        world_angle = robot_yaw + float(relative_angle)
        cos_theta = float(np.cos(world_angle))
        sin_theta = float(np.sin(world_angle))
        has_hit = float(measured_range) < float(range_max)

        free_limit = float(measured_range) if has_hit else float(range_max)
        free_sample_distances = np.arange(0.0, free_limit, ray_step, dtype=float)

        for sample_distance in free_sample_distances:
            sample_x = robot_x + sample_distance * cos_theta
            sample_y = robot_y + sample_distance * sin_theta

            if not grid_map.is_world_point_inside(sample_x, sample_y):
                break

            row, col = grid_map.world_to_grid(sample_x, sample_y)
            if trinary_grid[row, col] != OCCUPIED:
                trinary_grid[row, col] = FREE

        if not has_hit:
            continue

        hit_x = robot_x + float(measured_range) * cos_theta
        hit_y = robot_y + float(measured_range) * sin_theta

        if not grid_map.is_world_point_inside(hit_x, hit_y):
            continue

        hit_row, hit_col = grid_map.world_to_grid(hit_x, hit_y)
        trinary_grid[hit_row, hit_col] = OCCUPIED

    return trinary_grid


def make_planning_grid_from_trinary(
    trinary_grid: np.ndarray,
    treat_unknown_as_obstacle: bool = True,
) -> np.ndarray:
    """Convert a trinary occupancy grid into a binary planning grid for A*."""
    binary_grid = np.zeros(trinary_grid.shape, dtype=np.uint8)
    binary_grid[trinary_grid == OCCUPIED] = 1

    if treat_unknown_as_obstacle:
        binary_grid[trinary_grid == UNKNOWN] = 1

    return binary_grid


def merge_trinary_grids(
    global_grid: np.ndarray,
    local_grid: np.ndarray,
) -> np.ndarray:
    """
    Merge a local trinary grid into the accumulated global trinary grid.

    Priority:
    1. OCCUPIED always wins.
    2. FREE can replace UNKNOWN.
    3. UNKNOWN carries no new information.
    """
    if global_grid.shape != local_grid.shape:
        raise ValueError("global_grid and local_grid must have the same shape")

    merged_grid = global_grid.copy()
    merged_grid[local_grid == OCCUPIED] = OCCUPIED

    free_mask = (local_grid == FREE) & (merged_grid == UNKNOWN)
    merged_grid[free_mask] = FREE

    return merged_grid


def compute_distance_field(
    binary_obstacle_grid: np.ndarray,
    resolution: float,
) -> np.ndarray:
    """
    Compute the distance from every cell to the nearest obstacle cell.

    The result is measured in meters.
    """
    if resolution <= 0.0:
        raise ValueError("resolution must be positive")

    obstacle_cells = np.argwhere(binary_obstacle_grid == 1)
    distance_field = np.full(binary_obstacle_grid.shape, np.inf, dtype=float)

    if obstacle_cells.size == 0:
        return distance_field

    num_rows, num_cols = binary_obstacle_grid.shape
    for row in range(num_rows):
        for col in range(num_cols):
            if binary_obstacle_grid[row, col] == 1:
                distance_field[row, col] = 0.0
                continue

            delta = obstacle_cells - np.array([row, col], dtype=float)
            min_distance_in_cells = float(np.min(np.sqrt(np.sum(delta**2, axis=1))))
            distance_field[row, col] = min_distance_in_cells * resolution

    return distance_field


def build_costmap_from_distance(
    distance_field: np.ndarray,
    inflation_radius_m: float,
    lethal_radius_m: float = 0.2,
) -> np.ndarray:
    """
    Convert a distance field into a teaching-style risk costmap in [0, 1].

    Higher values mean the cell is closer to obstacles and is therefore riskier.
    """
    if inflation_radius_m <= lethal_radius_m:
        raise ValueError("inflation_radius_m must be larger than lethal_radius_m")
    if lethal_radius_m < 0.0:
        raise ValueError("lethal_radius_m must be non-negative")

    costmap = np.zeros(distance_field.shape, dtype=float)

    lethal_mask = distance_field <= lethal_radius_m
    transition_mask = (distance_field > lethal_radius_m) & (distance_field < inflation_radius_m)

    costmap[lethal_mask] = 1.0
    costmap[transition_mask] = (
        (inflation_radius_m - distance_field[transition_mask])
        / (inflation_radius_m - lethal_radius_m)
    )

    return np.clip(costmap, 0.0, 1.0)


def inflate_obstacles(
    grid: np.ndarray,
    inflation_radius_m: float = 0.4,
    resolution: float = 0.2,
) -> np.ndarray:
    """
    Inflate occupied cells with a simple circular neighborhood.

    The inflated result roughly simulates a safety radius around obstacles.
    """
    if inflation_radius_m <= 0.0:
        return grid.copy()

    radius_in_cells = int(np.ceil(inflation_radius_m / resolution))
    inflated_grid = grid.copy()

    obstacle_cells = np.argwhere(grid == 1)
    if obstacle_cells.size == 0:
        return inflated_grid

    circular_offsets: List[GridIndex] = []
    for delta_row in range(-radius_in_cells, radius_in_cells + 1):
        for delta_col in range(-radius_in_cells, radius_in_cells + 1):
            if np.hypot(delta_row, delta_col) <= radius_in_cells:
                circular_offsets.append((delta_row, delta_col))

    num_rows, num_cols = grid.shape
    for obstacle_row, obstacle_col in obstacle_cells:
        for delta_row, delta_col in circular_offsets:
            neighbor_row = obstacle_row + delta_row
            neighbor_col = obstacle_col + delta_col

            if 0 <= neighbor_row < num_rows and 0 <= neighbor_col < num_cols:
                inflated_grid[neighbor_row, neighbor_col] = 1

    return inflated_grid
