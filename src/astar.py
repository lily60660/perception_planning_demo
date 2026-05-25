import heapq
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

GridIndex = Tuple[int, int]


def heuristic(cell: GridIndex, goal: GridIndex) -> float:
    """Euclidean-distance heuristic for 8-connected A* search."""
    return math.hypot(goal[0] - cell[0], goal[1] - cell[1])


def reconstruct_path(came_from: Dict[GridIndex, GridIndex], current: GridIndex) -> List[GridIndex]:
    """Backtrack from goal to start through the predecessor table."""
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def _neighbor_steps() -> Sequence[Tuple[int, int, float]]:
    return (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (1, 1, math.sqrt(2.0)),
    )


def astar_search(
    occupancy_grid: np.ndarray,
    start: GridIndex,
    goal: GridIndex,
) -> List[GridIndex]:
    """
    Run A* search on a binary occupancy grid.

    g_cost: known path cost from start to the current cell
    h_cost: heuristic estimate from the current cell to the goal
    f_cost: total estimated cost, f = g + h
    came_from: predecessor table for reconstructing the final path
    """
    num_rows, num_cols = occupancy_grid.shape

    def is_in_bounds(cell: GridIndex) -> bool:
        row, col = cell
        return 0 <= row < num_rows and 0 <= col < num_cols

    if not is_in_bounds(start) or not is_in_bounds(goal):
        return []
    if occupancy_grid[start] == 1 or occupancy_grid[goal] == 1:
        return []

    neighbor_steps = _neighbor_steps()

    open_heap: List[Tuple[float, GridIndex]] = []
    came_from: Dict[GridIndex, GridIndex] = {}
    g_cost: Dict[GridIndex, float] = {start: 0.0}
    closed_set = set()

    heapq.heappush(open_heap, (heuristic(start, goal), start))

    while open_heap:
        _, current = heapq.heappop(open_heap)

        if current in closed_set:
            continue

        if current == goal:
            return reconstruct_path(came_from, current)

        closed_set.add(current)
        current_g = g_cost[current]

        for delta_row, delta_col, step_cost in neighbor_steps:
            next_row = current[0] + delta_row
            next_col = current[1] + delta_col
            neighbor = (next_row, next_col)

            if not is_in_bounds(neighbor):
                continue
            if occupancy_grid[neighbor] == 1:
                continue
            if neighbor in closed_set:
                continue

            # Prevent diagonal corner cutting so the path does not squeeze
            # between two inflated obstacle cells.
            if delta_row != 0 and delta_col != 0:
                side_cell_1 = (current[0], next_col)
                side_cell_2 = (next_row, current[1])
                if occupancy_grid[side_cell_1] == 1 or occupancy_grid[side_cell_2] == 1:
                    continue

            tentative_g = current_g + step_cost
            old_g = g_cost.get(neighbor, math.inf)

            if tentative_g < old_g:
                came_from[neighbor] = current
                g_cost[neighbor] = tentative_g

                h_cost = heuristic(neighbor, goal)
                f_cost = tentative_g + h_cost
                heapq.heappush(open_heap, (f_cost, neighbor))

    return []


def astar_search_with_costmap(
    obstacle_grid: np.ndarray,
    costmap: np.ndarray,
    start: GridIndex,
    goal: GridIndex,
    cost_weight: float = 5.0,
) -> List[GridIndex]:
    """
    Run A* on a binary obstacle grid while adding a soft obstacle-distance cost.

    motion_cost: geometric move cost
    risk_cost: cost_weight * costmap[cell]
    total step cost: motion_cost + risk_cost
    """
    if obstacle_grid.shape != costmap.shape:
        raise ValueError("obstacle_grid and costmap must have the same shape")

    num_rows, num_cols = obstacle_grid.shape

    def is_in_bounds(cell: GridIndex) -> bool:
        row, col = cell
        return 0 <= row < num_rows and 0 <= col < num_cols

    if not is_in_bounds(start) or not is_in_bounds(goal):
        return []
    if obstacle_grid[start] == 1 or obstacle_grid[goal] == 1:
        return []

    neighbor_steps = _neighbor_steps()
    open_heap: List[Tuple[float, GridIndex]] = []
    came_from: Dict[GridIndex, GridIndex] = {}
    g_cost: Dict[GridIndex, float] = {start: 0.0}
    closed_set = set()

    heapq.heappush(open_heap, (heuristic(start, goal), start))

    while open_heap:
        _, current = heapq.heappop(open_heap)

        if current in closed_set:
            continue

        if current == goal:
            return reconstruct_path(came_from, current)

        closed_set.add(current)
        current_g = g_cost[current]

        for delta_row, delta_col, motion_cost in neighbor_steps:
            next_row = current[0] + delta_row
            next_col = current[1] + delta_col
            neighbor = (next_row, next_col)

            if not is_in_bounds(neighbor):
                continue
            if obstacle_grid[neighbor] == 1:
                continue
            if neighbor in closed_set:
                continue

            # Keep the same corner-cutting protection as the binary A*.
            if delta_row != 0 and delta_col != 0:
                side_cell_1 = (current[0], next_col)
                side_cell_2 = (next_row, current[1])
                if obstacle_grid[side_cell_1] == 1 or obstacle_grid[side_cell_2] == 1:
                    continue

            risk_cost = cost_weight * float(costmap[neighbor])
            step_cost = motion_cost + risk_cost
            tentative_g = current_g + step_cost
            old_g = g_cost.get(neighbor, math.inf)

            if tentative_g < old_g:
                came_from[neighbor] = current
                g_cost[neighbor] = tentative_g

                h_cost = heuristic(neighbor, goal)
                f_cost = tentative_g + h_cost
                heapq.heappush(open_heap, (f_cost, neighbor))

    return []
