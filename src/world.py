from dataclasses import dataclass
from typing import List, Tuple, Union

Point2D = Tuple[float, float]
WorldBounds = Tuple[float, float, float, float]


@dataclass(frozen=True)
class CircleObstacle:
    center_x: float
    center_y: float
    radius: float


@dataclass(frozen=True)
class RectangleObstacle:
    min_x: float
    min_y: float
    max_x: float
    max_y: float


Obstacle = Union[CircleObstacle, RectangleObstacle]


def create_demo_world() -> Tuple[WorldBounds, Point2D, Point2D, List[Obstacle]]:
    """Create a small static 2D world for grid-based planning."""
    world_bounds = (0.0, 20.0, 0.0, 20.0)
    start = (1.0, 1.0)
    goal = (18.0, 18.0)

    obstacles: List[Obstacle] = [
        RectangleObstacle(min_x=4.0, min_y=4.0, max_x=7.0, max_y=6.5),
        RectangleObstacle(min_x=9.0, min_y=0.0, max_x=10.5, max_y=12.5),
        RectangleObstacle(min_x=12.0, min_y=13.0, max_x=16.5, max_y=15.0),
        CircleObstacle(center_x=6.0, center_y=12.0, radius=1.5),
        CircleObstacle(center_x=14.0, center_y=7.0, radius=1.8),
    ]

    return world_bounds, start, goal, obstacles
