from typing import Self, cast
from collections.abc import Iterable
from functools import cache
import heapq
import time

EXAMPLE = """
###################
#@#...#@....#@....#
#.#.#.#.###.#.#####
#...#.#.#.#.#.#...#
#.#####.#.#.#.#.#.#
#....S#...#S#...#S#
###################

#########################
#@..#.#@....#@..#.#@....#
#.###.#.#####.#.#.#####.#
#.....#.#...#.#.#.#.#...#
#####.#.#.###.###.#.#.###
#....S#....S#....S#....S#
#########################

#########################
#@..#...#@....#.#@......#
#.#.#.#.#.#####.#.#.#####
#.#...#.#.#.....#.#.....#
#.#######.#.###.#.#####.#
#...#...#.#...#.#.#...#.#
#.#.#.###.###.#.#.###.#.#
#.#....S#.....#S#...#..S#
#########################
"""


class PreComputedHashTuple[T](tuple[T, ...]):
    """
    A tuple that is hashable and has a pre-computed hash value. This is useful for
    caching, since the hash value of a tuple is computed recursively over its elements,
    which can be expensive for large tuples. By pre-computing the hash value, we can
    avoid this overhead.
    """

    _hash: int

    def __new__(cls, iterable: Iterable[T]) -> Self:
        obj = cast(Self, super().__new__(cls, iterable))
        obj._hash = tuple.__hash__(obj)
        return obj

    def __hash__(self) -> int:
        return self._hash


def parse_input(
    text: str,
) -> list[PreComputedHashTuple[tuple[str, ...]]]:
    return [
        PreComputedHashTuple(tuple(line) for line in block.split("\n"))
        for block in text.strip().split("\n\n")
    ]


def split_single_robot_areas(
    grid: PreComputedHashTuple[tuple[str, ...]],
) -> list[PreComputedHashTuple[tuple[str, ...]]]:
    """
    Inspecting the input, we can see that each robot is in its own area, separated by
    walls. We can therefore split the grid into separate areas, one for each robot.
    This will allow us to solve the problem for each robot independently. Else we would
    have to solve a MAPF problem, which is much more complex.

    """
    sub_grids: list[PreComputedHashTuple[tuple[str, ...]]] = []
    left_wall_col_idx = 0
    for col in range(1, len(grid[0])):
        for row in range(len(grid)):
            if grid[row][col] != "#":
                break
        else:
            # This column is a wall (all #), so we can split the grid here.
            sub_grids.append(
                PreComputedHashTuple(line[left_wall_col_idx : col + 1] for line in grid)
            )
            left_wall_col_idx = col

    return sub_grids


def heuristic(
    grid: PreComputedHashTuple[tuple[str, ...]],
    current_coords: tuple[tuple[int, int], ...],
    target_coords: tuple[tuple[int, int], ...],
) -> int:
    """
    The heuristic function for the A* search. For multiple robots, it is the maximum over
    all robots of each robot's individual shortest path length to its target, computed
    with a (cached) single-robot A* search. For a single robot, it is the Manhattan (L1)
    distance to its target. Since every step moves each robot by at most one cell, both
    variants are admissible and consistent.

    """
    if len(current_coords) > 1:
        return max(
            find_shortest_distance_astar(grid, (cc,), (tc,))
            for cc, tc in zip(current_coords, target_coords)
        )
    return max(
        abs(ci - ti) + abs(cj - tj)
        for (ci, cj), (ti, tj) in zip(current_coords, target_coords)
    )


@cache
def find_shortest_distance_astar(
    grid: PreComputedHashTuple[tuple[str, ...]],
    start_coords: tuple[tuple[int, int], ...],
    target_coords: tuple[tuple[int, int], ...],
) -> int:
    if not len(start_coords) == len(target_coords):
        err_msg = (
            "The number of start coordinates must match the number of target "
            "coordinates."
        )
        raise ValueError(err_msg)

    i_max, j_max = len(grid), len(grid[0])

    # Item structure of open_heap:
    # tuple(f = g + h, -g, <coordinates (as tuples) of all robots on the grid>),
    # where g is the cost to reach the current node and h is the heuristic estimate of
    # the cost to reach the target node from the current node. Accordingly, f is the
    # estimated total cost to reach the target node from the start node, given that the
    # path goes through the current node. We use -g instead of +g for the second item,
    # to prioritize nodes with higher values of g in case of ties on f. This explores
    # the search space in a more depth-first manner.
    open_heap: list[tuple[int, int, tuple[tuple[int, int], ...]]] = [
        (heuristic(grid, start_coords, target_coords), 0, start_coords)
    ]
    # Best known cost (g) for every node discovered so far.
    best_g: dict[tuple[tuple[int, int], ...], int] = {start_coords: 0}

    while open_heap:
        _f, neg_g, current_coords = heapq.heappop(open_heap)
        current_g = -neg_g
        if current_g > best_g[current_coords]:
            # A better path to this node has already been found.
            continue
        if current_coords == target_coords:
            return current_g
        new_g = current_g + 1
        for direction in [(0, -1), (-1, 0), (0, 1), (1, 0)]:
            next_coords = tuple(
                (i + direction[0], j + direction[1])
                if (
                    0 <= i + direction[0] < i_max
                    and 0 <= j + direction[1] < j_max
                    and grid[i + direction[0]][j + direction[1]] != "#"
                )
                else (i, j)
                for (i, j) in current_coords
            )
            if new_g < best_g.get(next_coords, new_g + 1):
                best_g[next_coords] = new_g
                heapq.heappush(
                    open_heap,
                    (
                        new_g + heuristic(grid, next_coords, target_coords),
                        -new_g,
                        next_coords,
                    ),
                )

    err_msg = "No path found from start to target coordinates."
    raise ValueError(err_msg)


def find_start_and_end_position(
    grid: PreComputedHashTuple[tuple[str, ...]],
) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    """
    Find the robot start and end positions in the grid. If we search on a multi-robot
    grid, i.e., a grid with multiple start and end positions, the grid layout (with
    vertical walls separating the robots and all starting positions and ending positions
    being in the same row, respectively) ensures that we first find the start positions
    of all robots, and then their end positions, in the same order.

    """
    start_coords = []
    target_coords = []
    for i in range(len(grid)):
        for j in range(len(grid[0])):
            if grid[i][j] == "@":
                start_coords.append((i, j))
            elif grid[i][j] == "S":
                target_coords.append((i, j))

    if not start_coords or not target_coords:
        err_msg = "Grid does not contain a start or target position."
        raise ValueError(err_msg)

    if len(start_coords) != len(target_coords):
        err_msg = "Grid does not contain the same number of start and target positions."
        raise ValueError(err_msg)

    return tuple(start_coords), tuple(target_coords)


def get_product_of_shortest_path_lengths_individual_robot_control(
    multi_robot_grids: list[PreComputedHashTuple[tuple[str, ...]]],
) -> int:
    result = 1
    for multi_robot_grid in multi_robot_grids:
        single_robot_grids = split_single_robot_areas(multi_robot_grid)
        path_length_sum = 0
        for single_robot_grid in single_robot_grids:
            start_coords, target_coords = find_start_and_end_position(single_robot_grid)
            shortest_distance = find_shortest_distance_astar(
                single_robot_grid, start_coords, target_coords
            )
            path_length_sum += shortest_distance
        result *= path_length_sum

    return result


def get_product_of_shortest_path_lengths_broadcast_robot_control(
    multi_robot_grids: list[PreComputedHashTuple[tuple[str, ...]]],
) -> int:
    result = 1
    for multi_robot_grid in multi_robot_grids:
        start_coords, target_coords = find_start_and_end_position(multi_robot_grid)
        shortest_distance = find_shortest_distance_astar(
            multi_robot_grid,
            start_coords,
            target_coords,
        )
        result *= shortest_distance

    return result


if __name__ == "__main__":
    with open("../inputs/10.txt", "r") as fh:
        in_text = fh.read()

    all_robot_grids = parse_input(in_text)

    # PART 1
    start = time.perf_counter()
    res = get_product_of_shortest_path_lengths_individual_robot_control(all_robot_grids)
    end = time.perf_counter()
    print(f"Part 1 Result: {res}. Took {(end - start) * 1000:.2f} ms.")

    # PART 2
    start = time.perf_counter()
    res = get_product_of_shortest_path_lengths_broadcast_robot_control(all_robot_grids)
    end = time.perf_counter()
    print(f"Part 2 Result: {res}. Took {(end - start) * 1000:.2f} ms.")
