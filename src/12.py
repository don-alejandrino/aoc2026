from collections import defaultdict
from queue import PriorityQueue
import re
import time

import numpy as np

EXAMPLE = """
Room "T":

92tt9
2929t
TTt2T
ttt29
99t9t

##.##
##..#
..#..
#...#
##.##


Room "t":

t9tt9
9t2tt
t9t9t
tt22t
9tt29

##.##
##..#
..#..
#..##
##.##


Room "9":

92229
ttt9t
t2ttt
t9t29
9tt9t

##.##
###.#
..#..
#.###
##.##


Room "2":

92299
222t2
222t2
9t222
29229

##.##
#..##
..#..
##..#
##.##
"""

EXIT_SIDE_TO_NEIGHBOR_DISPLACEMENTS = {
    0: lambda coords: (coords[0], coords[1] - 1),  # left
    1: lambda coords: (coords[0] - 1, coords[1]),  # top
    2: lambda coords: (coords[0], coords[1] + 1),  # right
    3: lambda coords: (coords[0] + 1, coords[1]),  # bottom
}


def parse_input(text: str) -> dict[str, dict[str, np.ndarray]]:
    rooms = {}
    blocks = text.strip().split("\n\n\n")
    for block in blocks:
        heading, recursive_block, mundane_block = block.strip().split("\n\n")
        room_match = re.match(r'Room "([a-zA-Z0-9])":', heading)
        if not room_match:
            err_msg = f"Invalid room block:\n{block}"
            raise ValueError(err_msg)
        room_name = room_match.group(1)
        rooms[room_name] = {}
        for key, block in (("recursive", recursive_block), ("mundane", mundane_block)):
            grid_lines = block.strip().split("\n")
            grid_array = np.array([list(line) for line in grid_lines])
            rooms[room_name][key] = grid_array

    return rooms


def get_crossing_costs_mundane(
    rooms: dict[str, dict[str, np.ndarray]],
) -> dict[str, dict[int, dict[int, int]]]:
    crossing_costs = {}
    for room_name, grids in rooms.items():
        grid = grids["mundane"]
        adjacency_matrix = np.ones((*grid.shape, *grid.shape)) * np.inf
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                if grid[i, j] == "#":
                    continue
                adjacency_matrix[i, j, i, j] = 0
                for di, dj in [(-1, 0), (0, -1), (1, 0), (0, 1)]:
                    ni, nj = i + di, j + dj
                    if 0 <= ni < grid.shape[0] and 0 <= nj < grid.shape[1]:
                        if grid[ni, nj] != "#":
                            adjacency_matrix[i, j, ni, nj] = 1
        shortest_paths = adjacency_matrix.copy()
        for k in range(grid.shape[0]):
            for m in range(grid.shape[1]):
                # Vectorize the inner two loops of the Floyd-Warshall algorithm using NumPy
                # array broadcasting to speed up the computation.
                shortest_paths = np.minimum(
                    shortest_paths,
                    shortest_paths[:, :, k, m, None, None]
                    + shortest_paths[None, None, k, m, :, :],
                )

        i_max = grid.shape[0] - 1
        j_max = grid.shape[1] - 1
        i_middle, j_middle = (grid.shape[0] // 2, grid.shape[1] // 2)

        entrance_side_to_coords = {
            0: (i_middle, 0),
            1: (0, j_middle),
            2: (i_middle, j_max),
            3: (i_max, j_middle),
        }

        crossing_costs[room_name] = defaultdict(dict)
        for in_side in range(4):
            for out_side in range(4):
                if in_side == out_side:
                    continue
                if crossing_costs[room_name].get(out_side, {}).get(in_side) is not None:
                    # We've already computed the cost for this pair of sides in the
                    # opposite direction.
                    crossing_costs[room_name][in_side][out_side] = crossing_costs[
                        room_name
                    ][out_side][in_side]
                    continue
                in_coords = entrance_side_to_coords[in_side]
                out_coords = entrance_side_to_coords[out_side]
                if grid[in_coords] != "#" and grid[out_coords] != "#":
                    sp_length = shortest_paths[in_coords][out_coords]
                    if np.isfinite(sp_length):
                        # Add 1 to the cost to account for the last exit step.
                        crossing_costs[room_name][in_side][out_side] = (
                            int(shortest_paths[in_coords][out_coords]) + 1
                        )

    return crossing_costs


def get_crossing_costs_recursive(
    rooms: dict[str, dict[str, np.ndarray]],
    room_crossing_costs: dict[str, dict[int, dict[int, int]]],
) -> dict[str, dict[int, dict[int, int]]]:
    next_level_room_crossing_costs = {}
    for room_name, grids in rooms.items():
        room_crossing_costs[room_name]
        grid = grids["recursive"]

        i_max = grid.shape[0] - 1
        j_max = grid.shape[1] - 1
        i_middle, j_middle = (grid.shape[0] // 2, grid.shape[1] // 2)

        entrance_side_to_coords = {
            0: (i_middle, 0),
            1: (0, j_middle),
            2: (i_middle, j_max),
            3: (i_max, j_middle),
        }

        next_level_room_crossing_costs[room_name] = defaultdict(dict)
        for in_side in range(4):
            for out_side in range(4):
                if in_side == out_side:
                    continue
                if (
                    next_level_room_crossing_costs[room_name]
                    .get(out_side, {})
                    .get(in_side)
                    is not None
                ):
                    # We've already computed the cost for this pair of sides in the
                    # opposite direction.
                    next_level_room_crossing_costs[room_name][in_side][out_side] = (
                        next_level_room_crossing_costs[room_name][out_side][in_side]
                    )
                    continue
                in_coords = entrance_side_to_coords[in_side]
                out_coords = entrance_side_to_coords[out_side]

                i_max, j_max = grid.shape

                unvisited_nodes = PriorityQueue()
                # Item structure of unvisited_nodes:
                # Tuple(
                #     distance, Tuple(
                #         <node coordinates on the grid>,
                #         <from which direction was the node entered>
                #     )
                # )
                unvisited_nodes.put((0, (in_coords, in_side)))
                visited_nodes = {}

                # Basic Dijkstra algorithm.
                while unvisited_nodes.queue:
                    current_cost, (current_coords, current_entrance_side) = (
                        unvisited_nodes.get()
                    )
                    if (
                        visited_nodes.get((current_coords, current_entrance_side))
                        is not None
                    ):
                        # Node has already been visited
                        continue
                    if current_coords == out_coords:
                        # We've reached the target node. Last check is if we can exit
                        # the room through the correct side.
                        last_room_crossing_cost = (
                            room_crossing_costs[grid[current_coords]]
                            .get(current_entrance_side, {})
                            .get(out_side)
                        )
                        if last_room_crossing_cost is not None:
                            next_level_room_crossing_costs[room_name][in_side][
                                out_side
                            ] = current_cost + last_room_crossing_cost
                            break
                    for (
                        exit_side,
                        current_room_crossing_cost,
                    ) in room_crossing_costs[grid[current_coords]][
                        current_entrance_side
                    ].items():
                        # The entrance side of the next room is always the opposite side
                        # of the exit side of the current room. Since the sides are
                        # numbered as 0 = left, 1 = top, 2 = right, 3 = bottom, we can
                        # compute the entrance side of the next room as
                        # (exit_side + 2) % 4.
                        neighbor_entrance_side = (exit_side + 2) % 4
                        neighbor_coords = EXIT_SIDE_TO_NEIGHBOR_DISPLACEMENTS[
                            exit_side
                        ](current_coords)
                        if (
                            visited_nodes.get((neighbor_coords, neighbor_entrance_side))
                            is None
                        ):
                            # Node hasn't already been visited
                            if (
                                0 <= neighbor_coords[0] < i_max
                                and 0 <= neighbor_coords[1] < j_max
                            ):
                                new_cost = current_cost + current_room_crossing_cost
                                unvisited_nodes.put(
                                    (
                                        new_cost,
                                        (neighbor_coords, neighbor_entrance_side),
                                    )
                                )

                    visited_nodes[(current_coords, current_entrance_side)] = (
                        current_cost
                    )

    return next_level_room_crossing_costs


def get_crossing_cost_for_room_after_n_recursions(
    rooms: dict[str, dict[str, np.ndarray]],
    room_name: str,
    in_side: int,
    out_side: int,
    n_recursions: int,
) -> int:
    crossing_costs = get_crossing_costs_mundane(rooms)
    # The first iteration (_n = 0) doesn't count as a recursion, so we need to run the
    # loop n_recursions + 1 times.
    for _n in range(n_recursions + 1):
        crossing_costs = get_crossing_costs_recursive(rooms, crossing_costs)

    # We subtract 1 from the crossing cost because we don't need to exit the last room
    # at the very end.
    return crossing_costs[room_name][in_side][out_side] - 1


if __name__ == "__main__":
    with open("../inputs/12.txt", "r") as fh:
        in_text = fh.read()

    rooms_dict = parse_input(in_text)

    start = time.perf_counter()
    res = get_crossing_cost_for_room_after_n_recursions(
        rooms=rooms_dict,
        room_name="T",
        in_side=0,
        out_side=2,
        n_recursions=8,
    )
    end = time.perf_counter()
    print(f"Part 1 Result: {res}. Took {(end - start) * 1000:.2f} ms.")
