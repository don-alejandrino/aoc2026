"""
Shortest path through recursively nested rooms.

Each room has two square grids:

* A "mundane" grid of open (``.``) and blocked (``#``) cells. This is what the room
  looks like at the innermost recursion level.
* A "recursive" grid in which every cell is itself a room, given by its name. This is
  what the room looks like at every higher level.

Every room has four entrances, one in the middle of each side. We number the sides as
0 = left, 1 = top, 2 = right, 3 = bottom.
[Note that it is crucial for this solution to work that entrances that actually allow
for any room crossing are always at the middle of the sides and nowhere else. Otherwise,
the search would have to track the exact coordinates of the entrances and check
whether they match between neighboring rooms, which would make it much more complicated.
Plus, if there was more than one entrance per side, the search would become even more
complex, to the point that an explicit search over the wholly inflated mundane grid
would be required, which is of course not feasible for large recursion depths. So,
although not explicitly stated in the problem description, the solution assumes that
the recursive rooms behave exactly like the mundane rooms with respect to the entrance
positions.]

Instead of building the full nested grid, which grows exponentially with depth, the
solution only tracks crossing costs: for every room and every pair of sides
(in_side, out_side), it computes the number of steps needed to leave the room through
the door on ``out_side``, given that the room was just entered through ``in_side``.
This number of steps also counts the final step out of the room, so the calculation for
the next room can directly take over.

1. Base level (``get_crossing_costs_mundane``):
   Run Floyd-Warshall (vectorized with NumPy) on each mundane grid to get all-pairs
   shortest paths. Read off the distances between the four entrance cells and add 1
   for the exit step.

2. Recursion step (``get_crossing_costs_recursive``):
   Given the crossing costs of every room at level n, compute them at level n + 1. For
   each room and each (in_side, out_side) pair, run Dijkstra on the room's recursive
   grid. A search state is (c: cell coordinates, s: side the cell was entered through).
   From state (c, s), the room at coordinates c can be left through any side e it
   connects to, given it was entered through s, at a cost of ``costs[room][s][e]``.
   This nested dictionary is the core of the recursion and is precomputed from the
   previous recursion level (or from the base level at the beginning).
   Leaving through the exit at a side e leads to the neighboring cell in direction e,
   entered through the opposite side (e + 2) % 4. Whenever the search reaches the
   grid's exit cell on side ``out_side`` through a side from which that cell's room can
   be left through its ``out_side`` side, a virtual exit node is queued with the final
   crossing cost of that room added on top. The search ends when this exit node is
   popped. Stopping already at the exit cell would be wrong, because the cost of
   crossing the last room depends on the side through which it was entered.
   Crossing costs are symmetric, so each pair is computed only once.

3. Iterate the recursion step for the required depth
   (``get_crossing_cost_for_room_after_n_recursions``), then subtract 1, because the
   final path ends just before the exit and doesn't step out of the outermost room.
"""

from collections import defaultdict
import heapq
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

NodeType = tuple[tuple[int, int], int]

# Virtual Dijkstra node representing "left the grid through the target side". It has
# the same shape as regular nodes so that heap entries with equal costs stay comparable.
EXIT_NODE: NodeType = ((-1, -1), -1)


class NoSolutionError(Exception):
    """Raised when no solution exists for the given input."""


def get_entrance_side_to_coords_mapping(
    grid_shape: tuple[int, ...],
) -> dict[int, tuple[int, int]]:
    i_max = grid_shape[0] - 1
    j_max = grid_shape[1] - 1
    i_middle, j_middle = (grid_shape[0] // 2, grid_shape[1] // 2)

    return {
        0: (i_middle, 0),
        1: (0, j_middle),
        2: (i_middle, j_max),
        3: (i_max, j_middle),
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
        for key, grid_block in (
            ("recursive", recursive_block),
            ("mundane", mundane_block),
        ):
            grid_lines = grid_block.strip().split("\n")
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

        entrance_side_to_coords = get_entrance_side_to_coords_mapping(grid.shape)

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
                sp_length = shortest_paths[in_coords][out_coords]
                if np.isfinite(sp_length):
                    # Add 1 to the cost to account for the last exit step.
                    crossing_costs[room_name][in_side][out_side] = int(sp_length) + 1

    return crossing_costs


def get_crossing_costs_recursive(
    rooms: dict[str, dict[str, np.ndarray]],
    room_crossing_costs: dict[str, dict[int, dict[int, int]]],
) -> dict[str, dict[int, dict[int, int]]]:
    next_level_room_crossing_costs = {}
    for room_name, grids in rooms.items():
        grid = grids["recursive"]

        n_rows, n_cols = grid.shape
        entrance_side_to_coords = get_entrance_side_to_coords_mapping(grid.shape)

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

                unvisited_nodes: list[tuple[int, NodeType]] = []
                # Item structure of unvisited_nodes:
                # Tuple(
                #     distance, Tuple(
                #         <node coordinates on the grid>,
                #         <from which direction was the node entered>
                #     )
                # )
                heapq.heappush(unvisited_nodes, (0, (in_coords, in_side)))
                visited_nodes = set()

                # Basic Dijkstra algorithm.
                while unvisited_nodes:
                    current_cost, current_node = heapq.heappop(unvisited_nodes)
                    if current_node == EXIT_NODE:
                        next_level_room_crossing_costs[room_name][in_side][out_side] = (
                            current_cost
                        )
                        break
                    if current_node in visited_nodes:
                        continue
                    visited_nodes.add(current_node)
                    current_coords, current_entrance_side = current_node
                    current_room_crossing_costs = room_crossing_costs[
                        grid[current_coords]
                    ].get(current_entrance_side, {})
                    if current_coords == out_coords:
                        # We've reached the target cell. If its room can be left
                        # through the correct side, queue the virtual exit node with
                        # the total cost. We must not stop here yet: the cost of
                        # crossing the last room depends on the side it was entered
                        # through, so a target state popped later may still be cheaper.
                        last_room_crossing_cost = current_room_crossing_costs.get(
                            out_side
                        )
                        if last_room_crossing_cost is not None:
                            heapq.heappush(
                                unvisited_nodes,
                                (current_cost + last_room_crossing_cost, EXIT_NODE),
                            )
                    for (
                        exit_side,
                        current_room_crossing_cost,
                    ) in current_room_crossing_costs.items():
                        # The entrance side of the next room is always the opposite side
                        # of the exit side of the current room. Since the sides are
                        # numbered as 0 = left, 1 = top, 2 = right, 3 = bottom, we can
                        # compute the entrance side of the next room as
                        # (exit_side + 2) % 4.
                        neighbor_entrance_side = (exit_side + 2) % 4
                        neighbor_coords = EXIT_SIDE_TO_NEIGHBOR_DISPLACEMENTS[
                            exit_side
                        ](current_coords)
                        neighbor_node = (neighbor_coords, neighbor_entrance_side)
                        if (
                            neighbor_node not in visited_nodes
                            and 0 <= neighbor_coords[0] < n_rows
                            and 0 <= neighbor_coords[1] < n_cols
                        ):
                            heapq.heappush(
                                unvisited_nodes,
                                (
                                    current_cost + current_room_crossing_cost,
                                    neighbor_node,
                                ),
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

    crossing_cost = crossing_costs[room_name].get(in_side, {}).get(out_side)
    if crossing_cost is None:
        err_msg = (
            f"Room {room_name} cannot be crossed from side {in_side} to side "
            f"{out_side} after {n_recursions} recursions."
        )
        raise NoSolutionError(err_msg)

    # We subtract 1 from the crossing cost because we don't need to exit the last room
    # at the very end.
    return crossing_cost - 1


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
