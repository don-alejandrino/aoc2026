"""
Day 9: Restore a grid of trace elements (| - F 7 L J) with unknown cells (".") and
blocked cells ("#").

Part 1: Fill every "." cell whose element is uniquely determined by its neighbors,
repeating until nothing changes (restore_traces).

Part 2: Complete the grid so that all non-"#" cells form one single closed loop. The
method is a backtracking search with constraint propagation:

1. Collect the trace segments already present after part 1 (build_known_segments).
   Each segment is stored by its two ends in a bidict, plus its length in number of
   steps.
2. Take the first "." cell in row-major order. Its top and left neighbors are always
   known, and exactly one of them leads into it. So only the three elements that
   continue this trace are candidates, and those that clash with a known neighbor are
   discarded right away (is_possible).
3. After placing a candidate, fill all cells that are now uniquely determined
   (restore_traces). Every filled cell extends or merges segments
   (update_known_segments). If a cell joins both ends of the same segment, a loop is
   closed: if it covers all non-"#" cells, it is the solution, otherwise it is a dead
   end. A cell with more than two connected or blocked sides is a dead end, too.
4. If "." cells remain, recurse on the next one. On a dead end, try the next
   candidate. If no candidate is left, backtrack to the previous guess.

"""

from bidict import bidict
from copy import deepcopy
from collections.abc import Callable
import time

EXAMPLE = """
..........
.|.F..|...
..|....-..
...L.F-..J
L...#...-.
.....-...|
..7#L..|..
|.........
..||..-.-.
..........
"""

PRINT_TIMES = {
    "|": 2,
    "-": 3,
    "F": 5,
    "7": 7,
    "L": 11,
    "J": 13,
    ".": 0,
    "#": 0,
}

# Directions: 0=left, 1=up, 2=right, 3=down, -1: blocked.
ROTATIONS = {
    0: {"-": 0, "|": -1, "F": 3, "7": -1, "L": 1, "J": -1, ".": 0, "#": -1},
    1: {"-": -1, "|": 1, "F": 2, "7": 0, "L": -1, "J": -1, ".": 1, "#": -1},
    2: {"-": 2, "|": -1, "F": -1, "7": 3, "L": -1, "J": 1, ".": 2, "#": -1},
    3: {"-": -1, "|": 3, "F": -1, "7": -1, "L": 2, "J": 0, ".": 3, "#": -1},
}

TRANSLATIONS: dict[int, Callable[[int, int], tuple[int, int]]] = {
    0: lambda i, j: (i, j - 1),
    1: lambda i, j: (i - 1, j),
    2: lambda i, j: (i, j + 1),
    3: lambda i, j: (i + 1, j),
}

# Keys are the directions in which a decision point cell is entered, values are the
# possible elements that can be in the cell.
TRACE_CANDIDATES = {
    0: ["F", "-", "L"],
    1: ["F", "|", "7"],
    2: ["7", "-", "J"],
    3: ["L", "|", "J"],
}

POSSIBLE_NEIGHBORS = {
    "-": {
        0: {"-", "F", "L"},
        1: {"#", "-", "L", "J"},
        2: {"-", "7", "J"},
        3: {"#", "-", "F", "7"},
    },
    "|": {
        0: {"#", "|", "7", "J"},
        1: {"|", "F", "7"},
        2: {"#", "|", "F", "L"},
        3: {"|", "L", "J"},
    },
    "F": {
        0: {"#", "|", "7", "J"},
        1: {"#", "-", "L", "J"},
        2: {"-", "7", "J"},
        3: {"|", "L", "J"},
    },
    "7": {
        0: {"-", "F", "L"},
        1: {"#", "-", "L", "J"},
        2: {"#", "|", "F", "L"},
        3: {"|", "L", "J"},
    },
    "L": {
        0: {"#", "|", "7", "J"},
        1: {"|", "F", "7"},
        2: {"-", "7", "J"},
        3: {"#", "-", "F", "7"},
    },
    "J": {
        0: {"-", "F", "L"},
        1: {"|", "F", "7"},
        2: {"#", "|", "F", "L"},
        3: {"#", "-", "F", "7"},
    },
}


class ConstraintViolationError(Exception):
    """Raised when the filling algorithm violates a neighbor constraint."""


class NoSolutionError(Exception):
    """Raised when the algorithm cannot find a solution."""


class EmptyCellFound(Exception):
    """Raised when an empty cell is found in a grid."""

    def __init__(self, i: int, j: int) -> None:
        self.i = i
        self.j = j


class LoopFound(Exception):
    """Raised when a loop is found in the grid."""

    def __init__(self, i: int, j: int, length: int, grid: list[list[str]]) -> None:
        self.i = i
        self.j = j
        self.length = length
        self.grid = grid


def parse_input(text: str) -> list[list[str]]:
    """
    Parse the puzzle input into a grid of single-character cells.

    :param text: Raw puzzle input, one grid row per line.

    :return: The grid as a list of rows, each row being a list of cell characters.

    """
    lines = text.strip().split("\n")

    return [list(line.strip()) for line in lines]


def restore_traces(
    grid: list[list[str]],
    known_segments: bidict[tuple[int, int], tuple[int, int]],
    known_segment_lengths: dict[tuple[int, int], int],
) -> tuple[
    list[list[str]],
    bidict[tuple[int, int], tuple[int, int]],
    dict[tuple[int, int], int],
]:
    """
    Fill in all "." cells whose trace element is uniquely determined by their
    neighbors. The grid is swept repeatedly until a full sweep makes no more changes.
    A cell is determined if two of its sides are known to be connected, or two are
    known to be blocked. Every filled cell is registered in the known segments, so
    that closed loops are detected immediately.

    The input grid and segment tables are not modified; copies are returned instead.

    :param grid: The (partially restored) grid.
    :param known_segments: Bidirectional mapping from one end of each known trace
        segment to its other end.
    :param known_segment_lengths: Length (in number of steps) of each known segment,
        keyed by the segment end that is stored as key in known_segments.

    :return: tuple of (restored_grid, known_segments, known_segment_lengths) after all
        uniquely determined cells have been filled.

    :raise ConstraintViolationError: If a "." cell has more than two connected or
        blocked neighbors, i.e. the grid has no valid completion.
    :raise LoopFound: If filling a cell closes a loop. The exception carries the loop
        length and the grid at that moment.

    """
    known_segments = known_segments.copy()
    known_segment_lengths = known_segment_lengths.copy()
    restored_grid = deepcopy(grid)
    i_max = len(restored_grid) - 1
    j_max = len(restored_grid[0]) - 1

    grid_changed = True
    while grid_changed:
        grid_changed = False
        for i, row in enumerate(restored_grid):
            for j, cell in enumerate(row):
                if cell == ".":
                    neighbors = check_neighboring_connections(
                        i, j, i_max, j_max, restored_grid
                    )

                    if (neighbors[0] == -1 and neighbors[1] == -1) or (
                        neighbors[2] == 1 and neighbors[3] == 1
                    ):
                        # Blocked to the left and top or
                        # connected to the right and bottom.
                        restored_grid[i][j] = "F"
                        update_known_segments(
                            known_segments,
                            known_segment_lengths,
                            (i, j),
                            restored_grid,
                            2,
                            3,
                        )
                        grid_changed = True
                        continue
                    if (neighbors[0] == -1 and neighbors[3] == -1) or (
                        neighbors[2] == 1 and neighbors[1] == 1
                    ):
                        # Blocked to the left and bottom or
                        # connected to the right and top.
                        restored_grid[i][j] = "L"
                        update_known_segments(
                            known_segments,
                            known_segment_lengths,
                            (i, j),
                            restored_grid,
                            2,
                            1,
                        )
                        grid_changed = True
                        continue
                    if (neighbors[2] == -1 and neighbors[1] == -1) or (
                        neighbors[0] == 1 and neighbors[3] == 1
                    ):
                        # Blocked to the right and top or
                        # connected to the left and bottom.
                        restored_grid[i][j] = "7"
                        update_known_segments(
                            known_segments,
                            known_segment_lengths,
                            (i, j),
                            restored_grid,
                            0,
                            3,
                        )
                        grid_changed = True
                        continue
                    if (neighbors[2] == -1 and neighbors[3] == -1) or (
                        neighbors[0] == 1 and neighbors[1] == 1
                    ):
                        # Blocked to the right and bottom or
                        # connected to the left and top.
                        restored_grid[i][j] = "J"
                        update_known_segments(
                            known_segments,
                            known_segment_lengths,
                            (i, j),
                            restored_grid,
                            0,
                            1,
                        )
                        grid_changed = True
                        continue
                    if (
                        neighbors[0] == -1
                        and neighbors[2] == -1
                        or neighbors[1] == 1
                        and neighbors[3] == 1
                    ):
                        # Blocked to the left and right,
                        # or connected to the top and bottom.
                        restored_grid[i][j] = "|"
                        update_known_segments(
                            known_segments,
                            known_segment_lengths,
                            (i, j),
                            restored_grid,
                            1,
                            3,
                        )
                        grid_changed = True
                        continue
                    if (
                        neighbors[0] == 1
                        and neighbors[2] == 1
                        or neighbors[1] == -1
                        and neighbors[3] == -1
                    ):
                        # Connected to the left and right,
                        # or blocked to the top and bottom.
                        restored_grid[i][j] = "-"
                        update_known_segments(
                            known_segments,
                            known_segment_lengths,
                            (i, j),
                            restored_grid,
                            0,
                            2,
                        )
                        grid_changed = True
                        continue

    return restored_grid, known_segments, known_segment_lengths


def check_neighboring_connections(
    i: int,
    j: int,
    i_max: int,
    j_max: int,
    restored_grid: list[list[str]],
) -> list[int]:
    """
    Check whether the neighbors of a cell are connected to it. Grid boundaries count as
    blocked.

    :param i: Row index of the cell.
    :param j: Column index of the cell.
    :param i_max: Largest valid row index.
    :param j_max: Largest valid column index.
    :param restored_grid: The grid to check.

    :return: List of four states in the order left, top, right, bottom. -1 means
        blocked, 1 means connected, 0 means unknown (neighbor is ".").

    :raise ConstraintViolationError: If more than two neighbors are connected or
        blocked.

    """
    neighbors = [0, 0, 0, 0]

    # Check left neighbor
    if j == 0:
        neighbors[0] = -1
    elif restored_grid[i][j - 1] in ("#", "7", "J", "|"):
        neighbors[0] = -1
    elif restored_grid[i][j - 1] in ("F", "L", "-"):
        neighbors[0] = 1

    # Check top neighbor
    if i == 0:
        neighbors[1] = -1
    elif restored_grid[i - 1][j] in ("#", "L", "J", "-"):
        neighbors[1] = -1
    elif restored_grid[i - 1][j] in ("F", "7", "|"):
        neighbors[1] = 1

    # Check right neighbor
    if j == j_max:
        neighbors[2] = -1
    elif restored_grid[i][j + 1] in ("#", "F", "L", "|"):
        neighbors[2] = -1
    elif restored_grid[i][j + 1] in ("7", "J", "-"):
        neighbors[2] = 1

    # Check bottom neighbor
    if i == i_max:
        neighbors[3] = -1
    elif restored_grid[i + 1][j] in ("#", "F", "7", "-"):
        neighbors[3] = -1
    elif restored_grid[i + 1][j] in ("L", "J", "|"):
        neighbors[3] = 1

    if neighbors.count(1) > 2 or neighbors.count(-1) > 2:
        err_msg = f"Cell ({i}, {j}) has more than 2 connected or blocked neighbors."
        raise ConstraintViolationError(err_msg)
    return neighbors


def get_printing_time_part1(grid: list[list[str]]) -> tuple[int, list[list[str]]]:
    """
    Restore all uniquely determined traces and compute the printing time of the
    resulting grid. Cells that are still "." contribute nothing.

    :param grid: The grid as parsed from the puzzle input.

    :return: tuple of (printing_time, restored_grid).

    """
    restored_grid, _, _ = restore_traces(grid, bidict(), {})

    result = 0
    for i, row in enumerate(restored_grid):
        for j, cell in enumerate(row):
            result += PRINT_TIMES[cell] * (1 + i + 1000 * j)

    return result, restored_grid


def build_known_segments(
    grid: list[list[str]],
) -> tuple[bidict[tuple[int, int], tuple[int, int]], dict[tuple[int, int], int]]:
    """
    Find all trace segments that are already present in a partially restored grid.
    A segment is a maximal chain of connected trace cells. Both of its ends are next
    to a "." cell.

    :param grid: The partially restored grid.

    :return: tuple of (known_segments, known_segment_lengths). known_segments maps one
        end of each segment to its other end (bidirectionally), and
        known_segment_lengths holds the length (in number of steps) of each segment,
        keyed by the end that is stored as key in known_segments.

    """
    known_segments: bidict[tuple[int, int], tuple[int, int]] = bidict()
    known_segment_lengths: dict[tuple[int, int], int] = {}
    i_max = len(grid) - 1
    j_max = len(grid[0]) - 1
    for i, row in enumerate(grid):
        for j, cell in enumerate(row):
            if cell == ".":
                neighbors = check_neighboring_connections(i, j, i_max, j_max, grid)
                if 1 in set(neighbors):
                    # There is a connected known neighbor (and it can also be only one,
                    # else the cell would already have been filled with a trace before),
                    # so this neighbor is the start of a known segment.
                    direction = neighbors.index(1)

                    # Note that the segments don't start at the current cell, but at the
                    # connected neighbor cell. Therefore, we have to do one step
                    # manually to get the starting coordinates of the segment.
                    i_start, j_start = TRANSLATIONS[direction](i, j)
                    direction_start = ROTATIONS[direction][grid[i_start][j_start]]
                    i_end, j_end, segment_length = follow_trace(
                        i_start, j_start, direction_start, grid
                    )

                    # Store each segment only once, not twice from each starting point.
                    if (i_start, j_start) not in known_segments.inverse:
                        known_segments[(i_start, j_start)] = (
                            i_end,
                            j_end,
                        )
                        known_segment_lengths[(i_start, j_start)] = segment_length

    return known_segments, known_segment_lengths


def update_known_segments(
    known_segments: bidict[tuple[int, int], tuple[int, int]],
    known_segment_lengths: dict[tuple[int, int], int],
    coords: tuple[int, int],
    grid: list[list[str]],
    direction_1: int,
    direction_2: int | None = None,
) -> None:
    """
    Register a newly restored cell in the known segments (in-place). Depending on its
    neighbors, the cell merges two segments, extends one segment, or starts a new
    single-cell segment, which is stored as (i, j) -> (i, j).

    :param known_segments: Bidirectional mapping from one end of each known segment to
        its other end. Modified in-place.
    :param known_segment_lengths: Length (in number of steps) of each segment, keyed by
        the end that is stored as key in known_segments. Modified in-place.
    :param coords: (i, j) coordinates of the newly restored cell.
    :param grid: The current grid. Only used to attach it to a LoopFound exception.
    :param direction_1: First side on which the cell is connected. 0=left, 1=up,
        2=right, 3=down.
    :param direction_2: Second side on which the cell is connected, or None if the cell
        element is not determined yet and only direction_1 is known.

    :raise LoopFound: If the cell connects both ends of the same segment, i.e. closes
        a loop. The exception carries the loop length and the grid.
    :raise KeyError: If the segment tables are inconsistent.

    """
    i, j = coords
    neighbor_1_coords = TRANSLATIONS[direction_1](i, j)
    neighbor_2_coords = (
        TRANSLATIONS[direction_2](i, j) if direction_2 is not None else None
    )
    # 1. Check if the newly restored trace at (i, j) closes the loop for an already
    #    known segment. If so, raise LoopFound.
    if neighbor_2_coords is not None:
        if (
            known_segments.get(neighbor_1_coords) == neighbor_2_coords
            or known_segments.get(neighbor_2_coords) == neighbor_1_coords
        ):
            # Setting a trace to (i, j) has closed a loop.
            segment_length = known_segment_lengths.get(
                neighbor_1_coords
            ) or known_segment_lengths.get(neighbor_2_coords)
            if segment_length is None:
                err_msg = (
                    f"Segment length for {neighbor_1_coords} or {neighbor_2_coords} "
                    "not found."
                )
                raise KeyError(err_msg)
            raise LoopFound(i, j, segment_length + 1, grid)

    # 2. Get a possible known segment starting from or ending at neighbor_1_coords.
    neighbor_1_segment_end = known_segments.pop(
        neighbor_1_coords, None
    ) or known_segments.inverse.pop(neighbor_1_coords, None)
    if neighbor_1_segment_end is not None:
        neighbor_1_segment_length = known_segment_lengths.pop(
            neighbor_1_segment_end, None
        ) or known_segment_lengths.pop(neighbor_1_coords, None)
        if neighbor_1_segment_length is None:
            err_msg = (
                f"Segment length for {neighbor_1_coords} or {neighbor_1_segment_length} "
                f"not found."
            )
            raise KeyError(err_msg)
    else:
        neighbor_1_segment_length = 0

    # 3. Get a possible known segment starting from or ending at neighbor_2_coords, if
    #    not None.
    if neighbor_2_coords is not None:
        neighbor_2_segment_end = known_segments.pop(
            neighbor_2_coords, None
        ) or known_segments.inverse.pop(neighbor_2_coords, None)
        if neighbor_2_segment_end is not None:
            neighbor_2_segment_length = known_segment_lengths.pop(
                neighbor_2_segment_end, None
            ) or known_segment_lengths.pop(neighbor_2_coords, None)
            if neighbor_2_segment_length is None:
                err_msg = (
                    f"Segment length for {neighbor_2_coords} or "
                    f"{neighbor_2_segment_length} not found."
                )
                raise KeyError(err_msg)
        else:
            neighbor_2_segment_length = 0
    else:
        neighbor_2_segment_end = None
        neighbor_2_segment_length = 0

    # 4. Update all known segments connected to the current cell (i, j).
    if neighbor_1_segment_end is not None and neighbor_2_segment_end is not None:
        # Both neighbors are part of known segments, so we merge them into one segment.
        known_segments[neighbor_1_segment_end] = neighbor_2_segment_end
        known_segment_lengths[neighbor_1_segment_end] = (
            neighbor_1_segment_length + neighbor_2_segment_length + 1
        )
    elif neighbor_1_segment_end is not None:
        # Only neighbor 1 is part of a known segment, so we extend that segment to
        # include the current cell.
        known_segments[(i, j)] = neighbor_1_segment_end
        known_segment_lengths[(i, j)] = neighbor_1_segment_length + 1
    elif neighbor_2_segment_end is not None:
        # Only neighbor 2 is part of a known segment, so we extend that segment to
        # include the current cell.
        known_segments[(i, j)] = neighbor_2_segment_end
        known_segment_lengths[(i, j)] = neighbor_2_segment_length + 1

    # 5. If neither neighbor is part of a known segment, we have to start a new segment
    #    with the current cell as seed.
    else:
        known_segments[(i, j)] = (i, j)
        known_segment_lengths[(i, j)] = 1


def is_possible(i: int, j: int, value: str, grid: list[list[str]]) -> bool:
    """
    Check whether setting ``grid[i][j] = value`` is consistent with all already known
    neighbors. Grid boundaries count as blocked ("#") neighbors, and "." neighbors are
    always accepted.

    :param i: Row index of the cell.
    :param j: Column index of the cell.
    :param value: Trace element to place in the cell.
    :param grid: The current grid.

    :return: True if no neighbor constraint is violated, False otherwise.

    """
    i_size = len(grid)
    j_size = len(grid[0])
    for side in range(4):
        ni, nj = TRANSLATIONS[side](i, j)
        neighbor = (
            grid[ni][nj] if 0 <= ni < i_size and 0 <= nj < j_size else "#"
        )  # Grid boundaries are the same as blocked neighbors.
        if neighbor != "." and neighbor not in POSSIBLE_NEIGHBORS[value][side]:
            return False

    return True


def restore_traces_single_circuit(
    grid: list[list[str]],
    num_traces: int,
    known_segments: bidict[tuple[int, int], tuple[int, int]],
    known_segment_lengths: dict[tuple[int, int], int],
) -> list[list[str]]:
    """
    Recursive backtracking search for a single closed loop that covers all non-"#"
    cells. The first "." cell (in row-major order) is guessed with every element that
    continues the trace entering it. After each guess, restore_traces fills all cells
    that become uniquely determined. Then the search recurses on the next "." cell.

    Note that grid, known_segments and known_segment_lengths are modified in-place for
    the guessed start cell.

    :param grid: The partially restored grid. It must contain at least one "." cell.
    :param num_traces: Number of non-"#" cells, i.e. the length of the full loop.
    :param known_segments: Bidirectional mapping from one end of each known segment to
        its other end.
    :param known_segment_lengths: Length (in number of steps) of each segment, keyed by
        the end that is stored as key in known_segments.

    :return: The fully restored grid.

    :raise ConstraintViolationError: If no guess leads to a valid solution, so the
        caller has to backtrack.
    :raise ValueError: If inconsistencies are found within the algorithm itself.

    """
    # Find the first empty cell (".") in the grid to start the restoration process.
    try:
        for i, row in enumerate(grid):
            for j, cell in enumerate(row):
                if cell == ".":
                    raise EmptyCellFound(i, j)
    except EmptyCellFound as e:
        i_start: int = e.i
        j_start: int = e.j
    else:
        # Safety net because we should never reach this point. Any grid completion must
        # happen in `restore_traces`, where traces that are uniquely determined will be
        # filled (and the last trace is always uniquely determined). If we land here, it
        # means that the grid is fully occupied, but no LoopFound exception was raised.
        err_msg = (
            "Something went wrong. The grid is fully occupied, but neither a single "
            "loop was found, nor a constraints violation was detected. This shouldn't "
            "happen, check the algorithm."
        )
        raise ValueError(err_msg)

    # Get all possible values that can be placed in the empty cell based on its
    # neighbors. For that, we first find out in which direction the trace from its
    # connecting neighbor (there must be one) enters the empty cell.
    neighbors = check_neighboring_connections(
        i_start,
        j_start,
        len(grid) - 1,
        len(grid[0]) - 1,
        grid,
    )
    if set(neighbors) != {0, 1, -1}:
        err_msg = (
            "The first found '.' cell must have exactly one connected and one blocked "
            "neighbor. Check the algorithm."
        )
        raise ValueError(err_msg)
    connected_neighbor = neighbors.index(1)
    update_known_segments(
        known_segments,
        known_segment_lengths,
        (i_start, j_start),
        grid,
        connected_neighbor,
        None,
    )

    # Loop through all possible values for the empty cell and try to restore the trace
    # from there. If we reach a dead end, we backtrack and try the next possible value.
    # If we exhaust all options, we raise a ConstraintViolationError to signal that the
    # current branch of the search tree does not lead to a solution, so that the caller
    # can backtrack.
    enter_direction = (connected_neighbor + 2) % 4  # opposite direction
    for value in TRACE_CANDIDATES[enter_direction]:
        if not is_possible(i_start, j_start, value, grid):
            continue
        grid[i_start][j_start] = value
        try:
            restored_grid, updated_known_segments, updated_known_segment_lengths = (
                restore_traces(grid, known_segments, known_segment_lengths)
            )
        except ConstraintViolationError:
            continue
        except LoopFound as e:
            if e.length == num_traces:
                # We have restored the entire circuit and can return.
                return e.grid
            else:
                # We have closed a loop, but it doesn't cover all cells. This is not a
                # valid solution.
                continue

        # When we reach this point, partial restoration finished without errors, but we
        # still couldn't uniquely restore the entire circuit. We need to recurse on the
        # next found "." cell.
        try:
            return restore_traces_single_circuit(
                restored_grid,
                num_traces,
                updated_known_segments,
                updated_known_segment_lengths,
            )
        except ConstraintViolationError:
            continue

    # We have exhausted all possible options.
    raise ConstraintViolationError


def step(
    i: int,
    j: int,
    direction: int,
    grid: list[list[str]],
) -> tuple[int, int, int]:
    """
    Make a step from (i, j) into the given direction and determine in which direction
    the next cell must be left.

    When the next cell is a decision point ("."), the direction in which it must be left
    is not known yet. In that case the current direction is returned unchanged.

    :param i: Current row index.
    :param j: Current column index.
    :param direction: Direction of movement. 0=left, 1=up, 2=right, 3=down.
    :param grid: The grid to move on.

    :return: tuple of (next_i, next_j, next_direction).

    :raise ConstraintViolationError: If the next cell is outside the grid or can't be
        entered from the given direction.

    """
    next_i, next_j = TRANSLATIONS[direction](i, j)
    if next_i < 0 or next_i >= len(grid) or next_j < 0 or next_j >= len(grid[0]):
        raise ConstraintViolationError
    next_orientation = ROTATIONS[direction][grid[next_i][next_j]]
    if next_orientation == -1:
        raise ConstraintViolationError

    return next_i, next_j, next_orientation


def follow_trace(
    i: int,
    j: int,
    direction: int,
    grid: list[list[str]],
) -> tuple[int, int, int]:
    """
    Follow the trace in the given direction until you reach a dead end (in which case a
    ConstraintViolationError is raised), a decision point, or close the loop.

    :param i: Start row index.
    :param j: Start column index.
    :param direction: Start direction. 0=left, 1=up, 2=right, 3=down.
    :param grid: The grid to follow the trace on.

    :return: tuple of (i, j, trace_length) where (i, j) are the end coordinates of the
        trace just before the decision point, and trace_length is the length of the
        trace.

    :raise ConstraintViolationError: If the trace runs into a dead end.

    """
    i_0 = i_old = i
    j_0 = j_old = j

    trace_length = 0
    while trace_length == 0 or (grid[i][j] != "." and (i != i_0 or j != j_0)):
        i_old = i
        j_old = j
        i, j, direction = step(i, j, direction, grid)
        trace_length += 1

    # We closed the loop or reached a decision point.
    return i_old, j_old, trace_length


def get_printing_time_part2(partially_restored_grid: list[list[str]]) -> int:
    """
    Restore the complete grid as one closed loop through all non-"#" cells, and
    compute its printing time.

    :param partially_restored_grid: The grid after part 1. It is not modified.

    :return: The printing time of the fully restored grid.

    :raise NoSolutionError: If no single loop covering all non-"#" cells exists.

    """
    partially_restored_grid = deepcopy(partially_restored_grid)
    num_traces = int(
        sum(len(row) for row in partially_restored_grid)
        - sum(row.count("#") for row in partially_restored_grid)
    )

    try:
        restored_grid = restore_traces_single_circuit(
            partially_restored_grid,
            num_traces,
            *build_known_segments(partially_restored_grid),
        )
    except ConstraintViolationError:
        raise NoSolutionError

    if any("." in row for row in restored_grid):
        # Should not happen here because of the way the search algorithm works, but just
        # as safety net.
        err_msg = (
            "Couldn't restore all traces. There are still '.' cells left. "
            "Check the search algorithm."
        )
        raise ValueError(err_msg)

    result = 0
    for i in range(len(restored_grid)):
        for j in range(len(restored_grid[0])):
            result += PRINT_TIMES[restored_grid[i][j]] * (1 + i + 1000 * j)

    return result


if __name__ == "__main__":
    with open("../inputs/09.txt", "r") as fh:
        in_text = fh.read()

    circuit_grid = parse_input(in_text)

    # PART 1
    start = time.perf_counter()
    res, restored_grid_pt1 = get_printing_time_part1(circuit_grid)
    end = time.perf_counter()
    print(f"Part 1 Result: {res}. Took {(end - start) * 1000:.2f} ms.")

    # PART 2
    start = time.perf_counter()
    res = get_printing_time_part2(restored_grid_pt1)
    end = time.perf_counter()
    print(f"Part 2 Result: {res}. Took {(end - start) * 1000:.2f} ms.")
