import time

import numpy as np

EXAMPLE = """
..#....
....#..
.#....#
...#...
#....#.
..#....
....#..
"""


def parse_input(text: str) -> np.ndarray:
    lines = text.strip().split("\n")
    grid = np.array(
        [[True if char == "#" else False for char in line.strip()] for line in lines],
        dtype=bool,
    )

    return grid


def count_squares(grid: np.ndarray) -> int:
    num_squares = 0
    i_size = grid.shape[0]
    j_size = grid.shape[1]
    for i in range(i_size - 1):
        for j in range(j_size - 1):
            if grid[i, j]:
                for k in range(1, min(i_size - i, j_size - j)):
                    if grid[i, j + k] and grid[i + k, j] and grid[i + k, j + k]:
                        num_squares += 1

    return num_squares


def count_squares_at_any_angle(grid: np.ndarray) -> int:
    num_squares = 0
    i_size = grid.shape[0]
    j_size = grid.shape[1]
    for i in range(i_size - 1):
        for j in range(j_size - 1):
            # The current algorithm detects squares always from the top left corner.
            # Therefore, to catch all rotated squares, we must check for any possible
            # rotation < 90 degrees only. For rotations with angles >= 90 degrees,
            # another corner of the square will be the top left corner.
            # We thus would count squares multiple times if we checked for ALL possible
            # rotations. We use here the convention to rotate clockwise.
            if grid[i, j]:
                for k in range(i_size - i):
                    for m in range(1, j_size - j):
                        # Top right: top left + the displacement vector (k, m)
                        top_right = (i + k, j + m)
                        # bottom right: top right + the displacement vector (k, m)
                        # rotated 90 degrees clockwise
                        bottom_right = (
                            i + k + m,
                            j + m - k,
                        )
                        # bottom left: top left + the displacement vector (k, m)
                        # rotated 90 degrees clockwise
                        bottom_left = (i + m, j - k)
                        if (
                            0 <= top_right[0] < i_size
                            and 0 <= top_right[1] < j_size
                            and 0 <= bottom_right[0] < i_size
                            and 0 <= bottom_right[1] < j_size
                            and 0 <= bottom_left[0] < i_size
                            and 0 <= bottom_left[1] < j_size
                            and grid[top_right]
                            and grid[bottom_right]
                            and grid[bottom_left]
                        ):
                            num_squares += 1

    return num_squares


if __name__ == "__main__":
    with open("../inputs/03.txt", "r") as fh:
        in_text = fh.read()

    tree_grid = parse_input(in_text)

    # PART 1
    start = time.perf_counter()
    res = count_squares(tree_grid)
    end = time.perf_counter()
    print(f"Part 1 Result: {res}. Took {(end - start) * 1000:.2f} ms.")

    # PART 2
    start = time.perf_counter()
    res = count_squares_at_any_angle(tree_grid)
    end = time.perf_counter()
    print(f"Part 2 Result: {res}. Took {(end - start) * 1000:.2f} ms.")
