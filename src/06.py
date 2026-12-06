import re
import time

import numpy as np

EXAMPLE = """
7-8
6-9,8
1-4,6
5-7,6,2
9-2,4
3-1
8-3
"""
# All 8 possible ways to rotate or flip a square grid, as 2x2 matrices.
GRID_TRANSFORMATIONS = [
    np.array(m)
    for m in (
        [[1, 0], [0, 1]],  # identity
        [[0, -1], [1, 0]],  # rotate 90°
        [[-1, 0], [0, -1]],  # rotate 180°
        [[0, 1], [-1, 0]],  # rotate 270°
        [[1, 0], [0, -1]],  # mirror y-axis
        [[-1, 0], [0, 1]],  # mirror x-axis
        [[0, 1], [1, 0]],  # mirror along main diagonal
        [[0, -1], [-1, 0]],  # mirror along anti-diagonal
    )
]


def parse_input(text: str) -> tuple[np.ndarray, dict[int, int], dict[int, int]]:
    """Parse the input text into an adjacency matrix.

    Return the adjacency matrix, a dictionary mapping node indices in the adjacency
    matrix back to their original IDs, and a dictionary mapping original node IDs to
    their indices in the adjacency matrix.
    """
    nodes = set(
        int(x) for x in re.split(pattern=r"[-,\n]", string=text.strip()) if x.isdigit()
    )
    num_nodes = len(nodes)
    node_to_idx_dict: dict[int, int] = {}
    idx_to_node_dict: dict[int, int] = {}
    for i, node in enumerate(nodes):
        node_to_idx_dict[node] = i
        idx_to_node_dict[i] = node
    adjacency_matrix = np.ones((num_nodes, num_nodes)) * np.inf
    np.fill_diagonal(adjacency_matrix, 0)
    for line in text.strip().split("\n"):
        parts = re.split(pattern=r"[-,]", string=line.strip())
        if len(parts) > 1:
            src = node_to_idx_dict[int(parts[0])]
            for dst_str in parts[1:]:
                dst = node_to_idx_dict[int(dst_str)]
                adjacency_matrix[src, dst] = 1
                adjacency_matrix[dst, src] = 1

    return adjacency_matrix, idx_to_node_dict, node_to_idx_dict


def get_all_shortest_paths(adjacency_matrix: np.ndarray) -> np.ndarray:
    """Get the shortest paths between all nodes using the Floyd-Warshall algorithm."""
    num_nodes = adjacency_matrix.shape[0]
    shortest_paths = adjacency_matrix.copy()
    for k in range(num_nodes):
        # Vectorize the inner two loops of the Floyd-Warshall algorithm using NumPy
        # array broadcasting to speed up the computation.
        shortest_paths = np.minimum(
            shortest_paths, shortest_paths[:, k, None] + shortest_paths[None, k, :]
        )
    return shortest_paths


def get_center_node(
    shortest_paths: np.ndarray, idx_to_node_dict: dict[int, int]
) -> int:
    """Get the center node of the graph represented by `shortest_paths`."""
    eccentricities = np.max(shortest_paths, axis=1)
    center_node = int(np.argmin(eccentricities))

    return idx_to_node_dict[center_node]


def get_node_coordinates(
    target_node_id: int,
    shortest_paths: np.ndarray,
    adjacency_matrix: np.ndarray,
    node_to_idx_dict: dict[int, int],
    known_coordinates: dict[int, tuple[int, int]],
) -> str:
    """
    Get the final coordinates of a node after the grid is oriented to match the
    known coordinates.

    Three distances alone don't fix a position under Manhattan distance, so the
    whole grid is reconstructed instead:
    1. Give every light coordinates in a local frame built from two corners.
    2. Find the rotation/flip and shift transformation that move the known lights onto
       their given coordinates.
    3. Apply that transformation to the target light.

    """
    # Step 1: local coordinates
    num_nodes = shortest_paths.shape[0]
    side_length = int(round(np.sqrt(num_nodes)))

    # Corner nodes are the only ones with exactly 2 edges.
    degrees = (adjacency_matrix == 1).sum(axis=1)
    corners = np.flatnonzero(degrees == 2)

    # For the local coordinate system, we set without loss of generality corners[0] to
    # (0, 0). Next, we pick a corner adjacent to it, (i.e. one that is side_length - 1
    # steps away), and set that to (side_length - 1, 0), i.e., the bottom right, again
    # without loss of generality. The other adjacent corner must then be at
    # (0, side_length - 1), and the last corner must be at
    # (side_length - 1, side_length - 1).
    origin = corners[0]
    bottom_right = next(
        c for c in corners if shortest_paths[origin, c] == side_length - 1
    )

    # A node at local coordinates (x, y) has these grid distances:
    #  - to origin:     x + y
    #  - to bottom_right: (side_length - 1 - x) + y
    # Because we know these distances from the shortest_paths matrix, we can solve for
    # x and y.
    dist_to_origin = shortest_paths[origin]
    dist_to_bottom_right = shortest_paths[bottom_right]
    local_x = (dist_to_origin - dist_to_bottom_right + side_length - 1) / 2
    local_y = dist_to_origin - local_x
    local_coords = np.stack([local_x, local_y], axis=1).astype(int)

    # Step 2: find the transformation local coordinates -> world coordinates
    anchor_ids = list(known_coordinates)
    anchors_local_coords = np.array(
        [local_coords[node_to_idx_dict[i]] for i in anchor_ids]
    )
    anchors_world_coords = np.array([known_coordinates[i] for i in anchor_ids])

    for transformation in GRID_TRANSFORMATIONS:
        # The shift is fixed by requiring the first anchor to land correctly.
        shift = anchors_world_coords[0] - transformation @ anchors_local_coords[0]
        # The transformation is right only if all the other anchors land too.
        if all(
            (
                transformation @ anchors_local_coords[i] + shift
                == anchors_world_coords[i]
            ).all()
            for i in range(1, len(anchor_ids))
        ):
            # Step 3: When we have found the correct transformation, transform the
            # target node.
            target_local_coords = local_coords[node_to_idx_dict[target_node_id]]
            x, y = transformation @ target_local_coords + shift
            return f"{x},{y}"

    err_msg = (
        "No transformation exists that maps the known nodes onto their coordinates!"
    )
    raise ValueError(err_msg)


if __name__ == "__main__":
    with open("../inputs/06.txt", "r") as fh:
        in_text = fh.read()

    grid_adjacency_matrix, idx_to_node_mapping, node_to_idx_mapping = parse_input(
        in_text
    )
    all_shortest_paths = get_all_shortest_paths(grid_adjacency_matrix)

    # PART 1
    start = time.perf_counter()
    res = get_center_node(all_shortest_paths, idx_to_node_mapping)
    end = time.perf_counter()
    print(f"Part 1 Result: {res}. Took {(end - start) * 1000:.2f} ms.")

    # PART 2
    start = time.perf_counter()
    res = get_node_coordinates(
        target_node_id=2026,
        shortest_paths=all_shortest_paths,
        adjacency_matrix=grid_adjacency_matrix,
        node_to_idx_dict=node_to_idx_mapping,
        known_coordinates={1: (47, 30), 2: (29, 59), 3: (56, 35)},
    )
    end = time.perf_counter()
    print(f"Part 2 Result: {res}. Took {(end - start) * 1000:.2f} ms.")
