from itertools import chain
from dataclasses import dataclass
import time

import numpy as np

EXAMPLE = """
A is at 10606,13707
B is +17,-161 from A
C is -91,+60 from D
E is at 10379,13888
G is +0,-0 from H
SHOVEL is between F and C
F is at 9960,13817
D is between E and B
"""


@dataclass
class MiddleRelation:
    """
    Models the relation `c = (a + b) / 2` between the coordinates of three nodes
    `a`, `b`, and `c`.
    """

    a: str
    b: str
    c: str

    def get_c_coords(self, coords_dict: dict[str, complex]) -> complex:
        return (coords_dict[self.a] + coords_dict[self.b]) / 2

    def get_a_coords(self, coords_dict: dict[str, complex]) -> complex:
        return 2 * coords_dict[self.c] - coords_dict[self.b]

    def get_b_coords(self, coords_dict: dict[str, complex]) -> complex:
        return 2 * coords_dict[self.c] - coords_dict[self.a]


@dataclass
class OffsetRelation:
    """
    Models the relation `b = a + (x, y)` between the coordinates of two nodes
    `a` and `b`.
    """

    a: str
    b: str
    vec: complex

    def get_b_coords(self, coords_dict: dict[str, complex]) -> complex:
        return coords_dict[self.a] + self.vec

    def get_a_coords(self, coords_dict: dict[str, complex]) -> complex:
        return coords_dict[self.b] - self.vec


def parse_input(
    text: str,
) -> tuple[dict[str, complex], list[OffsetRelation | MiddleRelation]]:
    lines = text.strip().split("\n")
    known_nodes = {}
    relations = []
    for line in lines:
        if "is at" in line:
            node_id, coords = line.split(" is at ")
            known_nodes[node_id.strip()] = complex(*map(int, coords.split(",")))
        elif "is between" in line:
            c, between = line.split(" is between ")
            a, b = between.split(" and ")
            relations.append(MiddleRelation(a.strip(), b.strip(), c.strip()))
        elif "from" in line:
            b, offset = line.split(" is ")
            vec, a = offset.split(" from ")
            relations.append(
                OffsetRelation(a.strip(), b.strip(), complex(*map(int, vec.split(","))))
            )

    return known_nodes, relations


def get_node_coordinates(
    target_node_id: str,
    known_nodes: dict[str, complex],
    relations: list[OffsetRelation | MiddleRelation],
) -> str:
    known_nodes = known_nodes.copy()
    new_coords_found = True
    while new_coords_found and target_node_id not in known_nodes:
        new_coords_found = False
        for relation in relations:
            if isinstance(relation, OffsetRelation):
                if relation.a in known_nodes and relation.b not in known_nodes:
                    known_nodes[relation.b] = relation.get_b_coords(known_nodes)
                    new_coords_found = True
                elif relation.b in known_nodes and relation.a not in known_nodes:
                    known_nodes[relation.a] = relation.get_a_coords(known_nodes)
                    new_coords_found = True
            else:
                if (
                    relation.a in known_nodes
                    and relation.b in known_nodes
                    and relation.c not in known_nodes
                ):
                    known_nodes[relation.c] = relation.get_c_coords(known_nodes)
                    new_coords_found = True
                elif (
                    relation.a in known_nodes
                    and relation.c in known_nodes
                    and relation.b not in known_nodes
                ):
                    known_nodes[relation.b] = relation.get_b_coords(known_nodes)
                    new_coords_found = True
                elif (
                    relation.b in known_nodes
                    and relation.c in known_nodes
                    and relation.a not in known_nodes
                ):
                    known_nodes[relation.a] = relation.get_a_coords(known_nodes)
                    new_coords_found = True

    target_coords = known_nodes.get(target_node_id)
    if target_coords is None:
        # No easy iterative solution exists, so we have to consider multiple relations
        # at once. More specifically, we have to solve a system of linear equations.
        target_coords = get_node_coordinates_from_linear_system(
            target_node_id=target_node_id,
            known_nodes=known_nodes,
            relations=relations,
        )
    target_coords = np.round(target_coords)

    return f"{int(target_coords.real)},{int(target_coords.imag)}"


def get_node_coordinates_from_linear_system(
    target_node_id: str,
    known_nodes: dict[str, complex],
    relations: list[OffsetRelation | MiddleRelation],
    tolerance: float = 1e-9,
) -> complex:
    """
    Solve a system of linear equations to find the coordinates of the target node.
    This is necessary when the iterative approach in `get_node_coordinates` fails to
    find the coordinates of the target node.

    """
    # Step 1: Create a mapping from node IDs to indices in the linear system.
    node_ids = set(known_nodes.keys())
    for relation in relations:
        node_ids.update((relation.a, relation.b))
        if isinstance(relation, MiddleRelation):
            node_ids.add(relation.c)

    # Nodes that are already known will be the first rows in the linear system, in the
    # order of their appearance in the `known_nodes` dictionary. This ensures that the
    # matrix A has a block structure, with the known nodes forming an identity matrix in
    # the top left corner.
    node_to_idx = {
        node_id: idx
        for idx, node_id in enumerate(
            chain(known_nodes.keys(), node_ids - known_nodes.keys()),
        )
    }

    # Step 2: Create the coefficient matrix and the constant vector.
    n = len(node_ids)
    m = len(known_nodes) + len(relations)
    A = np.zeros((m, n))
    b = np.zeros(m, dtype=complex)
    for node_id, coords in known_nodes.items():
        idx = node_to_idx[node_id]
        A[idx, idx] = 1
        b[idx] = coords
    for i, relation in enumerate(relations, start=len(known_nodes)):
        if isinstance(relation, OffsetRelation):
            # Equation: b = a + (x, y) <=> - a + b = (x, y)
            idx_a = node_to_idx[relation.a]
            idx_b = node_to_idx[relation.b]
            A[i, idx_a] = -1
            A[i, idx_b] = 1
            b[i] = relation.vec
        else:
            # Equation: c = (a + b) / 2 <=> -0.5 * a - 0.5 * b + c = 0
            idx_a = node_to_idx[relation.a]
            idx_b = node_to_idx[relation.b]
            idx_c = node_to_idx[relation.c]
            A[i, idx_a] = -0.5
            A[i, idx_b] = -0.5
            A[i, idx_c] = 1

    # Step 3: Solve the linear system Ax = b.
    result, _residuals, _rank, _ = np.linalg.lstsq(A, b, rcond=None)
    if not np.allclose(A @ result, b, atol=tolerance):
        err_msg = "Linear system is inconsistent."
        raise ValueError(err_msg)

    # Null-space check to ensure that the found solution is unique.
    _, s, vt = np.linalg.svd(A)
    null_space = vt[(s > tolerance).sum() :]
    if not np.allclose(null_space[:, node_to_idx[target_node_id]], 0, atol=tolerance):
        raise ValueError(
            f"Coordinates of {target_node_id} are not uniquely determined."
        )

    return result[node_to_idx[target_node_id]]


if __name__ == "__main__":
    with open("../inputs/07.txt", "r") as fh:
        in_text = fh.read()

    known_nodes_dict, relations_list = parse_input(in_text)

    # PART 1
    start = time.perf_counter()
    res = get_node_coordinates(
        target_node_id="SHOVEL",
        known_nodes=known_nodes_dict,
        relations=relations_list,
    )
    end = time.perf_counter()
    print(f"Part 1 Result: {res}. Took {(end - start) * 1000:.2f} ms.")

    # PART 2
    start = time.perf_counter()
    res = get_node_coordinates(
        target_node_id="X",
        known_nodes=known_nodes_dict,
        relations=relations_list,
    )
    end = time.perf_counter()
    print(f"Part 2 Result: {res}. Took {(end - start) * 1000:.2f} ms.")
