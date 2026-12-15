from collections.abc import Callable
import re
import time

EXAMPLE = """
acc = acc + 48 if acc < 460
acc = 1538 - acc
acc = 2109 - acc if acc > 1055
acc = acc + 513
acc = acc + -8 if acc > 1554
acc = 3937 - acc
acc = 4773 - acc if acc > 2385
acc = acc + 1 if acc > 2380
acc = 4765 - acc if acc < 2382
acc = acc + -1 if acc < 2384
acc = 4769 - acc if acc < 2385
acc = acc + -359
"""

INF = float("inf")

# A branch of an inverse instruction: ((lower_bound, upper_bound), operation). The
# bounds are inclusive and may be ±INF.
Branch = tuple[tuple[float, float], Callable[[int], int]]


def parse_input(
    text: str,
) -> list[Callable[[int], int]]:
    instructions: list[Callable[[int], int]] = []
    for line in text.strip().split("\n"):
        if operation_match := re.search(r"^acc = acc \+ (-?\d+)", line):
            if condition_match := re.search(r"if acc ([<>]) (-?\d+)$", line):
                instructions.append(
                    lambda acc, op=int(operation_match.group(1)), cond_op=condition_match.group(1), cond_val=int(condition_match.group(2)): (
                        acc + op
                        if (acc < cond_val if cond_op == "<" else acc > cond_val)
                        else acc
                    )
                )
            else:
                instructions.append(
                    lambda acc, op=int(operation_match.group(1)): acc + op
                )
        elif operation_match := re.search(r"^acc = (-?\d+) - acc", line):
            if condition_match := re.search(r"if acc ([<>]) (-?\d+)$", line):
                instructions.append(
                    lambda acc, op=int(operation_match.group(1)), cond_op=condition_match.group(1), cond_val=int(condition_match.group(2)): (
                        op - acc
                        if (acc < cond_val if cond_op == "<" else acc > cond_val)
                        else acc
                    )
                )
            else:
                instructions.append(
                    lambda acc, op=int(operation_match.group(1)): op - acc
                )

        else:
            err_msg = f"Unknown instruction: {line}"
            raise ValueError(err_msg)

    return instructions


def parse_input_inverse(
    text: str,
) -> list[list[Branch]]:
    """
    Inverting the unconditional (linear) operations is straightforward, but the
    conditional operations are a bit more complex. These define piecewise linear
    operations, the inverse of which can have no, one, or two solutions, depending on
    the input value. Take the example y = x + c if x > k else x. Inverting this relation
    gives two possible branches: i) x = y - c if y > k + c, and ii) x = y if y <= k.
    So, if c > 0, there is a gap between the two branches, and if c < 0, there is an
    overlap between them. This means that if c > 0 ∧ y ∈ (k, k + c], there is no
    solution, and if c < 0 ∧ y ∈ (k, k + c], there are two solutions. Outside the range
    (k, k + c], there is always exactly one solution.
    We store these piecewise linear relations as a list of tuples mapping a range of
    input values to a function that computes the corresponding output value. The range
    is represented as a tuple of two values (lower_bound, upper_bound), where both
    lower_bound and upper_bound are inclusive.

    """
    instructions: list[list[Branch]] = []
    for line in text.strip().split("\n")[::-1]:
        instruction_branches: list[Branch] = []
        if operation_match := re.search(r"^acc = acc \+ (-?\d+)", line):
            c = int(operation_match.group(1))
            if condition_match := re.search(r"if acc ([<>]) (-?\d+)$", line):
                comparison = condition_match.group(1)
                k = int(condition_match.group(2))
                # Relation: y = x + c if x <(>) k else x
                # Inverse relations:
                # i)  x = y - c if y <(>) k + c
                # ii) x = y     if y ≥(≤) k
                if comparison == "<":
                    instruction_branches.append(
                        ((-INF, k + c - 1), lambda x, c_=c: x - c_)
                    )
                    instruction_branches.append(((k, INF), lambda x: x))
                elif comparison == ">":
                    instruction_branches.append(
                        ((k + c + 1, INF), lambda x, c_=c: x - c_)
                    )
                    instruction_branches.append(((-INF, k), lambda x: x))
                else:
                    err_msg = f"Unknown comparison operator: {comparison}"
                    raise ValueError(err_msg)
            else:
                instruction_branches.append(((-INF, INF), lambda x, c_=c: x - c_))

        elif operation_match := re.search(r"^acc = (-?\d+) - acc", line):
            c = int(operation_match.group(1))
            if condition_match := re.search(r"if acc ([<>]) (-?\d+)$", line):
                comparison = condition_match.group(1)
                k = int(condition_match.group(2))
                # Relation: y = c - x if x <(>) k else x
                # Inverse relations:
                # i)  x = c - y if y >(<) c - k
                # ii) x = y     if y ≥(≤) k
                if comparison == "<":
                    instruction_branches.append(
                        ((c - k + 1, INF), lambda x, c_=c: c_ - x)
                    )
                    instruction_branches.append(((k, INF), lambda x: x))
                elif comparison == ">":
                    instruction_branches.append(
                        ((-INF, c - k - 1), lambda x, c_=c: c_ - x)
                    )
                    instruction_branches.append(((-INF, k), lambda x: x))
                else:
                    err_msg = f"Unknown comparison operator: {comparison}"
                    raise ValueError(err_msg)
            else:
                instruction_branches.append(((-INF, INF), lambda x, c_=c: c_ - x))

        else:
            err_msg = f"Unknown instruction: {line}"
            raise ValueError(err_msg)

        instructions.append(instruction_branches)

    return instructions


def run_instructions(
    instructions: list[Callable[[int], int]], initial_value: int
) -> int:
    acc = initial_value
    for instruction in instructions:
        acc = instruction(acc)

    return acc


def get_num_possible_initial_values(
    inverse_instructions: list[list[Branch]],
    final_value: int,
) -> int:
    """
    The brute-force approach to this problem is to explicitly calculate all possible
    initial values that lead to the final value by applying the inverse operations one
    after another. Since an inverse operation can return two values for one input value,
    the number of possible initial values can grow exponentially with the number of
    instructions. We fight this by not considering single values, but ranges of values.
    The inverse operations are piecewise linear, so the remaining complexity is:
    1) Find out how an input range is split across the different branches of an
       inverse instruction. Once this is done, since the operations are linear with
       slope ±1 within each branch, we can just apply the linear operations to the lower
       and upper bounds of the branch's input ranges to get the corresponding output
       ranges.
    2) Merge any neighboring or overlapping output ranges of all branches to get the
       total output ranges of the inverse instruction.

    """
    possible_ranges = [(final_value, final_value)]
    for inverse_instruction in inverse_instructions:
        new_possible_ranges: list[tuple[int, int]] = []
        for branch_range, operation in inverse_instruction:
            for possible_range in possible_ranges:
                # Check if the current branch's input range overlaps with the possible
                # range.
                if (
                    possible_range[0] <= branch_range[1]
                    and possible_range[1] >= branch_range[0]
                ):
                    # Calculate the intersection of the two ranges and apply the linear
                    # operation to it. The possible range is always finite, so the
                    # intersection bounds are integers (never ±INF).
                    intersection = (
                        int(max(branch_range[0], possible_range[0])),
                        int(min(branch_range[1], possible_range[1])),
                    )
                    # Sorting the lower and upper bounds of the output range is
                    # necessary because the linear operation can have a slope of -1,
                    # which would flip the lower and upper bounds.
                    transformed_lower = operation(intersection[0])
                    transformed_upper = operation(intersection[1])
                    new_possible_ranges.append(
                        (
                            min(transformed_lower, transformed_upper),
                            max(transformed_lower, transformed_upper),
                        )
                    )

        possible_ranges = merge_ranges(new_possible_ranges)

    return sum(high - low + 1 for low, high in possible_ranges)


def merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge any overlapping or adjacent ranges in a list of ranges."""
    merged_ranges: list[tuple[int, int]] = []
    for lower, upper in sorted(ranges):
        # The ranges are sorted, so we know that the starting point of the new range is
        # always greater than or equal to the starting point of the last merged range.
        if merged_ranges and lower <= merged_ranges[-1][1] + 1:
            # The beginning of the current range is less than or equal to the end of the
            # last merged range + 1, so we update the previous merged range. The "+1" is
            # necessary to merge not only overlapping, but also adjacent ranges.
            # E.g., (1, 3) and (4, 5) should be merged into (1, 5).
            merged_ranges[-1] = (merged_ranges[-1][0], max(merged_ranges[-1][1], upper))
        else:
            merged_ranges.append((lower, upper))

    return merged_ranges


if __name__ == "__main__":
    with open("../inputs/11.txt", "r") as fh:
        in_text = fh.read()

    instruction_list = parse_input(in_text)
    inverse_instruction_list = parse_input_inverse(in_text)

    # PART 1
    start = time.perf_counter()
    res = run_instructions(instruction_list, 2026)
    end = time.perf_counter()
    print(f"Part 1 Result: {res}. Took {(end - start) * 1000:.2f} ms.")

    # PART 2
    start = time.perf_counter()
    res = get_num_possible_initial_values(inverse_instruction_list, 2026)
    end = time.perf_counter()
    print(f"Part 2 Result: {res}. Took {(end - start) * 1000:.2f} ms.")
