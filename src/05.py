from collections.abc import Sequence
import re
import time
from typing import Callable


EXAMPLE = "[9] [*9] [/2] [1->9] [oct] [bksp]"


def parse_input(text: str) -> list[tuple[str, Callable[[int], int]]]:
    instructions_str = text.strip().split(" ")
    instructions = []
    for instruction_str in instructions_str:
        if (m := re.match(r"^\[(\d)]$", instruction_str)) is not None:
            num = int(m.group(1))
            instructions.append((f"Append {num}", lambda x, y=num: x * 10 + y))
        elif (m := re.match(r"^\[\*(\d)]$", instruction_str)) is not None:
            num = int(m.group(1))
            instructions.append((f"Multiply with {num}", lambda x, y=num: x * y))
        elif (m := re.match(r"^\[/(\d)]$", instruction_str)) is not None:
            num = int(m.group(1))
            instructions.append((f"Divide by {num}", lambda x, y=num: x // y))
        elif (m := re.match(r"^\[(\d)->(\d)]$", instruction_str)) is not None:
            old_num = m.group(1)
            new_num = m.group(2)
            instructions.append(
                (
                    f"Replace {old_num} with {new_num}",
                    lambda x, y=old_num, z=new_num: int(str(x).replace(y, z)),
                )
            )
        elif instruction_str == "[oct]":
            instructions.append(("Convert to octal", lambda x: int(oct(x)[2:])))
        elif instruction_str == "[bksp]":
            instructions.append(("Backspace", lambda x: x // 10))
        else:
            err_msg = f"Invalid instruction: {instruction_str}"
            raise ValueError(err_msg)

    return instructions


def get_sum_of_all_reachable_values(
    start_value: int,
    instructions: Sequence[tuple[str, Callable[[int], int]]],
    max_button_presses: int | None = None,
    max_value: int | None = None,
) -> int:
    """
    Basically a BFS search through the graph of reachable values. The graph's nodes are
    the reachable values, and the edges are the instructions. The search can be limited
    by a maximum number of button presses and/or a maximum value of the nodes.
    """
    button_presses = 0
    next_values = {start_value}
    reached_values = {start_value}
    while next_values and (
        max_button_presses is None or button_presses < max_button_presses
    ):
        # Values that were already reached with less button presses (stored in
        # `reached_values`) are not considered again.
        # These are graph cycles that can't lead to new values.
        next_values = {
            instruction[1](next_value)
            for instruction in instructions
            for next_value in next_values
        } - reached_values

        # If a maximum value is specified, we filter out all values that are larger than
        # the maximum value.
        next_values = {v for v in next_values if max_value is None or v <= max_value}

        reached_values.update(next_values)
        button_presses += 1

    return sum(reached_values)


if __name__ == "__main__":
    with open("../inputs/05.txt", "r") as fh:
        in_text = fh.read()

    buttons = parse_input(in_text)

    # PART 1
    start = time.perf_counter()
    res = get_sum_of_all_reachable_values(
        start_value=0,
        instructions=buttons,
        max_button_presses=3,
    )
    end = time.perf_counter()
    print(f"Part 1 Result: {res}. Took {(end - start) * 1000:.2f} ms.")

    # PART 2
    start = time.perf_counter()
    res = get_sum_of_all_reachable_values(
        start_value=0,
        instructions=buttons,
        max_value=9999,
    )
    end = time.perf_counter()
    print(f"Part 2 Result: {res}. Took {(end - start) * 1000:.2f} ms.")
