import time

EXAMPLE = "roygbvroygbvroygbv"
COLORS = "roygbv"


def get_distance(start_color: str, end_color: str) -> int:
    start_idx = COLORS.index(start_color)
    end_idx = COLORS.index(end_color)
    distance = (end_idx - start_idx) % len(COLORS)
    if distance == 0:
        # If we are already at the same color, we need to
        # make a full loop around the circle.
        return len(COLORS)
    return distance


def parse_input(text: str) -> str:
    return text.strip()


def get_jump_dict() -> dict[str, dict[str, int]]:
    return {
        start_color: {
            end_color: get_distance(start_color, end_color) for end_color in COLORS
        }
        for start_color in COLORS
    }


def get_travel_distance(color_sequence: str) -> int:
    color_sequence = "r" + color_sequence  # We always start at red
    jump_dict = get_jump_dict()
    total_distance = 0
    for i in range(len(color_sequence) - 1):
        start_color = color_sequence[i]
        end_color = color_sequence[i + 1]
        total_distance += jump_dict[start_color][end_color]
    return total_distance


def sort_color_sequence(color_sequence: str) -> str:
    sort_order = "rvbgyo"  # basically reverse of `COLOR`, except we start with "r"
    return "".join(sorted(color_sequence, key=sort_order.index))


if __name__ == "__main__":
    with open("../inputs/02.txt", "r") as fh:
        in_text = fh.read()

    sequence = parse_input(in_text)

    # PART 1
    start = time.perf_counter()
    res = get_travel_distance(sequence)
    end = time.perf_counter()
    print(f"Part 1 Result: {res}. Took {(end - start) * 1000:.2f} ms.")

    # PART 2
    start = time.perf_counter()
    res = get_travel_distance(sort_color_sequence(sequence))
    end = time.perf_counter()
    print(f"Part 2 Result: {res}. Took {(end - start) * 1000:.2f} ms.")
