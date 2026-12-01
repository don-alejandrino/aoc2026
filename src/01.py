import math
from collections import Counter
from typing import Sequence
import time

EXAMPLE = """
57
57
55
57
76
78
57
45
43
78
43
76
43
78
57
45
57
76
43
43
76
"""


def parse_input(text: str) -> list[int]:
    return list(map(lambda x: int(x.strip()), text.strip().split("\n")))


def get_product_of_n_most_common_numbers(numbers: Sequence[int], n: int = 3) -> int:
    counter = Counter(numbers)
    return math.prod([num for num, _ in counter.most_common(n)])


def get_product_of_n_most_scarce_numbers(numbers: Sequence[int], n: int = 3) -> int:
    counter = Counter(numbers)
    return math.prod([num for num, _ in counter.most_common()[-n:]])


if __name__ == "__main__":
    with open("../inputs/01.txt", "r") as fh:
        in_text = fh.read()

    increments_list = parse_input(in_text)

    # PART 1
    start = time.perf_counter()
    res = get_product_of_n_most_common_numbers(increments_list)
    end = time.perf_counter()
    print(f"Part 1 Result: {res}. Took {(end - start) * 1000:.2f} ms.")

    # PART 2
    start = time.perf_counter()
    res = get_product_of_n_most_scarce_numbers(increments_list)
    end = time.perf_counter()
    print(f"Part 2 Result: {res}. Took {(end - start) * 1000:.2f} ms.")
