import time

EXAMPLE = """
rgbrgbrgbr
?rv
o??v???y
??bg?v??
??b?????
???
"""
COLORS = "roygbv"


def parse_input(text: str) -> list[str]:
    return [s.strip() for s in text.strip().split("\n")]


def get_min_length_of_core_instruction(barcode: str) -> int:
    n_stripes = len(barcode)
    for periodicity in range(1, n_stripes + 1):
        for i in range(periodicity):
            # Check if all characters at positions i, i + periodicity,
            # i + 2 * periodicity, ... are the same (ignoring the wildcard "?",
            # since it can take any color). If they are not, then the barcode can't be
            # periodic with the current periodicity, and we try the next larger
            # periodicity.
            distinct_chars = set(barcode[i::periodicity]) - {"?"}
            if len(distinct_chars) > 1:
                break
        else:
            # If we didn't break the inner loop, i.e., all characters at positions i,
            # i + periodicity, i + 2 * periodicity, ... are the same
            # ∀ i ∈ [0, periodicity), still ignoring "?", then the barcode is periodic
            # with the current periodicity and we can return .
            return periodicity

    return n_stripes


def sum_min_lengths_of_core_instructions(barcodes_list: list[str]) -> int:
    total_length = 0
    for barcode in barcodes_list:
        total_length += get_min_length_of_core_instruction(barcode)
    return total_length


if __name__ == "__main__":
    with open("../inputs/04.txt", "r") as fh:
        in_text = fh.read()

    barcodes = parse_input(in_text)

    # PART 1
    start = time.perf_counter()
    res = sum_min_lengths_of_core_instructions(barcodes)
    end = time.perf_counter()
    print(f"Part 1 Result: {res}. Took {(end - start) * 1000:.2f} ms.")

    # PART 2
    start = time.perf_counter()
    res = get_min_length_of_core_instruction("".join(barcodes))
    end = time.perf_counter()
    print(f"Part 2 Result: {res}. Took {(end - start) * 1000:.2f} ms.")
