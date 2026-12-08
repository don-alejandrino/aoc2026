import math
import re
import time

EXAMPLE = """
Seed: abcde
Password start: 60
Password length: 8
"""


def parse_input(
    text: str,
) -> tuple[str, int, int]:
    seed = re.search(r"Seed: ([a-z]+)", text)
    pw_start = re.search(r"Password start: (\d+)", text)
    pw_length = re.search(r"Password length: (\d+)", text)

    if seed is None or pw_start is None or pw_length is None:
        raise ValueError("Input text is not in the expected format.")

    return seed.group(1), int(pw_start.group(1)), int(pw_length.group(1))


def get_password_brute_force(seed: str, pw_start: int, pw_length: int) -> str:
    target_str_len = pw_start + pw_length
    # The length `l` of the password string after `n` iterations is given by the
    # relation `l = l_0 + ∑_{k=1}^{n} k = l_0 + (n * (n + 1) / 2)`, where `l_0` is the
    # initial seed length. This can be solved for `n`.
    n_iter = math.ceil((-1 + math.sqrt(1 + 8 * (target_str_len - len(seed)))) / 2)
    # For clarity, we count the iterations starting from 1, so that the above formula
    # can be applied directly.
    for i in range(1, n_iter + 1):
        seed += seed[(i - 1) : 2 * i - 1][::-1]

    # `pw_start` is 1-indexed, so we need to subtract 1.
    return seed[pw_start - 1 : pw_start - 1 + pw_length]


def get_password(seed: str, pw_start: int, pw_length: int) -> str:
    """
    Instead of generating the entire string and then picking the password from it, we
    compute the password directly by backtracking each character's position in the final
    string to its corresponding position in the seed.
    """
    password_chars = []

    # `pw_start` is 1-indexed, so we need to subtract 1.
    for i in range(pw_start - 1, pw_start - 1 + pw_length):
        # Find out to which position in the original seed "cell" the position `i` in the
        # final string corresponds. For this, we basically reverse the instructions of
        # the string generation process.
        current_index = i
        while current_index >= len(seed):
            # 1) Find the number of iterations `n` required to generate the string up to
            #    the current index. For details on how this formula is derived, see
            #    `get_password_brute_force`.
            n = math.ceil(
                (-1 + math.sqrt(1 + 8 * ((current_index + 1) - len(seed)))) / 2
            )

            # 2) Find to which position in the string increment at step `n` the current
            #    index corresponds. For this, we make use of the fact that the string at
            #    step `n - 1` is known to have length `len(seed) + (n * (n - 1) / 2)`.
            current_index = current_index - len(seed) - (n * (n - 1) // 2)

            # 3) Finally, to get the corresponding position in the next earlier
            #    generation cell, subtract the value from Step 2 from the right edge of
            #    the increment window, which is at position `2 * n - 2` for step `n`.
            current_index = 2 * n - 2 - current_index

            # 4) Repeat mapping the position onto earlier generations cells until we
            #    reach a position in the original seed.

        password_chars.append(seed[current_index])

    return "".join(password_chars)


if __name__ == "__main__":
    with open("../inputs/08.txt", "r") as fh:
        in_text = fh.read()

    password_seed, password_start, password_length = parse_input(in_text)

    # PART 1
    start = time.perf_counter()
    res = get_password_brute_force(password_seed, password_start, password_length)
    end = time.perf_counter()
    print(f"Part 1 Result: {res}. Took {(end - start) * 1000:.2f} ms.")

    # PART 2
    start = time.perf_counter()
    res = get_password(password_seed, password_start + 100000000000000, password_length)
    end = time.perf_counter()
    print(f"Part 2 Result: {res}. Took {(end - start) * 1000:.2f} ms.")
