#!/usr/bin/env python3
"""Tiny stdlib PSI check mirroring src/utils/psi.py behavior."""

import math


def percentile(values: list[float], pct: float) -> float:
    values = sorted(values)
    idx = (len(values) - 1) * pct / 100
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return values[lo]
    return values[lo] + (values[hi] - values[lo]) * (idx - lo)


def hist(values: list[float], breaks: list[float]) -> list[int]:
    counts = [0] * (len(breaks) - 1)
    for value in values:
        for i in range(len(counts)):
            left, right = breaks[i], breaks[i + 1]
            if (left <= value < right) or (i == len(counts) - 1 and left <= value <= right):
                counts[i] += 1
                break
    return counts


def psi(expected: list[float], actual: list[float], bins: int = 10) -> float:
    breaks = [percentile(expected, i * 100 / bins) for i in range(bins + 1)]
    if len(set(breaks)) != len(breaks):
        raise ValueError("duplicate bin edges")
    expected_counts = hist(expected, breaks)
    actual_counts = hist(actual, breaks)
    total_expected = len(expected)
    total_actual = len(actual)
    value = 0.0
    for exp_count, act_count in zip(expected_counts, actual_counts):
        exp = exp_count / total_expected or 0.0001
        act = act_count / total_actual or 0.0001
        value += (act - exp) * math.log(act / exp)
    return value


def main() -> None:
    checks = {
        "same": ([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]),
        "shift": ([1, 2, 3, 4, 5], [10, 11, 12, 13, 14]),
        "constant": ([1, 1, 1, 1], [1, 1, 1, 1]),
    }
    for name, (expected, actual) in checks.items():
        try:
            print(name, round(psi(expected, actual), 6))
        except Exception as exc:
            print(name, type(exc).__name__, str(exc))


if __name__ == "__main__":
    main()
