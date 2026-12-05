"""Record and summarize benchmark timings."""

import math
from statistics import median
from time import perf_counter_ns


def time_call(operation, /, *args, **kwargs):
    start = perf_counter_ns()
    result = operation(*args, **kwargs)
    return result, perf_counter_ns() - start


def scheduled_samples(samples, rounds, *, warmups: int = 1):
    """Yield each scheduled label and the list for its validated duration."""
    for index, order in enumerate(rounds):
        for label in order:
            yield label, [] if index < warmups else samples[label]


def p95_ms(times: list[int]) -> float:
    return sorted(times)[math.ceil(.95 * len(times)) - 1] / 1e6


def summarize(times: list[int]) -> dict:
    return {"p50_ms": median(times) / 1e6, "p95_ms": p95_ms(times), "ns": times}
