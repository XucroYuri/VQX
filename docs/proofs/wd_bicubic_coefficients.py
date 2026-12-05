"""Verify Pillow's signed 8-bit bicubic saturation for steps 2–64.

The assertions use exact arithmetic. They enumerate integer edge layouts and
bound fractional coefficients, including floating-point error before rounding.
Run with Python 3.11+ without -O. See docs/invariants.md for the assumptions.
"""

from fractions import Fraction
from itertools import product


UNIT = 1 << 22
BIAS = UNIT // 2


def numerator(distance: int, denominator: int) -> int:
    """Catmull–Rom evaluated at m/d, represented over 2*d**3."""
    m, d = distance, denominator
    if m < d:
        return 2 * d**3 - 5 * d * m**2 + 3 * m**3
    if m < 2 * d:
        return -(m - d) * (m - 2 * d) ** 2
    return 0


def verify_fractional_saturation() -> None:
    """Bound full-source clipped tap sets at scales 2–64 and side <=2**24."""
    # In the central cell there are at least floor(step) taps of weight >= 9/16.
    # Each negative lobe has <= floor(step)+1 taps, of magnitude <= 2/27.
    # Two such lobes contribute at most 3*floor(step) taps when step >= 2.
    positive_per_cell, negative_per_cell = Fraction(9, 16), 3 * Fraction(2, 27)
    normalizer_per_cell = positive_per_cell - negative_per_cell
    negative_mass = negative_per_cell / normalizer_per_cell
    positive_mass = 1 + negative_mass
    l1_mass = positive_mass + negative_mass

    # For the full source box, bound non-dyadic scale and center errors too.
    # The source side is <=2**24. Division and multiplication give a center
    # error <3*u*side. Two distance operations near a tap use at most 130*u
    # each. The reciprocal and final product add fewer than 16*u at |r|<=2.
    u = Fraction(1, 2**53)
    scaled_distance_error = (3 * u * 2**24 + 2 * 130 * u) / 2 + 16 * u
    raw_error = Fraction(1, 2**26)
    assert 2 * scaled_distance_error + 5 * 4 * 16 * u < raw_error
    taps = 4 * 64 + 1
    gamma = taps * u / (1 - taps * u)
    normalizer = 2 * normalizer_per_cell
    relative_tap_error = taps * raw_error / normalizer
    computed_l1 = l1_mass + relative_tap_error
    relative_sum_error = relative_tap_error + gamma * computed_l1
    worst_division = (1 + u) / (1 - relative_sum_error)

    # Signed rounding has an allowance for binary64's addition of half a unit.
    per_tap_rounding = Fraction(1, 2) + 4 * UNIT * u
    rounding = taps * per_tap_rounding
    negative = UNIT * (negative_mass + relative_tap_error) * worst_division + rounding
    positive = UNIT * (positive_mass + relative_tap_error) * worst_division + rounding
    lower, upper = BIAS - 255 * negative, BIAS + 255 * positive
    assert -(1 << 31) <= lower <= upper < 1 << 31
    assert -640 <= lower // UNIT <= upper // UNIT < 640

    # A tap with exact weight <= 0 cannot become a positive integer weight.
    assert UNIT * raw_error * worst_division / normalizer < 1 - per_tap_rounding
    # The computed denominator and quotient add only summation/division error
    # to the *signed* sum, since the raw tap errors affect both numerator and
    # denominator. Uniform white therefore still lands in the 255 bin.
    sum_error = UNIT * (gamma + u) * computed_l1 / (1 - relative_sum_error) + rounding
    assert 255 * sum_error < BIAS
    print("Fractional steps 2–64: saturation and accumulation bounds passed.")


def verify() -> None:
    profiles = taps = 0
    min_normalizer_per_step = Fraction(1)
    max_l1 = Fraction(0)
    min_half_gap = Fraction(1, 2)
    for step, left, right in product(range(2, 65), range(3), range(3)):
        # At least two complete cells beyond a sample put the image boundary
        # outside its two-step support. One representative then suffices.
        side = (left + 1 + right) * step
        center = (2 * left + 1) * step
        start = max(0, (center - 4 * step + 1) // 2)
        stop = min(side, (center + 4 * step + 1) // 2)
        distances = [abs(2 * column + 1 - center) for column in range(start, stop)]
        d = 2 * step
        weights = [numerator(m, d) for m in distances]
        total = sum(weights)
        assert total > 0 and len(weights) <= 4 * step
        min_normalizer_per_step = min(min_normalizer_per_step, Fraction(total, 2 * d**3 * step))
        max_l1 = max(max_l1, Fraction(sum(map(abs, weights)), total))

        coefficients = []
        for m, weight in zip(distances, weights, strict=True):
            scaled = abs(weight) * UNIT
            magnitude = (2 * scaled + total) // (2 * total)
            coefficient = -magnitude if weight < 0 else magnitude
            coefficients.append(coefficient)
            if m >= d:
                assert coefficient <= 0
            gap = Fraction(abs(2 * (scaled % total) - total), 2 * total)
            min_half_gap = min(min_half_gap, gap)

        # Bound every partial sum, independent of traversal order and pixels.
        lower = BIAS + 255 * sum(min(0, q) for q in coefficients)
        upper = BIAS + 255 * sum(max(0, q) for q in coefficients)
        assert -(1 << 31) <= lower <= upper < 1 << 31
        assert -640 <= lower // UNIT <= upper // UNIT < 640
        assert (BIAS + 255 * sum(coefficients)) // UNIT == 255
        profiles += 1
        taps += len(coefficients)

    # Ordinary IEEE binary64, round-to-nearest. Integer boxes up to 2**24
    # give exact half-integer distances before division by step. Coordinate
    # error is <5u. Both cubic pieces are 2-Lipschitz. Horner intermediates
    # have magnitude <=16, with at most five rounded operations and <=4x
    # amplification, yielding a per-tap absolute error <2**-42.
    u = Fraction(1, 2**53)
    raw_error = Fraction(1, 2**42)
    assert 2 * 5 * u + 5 * 4 * 16 * u < raw_error
    gamma = (256 * u) / (1 - 256 * u)
    tap_error = 4 * raw_error / min_normalizer_per_step
    relative_sum_error = tap_error + gamma * (max_l1 + tap_error)
    assert relative_sum_error < Fraction(1, 2**39)
    assert 2 * min_normalizer_per_step > 1  # Every unscaled normalizer exceeds 1.
    # |kernel| <= 1. Bound division, power-of-two scaling, and addition of
    # the half-unit rounding bias before truncation to a signed integer.
    division_error = (raw_error + relative_sum_error) / (1 - relative_sum_error) + 2 * u
    rounding_error = UNIT * division_error + 2 * UNIT * u
    assert rounding_error < Fraction(1, 2**16) < min_half_gap
    assert (profiles, taps) == (567, 49896)
    print(f"{profiles} coefficient profiles, {taps} taps. Minimum half-unit separation {min_half_gap}.")


if __name__ == "__main__":
    verify()
    verify_fractional_saturation()
