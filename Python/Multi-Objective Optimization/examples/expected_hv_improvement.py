"""Rank two-objective candidates by expected new area in a discrete toy model."""

from __future__ import annotations

import math

Point = tuple[float, float]
Outcome = tuple[float, Point]


def hypervolume(points: list[Point], reference: Point) -> float:
    """Measure the union of rectangles to a fixed reference (both goals minimize)."""
    if not all(math.isfinite(value) for value in reference):
        raise ValueError("Reference coordinates must be finite")
    right_edge, best_y = reference
    strips = []
    for x, y in sorted(points):
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("Objective values must be finite")
        if x < right_edge and y < best_y:
            strips.append((right_edge - x) * (best_y - y))
            best_y = y
    return math.fsum(strips)


def expected_improvement(
    observed: list[Point], outcomes: list[Outcome], reference: Point,
) -> float:
    """Average hypervolume gains over finite predicted outcomes for one candidate."""
    if not outcomes or any(not 0 <= probability <= 1 for probability, _ in outcomes):
        raise ValueError("Outcomes must have probabilities in [0, 1]")
    if not math.isclose(math.fsum(probability for probability, _ in outcomes), 1.0):
        raise ValueError("Outcome probabilities must sum to one")
    baseline = hypervolume(observed, reference)
    return math.fsum(
        probability * max(0.0, hypervolume([*observed, point], reference) - baseline)
        for probability, point in outcomes
    )


def main() -> None:
    observed = [(2.0, 5.0), (5.0, 2.0)]
    reference = (8.0, 8.0)
    candidates = {
        "A": [(1.0, (3.0, 3.0))],
        "B": [(0.25, (1.0, 1.0)), (0.75, (7.0, 7.0))],
    }
    baseline = hypervolume(observed, reference)
    print(f"Observed hypervolume: {baseline:g}, reference: {reference}")
    expected = {}
    mean_only = {}
    for label, outcomes in candidates.items():
        mean_point = tuple(
            math.fsum(probability * point[axis] for probability, point in outcomes)
            for axis in range(2)
        )
        expected[label] = expected_improvement(observed, outcomes, reference)
        mean_only[label] = hypervolume([*observed, mean_point], reference) - baseline
        print(f"{label}: predicted mean {mean_point}, gain at mean {mean_only[label]:g}, "
              f"expected gain {expected[label]:g}")
    print(f"Select {max(expected, key=expected.__getitem__)} by expected gain.")

    assert hypervolume([], reference) == 0
    assert hypervolume([*observed, (2.0, 5.0), (7.0, 7.0)], reference) == 27
    assert hypervolume([*observed, (9.0, 0.0), (0.0, 8.0)], reference) == 27
    assert expected == {"A": 4.0, "B": 5.5}
    assert mean_only == {"A": 4.0, "B": 0.0}


if __name__ == "__main__":
    main()
