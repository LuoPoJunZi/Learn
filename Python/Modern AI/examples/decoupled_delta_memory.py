"""Demonstrate a single-head decoupled erase/write recurrence (no training)."""

from __future__ import annotations

import math

Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]


def read(state: Matrix, query: Vector) -> Vector:
    """Read one value vector by projecting the state along a query."""
    return tuple(
        math.fsum(weight * cell for weight, cell in zip(query, column, strict=True))
        for column in zip(*state, strict=True)
    )


def update(
    state: Matrix,
    key: Vector,
    value: Vector,
    *,
    decay: Vector,
    erase: Vector,
    write: Vector,
) -> Matrix:
    """Apply decay, then subtract and add rank-one updates along the same key."""
    if not state or not state[0] or any(len(row) != len(state[0]) for row in state):
        raise ValueError("State must be a nonempty rectangular matrix")
    if not len(state) == len(key) == len(decay) == len(erase):
        raise ValueError("Key, decay, and erase must match the state rows")
    if not len(state[0]) == len(value) == len(write):
        raise ValueError("Value and write must match the state columns")
    if any(not 0 <= gate <= 1 for gate in decay + erase + write):
        raise ValueError("This example uses gates in [0, 1]")
    if not math.isclose(math.hypot(*key), 1.0, rel_tol=1e-9):
        raise ValueError("Key must have unit length")

    decayed = tuple(
        tuple(factor * item for item in row)
        for factor, row in zip(decay, state)
    )
    erase_key = tuple(gate * coordinate for gate, coordinate in zip(erase, key))
    erased_value = read(decayed, erase_key)
    written_value = tuple(gate * item for gate, item in zip(write, value))
    return tuple(
        tuple(cell + coordinate * (new - old)
              for cell, new, old in zip(row, written_value, erased_value))
        for coordinate, row in zip(key, decayed)
    )


def main() -> None:
    key_a, key_b = (1.0, 0.0), (0.0, 1.0)
    current = ((3.0, 5.0), (7.0, 11.0))
    full = (1.0, 1.0)
    off = (0.0, 0.0)
    incoming = (2.0, 8.0)

    cleared = update(current, key_a, incoming, decay=full, erase=full, write=off)
    selective = update(
        current, key_a, incoming, decay=full, erase=full, write=(1.0, 0.0),
    )
    decayed = update(current, key_a, incoming, decay=(0.5, 1.0), erase=off, write=off)
    tied = update(
        current, key_a, incoming, decay=full, erase=(0.5, 0.5), write=(0.5, 0.5),
    )

    print("Scenario                         Read A        Read B")
    for name, state in (
        ("Original", current),
        ("Erase A only", cleared),
        ("Erase A, write first value", selective),
        ("Decay first key channel only", decayed),
        ("Tied scalar gate, beta = 0.5", tied),
    ):
        print(f"{name:32} {str(read(state, key_a)):13} {read(state, key_b)}")

    assert read(cleared, key_a) == (0.0, 0.0)
    assert read(selective, key_a) == (2.0, 0.0)
    assert read(decayed, key_a) == (1.5, 2.5)
    assert read(tied, key_a) == (2.5, 6.5)
    assert all(read(state, key_b) == read(current, key_b)
               for state in (cleared, selective, decayed, tied))

    mixed_key = (0.6, 0.8)
    mixed = update(current, mixed_key, incoming, decay=full, erase=full, write=off)
    print(f"Erase mixed key: read mixed = {read(mixed, mixed_key)}, read B = {read(mixed, key_b)}")
    assert all(abs(item) < 1e-12 for item in read(mixed, mixed_key))
    assert read(mixed, key_b) != read(current, key_b)

    partial = update(current, mixed_key, incoming, decay=full, erase=(1.0, 0.0), write=off)
    partial_read = read(partial, mixed_key)
    print(f"Erase using first key channel: read mixed = {partial_read}")
    assert all(math.isclose(actual, expected, abs_tol=1e-12)
               for actual, expected in zip(partial_read, (5.6, 8.8), strict=True))


if __name__ == "__main__":
    main()
