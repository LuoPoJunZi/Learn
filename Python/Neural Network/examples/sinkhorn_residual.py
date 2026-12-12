"""Isolate the residual mixing matrix in manifold-constrained hyper-connections."""

from math import exp, isfinite


def normalize_rows(matrix):
    result = []
    for row in matrix:
        total = sum(row)
        if total == 0:
            raise ValueError("A row or column rounded to zero. Reduce the score spread.")
        result.append([x / total for x in row])
    return result


def sinkhorn(logits, rounds):
    """Return row softmax (0 rounds) or alternating column/row normalization."""
    n = len(logits)
    if not n or any(len(row) != n for row in logits):
        raise ValueError("Expected a nonempty square score matrix.")
    if type(rounds) is not int or rounds < 0:
        raise ValueError("Rounds must be a nonnegative integer.")
    weights = []
    for row in logits:
        # Subtracting a row constant leaves the first row normalization unchanged.
        peak = max(row)
        values = [exp(x - peak) for x in row]
        if not all(isfinite(x) and x > 0 for x in values):
            raise ValueError("Use finite scores with a smaller spread.")
        weights.append(values)
    weights = normalize_rows(weights)
    for _ in range(rounds):
        columns = normalize_rows(zip(*weights))
        weights = normalize_rows(zip(*columns))
    return weights


def mix(weights, streams):
    if len(streams) != len(weights) or any(len(row) != len(streams) for row in weights):
        raise ValueError("Expected one input and output per stream.")
    return [sum(w * x for w, x in zip(row, streams)) for row in weights]


def main():
    logits = [[3, 0, 0], [2, 1, 0], [1, 0, 1]]
    initial = [9, 3, 0]
    print("Input:", initial, "total:", sum(initial))
    for rounds in (0, 1, 20):
        weights = sinkhorn(logits, rounds)
        column_sums = [round(sum(col), 5) for col in zip(*weights)]
        first = mix(weights, initial)
        streams = first
        for _ in range(9):
            streams = mix(weights, streams)
        print(f"rounds={rounds:2}  column sums={column_sums}")
        print(f"  total after 1 layer: {sum(first):.5f}; after 10: {sum(streams):.5f}")


if __name__ == "__main__":
    main()
