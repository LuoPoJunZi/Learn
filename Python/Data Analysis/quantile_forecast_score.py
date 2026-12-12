"""Compare three demand forecasts with the same median, using only Python."""

from math import isfinite

LEVELS = (0.1, 0.5, 0.9)


def quantile_loss(actual, predicted, q):
    """Twice the pinball loss: at q=0.5 this is the absolute error."""
    error = actual - predicted
    return 2 * (q if error >= 0 else 1 - q) * abs(error)


def evaluate(actuals, forecasts):
    """Each forecast row gives (P10, P50, P90) for one day."""
    if not actuals or len(actuals) != len(forecasts):
        raise ValueError("Provide one forecast per day and at least one day.")
    if not all(isfinite(y) for y in actuals):
        raise ValueError("Actuals must be finite.")
    scale = sum(abs(y) for y in actuals)
    if scale == 0:
        raise ValueError("WQL is undefined for all-zero actuals.")

    losses = [0.0] * len(LEVELS)
    hits = 0
    for y, row in zip(actuals, forecasts):
        low, median, high = row
        if not all(isfinite(x) for x in row) or not low <= median <= high:
            raise ValueError("Expected finite P10 <= P50 <= P90.")
        hits += int(low <= y <= high)
        for i, q in enumerate(LEVELS):
            losses[i] += quantile_loss(y, row[i], q)

    median_mae = losses[1] / len(actuals)
    coverage = hits / len(actuals)
    wql = sum(losses) / len(LEVELS) / scale
    return median_mae, coverage, wql


def main():
    actuals = [8, 10, 12, 10]
    print("forecast  median_MAE  coverage     WQL")
    for label, width in [("narrow", 1), ("medium", 2), ("wide", 6)]:
        forecasts = [(10 - width, 10, 10 + width)] * len(actuals)
        mae, coverage, wql = evaluate(actuals, forecasts)
        print(f"{label:8}  {mae:10.2f}  {coverage:8.0%}  {wql:.4f}")


if __name__ == "__main__":
    main()
