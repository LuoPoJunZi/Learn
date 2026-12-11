"""Inspect a lazy Polars query over the bundled sales CSV and verify its result."""

from __future__ import annotations

import argparse
from pathlib import Path


DATA = Path(__file__).resolve().with_name("sales.csv")
MAX_QUANTITY = 2**63 - 1


def sales_summary(frame, pl, min_quantity: int):
    """Apply the same expressions to an eager DataFrame or a lazy LazyFrame."""
    return (
        frame.filter(pl.col("quantity") >= pl.lit(min_quantity, dtype=pl.Int64))
        .select("category", "quantity", "unit_price_cents")
        .group_by("category")
        .agg(
            pl.col("quantity").sum().alias("units"),
            (pl.col("quantity") * pl.col("unit_price_cents")).sum().alias("revenue_cents"),
        )
        .sort(["revenue_cents", "category"], descending=[True, False])
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-quantity", type=int, default=2, help="minimum units per order")
    args = parser.parse_args()
    if not 1 <= args.min_quantity <= MAX_QUANTITY:
        parser.error(f"--min-quantity must be between 1 and {MAX_QUANTITY}")

    try:
        import polars as pl
    except ModuleNotFoundError as exc:
        if exc.name != "polars":
            raise
        parser.exit(2, "Install Polars; see POLARS_LAZY_QUERY_GUIDE.md.\n")

    schema = {
        "order_id": pl.Int64,
        "category": pl.String,
        "quantity": pl.Int64,
        "unit_price_cents": pl.Int64,
    }
    query = sales_summary(pl.scan_csv(DATA, schema=schema), pl, args.min_quantity)
    print(f"Polars: {pl.__version__}; minimum units per order: {args.min_quantity}")
    print("\nUnoptimized plan")
    print(query.explain(optimized=False))
    print("\nOptimized plan")
    print(query.explain())

    result = query.collect()
    eager = sales_summary(pl.read_csv(DATA, schema=schema), pl, args.min_quantity)
    if not result.equals(eager):
        raise RuntimeError("Lazy and eager results differ.")
    print("\ncategory, units, revenue_cents")
    for row in result.iter_rows():
        print(*row, sep=", ")
    print("Lazy and eager results agree.")


if __name__ == "__main__":
    main()
