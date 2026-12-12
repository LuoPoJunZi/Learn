"""Offline checks for learning examples and optional DuckDB integration."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType


ROOT = Path(__file__).resolve().parents[3]


def load_example(name: str, relative_path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


evaluation = load_example("agent_evaluation", "Python/Modern AI/examples/agent_evaluation.py")
migration = load_example("migration_checks", "Python/Modern Python/migration_checks.py")
sales = load_example("duckdb_sales", "Python/Data Analysis/duckdb_sales.py")
forecast = load_example(
    "quantile_forecast_score", "Python/Data Analysis/quantile_forecast_score.py"
)
retrieval = load_example("late_interaction", "Python/Modern AI/examples/late_interaction.py")
residual = load_example("sinkhorn_residual", "Python/Neural Network/examples/sinkhorn_residual.py")


class NumericalExampleTests(unittest.TestCase):
    def test_forecast_width_changes_score_at_equal_coverage(self) -> None:
        actuals = [8, 10, 12, 10]
        medium = forecast.evaluate(actuals, [(8, 10, 12)] * 4)
        wide = forecast.evaluate(actuals, [(4, 10, 16)] * 4)
        self.assertEqual(medium[:2], (1, 1))
        self.assertEqual(wide[:2], medium[:2])
        self.assertAlmostEqual(medium[2], 0.06)
        self.assertGreater(wide[2], medium[2])
        self.assertAlmostEqual(forecast.quantile_loss(12, 8, 0.9), 7.2)

    def test_invalid_forecasts(self) -> None:
        for actuals, rows in [([0], [(0, 0, 1)]), ([1], [(2, 1, 3)]), ([1], [])]:
            with self.assertRaises(ValueError):
                forecast.evaluate(actuals, rows)

    def test_pooling_per_token(self) -> None:
        query = [(1, 0), (0, 1)]
        doc = [(1, 0), (3, 4)]
        self.assertEqual(retrieval.token_scores(query, doc, 1), [1, 0.8])
        self.assertEqual(retrieval.token_scores(query, doc, 2), [0.8, 0.4])
        for k in (0, 1.5, 3):
            with self.assertRaises(ValueError):
                retrieval.token_scores(query, doc, k)
        for vector in [(0, 0), (float("nan"), 1), (float("inf"), 1)]:
            with self.assertRaises(ValueError):
                retrieval.cosine(vector, (0, 1))

    def test_sinkhorn_rejects_invalid_rounds_and_underflow(self) -> None:
        for rounds in (-1, 1.5):
            with self.assertRaises(ValueError):
                residual.sinkhorn([[0]], rounds)
        # exp(-745) can round to zero when divided by the row sum.
        with self.assertRaises(ValueError):
            residual.sinkhorn([[0, 0, -745]] * 3, 1)

    def test_sinkhorn_preserves_the_sum_not_each_input(self) -> None:
        scores = [[3, 0, 0], [2, 1, 0], [1, 0, 1]]
        inputs = [9, 3, 0]
        baseline = residual.mix(residual.sinkhorn(scores, 0), inputs)
        self.assertGreater(sum(baseline), sum(inputs))
        weights = residual.sinkhorn(scores, 20)
        for axis in (weights, zip(*weights)):
            for row in axis:
                self.assertAlmostEqual(sum(row), 1.0)
        output = residual.mix(weights, inputs)
        self.assertNotEqual(output, inputs)
        self.assertAlmostEqual(sum(output), sum(inputs))


class EvaluationTests(unittest.TestCase):
    def test_fixture_metrics_separate_answer_and_task_success(self) -> None:
        cases, baseline, candidate = evaluation.fixtures()
        first = evaluation.evaluate(cases, baseline)
        second = evaluation.evaluate(cases, candidate)
        self.assertEqual(first["answer_exact_match"], 1.0)
        self.assertAlmostEqual(first["task_success_rate"], 2 / 3)
        self.assertEqual(second["task_success_rate"], 1.0)
        self.assertEqual(first["failed_tool_calls"], 1)
        self.assertEqual(first["tool_error_rate"], 0.5)

    def test_missing_required_tool_and_budget(self) -> None:
        case = evaluation.Case("a", "4", ("calculator",), max_calls=1)
        for events in [(), (evaluation.ToolEvent("calculator", True),) * 2]:
            run = evaluation.Run("a", "4", events, 0)
            self.assertEqual(evaluation.evaluate([case], [run])["task_success_rate"], 0)

    def test_runtime_error_and_wrong_answer(self) -> None:
        case = evaluation.Case("a", "4")
        for run in [evaluation.Run("a", "4", (), 1, "timeout"),
                    evaluation.Run("a", "5", (), 1)]:
            self.assertEqual(evaluation.evaluate([case], [run])["answer_exact_match"], 0)

    def test_missing_extra_and_duplicate_runs_are_not_silent(self) -> None:
        case = evaluation.Case("a", "4")
        run = evaluation.Run("a", "4", (), 1)
        for cases, runs in [([], []), ([case], []), ([case], [run, run]),
                            ([case, case], [run]),
                            ([case], [evaluation.Run("b", "4", (), 1)])]:
            with self.assertRaises(ValueError):
                evaluation.evaluate(cases, runs)

    def test_invalid_latency_and_budget(self) -> None:
        for latency in [-1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                evaluation.evaluate([evaluation.Case("a", "4")],
                                    [evaluation.Run("a", "4", (), latency)])
        with self.assertRaises(ValueError):
            evaluation.evaluate([evaluation.Case("a", "4", max_calls=-1)],
                                [evaluation.Run("a", "4", (), 1)])

    def test_no_tool_calls_and_whitespace(self) -> None:
        result = evaluation.evaluate([evaluation.Case("a", "4")],
                                     [evaluation.Run("a", " 4\n", (), 0)])
        self.assertEqual(result["task_success_rate"], 1.0)
        self.assertEqual(result["tool_calls"], 0)
        self.assertEqual(result["tool_error_rate"], 0)


class MigrationTests(unittest.TestCase):
    def test_omitted_none_and_falsy_values_are_distinct(self) -> None:
        self.assertEqual(migration.describe_update(), "keep current value")
        self.assertEqual(migration.describe_update(None), "clear current value")
        self.assertEqual(migration.describe_update(0), "set value: 0")
        self.assertEqual(migration.describe_update(""), "set value: ")


@unittest.skipUnless(importlib.util.find_spec("duckdb"), "optional DuckDB is not installed")
class DuckDBTests(unittest.TestCase):
    def setUp(self) -> None:
        import duckdb

        self.connection = duckdb.connect(":memory:")
        self.addCleanup(self.connection.close)
        sales.load_sales(self.connection)

    def test_summary_and_filter(self) -> None:
        self.assertEqual(sales.summary(self.connection), [
            ("courses", 3, 19700), ("books", 3, 11500), ("tools", 3, 3600),
        ])
        self.assertEqual(sales.summary(self.connection, 4), [])
        self.assertEqual(sales.summary(self.connection, 2)[0], ("courses", 2, 9800))

    def test_parquet_roundtrip_in_temporary_directory(self) -> None:
        size, restored = sales.parquet_roundtrip(self.connection)
        self.assertGreater(size, 0)
        self.assertEqual(restored, sales.summary(self.connection))

    def test_invalid_threshold(self) -> None:
        for threshold in [0, -1, True, "1 OR 1=1"]:
            with self.assertRaises(ValueError):
                sales.summary(self.connection, threshold)


if __name__ == "__main__":
    unittest.main()
