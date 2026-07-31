"""Tests for production-grade evaluation metrics and dataset loading."""
from __future__ import annotations

import json
import os
import tempfile
import unittest

from backend.monitoring.evaluation import (
    EvaluationExample,
    component_accuracy,
    compute_evaluation_metrics,
    extract_sql_components,
    load_evaluation_dataset,
    normalize_sql,
    result_set_accuracy,
    token_f1_score,
)


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

class TestLoadEvaluationDataset(unittest.TestCase):
    def test_loads_minimal_dataset(self):
        data = [
            {"id": "q1", "question": "Show top 5 products", "expected_sql": "SELECT * FROM products LIMIT 5"},
            {"id": "q2", "question": "Show customers by state", "expected_sql": "SELECT customer_state, COUNT(*) FROM customers GROUP BY customer_state"},
        ]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(data, f)
            path = f.name
        try:
            examples = load_evaluation_dataset(path)
            self.assertEqual(len(examples), 2)
            self.assertIsInstance(examples[0], EvaluationExample)
            self.assertEqual(examples[0].question, "Show top 5 products")
        finally:
            os.unlink(path)

    def test_loads_optional_fields(self):
        data = [{"id": "q1", "question": "q", "expected_sql": "SELECT 1", "category": "simple", "difficulty": "easy", "tags": ["a", "b"]}]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(data, f)
            path = f.name
        try:
            examples = load_evaluation_dataset(path)
            self.assertEqual(examples[0].category, "simple")
            self.assertEqual(examples[0].difficulty, "easy")
            self.assertEqual(examples[0].tags, ("a", "b"))
        finally:
            os.unlink(path)

    def test_real_dataset_has_minimum_examples(self):
        """The bundled evaluation dataset must have at least 25 examples."""
        from pathlib import Path
        dataset_path = Path(__file__).parent.parent / "data" / "evaluation_dataset.json"
        if not dataset_path.exists():
            self.skipTest("evaluation_dataset.json not found")
        examples = load_evaluation_dataset(dataset_path)
        self.assertGreaterEqual(len(examples), 25, "Dataset should have at least 25 examples")

    def test_real_dataset_covers_required_categories(self):
        """The bundled dataset must include examples for core SQL categories."""
        from pathlib import Path
        dataset_path = Path(__file__).parent.parent / "data" / "evaluation_dataset.json"
        if not dataset_path.exists():
            self.skipTest("evaluation_dataset.json not found")
        examples = load_evaluation_dataset(dataset_path)
        categories = {e.category for e in examples if e.category}
        required = {"simple", "aggregation", "join", "time_series", "subquery", "cte", "window"}
        missing = required - categories
        self.assertFalse(missing, f"Dataset is missing categories: {missing}")


# ---------------------------------------------------------------------------
# SQL normalisation
# ---------------------------------------------------------------------------

class TestNormalizeSql(unittest.TestCase):
    def test_lowercases(self):
        self.assertEqual(normalize_sql("SELECT * FROM Orders"), "select * from orders")

    def test_collapses_whitespace(self):
        self.assertEqual(normalize_sql("SELECT  *  FROM\t orders"), "select * from orders")

    def test_strips_trailing_semicolon(self):
        self.assertEqual(normalize_sql("SELECT 1;"), "select 1")

    def test_empty_string(self):
        self.assertEqual(normalize_sql(""), "")


# ---------------------------------------------------------------------------
# Token F1
# ---------------------------------------------------------------------------

class TestTokenF1Score(unittest.TestCase):
    def test_identical_sql_gives_one(self):
        sql = "SELECT customer_state FROM customers GROUP BY customer_state"
        self.assertAlmostEqual(token_f1_score(sql, sql), 1.0)

    def test_empty_strings_give_one(self):
        self.assertAlmostEqual(token_f1_score("", ""), 1.0)

    def test_completely_different_gives_zero(self):
        score = token_f1_score("SELECT a FROM x", "UPDATE y SET b = 1")
        self.assertLess(score, 0.5)

    def test_partial_overlap(self):
        pred = "SELECT customer_state FROM customers"
        ref = "SELECT customer_state, COUNT(*) FROM customers GROUP BY customer_state"
        score = token_f1_score(pred, ref)
        self.assertGreater(score, 0.3)
        self.assertLess(score, 1.0)

    def test_predicted_empty_reference_nonempty_gives_zero(self):
        self.assertAlmostEqual(token_f1_score("", "SELECT 1"), 0.0)


# ---------------------------------------------------------------------------
# SQL component extraction
# ---------------------------------------------------------------------------

class TestExtractSqlComponents(unittest.TestCase):
    def test_extracts_tables(self):
        sql = "SELECT * FROM orders JOIN customers ON orders.customer_id = customers.customer_id"
        comps = extract_sql_components(sql)
        self.assertIn("orders", comps["tables"])
        self.assertIn("customers", comps["tables"])

    def test_extracts_aggregations(self):
        sql = "SELECT seller_id, SUM(price), COUNT(*), AVG(freight_value) FROM order_items GROUP BY seller_id"
        comps = extract_sql_components(sql)
        self.assertIn("sum", comps["aggregations"])
        self.assertIn("count", comps["aggregations"])
        self.assertIn("avg", comps["aggregations"])

    def test_detects_clauses(self):
        sql = "SELECT x FROM t WHERE x > 1 GROUP BY x HAVING COUNT(*) > 5 ORDER BY x LIMIT 10"
        comps = extract_sql_components(sql)
        self.assertTrue(comps["clauses"]["where"])
        self.assertTrue(comps["clauses"]["group_by"])
        self.assertTrue(comps["clauses"]["having"])
        self.assertTrue(comps["clauses"]["order_by"])
        self.assertTrue(comps["clauses"]["limit"])

    def test_detects_window(self):
        sql = "SELECT id, RANK() OVER (ORDER BY val DESC) FROM t"
        comps = extract_sql_components(sql)
        self.assertTrue(comps["clauses"]["window"])

    def test_detects_cte(self):
        sql = "WITH cte AS (SELECT 1) SELECT * FROM cte"
        comps = extract_sql_components(sql)
        self.assertTrue(comps["clauses"]["cte"])


# ---------------------------------------------------------------------------
# Component accuracy
# ---------------------------------------------------------------------------

class TestComponentAccuracy(unittest.TestCase):
    def test_perfect_match_gives_high_score(self):
        sql = "SELECT seller_id, SUM(price) FROM order_items GROUP BY seller_id ORDER BY SUM(price) DESC LIMIT 10"
        acc = component_accuracy(sql, sql)
        self.assertGreaterEqual(acc["overall"], 0.9)

    def test_wrong_table_lowers_table_recall(self):
        pred = "SELECT customer_id, SUM(price) FROM customers GROUP BY customer_id"
        ref = "SELECT seller_id, SUM(price) FROM order_items GROUP BY seller_id"
        acc = component_accuracy(pred, ref)
        self.assertLess(acc["table_recall"], 0.5)

    def test_missing_aggregation_lowers_recall(self):
        pred = "SELECT seller_id FROM order_items GROUP BY seller_id"
        ref = "SELECT seller_id, SUM(price) FROM order_items GROUP BY seller_id"
        acc = component_accuracy(pred, ref)
        self.assertLess(acc["aggregation_recall"], 1.0)

    def test_returns_all_keys(self):
        acc = component_accuracy("SELECT 1", "SELECT 1")
        for key in ("table_recall", "table_precision", "aggregation_recall", "clause_accuracy", "overall"):
            self.assertIn(key, acc)


# ---------------------------------------------------------------------------
# Result-set accuracy
# ---------------------------------------------------------------------------

class TestResultSetAccuracy(unittest.TestCase):
    def test_identical_rows_give_perfect_score(self):
        rows = [("SP", 1000), ("RJ", 500)]
        m = result_set_accuracy(rows, rows)
        self.assertEqual(m["exact_match"], 1.0)
        self.assertAlmostEqual(m["f1"], 1.0)

    def test_empty_vs_empty_is_perfect(self):
        m = result_set_accuracy([], [])
        self.assertEqual(m["exact_match"], 1.0)

    def test_no_overlap_gives_zero_f1(self):
        m = result_set_accuracy([("SP",)], [("RJ",)])
        self.assertAlmostEqual(m["f1"], 0.0)

    def test_partial_overlap(self):
        pred = [("SP", 100), ("RJ", 50), ("MG", 25)]
        exp = [("SP", 100), ("RJ", 50), ("BA", 10)]
        m = result_set_accuracy(pred, exp)
        self.assertGreater(m["f1"], 0.5)
        self.assertLess(m["f1"], 1.0)
        self.assertEqual(m["exact_match"], 0.0)

    def test_order_independent(self):
        rows_a = [("SP", 1), ("RJ", 2)]
        rows_b = [("RJ", 2), ("SP", 1)]
        m = result_set_accuracy(rows_a, rows_b)
        self.assertEqual(m["exact_match"], 1.0)


# ---------------------------------------------------------------------------
# Aggregate metrics
# ---------------------------------------------------------------------------

class TestComputeEvaluationMetrics(unittest.TestCase):
    def _make_result(self, **kwargs):
        base = {
            "success": True,
            "execution_success": True,
            "exact_match": False,
            "normalized_exact_match": False,
            "latency_seconds": 0.5,
            "repair_attempts": 0,
            "token_f1": 0.8,
            "component_accuracy": {"overall": 0.85},
            "result_set_f1": 0.9,
            "error": None,
            "category": "aggregation",
            "difficulty": "medium",
        }
        base.update(kwargs)
        return base

    def test_empty_returns_zeros(self):
        m = compute_evaluation_metrics([])
        self.assertEqual(m["sample_count"], 0)
        self.assertEqual(m["success_rate"], 0.0)

    def test_success_rate(self):
        results = [
            self._make_result(success=True),
            self._make_result(success=False),
            self._make_result(success=True),
        ]
        m = compute_evaluation_metrics(results)
        self.assertAlmostEqual(m["success_rate"], 2 / 3, places=3)

    def test_exact_match_rate(self):
        results = [
            self._make_result(exact_match=True),
            self._make_result(exact_match=True),
            self._make_result(exact_match=False),
        ]
        m = compute_evaluation_metrics(results)
        self.assertAlmostEqual(m["exact_match_rate"], 2 / 3, places=3)

    def test_mean_token_f1(self):
        results = [self._make_result(token_f1=0.4), self._make_result(token_f1=0.8)]
        m = compute_evaluation_metrics(results)
        self.assertAlmostEqual(m["mean_token_f1"], 0.6)

    def test_mean_component_accuracy(self):
        results = [
            self._make_result(component_accuracy={"overall": 1.0}),
            self._make_result(component_accuracy={"overall": 0.5}),
        ]
        m = compute_evaluation_metrics(results)
        self.assertAlmostEqual(m["mean_component_accuracy"], 0.75)

    def test_mean_result_set_f1(self):
        results = [self._make_result(result_set_f1=0.6), self._make_result(result_set_f1=0.9)]
        m = compute_evaluation_metrics(results)
        self.assertAlmostEqual(m["mean_result_set_f1"], 0.75)

    def test_latency_percentiles(self):
        results = [self._make_result(latency_seconds=s) for s in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]]
        m = compute_evaluation_metrics(results)
        self.assertAlmostEqual(m["mean_latency_ms"], 550.0, delta=1.0)
        self.assertGreater(m["p95_latency_ms"], m["median_latency_ms"])
        self.assertGreaterEqual(m["p99_latency_ms"], m["p95_latency_ms"])

    def test_error_breakdown(self):
        results = [
            self._make_result(error="timeout"),
            self._make_result(error="timeout"),
            self._make_result(error="syntax_error"),
            self._make_result(error=None),
        ]
        m = compute_evaluation_metrics(results)
        self.assertEqual(m["error_breakdown"]["timeout"], 2)
        self.assertEqual(m["error_breakdown"]["syntax_error"], 1)
        self.assertNotIn(None, m["error_breakdown"])

    def test_by_category_breakdown(self):
        results = [
            self._make_result(category="aggregation", success=True),
            self._make_result(category="aggregation", success=False),
            self._make_result(category="join", success=True),
        ]
        m = compute_evaluation_metrics(results)
        self.assertIn("aggregation", m["by_category"])
        self.assertIn("join", m["by_category"])
        self.assertAlmostEqual(m["by_category"]["aggregation"]["success_rate"], 0.5)
        self.assertAlmostEqual(m["by_category"]["join"]["success_rate"], 1.0)

    def test_by_difficulty_breakdown(self):
        results = [
            self._make_result(difficulty="easy", success=True),
            self._make_result(difficulty="easy", success=True),
            self._make_result(difficulty="hard", success=False),
        ]
        m = compute_evaluation_metrics(results)
        self.assertAlmostEqual(m["by_difficulty"]["easy"]["success_rate"], 1.0)
        self.assertAlmostEqual(m["by_difficulty"]["hard"]["success_rate"], 0.0)

    def test_returns_all_required_keys(self):
        results = [self._make_result()]
        m = compute_evaluation_metrics(results)
        required_keys = [
            "dataset_name", "sample_count", "success_rate", "exact_match_rate",
            "normalized_exact_match_rate", "execution_success_rate",
            "mean_token_f1", "mean_component_accuracy", "mean_result_set_f1",
            "mean_latency_ms", "median_latency_ms", "p95_latency_ms", "p99_latency_ms",
            "repair_attempts_mean", "error_breakdown", "by_category", "by_difficulty",
        ]
        for key in required_keys:
            self.assertIn(key, m, f"Missing key: {key}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
