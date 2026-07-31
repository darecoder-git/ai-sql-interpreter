"""Offline evaluation runner for the SQL RAG pipeline.

For each example in the dataset:
1. Run the *expected* SQL against the real database to capture ground-truth rows.
2. Run the full pipeline (orchestrator) to obtain the *generated* SQL and its results.
3. Compute all production-grade metrics: NEM, token F1, component accuracy,
   result-set F1, execution accuracy, latency.
4. Aggregate and persist the summary.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.monitoring.evaluation import (
    EvaluationExample,
    component_accuracy,
    compute_evaluation_metrics,
    load_evaluation_dataset,
    normalize_sql,
    result_set_accuracy,
    token_f1_score,
)
from backend.monitoring.metrics import get_metrics


# ---------------------------------------------------------------------------
# Ground-truth execution helper
# ---------------------------------------------------------------------------

def _execute_sql_safe(db_path: str, sql: str) -> Tuple_or_none:
    """Execute *sql* against the DuckDB at *db_path*.

    Returns (rows, None) on success or (None, error_message) on failure.
    The connection is opened and closed per-call so that evaluation is
    completely isolated from the application connection pool.
    """
    try:
        import duckdb  # local import – optional dependency for offline eval
        conn = duckdb.connect(db_path, read_only=True)
        rows = conn.execute(sql).fetchall()
        conn.close()
        return rows, None
    except Exception as exc:
        return None, str(exc)


# satisfy the type annotation above without requiring typing_extensions
Tuple_or_none = Any  # (List | None, str | None)


# ---------------------------------------------------------------------------
# Per-example evaluation
# ---------------------------------------------------------------------------

def _evaluate_example(
    example: EvaluationExample,
    orchestrator: Any,
    db_path: str,
) -> Dict[str, Any]:
    """Run a single evaluation example and return a rich per-example result."""

    # --- ground truth rows ---------------------------------------------------
    expected_rows, expected_error = _execute_sql_safe(db_path, example.expected_sql)
    if expected_error:
        # The reference SQL itself is broken – mark and skip
        return {
            "id": example.id,
            "question": example.question,
            "category": example.category,
            "difficulty": example.difficulty,
            "success": False,
            "execution_success": False,
            "exact_match": False,
            "normalized_exact_match": False,
            "latency_seconds": 0.0,
            "repair_attempts": 0,
            "token_f1": 0.0,
            "component_accuracy": None,
            "result_set_f1": 0.0,
            "error": f"REFERENCE_SQL_ERROR: {expected_error}",
            "generated_sql": None,
            "expected_sql": example.expected_sql,
        }

    # --- run the pipeline ----------------------------------------------------
    start = time.perf_counter()
    try:
        response = orchestrator.process_question(example.question)
        latency = time.perf_counter() - start
    except Exception as exc:
        latency = time.perf_counter() - start
        return {
            "id": example.id,
            "question": example.question,
            "category": example.category,
            "difficulty": example.difficulty,
            "success": False,
            "execution_success": False,
            "exact_match": False,
            "normalized_exact_match": False,
            "latency_seconds": latency,
            "repair_attempts": 0,
            "token_f1": 0.0,
            "component_accuracy": None,
            "result_set_f1": 0.0,
            "error": str(exc),
            "generated_sql": None,
            "expected_sql": example.expected_sql,
        }

    generated_sql: Optional[str] = response.get("generated_sql")
    pipeline_error: Optional[str] = response.get("error")
    repair_attempts: int = int(response.get("repair_attempts", 0))

    success = bool(generated_sql) and not pipeline_error
    execution_success = not bool(pipeline_error)

    # --- SQL text metrics (only if we got a SQL string) ----------------------
    if generated_sql:
        exact_match = (
            generated_sql.strip().lower() == example.expected_sql.strip().lower()
        )
        normalized_exact_match = (
            normalize_sql(generated_sql) == normalize_sql(example.expected_sql)
        )
        tf1 = token_f1_score(generated_sql, example.expected_sql)
        comp_acc = component_accuracy(generated_sql, example.expected_sql)
    else:
        exact_match = False
        normalized_exact_match = False
        tf1 = 0.0
        comp_acc = None

    # --- result-set accuracy -------------------------------------------------
    generated_rows = response.get("results") or []
    # The pipeline may return list-of-dicts or list-of-tuples
    if generated_sql and not pipeline_error:
        # Re-execute generated SQL directly to get a canonical row format
        regen_rows, regen_err = _execute_sql_safe(db_path, generated_sql)
        if regen_rows is not None:
            rs_metrics = result_set_accuracy(regen_rows, expected_rows)
        else:
            rs_metrics = {"row_precision": 0.0, "row_recall": 0.0, "exact_match": 0.0, "f1": 0.0}
    else:
        rs_metrics = {"row_precision": 0.0, "row_recall": 0.0, "exact_match": 0.0, "f1": 0.0}

    return {
        "id": example.id,
        "question": example.question,
        "category": example.category,
        "difficulty": example.difficulty,
        "success": success,
        "execution_success": execution_success,
        "exact_match": exact_match,
        "normalized_exact_match": normalized_exact_match,
        "latency_seconds": latency,
        "repair_attempts": repair_attempts,
        "token_f1": tf1,
        "component_accuracy": comp_acc,
        "result_set_f1": rs_metrics["f1"],
        "result_set_exact_match": rs_metrics["exact_match"],
        "result_set_precision": rs_metrics["row_precision"],
        "result_set_recall": rs_metrics["row_recall"],
        "error": pipeline_error,
        "generated_sql": generated_sql,
        "expected_sql": example.expected_sql,
    }


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_evaluation(
    dataset_path: str | Path,
    output_path: Optional[str | Path] = None,
    db_path: Optional[str] = None,
    llm_base_url: str = "http://localhost:11434/v1",
    llm_model: str = "llama3",
) -> Dict[str, Any]:
    """Run the full evaluation dataset through the pipeline.

    Args:
        dataset_path: Path to the JSON evaluation dataset.
        output_path:  Where to write the JSON results report (optional).
        db_path:      Path to the DuckDB database (defaults to DUCKDB_PATH).
        llm_base_url: LLM server base URL forwarded to the orchestrator.
        llm_model:    Model name forwarded to the orchestrator.

    Returns:
        Full summary dict with aggregate metrics and per-example results.
    """
    from backend.config import DUCKDB_PATH
    from backend.pipelines.query_orchestrator import QueryOrchestrator

    resolved_db_path = db_path or DUCKDB_PATH
    examples = load_evaluation_dataset(dataset_path)

    orchestrator = QueryOrchestrator(
        db_path=resolved_db_path,
        llm_base_url=llm_base_url,
        llm_model=llm_model,
    )

    results: List[Dict[str, Any]] = []
    for i, example in enumerate(examples, start=1):
        print(f"  [{i}/{len(examples)}] {example.id}: {example.question[:60]}...")
        result = _evaluate_example(example, orchestrator, resolved_db_path)
        results.append(result)

    summary = compute_evaluation_metrics(results, dataset_name=Path(dataset_path).stem)
    summary["results"] = results

    get_metrics().record_evaluation_summary(summary)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, default=str)
        print(f"\nResults written to {out}")

    return summary


def _print_summary(summary: Dict[str, Any]) -> None:
    """Pretty-print key metrics to stdout."""
    n = summary.get("sample_count", 0)
    print(f"\n{'=' * 60}")
    print(f"Evaluation: {summary.get('dataset_name')}  ({n} examples)")
    print(f"{'=' * 60}")
    metrics_display = [
        ("Success rate",             summary.get("success_rate", 0)),
        ("Execution success rate",   summary.get("execution_success_rate", 0)),
        ("Exact match rate",         summary.get("exact_match_rate", 0)),
        ("Normalized exact match",   summary.get("normalized_exact_match_rate", 0)),
        ("Mean token F1",            summary.get("mean_token_f1", 0)),
        ("Mean component accuracy",  summary.get("mean_component_accuracy", 0)),
        ("Mean result-set F1",       summary.get("mean_result_set_f1", 0)),
        ("Mean latency (ms)",        summary.get("mean_latency_ms", 0)),
        ("P95 latency (ms)",         summary.get("p95_latency_ms", 0)),
        ("P99 latency (ms)",         summary.get("p99_latency_ms", 0)),
        ("Mean repair attempts",     summary.get("repair_attempts_mean", 0)),
    ]
    for label, value in metrics_display:
        if isinstance(value, float):
            print(f"  {label:<30} {value:.4f}")
        else:
            print(f"  {label:<30} {value}")

    print("\nBy category:")
    for cat, cat_metrics in sorted(summary.get("by_category", {}).items()):
        print(f"  {cat:<20} success={cat_metrics['success_rate']:.2f}  "
              f"token_f1={cat_metrics['mean_token_f1']:.2f}  "
              f"rs_f1={cat_metrics['mean_result_set_f1']:.2f}  "
              f"n={cat_metrics['count']}")

    print("\nBy difficulty:")
    for diff, diff_metrics in sorted(summary.get("by_difficulty", {}).items()):
        print(f"  {diff:<12} success={diff_metrics['success_rate']:.2f}  "
              f"token_f1={diff_metrics['mean_token_f1']:.2f}  "
              f"rs_f1={diff_metrics['mean_result_set_f1']:.2f}  "
              f"n={diff_metrics['count']}")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run offline evaluation for the SQL RAG pipeline")
    parser.add_argument("--dataset", default="data/evaluation_dataset.json", help="Path to evaluation dataset JSON")
    parser.add_argument("--output", default="data/evaluation_results.json", help="Where to write results JSON")
    parser.add_argument("--db-path", default=None, help="Override DuckDB path")
    parser.add_argument("--llm-url", default="http://localhost:11434/v1", help="LLM API base URL")
    parser.add_argument("--llm-model", default="llama3", help="LLM model name")
    args = parser.parse_args()

    summary = run_evaluation(
        dataset_path=args.dataset,
        output_path=args.output,
        db_path=args.db_path,
        llm_base_url=args.llm_url,
        llm_model=args.llm_model,
    )
    _print_summary(summary)
