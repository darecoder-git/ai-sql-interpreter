"""Production-grade evaluation metrics for the SQL RAG pipeline.

Metrics implemented:
- Normalized Exact Match (NEM): SQL comparison after canonicalization
- Token-level F1: precision/recall on SQL keyword tokens
- SQL Component Accuracy: tables, aggregations, clauses present in generated SQL
- Execution Accuracy: generated SQL runs without errors on the real database
- Result Set Accuracy: generated SQL output matches expected SQL output row-for-row
- Latency percentiles: p50, p95, p99
- Per-category and per-difficulty breakdowns
"""
from __future__ import annotations

import json
import math
import re
import string
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EvaluationExample:
    """A single benchmark item used for offline evaluation."""

    id: str
    question: str
    expected_sql: str
    category: Optional[str] = None
    difficulty: Optional[str] = None
    description: Optional[str] = None
    tags: Tuple[str, ...] = field(default_factory=tuple)

    def __hash__(self) -> int:
        return hash(self.id)


def load_evaluation_dataset(path: str | Path) -> List[EvaluationExample]:
    """Load an evaluation dataset from a JSON file."""
    dataset_path = Path(path)
    with dataset_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    return [
        EvaluationExample(
            id=item["id"],
            question=item["question"],
            expected_sql=item["expected_sql"],
            category=item.get("category"),
            difficulty=item.get("difficulty"),
            description=item.get("description"),
            tags=tuple(item.get("tags", [])),
        )
        for item in payload
    ]


# ---------------------------------------------------------------------------
# SQL normalisation helpers
# ---------------------------------------------------------------------------

_SQL_KEYWORDS: Set[str] = {
    "select", "from", "where", "join", "inner", "left", "right", "outer",
    "full", "cross", "on", "group", "by", "order", "having", "limit",
    "offset", "as", "and", "or", "not", "in", "is", "null", "between",
    "like", "ilike", "case", "when", "then", "else", "end", "with",
    "distinct", "union", "intersect", "except", "all", "exists",
    "count", "sum", "avg", "min", "max", "coalesce", "over",
    "partition", "rank", "row_number", "lag", "lead",
    "date_trunc", "date_part", "extract",
}

_WHITESPACE_RE = re.compile(r"\s+")
_ALIAS_RE = re.compile(r"\bAS\s+\w+\b", re.IGNORECASE)


def normalize_sql(sql: str) -> str:
    """Return a canonical form of *sql* for approximate comparison.

    Steps:
    1. Lower-case everything.
    2. Collapse runs of whitespace to a single space.
    3. Strip leading/trailing whitespace.
    4. Remove trailing semicolon.
    """
    if not sql:
        return ""
    normalized = sql.lower()
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    normalized = normalized.rstrip(";").strip()
    return normalized


def _tokenize_sql(sql: str) -> List[str]:
    """Split normalized SQL into tokens, keeping keywords and identifiers."""
    normalized = normalize_sql(sql)
    # Split on whitespace and punctuation (keep alphanumeric + underscore tokens)
    tokens = re.findall(r"[a-z0-9_']+", normalized)
    return tokens


def token_f1_score(predicted: str, reference: str) -> float:
    """Compute token-level F1 between predicted and reference SQL strings.

    Treats SQL as a bag of tokens (similar to QA span F1 scoring).
    Returns a float in [0, 1].
    """
    pred_tokens = _tokenize_sql(predicted)
    ref_tokens = _tokenize_sql(reference)

    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    pred_bag: Dict[str, int] = {}
    for t in pred_tokens:
        pred_bag[t] = pred_bag.get(t, 0) + 1

    ref_bag: Dict[str, int] = {}
    for t in ref_tokens:
        ref_bag[t] = ref_bag.get(t, 0) + 1

    common = 0
    for token, count in pred_bag.items():
        common += min(count, ref_bag.get(token, 0))

    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)

    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


# ---------------------------------------------------------------------------
# SQL component extraction
# ---------------------------------------------------------------------------

_TABLE_PATTERN = re.compile(
    r"(?:from|join)\s+([a-z_][a-z0-9_]*)",
    re.IGNORECASE,
)
_AGG_PATTERN = re.compile(
    r"\b(count|sum|avg|min|max)\s*\(",
    re.IGNORECASE,
)
_CLAUSE_PATTERNS: Dict[str, re.Pattern] = {
    "group_by": re.compile(r"\bgroup\s+by\b", re.IGNORECASE),
    "order_by": re.compile(r"\border\s+by\b", re.IGNORECASE),
    "having": re.compile(r"\bhaving\b", re.IGNORECASE),
    "where": re.compile(r"\bwhere\b", re.IGNORECASE),
    "limit": re.compile(r"\blimit\b", re.IGNORECASE),
    "join": re.compile(r"\bjoin\b", re.IGNORECASE),
    "cte": re.compile(r"^\s*with\b", re.IGNORECASE),
    "window": re.compile(r"\bover\s*\(", re.IGNORECASE),
    "subquery": re.compile(r"\(\s*select\b", re.IGNORECASE),
    "case": re.compile(r"\bcase\b", re.IGNORECASE),
    "distinct": re.compile(r"\bdistinct\b", re.IGNORECASE),
}


def extract_sql_components(sql: str) -> Dict[str, Any]:
    """Extract structural components from a SQL string.

    Returns a dict with:
    - tables: set of table names referenced
    - aggregations: set of aggregation functions used
    - clauses: dict[clause_name -> bool] indicating presence of each clause
    """
    tables = {m.group(1).lower() for m in _TABLE_PATTERN.finditer(sql)}
    aggregations = {m.group(1).lower() for m in _AGG_PATTERN.finditer(sql)}
    clauses = {name: bool(pattern.search(sql)) for name, pattern in _CLAUSE_PATTERNS.items()}
    return {"tables": tables, "aggregations": aggregations, "clauses": clauses}


def component_accuracy(predicted_sql: str, reference_sql: str) -> Dict[str, float]:
    """Compare component-level accuracy between predicted and reference SQL.

    Returns a dict with:
    - table_recall: fraction of reference tables present in predicted SQL
    - table_precision: fraction of predicted tables that are in reference SQL
    - aggregation_recall: fraction of reference aggregations present in predicted
    - clause_accuracy: fraction of clauses that match (present/absent) between both
    - overall: average of table_recall, aggregation_recall, clause_accuracy
    """
    pred = extract_sql_components(predicted_sql)
    ref = extract_sql_components(reference_sql)

    # Table metrics
    ref_tables = ref["tables"]
    pred_tables = pred["tables"]
    if ref_tables:
        table_recall = len(ref_tables & pred_tables) / len(ref_tables)
    else:
        table_recall = 1.0 if not pred_tables else 0.0

    if pred_tables:
        table_precision = len(ref_tables & pred_tables) / len(pred_tables)
    else:
        table_precision = 1.0 if not ref_tables else 0.0

    # Aggregation recall
    ref_aggs = ref["aggregations"]
    pred_aggs = pred["aggregations"]
    if ref_aggs:
        agg_recall = len(ref_aggs & pred_aggs) / len(ref_aggs)
    else:
        agg_recall = 1.0 if not pred_aggs else 0.8  # penalise hallucinated aggs

    # Clause accuracy (Jaccard on boolean presence)
    clause_matches = sum(
        1 for k in _CLAUSE_PATTERNS if pred["clauses"].get(k) == ref["clauses"].get(k)
    )
    clause_accuracy = clause_matches / len(_CLAUSE_PATTERNS)

    overall = (table_recall + agg_recall + clause_accuracy) / 3.0

    return {
        "table_recall": round(table_recall, 4),
        "table_precision": round(table_precision, 4),
        "aggregation_recall": round(agg_recall, 4),
        "clause_accuracy": round(clause_accuracy, 4),
        "overall": round(overall, 4),
    }


# ---------------------------------------------------------------------------
# Result-set comparison
# ---------------------------------------------------------------------------

def _rows_to_comparable(rows: List[Any]) -> List[tuple]:
    """Convert result rows to a normalised form for set comparison."""
    result = []
    for row in rows:
        if isinstance(row, (list, tuple)):
            result.append(tuple(str(v) if v is not None else "NULL" for v in row))
        elif isinstance(row, dict):
            result.append(tuple(str(v) if v is not None else "NULL" for v in row.values()))
        else:
            result.append((str(row),))
    return result


def result_set_accuracy(predicted_rows: List[Any], expected_rows: List[Any]) -> Dict[str, float]:
    """Compare two result sets and return accuracy metrics.

    Works regardless of row ordering (uses multiset comparison).
    Returns:
    - row_precision: fraction of predicted rows that appear in expected
    - row_recall: fraction of expected rows that appear in predicted
    - exact_match: 1.0 if both sets are identical, else 0.0
    - f1: harmonic mean of precision and recall
    """
    pred = _rows_to_comparable(predicted_rows)
    exp = _rows_to_comparable(expected_rows)

    pred_bag: Dict[tuple, int] = {}
    for row in pred:
        pred_bag[row] = pred_bag.get(row, 0) + 1

    exp_bag: Dict[tuple, int] = {}
    for row in exp:
        exp_bag[row] = exp_bag.get(row, 0) + 1

    if not pred and not exp:
        return {"row_precision": 1.0, "row_recall": 1.0, "exact_match": 1.0, "f1": 1.0}

    common = sum(min(pred_bag.get(row, 0), cnt) for row, cnt in exp_bag.items())

    precision = common / len(pred) if pred else 0.0
    recall = common / len(exp) if exp else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    exact = 1.0 if pred_bag == exp_bag else 0.0

    return {
        "row_precision": round(precision, 4),
        "row_recall": round(recall, 4),
        "exact_match": exact,
        "f1": round(f1, 4),
    }


# ---------------------------------------------------------------------------
# Aggregate metrics
# ---------------------------------------------------------------------------

def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, int(math.ceil(pct * len(ordered))) - 1))
    return ordered[idx]


def _safe_mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def compute_evaluation_metrics(
    results: List[Dict[str, Any]],
    dataset_name: str = "default",
) -> Dict[str, Any]:
    """Compute production-grade aggregate metrics from per-example results.

    Each item in *results* should contain:
    - success (bool)
    - execution_success (bool)
    - exact_match (bool)
    - latency_seconds (float)
    - repair_attempts (int)
    - error (str | None)
    - token_f1 (float, optional)
    - component_accuracy (dict, optional)
    - result_set_f1 (float, optional)
    - category (str, optional)
    - difficulty (str, optional)
    """
    if not results:
        return {
            "dataset_name": dataset_name,
            "sample_count": 0,
            "success_rate": 0.0,
            "exact_match_rate": 0.0,
            "normalized_exact_match_rate": 0.0,
            "execution_success_rate": 0.0,
            "mean_token_f1": 0.0,
            "mean_component_accuracy": 0.0,
            "mean_result_set_f1": 0.0,
            "mean_latency_ms": 0.0,
            "median_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "p99_latency_ms": 0.0,
            "repair_attempts_mean": 0.0,
            "error_breakdown": {},
            "by_category": {},
            "by_difficulty": {},
        }

    n = len(results)
    latencies_ms = [float(r.get("latency_seconds", 0.0)) * 1000.0 for r in results]
    sorted_lat = sorted(latencies_ms)

    # Core rates
    success_rate = sum(1 for r in results if r.get("success")) / n
    exact_match_rate = sum(1 for r in results if r.get("exact_match")) / n
    nem_rate = sum(1 for r in results if r.get("normalized_exact_match")) / n
    exec_success_rate = sum(1 for r in results if r.get("execution_success")) / n

    # Token F1
    token_f1_scores = [float(r["token_f1"]) for r in results if "token_f1" in r]
    mean_token_f1 = _safe_mean(token_f1_scores)

    # Component accuracy
    comp_acc_scores = [float(r["component_accuracy"]["overall"]) for r in results if r.get("component_accuracy")]
    mean_component_accuracy = _safe_mean(comp_acc_scores)

    # Result set F1
    rs_f1_scores = [float(r["result_set_f1"]) for r in results if "result_set_f1" in r]
    mean_result_set_f1 = _safe_mean(rs_f1_scores)

    # Latency
    median_lat = sorted_lat[n // 2] if n % 2 else (sorted_lat[n // 2 - 1] + sorted_lat[n // 2]) / 2

    # Repair
    repair_attempts = [float(r.get("repair_attempts", 0)) for r in results]

    # Error breakdown
    error_breakdown: Dict[str, int] = {}
    for r in results:
        err = r.get("error")
        if err:
            error_breakdown[err] = error_breakdown.get(err, 0) + 1

    # Per-category breakdown
    by_category: Dict[str, Any] = {}
    for r in results:
        cat = r.get("category") or "unknown"
        by_category.setdefault(cat, []).append(r)
    by_category_metrics = {
        cat: _group_summary(items) for cat, items in by_category.items()
    }

    # Per-difficulty breakdown
    by_difficulty: Dict[str, Any] = {}
    for r in results:
        diff = r.get("difficulty") or "unknown"
        by_difficulty.setdefault(diff, []).append(r)
    by_difficulty_metrics = {
        diff: _group_summary(items) for diff, items in by_difficulty.items()
    }

    return {
        "dataset_name": dataset_name,
        "sample_count": n,
        "success_rate": round(success_rate, 4),
        "exact_match_rate": round(exact_match_rate, 4),
        "normalized_exact_match_rate": round(nem_rate, 4),
        "execution_success_rate": round(exec_success_rate, 4),
        "mean_token_f1": round(mean_token_f1, 4),
        "mean_component_accuracy": round(mean_component_accuracy, 4),
        "mean_result_set_f1": round(mean_result_set_f1, 4),
        "mean_latency_ms": round(_safe_mean(latencies_ms), 2),
        "median_latency_ms": round(median_lat, 2),
        "p95_latency_ms": round(_percentile(latencies_ms, 0.95), 2),
        "p99_latency_ms": round(_percentile(latencies_ms, 0.99), 2),
        "repair_attempts_mean": round(_safe_mean(repair_attempts), 4),
        "error_breakdown": error_breakdown,
        "by_category": by_category_metrics,
        "by_difficulty": by_difficulty_metrics,
    }


def _group_summary(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compact summary for a subset of results (used for per-category/difficulty)."""
    n = len(items)
    token_f1_scores = [float(r["token_f1"]) for r in items if "token_f1" in r]
    comp_scores = [float(r["component_accuracy"]["overall"]) for r in items if r.get("component_accuracy")]
    rs_scores = [float(r["result_set_f1"]) for r in items if "result_set_f1" in r]
    return {
        "count": n,
        "success_rate": round(sum(1 for r in items if r.get("success")) / n, 4),
        "execution_success_rate": round(sum(1 for r in items if r.get("execution_success")) / n, 4),
        "exact_match_rate": round(sum(1 for r in items if r.get("exact_match")) / n, 4),
        "mean_token_f1": round(_safe_mean(token_f1_scores), 4),
        "mean_component_accuracy": round(_safe_mean(comp_scores), 4),
        "mean_result_set_f1": round(_safe_mean(rs_scores), 4),
    }
