"""
API main module using FastAPI.
Uses the Query Orchestrator to process natural language questions.
Includes comprehensive logging and metrics tracking.
"""
import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from backend.pipelines.query_orchestrator import QueryOrchestrator
from backend.config import DUCKDB_PATH, CHROMA_PERSIST_DIR, LOG_LEVEL
from backend.monitoring.logger import setup_logger
from backend.monitoring.metrics import get_metrics
from backend.monitoring.evaluation import compute_evaluation_metrics, load_evaluation_dataset

# Setup logging
root_logger = setup_logger("ai-sql-interpreter", LOG_LEVEL)
logger = logging.getLogger(__name__)

app = FastAPI(title="AI SQL Interpreter API")

# Initialize orchestrator
orchestrator = QueryOrchestrator(
    db_path=DUCKDB_PATH,
    chroma_dir=CHROMA_PERSIST_DIR
)

logger.info("FastAPI application initialized")


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    question: str
    generated_sql: str
    results: list
    columns: list
    execution_time: float
    chart: dict = None
    error: str = None
    repair_attempts: int = 0


class MetricsResponse(BaseModel):
    timestamp: str
    llm_calls: int
    total_errors: int
    cache_stats: dict
    operations: dict
    evaluation: dict | None = None


@app.get("/health")
def health_check():
    """Health check endpoint."""
    logger.debug("Health check requested")
    return {"status": "healthy"}


@app.post("/query", response_model=QueryResponse)
def process_query(request: QueryRequest):
    """
    Process natural language query through the orchestration pipeline.
    
    The pipeline:
    1. Retrieves relevant schema from vector store
    2. Generates SQL from the question and schema
    3. Validates the SQL syntax
    4. Executes the query against DuckDB
    5. Optionally repairs SQL if execution fails
    6. Prepares visualization if results are suitable
    
    Args:
        request: QueryRequest with 'question' field
        
    Returns:
        QueryResponse with generated SQL, results, and optional chart
        
    Raises:
        HTTPException: If query processing fails
    """
    try:
        logger.info(f"Query endpoint called", extra={"question": request.question[:100]})
        
        result = orchestrator.process_question(request.question)
        
        if result["error"]:
            logger.warning(f"Query processing resulted in error", extra={
                "error": result["error"],
                "question": request.question[:100]
            })
            raise HTTPException(
                status_code=400,
                detail=result["error"]
            )
        
        logger.info(f"Query processed successfully", extra={
            "result_count": len(result["results"]),
            "repair_attempts": result["repair_attempts"]
        })
        
        return QueryResponse(
            question=result["question"],
            generated_sql=result["generated_sql"],
            results=result["results"],
            columns=result["columns"],
            execution_time=result["execution_time"],
            chart=result.get("chart"),
            error=None,
            repair_attempts=result["repair_attempts"]
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error in query processing", extra={
            "error": str(e)
        })
        raise HTTPException(
            status_code=500,
            detail=f"Unexpected error: {str(e)}"
        )


@app.get("/metrics", response_model=MetricsResponse)
def get_system_metrics():
    """
    Get comprehensive system metrics including:
    - LLM call counts
    - Error rates by operation
    - Cache hit/miss statistics
    - Latency statistics (min, max, mean, p95, p99)
    - Operation-level breakdown
    
    Returns:
        MetricsResponse with all aggregated metrics
    """
    logger.debug("Metrics endpoint called")
    metrics = get_metrics().get_summary()
    
    evaluation_payload = None
    evaluation_dataset_path = "data/evaluation_dataset.json"
    try:
        examples = load_evaluation_dataset(evaluation_dataset_path)
        if examples:
            evaluation_payload = {
                "dataset_name": "evaluation_dataset",
                "sample_count": len(examples),
                "available_examples": [example.id for example in examples],
            }
    except Exception as exc:  # pragma: no cover - defensive fallback
        logger.warning("Evaluation dataset unavailable", extra={"error": str(exc)})

    return MetricsResponse(
        timestamp=metrics["timestamp"],
        llm_calls=metrics["llm_calls"],
        total_errors=metrics["total_errors"],
        cache_stats=metrics["cache_stats"],
        operations=metrics["operations"],
        evaluation=metrics.get("evaluation") or evaluation_payload
    )


@app.post("/metrics/reset")
def reset_metrics():
    """Reset all metrics. Useful for testing."""
    logger.info("Resetting all metrics")
    get_metrics().reset()
    return {"status": "metrics reset"}


@app.get("/metrics/cache")
def get_cache_stats():
    """Get cache statistics for all cache types."""
    logger.debug("Cache stats endpoint called")
    return get_metrics().get_cache_stats()


@app.post("/evaluation/run")
def run_evaluation_endpoint():
    """Run the offline evaluation dataset and return aggregate metrics."""
    from backend.monitoring.evaluation_runner import run_evaluation

    summary = run_evaluation("data/evaluation_dataset.json", "data/evaluation_results.json")
    return summary


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
