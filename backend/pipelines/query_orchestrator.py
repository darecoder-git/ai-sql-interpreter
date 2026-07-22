"""
Query Orchestration Pipeline
Thin coordination layer that orchestrates retrieval, generation, execution, and visualization services.
No business logic - only service coordination. Tracks comprehensive metrics and logs.
"""
import logging
import time
from typing import Dict, Any, Optional

from backend.services.retrieval_service import RetrievalService
from backend.services.sql_service import SQLService
from backend.services.execution_service import ExecutionService
from backend.services.chart_service import ChartService
from backend.validation.sql_validator import SQLValidator

from backend.config import DUCKDB_PATH, CHROMA_PERSIST_DIR, CHROMA_COLLECTION, EMBEDDING_MODEL
from backend.monitoring.metrics import get_metrics

logger = logging.getLogger(__name__)


class QueryOrchestrator:
    """Orchestrates the query pipeline: retrieve schema -> generate SQL -> execute -> visualize."""
    
    def __init__(
        self,
        db_path: str = DUCKDB_PATH,
        chroma_dir: str = CHROMA_PERSIST_DIR,
        llm_base_url: str = "http://localhost:11434/v1",
        llm_model: str = "llama3"
    ):
        """
        Initialize orchestrator with service parameters.
        Args:
            db_path: Path to DuckDB database
            chroma_dir: Path to Chroma vector store
            llm_base_url: Base URL for LLM API
            llm_model: LLM model name
        """

        self.db_path = db_path
        self.chroma_dir = chroma_dir
        self.sql_service = SQLService(llm_base_url=llm_base_url, model=llm_model)

        logger.info(f"Initialized QueryOrchestrator", extra={
            "db_path": db_path,
            "chroma_dir": chroma_dir,
            "llm_model": llm_model
        })
    
    def process_question(
        self,
        question: str,
        max_repair_attempts: int = 2,
        return_chart: bool = True
    ) -> Dict[str, Any]:
        """
        Process a natural language question end-to-end.
        
        Orchestration flow:
        1. Retrieve relevant schema via RetrievalService
        2. Generate SQL via SQLService
        3. Validate SQL via SQLValidator
        4. Execute SQL via ExecutionService
        5. Repair SQL on failure (up to N times)
        6. Generate chart via ChartService (optional)
        
        Args:
            question: User's natural language question
            max_repair_attempts: Number of times to attempt SQL repair on failure
            return_chart: Whether to generate a chart from results
            
        Returns:
            Dict with keys:
                - question: the original question
                - generated_sql: the final SQL query used
                - results: list of result dicts
                - columns: list of column names
                - execution_time: query execution time
                - chart: Plotly chart dict (if return_chart=True and chart could be generated)
                - error: error message (if failed)
                - repair_attempts: number of repair attempts made
        """
        start_time = time.time()
        
        result = {
            "question": question,
            "generated_sql": None,
            "results": [],
            "columns": [],
            "execution_time": 0,
            "chart": None,
            "error": None,
            "repair_attempts": 0
        }
        
        try:
            logger.info(f"Processing question", extra={"question": question[:100]})
            
            # Step 1: Retrieve schema
            logger.debug("Step 1: Retrieving schema")
            schema = RetrievalService.retrieve_schema(
                question,
                persist_dir=self.chroma_dir,
                collection_name=CHROMA_COLLECTION,
                embed_model=EMBEDDING_MODEL
            )
            
            if not schema:
                error_msg = "No relevant schema found for the question"
                result["error"] = error_msg
                logger.warning(error_msg, extra={"question": question[:100]})
                get_metrics().record_operation(
                    "process_question",
                    time.time() - start_time,
                    success=False,
                    error="no_schema_found"
                )
                return result
            

            # Step 2: Generate SQL
            logger.debug("Step 2: Generating SQL")
            sql = self.sql_service.generate_sql(question, schema)
            result["generated_sql"] = sql
            logger.debug(f"Generated SQL", extra={"sql": sql[:100]})
            

            # Step 3: Validate SQL
            logger.debug("Step 3: Validating SQL syntax")
            is_valid, validation_msg = SQLValidator.validate_syntax(sql)
            if not is_valid:
                error_msg = f"Generated SQL validation failed: {validation_msg}"
                result["error"] = error_msg
                logger.warning(error_msg, extra={"sql": sql})
                get_metrics().record_operation(
                    "process_question",
                    time.time() - start_time,
                    success=False,
                    error="validation_failed"
                )
                return result
            

            # Step 4: Execute SQL with repair attempts
            logger.debug("Step 4: Executing SQL")
            execution_result = ExecutionService.execute_with_columns(sql, self.db_path)
            
            # Attempt repair if execution failed
            attempts = 0
            while not execution_result["success"] and attempts < max_repair_attempts:
                attempts += 1
                result["repair_attempts"] = attempts
                
                logger.warning(f"Query execution failed, attempting repair {attempts}/{max_repair_attempts}", extra={
                    "error": execution_result["error"],
                    "attempt": attempts
                })
                
                try:
                    repaired_sql = self.sql_service.repair_sql(
                        sql,
                        execution_result["error"],
                        schema
                    )
                    
                    # Validate repaired SQL
                    is_valid, _ = SQLValidator.validate_syntax(repaired_sql)
                    if not is_valid:
                        logger.debug(f"Repaired SQL failed validation, skipping attempt {attempts}")
                        continue
                    
                    sql = repaired_sql
                    result["generated_sql"] = sql
                    logger.debug(f"Repaired SQL", extra={"sql": sql[:100], "attempt": attempts})
                    
                    execution_result = ExecutionService.execute_with_columns(sql, self.db_path)
                
                except Exception as repair_error:
                    logger.debug(f"Repair attempt {attempts} failed", extra={
                        "error": str(repair_error)
                    })
                    continue
            
            # Check final execution status
            if not execution_result["success"]:
                error_msg = execution_result["error"]
                result["error"] = error_msg
                logger.error(f"Query execution failed after all repair attempts", extra={
                    "error": error_msg,
                    "attempts": attempts
                })
                get_metrics().record_operation(
                    "process_question",
                    time.time() - start_time,
                    success=False,
                    error="execution_failed"
                )
                return result
            
            # Step 5: Prepare results
            logger.debug("Step 5: Processing results")
            result["results"] = execution_result["results"]
            result["columns"] = execution_result["columns"]
            result["execution_time"] = execution_result["execution_time"]
            
            logger.info(f"Query executed successfully", extra={
                "result_count": len(result["results"]),
                "column_count": len(result["columns"]),
                "execution_time_ms": result["execution_time"] * 1000,
                "repair_attempts": attempts
            })
            
            # Step 6: Generate chart if requested
            if return_chart and execution_result["results"]:
                logger.debug("Step 6: Generating chart")
                try:
                    chart = ChartService.prepare_chart(execution_result["results"])
                    if chart:
                        result["chart"] = chart
                        logger.debug("Chart generated successfully")
                    else:
                        logger.debug("Chart generation skipped (not suitable for results)")
                except Exception as chart_error:
                    # Chart generation failure is non-critical
                    logger.warning(f"Chart generation failed (non-critical)", extra={
                        "error": str(chart_error)
                    })
            
            # Record success metrics
            total_time = time.time() - start_time
            get_metrics().record_operation(
                "process_question",
                total_time,
                success=True,
                result_count=len(result["results"]),
                repair_attempts=attempts
            )
            
            logger.info(f"Question processed successfully", extra={
                "total_time_ms": total_time * 1000,
                "repair_attempts": attempts
            })
            
            return result
        
        except Exception as e:
            error_msg = str(e)
            result["error"] = error_msg
            logger.error(f"Unhandled exception in query processing", extra={
                "error": error_msg,
                "time_ms": (time.time() - start_time) * 1000
            })
            get_metrics().record_operation(
                "process_question",
                time.time() - start_time,
                success=False,
                error="unhandled_exception"
            )
            return result
