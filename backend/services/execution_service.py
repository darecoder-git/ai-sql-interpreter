"""
Stateless service for executing SQL queries against DuckDB.
Single responsibility: Execute a SQL query and return results with metrics.
"""
import time
import logging
import duckdb
from typing import Dict, List, Any, Tuple
from backend.services.cache_service import CacheService
from backend.monitoring.metrics import get_metrics

logger = logging.getLogger(__name__)
_cache = CacheService(ttl_seconds=3600)  # 1 hour TTL for results


class ExecutionService:
    """Stateless service for SQL query execution."""
    
    @staticmethod
    def execute(query: str, db_path: str, use_cache: bool = True) -> Dict[str, Any]:
        """
        Execute a SQL query against DuckDB.
        
        Args:
            query: SQL query to execute
            db_path: Path to DuckDB database file
            use_cache: Whether to use cache
            
        Returns:
            Dict with keys:
                - success: bool indicating execution success
                - results: list of tuples with query results (if successful)
                - execution_time: float execution time in seconds
                - error: error message (if failed)
        """
        start_time = time.time()
        cache_key = f"result:{query}"
        
        # Check cache first
        if use_cache:
            cached = _cache.get(cache_key, cache_type="result")
            if cached is not None:
                duration = time.time() - start_time
                logger.info(f"Query result retrieved from cache", extra={
                    "duration_ms": duration * 1000,
                    "cache_hit": True
                })
                return cached
        
        try:
            logger.debug(f"Executing query", extra={
                "query": query[:100],
                "db_path": db_path
            })
            
            connection = duckdb.connect(db_path)
            result = connection.execute(query).fetchall()
            execution_time = time.time() - start_time
            connection.close()
            
            response = {
                "success": True,
                "results": result,
                "execution_time": execution_time,
                "error": None
            }
            
            # Cache the result
            if use_cache:
                _cache.set(cache_key, response, cache_type="result")
            
            get_metrics().record_operation(
                "execute_query",
                execution_time,
                success=True,
                result_count=len(result)
            )
            
            logger.info(f"Query executed successfully", extra={
                "duration_ms": execution_time * 1000,
                "result_count": len(result)
            })
            
            return response
        
        except Exception as e:
            execution_time = time.time() - start_time
            response = {
                "success": False,
                "results": [],
                "execution_time": execution_time,
                "error": str(e)
            }
            
            get_metrics().record_operation(
                "execute_query",
                execution_time,
                success=False,
                error=str(e)
            )
            
            logger.error(f"Query execution failed", extra={
                "error": str(e),
                "duration_ms": execution_time * 1000
            })
            
            return response
    
    @staticmethod
    def execute_with_columns(
        query: str,
        db_path: str,
        use_cache: bool = True
    ) -> Dict[str, Any]:
        """
        Execute a SQL query and return results as list of dicts with column names.
        
        Args:
            query: SQL query to execute
            db_path: Path to DuckDB database file
            use_cache: Whether to use cache
            
        Returns:
            Dict with keys:
                - success: bool indicating execution success
                - results: list of dicts with column names (if successful)
                - columns: list of column names
                - execution_time: float execution time in seconds
                - error: error message (if failed)
        """
        start_time = time.time()
        cache_key = f"result_with_cols:{query}"
        
        # Check cache first
        if use_cache:
            cached = _cache.get(cache_key, cache_type="result")
            if cached is not None:
                duration = time.time() - start_time
                logger.info(f"Query result with columns retrieved from cache", extra={
                    "duration_ms": duration * 1000,
                    "cache_hit": True
                })
                return cached
        
        try:
            logger.debug(f"Executing query with columns", extra={
                "query": query[:100],
                "db_path": db_path
            })
            
            connection = duckdb.connect(db_path)
            relation = connection.execute(query)
            columns = [desc[0] for desc in relation.description]
            results = relation.fetchall()
            execution_time = time.time() - start_time
            connection.close()
            
            # Convert tuples to dicts
            result_dicts = [dict(zip(columns, row)) for row in results]
            
            response = {
                "success": True,
                "results": result_dicts,
                "columns": columns,
                "execution_time": execution_time,
                "error": None
            }
            
            # Cache the result
            if use_cache:
                _cache.set(cache_key, response, cache_type="result")
            
            get_metrics().record_operation(
                "execute_query_with_columns",
                execution_time,
                success=True,
                result_count=len(result_dicts),
                column_count=len(columns)
            )
            
            logger.info(f"Query executed with columns successfully", extra={
                "duration_ms": execution_time * 1000,
                "result_count": len(result_dicts),
                "column_count": len(columns)
            })
            
            return response
        
        except Exception as e:
            
            execution_time = time.time() - start_time
            response = {
                "success": False,
                "results": [],
                "columns": [],
                "execution_time": execution_time,
                "error": str(e)
            }
            
            get_metrics().record_operation(
                "execute_query_with_columns",
                execution_time,
                success=False,
                error=str(e)
            )
            
            logger.error(f"Query execution with columns failed", extra={
                "error": str(e),
                "duration_ms": execution_time * 1000
            })
            
            return response
