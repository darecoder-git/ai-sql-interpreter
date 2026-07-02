"""
Stateless service for generating and repairing SQL queries.
Single responsibility: Convert natural language + schema to SQL and repair invalid SQL.
"""
import re
import logging
import time
import hashlib
from typing import Tuple
from openai import OpenAI
from backend.services.cache_service import CacheService
from backend.monitoring.metrics import get_metrics

logger = logging.getLogger(__name__)
_cache = CacheService(ttl_seconds=86400)  # 24 hour TTL for SQL


class SQLService:
    """Stateless service for SQL generation and repair."""
    
    def __init__(self, llm_base_url: str = "http://localhost:11434/v1", model: str = "llama3"):
        """Initialize LLM client (stateless - no persistent connection)."""
        self.llm_base_url = llm_base_url
        self.model = model
        logger.info(f"Initialized SQLService", extra={
            "llm_base_url": llm_base_url,
            "model": model
        })
    
    @staticmethod
    def _clean_sql(raw_sql: str) -> str:
        """Remove markdown and extract clean SQL."""
        sql = raw_sql.strip()
        sql = sql.replace("```sql", "").replace("```", "")
        sql = re.sub(r"^(sql|SQL)\n", "", sql)
        return sql.strip()
    
    def generate_sql(
        self,
        question: str,
        schema: str,
        use_cache: bool = True
    ) -> str:
        """
        Generate SQL from natural language question and schema.
        
        Args:
            question: User's natural language question
            schema: Relevant database schema information
            use_cache: Whether to use cache
            
        Returns:
            Generated SQL query string
            
        Raises:
            RuntimeError: If SQL generation fails
        """
        start_time = time.time()
        cache_key = f"sql:{question}:{hashlib.md5(schema.encode()).hexdigest()}"
        
        # Check cache first
        if use_cache:
            cached = _cache.get(cache_key, cache_type="sql")
            if cached is not None:
                logger.info(f"SQL retrieved from cache", extra={
                    "duration_ms": (time.time() - start_time) * 1000,
                    "cache_hit": True
                })
                return cached
        
        prompt = self._build_generation_prompt(schema, question)
        
        try:
            logger.debug(f"Generating SQL", extra={
                "question": question[:100],
                "schema_length": len(schema)
            })
            
            get_metrics().record_llm_call()
            
            client = OpenAI(
                base_url=self.llm_base_url,
                api_key="ollama"
            )
            
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                top_p=0.1
            )
            
            sql = response.choices[0].message.content.strip()
            sql = self._clean_sql(sql)
            
            # Cache the result
            if use_cache:
                _cache.set(cache_key, sql, cache_type="sql")
            
            duration = time.time() - start_time
            get_metrics().record_operation(
                "generate_sql",
                duration,
                success=True,
                sql_length=len(sql)
            )
            
            logger.info(f"SQL generated successfully", extra={
                "duration_ms": duration * 1000,
                "sql_length": len(sql)
            })
            
            return sql
        
        except Exception as e:
            duration = time.time() - start_time
            get_metrics().record_operation(
                "generate_sql",
                duration,
                success=False,
                error=str(e)
            )
            logger.error(f"SQL generation failed", extra={
                "error": str(e),
                "duration_ms": duration * 1000
            })
            raise RuntimeError(f"SQL generation failed: {str(e)}")
    
    def repair_sql(
        self,
        invalid_sql: str,
        error_message: str,
        schema: str
    ) -> str:
        """
        Attempt to repair invalid SQL based on error message.
        
        Args:
            invalid_sql: The SQL query that failed
            error_message: Database error message
            schema: Relevant schema for fixing
            
        Returns:
            Repaired SQL query string
            
        Raises:
            RuntimeError: If repair fails
        """
        start_time = time.time()
        prompt = self._build_repair_prompt(invalid_sql, error_message, schema)
        
        try:
            logger.debug(f"Repairing SQL", extra={
                "error_message": error_message[:100],
                "sql_length": len(invalid_sql)
            })
            
            get_metrics().record_llm_call()
            
            client = OpenAI(
                base_url=self.llm_base_url,
                api_key="ollama"
            )
            
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                top_p=0.1
            )
            
            sql = response.choices[0].message.content.strip()
            sql = self._clean_sql(sql)
            
            duration = time.time() - start_time
            get_metrics().record_operation(
                "repair_sql",
                duration,
                success=True,
                sql_length=len(sql)
            )
            
            logger.info(f"SQL repaired successfully", extra={
                "duration_ms": duration * 1000,
                "sql_length": len(sql)
            })
            
            return sql
        
        except Exception as e:
            duration = time.time() - start_time
            get_metrics().record_operation(
                "repair_sql",
                duration,
                success=False,
                error=str(e)
            )
            logger.error(f"SQL repair failed", extra={
                "error": str(e),
                "duration_ms": duration * 1000
            })
            raise RuntimeError(f"SQL repair failed: {str(e)}")
    
    @staticmethod
    def _build_generation_prompt(schema: str, question: str) -> str:
        """Build the prompt for SQL generation."""
        return f"""You are an expert DuckDB SQL generator.

STRICT RULES:
- Return ONLY executable SQL
- No explanations
- No markdown
- No comments
- SQL must start with SELECT
- ALWAYS qualify columns with table names when joins exist
- NEVER use ambiguous column references
- Use explicit JOIN conditions
- Use DuckDB-compatible syntax only

Schema:
{schema}

Question:
{question}

Generate the SQL query:"""
    
    @staticmethod
    def _build_repair_prompt(invalid_sql: str, error_msg: str, schema: str) -> str:
        """Build the prompt for SQL repair."""
        return f"""You are an expert DuckDB SQL debugger.

Fix the following SQL query that resulted in an error.
Return ONLY the corrected SQL query, no explanations.

Schema:
{schema}

Invalid SQL:
{invalid_sql}

Error:
{error_msg}

Corrected SQL:"""







