"""
Comprehensive metrics collection and monitoring module.
Tracks performance, latency, error rates, and cache efficiency.
"""
import logging
from datetime import datetime
from collections import defaultdict
from typing import Dict, List, Any
import statistics

logger = logging.getLogger(__name__)


class MetricsCollector:
    """Collect and aggregate RAG pipeline performance metrics."""
    
    def __init__(self):
        """Initialize metrics collector."""
        self.operations: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        self.cache_stats = {
            "embedding_cache_hits": 0,
            "embedding_cache_misses": 0,
            "retrieval_cache_hits": 0,
            "retrieval_cache_misses": 0,
            "sql_cache_hits": 0,
            "sql_cache_misses": 0,
            "result_cache_hits": 0,
            "result_cache_misses": 0,
        }
        self.error_counts: Dict[str, int] = defaultdict(int)
        self.llm_calls = 0
        self.evaluation_summary: Dict[str, Any] = {}
    
    def record_operation(
        self,
        operation: str,
        duration: float,
        success: bool = True,
        error: str = None,
        **metadata
    ):
        """
        Record an operation's performance metrics.
        
        Args:
            operation: Operation name (e.g., 'retrieve_schema', 'generate_sql')
            duration: Duration in seconds
            success: Whether operation succeeded
            error: Error message if failed
            **metadata: Additional context
        """
        record = {
            "timestamp": datetime.utcnow().isoformat(),
            "duration": duration,
            "success": success,
            "error": error,
            **metadata
        }
        
        self.operations[operation].append(record)
        
        if not success:
            self.error_counts[operation] += 1
    
    def record_cache_hit(self, cache_type: str):
        """Record cache hit."""
        self.cache_stats[f"{cache_type}_cache_hits"] += 1
    
    def record_cache_miss(self, cache_type: str):
        """Record cache miss."""
        self.cache_stats[f"{cache_type}_cache_misses"] += 1
    
    def record_llm_call(self):
        """Record LLM API call."""
        self.llm_calls += 1
    
    def get_operation_stats(self, operation: str) -> Dict[str, Any]:
        """
        Get aggregated statistics for an operation.
        
        Returns:
            Dict with latency stats, success rate, error info
        """
        records = self.operations.get(operation, [])
        
        if not records:
            return {}
        
        successful = [r for r in records if r["success"]]
        failed = [r for r in records if not r["success"]]
        
        durations = [r["duration"] for r in successful]
        
        stats = {
            "count": len(records),
            "success_count": len(successful),
            "error_count": len(failed),
            "success_rate": len(successful) / len(records) if records else 0,
        }
        
        if durations:
            stats.update({
                "latency_min": min(durations),
                "latency_max": max(durations),
                "latency_mean": statistics.mean(durations),
                "latency_median": statistics.median(durations),
                "latency_stdev": statistics.stdev(durations) if len(durations) > 1 else 0,
                "latency_p95": sorted(durations)[int(len(durations) * 0.95)] if durations else 0,
                "latency_p99": sorted(durations)[int(len(durations) * 0.99)] if durations else 0,
            })
        
        if failed:
            error_types = defaultdict(int)
            for record in failed:
                error_types[record.get("error", "Unknown")] += 1
            stats["error_breakdown"] = dict(error_types)
        
        return stats
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache hit/miss statistics."""
        stats = {}
        
        for cache_type in ["embedding", "retrieval", "sql", "result"]:
            hits = self.cache_stats[f"{cache_type}_cache_hits"]
            misses = self.cache_stats[f"{cache_type}_cache_misses"]
            total = hits + misses
            
            stats[cache_type] = {
                "hits": hits,
                "misses": misses,
                "total": total,
                "hit_rate": hits / total if total > 0 else 0,
            }
        
        return stats
    
    def record_evaluation_summary(self, summary: Dict[str, Any]):
        """Store the latest offline evaluation summary."""
        self.evaluation_summary = summary

    def get_summary(self) -> Dict[str, Any]:
        """
        Get comprehensive metrics summary.
        
        Returns:
            Dict with all metrics aggregated
        """
        summary = {
            "timestamp": datetime.utcnow().isoformat(),
            "llm_calls": self.llm_calls,
            "total_errors": sum(self.error_counts.values()),
            "cache_stats": self.get_cache_stats(),
            "operations": {},
            "evaluation": self.evaluation_summary,
        }
        
        for operation in self.operations.keys():
            summary["operations"][operation] = self.get_operation_stats(operation)
        
        return summary
    

    
    def reset(self):
        """Reset all metrics."""
        self.operations.clear()
        self.cache_stats = {
            "embedding_cache_hits": 0,
            "embedding_cache_misses": 0,
            "retrieval_cache_hits": 0,
            "retrieval_cache_misses": 0,
            "sql_cache_hits": 0,
            "sql_cache_misses": 0,
            "result_cache_hits": 0,
            "result_cache_misses": 0,
        }
        self.error_counts.clear()
        self.llm_calls = 0
        self.evaluation_summary = {}


# Global metrics instance
_metrics_instance = MetricsCollector()


def get_metrics() -> MetricsCollector:
    """Get the global metrics collector instance."""
    return _metrics_instance
