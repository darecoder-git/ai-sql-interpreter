# Logging, Caching & Monitoring Quick Reference

## 🔍 Monitoring Endpoints

### Get All Metrics
```bash
curl http://localhost:8000/metrics | jq '.'
```

Response includes:
- LLM call counts
- Error rates per operation
- Cache hit/miss statistics
- Latency percentiles (min, max, mean, p95, p99)

### Get Cache Statistics Only
```bash
curl http://localhost:8000/metrics/cache | jq '.'
```

Output:
```json
{
  "embedding": {"hits": 100, "misses": 25, "hit_rate": 0.80},
  "retrieval": {"hits": 90, "misses": 10, "hit_rate": 0.90},
  "sql": {"hits": 80, "misses": 20, "hit_rate": 0.80},
  "result": {"hits": 150, "misses": 50, "hit_rate": 0.75}
}
```

### Reset All Metrics
```bash
curl -X POST http://localhost:8000/metrics/reset
```

## 📊 Interpreting Metrics

### Cache Hit Rates
- **> 80%**: Excellent - System is reusing cached results well
- **50-80%**: Good - Reasonable reuse
- **< 50%**: Poor - Consider investigating query patterns

### Latency Metrics
```
From operations.generate_sql:
- latency_mean: 2.34      # Average generation time
- latency_p95: 3.45       # 95% of requests finish by this time
- latency_p99: 4.12       # 99% of requests finish by this time
```

### Error Tracking
```
From operations.execute_query:
- success_rate: 0.95      # 95% success, 5% failures
- error_breakdown: {      # Types of errors
    "column not found": 2,
    "table not found": 1
  }
```

## 📝 Logging Examples

### View All Logs
```bash
python -m uvicorn backend.api.main:app 2>&1 | jq '.'
```

### Filter by Service
```bash
# Only SQL service logs
python -m uvicorn backend.api.main:app 2>&1 | jq 'select(.logger | contains("sql_service"))'

# Only retrieval service
python -m uvicorn backend.api.main:app 2>&1 | jq 'select(.logger | contains("retrieval_service"))'
```

### Filter by Level
```bash
# Only errors
python -m uvicorn backend.api.main:app 2>&1 | jq 'select(.level == "ERROR")'

# Only warnings and errors
python -m uvicorn backend.api.main:app 2>&1 | jq 'select(.level | IN("WARNING", "ERROR"))'
```

### Search by Message
```bash
# Cache hits
python -m uvicorn backend.api.main:app 2>&1 | jq 'select(.message | contains("cache hit"))'

# SQL repair attempts
python -m uvicorn backend.api.main:app 2>&1 | jq 'select(.message | contains("repair"))'
```

### Extract Performance Data
```bash
# Get latency of all SQL generations
python -m uvicorn backend.api.main:app 2>&1 | jq 'select(.message | contains("SQL generated")).duration_ms'

# Get cache performance
python -m uvicorn backend.api.main:app 2>&1 | jq 'select(.message | contains("cache")).cache_hit'
```

## 🎯 Caching Strategy

### What Gets Cached

1. **Embedding Cache** (1 hour)
   - Caches schema search results for identical questions
   - Saves Ollama embedding calls + Chroma searches
   - Key: `question:n_results`

2. **SQL Cache** (24 hours)
   - Caches generated SQL for identical questions
   - Saves LLM API calls
   - Key: `sql:question:schema_hash`

3. **Result Cache** (1 hour)
   - Caches query results for identical SQL
   - Saves DuckDB execution
   - Key: `result:query` or `result_with_cols:query`

### Cache Sizes
Monitor cache health:
```python
from backend.services.cache_service import CacheService

cache = CacheService()
stats = cache.get_stats()
print(f"Total entries: {stats['total_entries']}")
print(f"Valid entries: {stats['valid_entries']}")
print(f"Expired entries: {stats['expired_entries']}")
```

## 🚨 Alert Conditions

**High Error Rate (> 10%)**
- Check LLM availability: `ollama serve`
- Check DuckDB path: Verify DUCKDB_PATH env var
- Review error_breakdown in metrics

**Low Cache Hit Rate (< 50%)**
- Check TTL settings are appropriate
- Monitor query diversity
- Consider increasing cache TTL

**High Latency (p95 > 5s)**
- Check LLM response time (typically 2-3s)
- Check DuckDB performance (heavy queries)
- Monitor system resources

**High LLM Calls (frequent spikes)**
- Cache not working - check cache TTL
- Too many unique questions - increase TTL
- Check cache_misses > cache_hits

## 💡 Performance Tuning

### Scenario 1: Many Identical Queries
**Goal**: Maximize cache hit rate

```bash
# Current metrics
curl http://localhost:8000/metrics/cache

# If hit_rate < 70%:
# 1. Increase SQL_CACHE_TTL in .env
# 2. Increase CACHE_TTL in .env
# 3. Restart backend
```

### Scenario 2: Slow SQL Generation
**Goal**: Reduce latency

```bash
# Check operation latency
curl http://localhost:8000/metrics | jq '.operations.generate_sql'

# If latency_mean > 3s:
# 1. Check Ollama is healthy: ollama pull llama3
# 2. Try faster model: LLM_MODEL=neural-chat
# 3. Monitor system resources
```

### Scenario 3: High Error Rates
**Goal**: Improve reliability

```bash
# Check error breakdown
curl http://localhost:8000/metrics | jq '.operations.execute_query.error_breakdown'

# Common issues:
# - "column not found": Schema not updated, run embed_schema.py
# - "table not found": Data not loaded, run build_schema_index.py
# - "syntax error": LLM quality issue, use better model
```

## 📈 Usage Example: Complete Monitoring Setup

```python
import requests
import json
from datetime import datetime

def monitor_system():
    """Get comprehensive system health metrics."""
    metrics = requests.get("http://localhost:8000/metrics").json()
    
    print(f"\n=== System Metrics [{metrics['timestamp']}] ===\n")
    
    # LLM Usage
    print(f"LLM Calls: {metrics['llm_calls']}")
    print(f"Total Errors: {metrics['total_errors']}")
    
    # Cache Performance
    print(f"\n=== Cache Performance ===")
    for cache_type, stats in metrics['cache_stats'].items():
        print(f"{cache_type:12} | Hits: {stats['hits']:3d} | Misses: {stats['misses']:3d} | Rate: {stats['hit_rate']:.1%}")
    
    # Operation Performance
    print(f"\n=== Operation Latency ===")
    for op, stats in metrics['operations'].items():
        if 'latency_mean' in stats:
            print(f"{op:25} | Mean: {stats['latency_mean']:.2f}s | P95: {stats['latency_p95']:.2f}s | Success: {stats['success_rate']:.1%}")
    
    return metrics

if __name__ == "__main__":
    monitor_system()
```

Run it:
```bash
python monitor.py
```

Output:
```
=== System Metrics [2026-07-02T10:30:00.000Z] ===

LLM Calls: 42
Total Errors: 3

=== Cache Performance ===
embedding   | Hits: 100 | Misses:  25 | Rate: 80.0%
retrieval   | Hits:  90 | Misses:  10 | Rate: 90.0%
sql         | Hits:  80 | Misses:  20 | Rate: 80.0%
result      | Hits: 150 | Misses:  50 | Rate: 75.0%

=== Operation Latency ===
retrieve_schema              | Mean: 0.45s | P95: 0.89s | Success: 100.0%
generate_sql                 | Mean: 2.34s | P95: 3.45s | Success: 100.0%
execute_query_with_columns   | Mean: 0.12s | P95: 0.25s | Success: 100.0%
process_question             | Mean: 3.12s | P95: 4.56s | Success: 95.0%
```

## 🔧 Advanced Configuration

### Custom Log Filtering in Code

```python
import logging
from backend.monitoring.logger import setup_logger

logger = setup_logger("my_module", "DEBUG")

# Log with context
logger.info(f"Processing query", extra={
    "question_length": len(question),
    "user_id": "user_123",
    "session_id": "sess_456"
})

# This outputs as structured JSON with all context
```

### Custom Metrics Recording

```python
from backend.monitoring.metrics import get_metrics

metrics = get_metrics()

# Record a custom operation
metrics.record_operation(
    operation="custom_operation",
    duration=0.5,
    success=True,
    custom_field="value"
)

# Get aggregated stats
stats = metrics.get_operation_stats("custom_operation")
```

---

**Updated**: July 2, 2026
**Version**: 1.0.0
