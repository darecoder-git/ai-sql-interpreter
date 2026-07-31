# AI SQL Interpreter - RAG-Powered SQL Generation

A production-ready system that converts natural language questions into SQL queries using Retrieval-Augmented Generation (RAG), with automatic SQL repair, caching, and comprehensive monitoring.

![Overview](image.png)
## 📋 Table of Contents

- [Architecture](#architecture)
- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [API Documentation](#api-documentation)
- [Monitoring & Metrics](#monitoring--metrics)
- [Caching Strategy](#caching-strategy)
- [Configuration](#configuration)
- [Project Structure](#project-structure)

## 🏗️ Architecture

### System Design

The system is built on **stateless services** with a **thin orchestration layer**:

```
User Question
    ↓
[Streamlit Frontend]
    ↓
POST /query → [FastAPI]
    ↓
[QueryOrchestrator] - Coordinates services, no business logic
    ├→ RetrievalService - Vector search for schema
    ├→ SQLService - LLM-based SQL generation & repair
    ├→ SQLValidator - Syntax validation & safety checks
    ├→ ExecutionService - DuckDB query execution
    ├→ ChartService - Visualization generation
    └→ MetricsCollector - Performance tracking
    ↓
Response with results, chart, metrics
    ↓
[Display to User]
```

### Service Responsibilities

| Service | Purpose | Stateless |
|---------|---------|-----------|
| **RetrievalService** | Semantic search for relevant schema via vector embeddings | ✅ |
| **SQLService** | Generate SQL from NL + schema, repair on failure | ✅ |
| **ExecutionService** | Execute SQL on DuckDB, return results with timing | ✅ |
| **ChartService** | Convert results to Plotly visualizations | ✅ |
| **SQLValidator** | Validate SQL syntax & block dangerous queries | ✅ |
| **QueryOrchestrator** | Coordinate services, track metrics (no business logic) | ✅ |

## ✨ Features

### 🤖 Smart SQL Generation
- Natural language to SQL conversion via LLM
- Schema-aware prompts for accurate queries
- Markdown/formatting cleanup
- DuckDB-optimized syntax

### 🔧 Automatic SQL Repair
- Detects query execution failures
- Uses LLM to analyze errors and repair SQL
- Configurable retry attempts
- Transparent to users

### ⚡ Multi-Level Caching
- **Embedding Cache**: Cache schema search results (1hr TTL)
- **SQL Cache**: Cache generated SQL for identical questions (24hr TTL)
- **Result Cache**: Cache query results (1hr TTL)
- **Automatic Expiration**: TTL-based cleanup

### 📊 Comprehensive Monitoring
- **Latency Tracking**: Min, max, mean, p95, p99 per operation
- **Error Rates**: Success/failure per operation
- **Cache Statistics**: Hit/miss rates by cache type
- **LLM Call Counting**: Track LLM API usage
- **Structured Logging**: JSON logs with context

### 📈 Multiple Visualization Types
- Auto-detect temporal columns → Line charts
- Auto-detect categorical columns → Bar charts
- Graceful degradation if chart unsuitable
- Plotly interactive visualizations

### 🔒 Safety & Validation
- Block dangerous SQL keywords (DROP, DELETE, TRUNCATE, etc.)
- Validate all generated SQL before execution
- Only allow SELECT queries
- Comprehensive error messages

## 🛠️ Installation

### Prerequisites

- Python 3.8+
- DuckDB
- Ollama (for local LLM inference)
- Chroma (vector database)
- Git

### Setup Steps

1. **Clone repository**
   ```bash
   git clone <repo-url>
   cd ai-sql-interpreter
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set environment variables**
   ```bash
   cp .env.example .env
   # Edit .env with your configuration
   ```

5. **Load raw CSVs into DuckDB**
  ```bash
  python ingestion/build_schema_index.py
  ```

6. **Build the RAG schema index**
  ```bash
  # Creates one schema document per table and embeds it into Chroma
  python ingestion/embed_schema.py
  ```

8. **Optional: enable Hugging Face reranker**
  ```bash
  # Install optional dependency
  pip install sentence-transformers
  ```

  Then set in `.env`:
  ```bash
  RERANKER_ENABLED=true
  RERANKER_MODEL=BAAI/bge-reranker-base
  RERANKER_CANDIDATE_MULTIPLIER=3
  ```

  The indexer will warn if a single table document grows beyond the recommended size threshold, but it still keeps the table as one document unless you choose to change that policy later.

7. **Or run the full connected pipeline**
  ```bash
  # Loads CSVs into DuckDB and then incrementally rebuilds only changed table documents
  python ingestion/index_pipeline.py
  ```

  Re-running the full pipeline performs incremental updates for only changed or new tables. Use `--force` to rebuild everything.

  ```bash
  # Force a full rebuild when data or indexing strategy changes
  python ingestion/index_pipeline.py --force
  ```

## 🚀 Quick Start

### Option 1: Development Mode (Both Services)

```bash
# Terminal 1: Start backend API
python -m uvicorn backend.api.main:app --reload --host 0.0.0.0 --port 8000

# Terminal 2: Start frontend
streamlit run frontend/app.py
```

Visit `http://localhost:8501` in your browser.

### Option 2: Backend Only (API Testing)

```bash
python -m uvicorn backend.api.main:app --host 0.0.0.0 --port 8000
```

Test with curl:
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What were the top 5 products by revenue?"}'
```

### Evaluation Dataset and Metrics

A benchmark dataset is now included at [data/evaluation_dataset.json](data/evaluation_dataset.json) and can be run with:

```bash
python -m backend.monitoring.evaluation_runner --dataset data/evaluation_dataset.json --output data/evaluation_results.json
```

The runner emits production-grade metrics such as:
- success rate
- exact match rate
- execution success rate
- mean/median/p95/p99 latency
- error breakdown
- average repair attempts

You can also trigger it over HTTP:

```bash
curl -X POST http://localhost:8000/evaluation/run
```

## 📡 API Documentation

### Endpoints

#### `POST /query`
Process a natural language question and return SQL results.

**Request:**
```json
{
  "question": "What were top selling categories in 2018?"
}
```

**Response:**
```json
{
  "question": "What were top selling categories in 2018?",
  "generated_sql": "SELECT category, SUM(sales) as total_sales FROM products ...",
  "results": [
    {"category": "electronics", "total_sales": 50000},
    {"category": "fashion", "total_sales": 45000}
  ],
  "columns": ["category", "total_sales"],
  "execution_time": 0.234,
  "chart": {"type": "bar", "data": {...}},
  "repair_attempts": 0,
  "error": null
}
```

#### `GET /metrics`
Get comprehensive system metrics.

**Response:**
```json
{
  "timestamp": "2026-07-02T10:30:00.000Z",
  "llm_calls": 42,
  "total_errors": 3,
  "cache_stats": {
    "embedding": {"hits": 15, "misses": 5, "hit_rate": 0.75},
    "sql": {"hits": 8, "misses": 2, "hit_rate": 0.8},
    "retrieval": {"hits": 12, "misses": 3, "hit_rate": 0.8},
    "result": {"hits": 20, "misses": 10, "hit_rate": 0.67}
  },
  "operations": {
    "retrieve_schema": {
      "count": 18,
      "success_rate": 1.0,
      "latency_mean": 0.45,
      "latency_p95": 0.89,
      "latency_p99": 1.02
    },
    "generate_sql": {
      "count": 10,
      "success_rate": 1.0,
      "latency_mean": 2.34,
      "latency_p95": 3.45,
      "error_breakdown": {}
    }
  }
}
```

#### `GET /metrics/cache`
Get cache statistics only.

**Response:**
```json
{
  "embedding": {"hits": 15, "misses": 5, "total": 20, "hit_rate": 0.75},
  "retrieval": {"hits": 12, "misses": 3, "total": 15, "hit_rate": 0.8},
  "sql": {"hits": 8, "misses": 2, "total": 10, "hit_rate": 0.8},
  "result": {"hits": 20, "misses": 10, "total": 30, "hit_rate": 0.67}
}
```

#### `GET /health`
Health check endpoint.

**Response:**
```json
{"status": "healthy"}
```

#### `POST /metrics/reset`
Reset all metrics (useful for testing).

## 📊 Monitoring & Metrics

### What's Tracked

1. **Operation Latency**
   - Min, max, mean, median latency
   - Percentiles: p95, p99
   - Standard deviation

2. **Error Tracking**
   - Success/failure rates per operation
   - Error breakdown by type
   - Total error count

3. **Cache Performance**
   - Hit/miss counts
   - Hit rates per cache type
   - Cache size statistics

4. **LLM Usage**
   - Total LLM calls
   - Reduced calls via caching
   - Cost optimization insights

### Accessing Metrics

**In code:**
```python
from backend.monitoring.metrics import get_metrics

metrics = get_metrics()
summary = metrics.get_summary()
print(f"LLM Calls: {summary['llm_calls']}")
print(f"Cache Hit Rates: {summary['cache_stats']}")
print(f"Operations: {summary['operations']}")
```

**Via API:**
```bash
curl http://localhost:8000/metrics | jq '.'
```

**In logs:**
Metrics are logged as structured JSON, parseable by any logging system.

## 💾 Caching Strategy

### Cache Types

| Cache Type | TTL | Use Case | Saved Operations |
|-----------|-----|----------|------------------|
| **Embedding** | 1 hour | Schema search for repeated questions | Vector embedding + search |
| **Retrieval** | 1 hour | Schema context for identical questions | Chroma query |
| **SQL** | 24 hours | Generated SQL for same questions | LLM API call |
| **Result** | 1 hour | Query results for identical questions | DuckDB execution |

### Cache Keys

- **Embedding/Retrieval**: `question:n_results`
- **SQL**: `sql:question:schema_hash`
- **Result**: `result:query` or `result_with_cols:query`

### Cache Statistics

Monitor cache effectiveness via `/metrics/cache`:
```json
{
  "embedding": {"hits": 100, "misses": 25, "hit_rate": 0.80},
  "sql": {"hits": 80, "misses": 20, "hit_rate": 0.80},
  "retrieval": {"hits": 90, "misses": 10, "hit_rate": 0.90},
  "result": {"hits": 150, "misses": 50, "hit_rate": 0.75}
}
```

High cache hit rates (>70%) indicate good reuse and cost savings.

## ⚙️ Configuration

### Environment Variables

Create `.env` file:

```bash
# Database
DUCKDB_PATH=./data/ecommerce.duckdb
CHROMA_PERSIST_DIR=./chroma

# LLM
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=llama3

# Caching (seconds)
CACHE_TTL=3600          # 1 hour for embeddings/results
SQL_CACHE_TTL=86400     # 24 hours for SQL

# Logging
LOG_LEVEL=INFO          # DEBUG, INFO, WARNING, ERROR

# API
API_HOST=0.0.0.0
API_PORT=8000
```

## 📁 Project Structure

```
ai-sql-interpreter/
├── backend/
│   ├── api/
│   │   └── main.py              # FastAPI application
│   ├── config.py                # Configuration loading
│   ├── database/
│   │   └── duckdb_client.py     # DuckDB wrapper
│   ├── monitoring/
│   │   ├── logger.py            # Structured logging
│   │   └── metrics.py           # Metrics collection
│   ├── pipelines/
│   │   └── query_orchestrator.py # Main orchestration
│   ├── services/
│   │   ├── retrieval_service.py # Schema retrieval
│   │   ├── sql_service.py       # SQL generation
│   │   ├── execution_service.py # Query execution
│   │   ├── chart_service.py     # Visualization
│   │   └── cache_service.py     # Caching layer
│   └── validation/
│       └── sql_validator.py     # SQL safety checks
├── frontend/
│   └── app.py                   # Streamlit UI
├── ingestion/
│   ├── build_schema_index.py    # Load data to DuckDB
│   ├── chunk_schema.py          # Split schema
│   └── embed_schema.py          # Create embeddings
├── data/
│   ├── *.csv                    # Source data files
│   └── ecommerce.duckdb         # Database file
├── chroma/                      # Vector store
└── README.md                    # This file
```

## 🔍 Logging

### Log Format

Logs are output as structured JSON:

```json
{
  "timestamp": "2026-07-02T10:30:00.000Z",
  "level": "INFO",
  "logger": "backend.services.sql_service",
  "message": "SQL generated successfully",
  "function": "generate_sql",
  "line": 95,
  "duration_ms": 2340.0,
  "sql_length": 156
}
```

### Log Levels

- `DEBUG`: Detailed diagnostic information
- `INFO`: General informational messages
- `WARNING`: Warning messages for recoverable issues
- `ERROR`: Error messages for failures

### Viewing Logs

All services log to stdout with timestamps and context fields.

```bash
# Color-coded logs with jq
python -m uvicorn backend.api.main:app 2>&1 | jq '.level, .message'

# Filter by operation
python -m uvicorn backend.api.main:app 2>&1 | jq 'select(.logger | contains("sql_service"))'
```

## 📈 Performance Tuning

### Optimization Tips

1. **Increase Cache TTL** for stable schemas
2. **Batch similar questions** to maximize cache hits
3. **Monitor LLM latency** and consider faster models
4. **Use larger `n_results`** for better schema context
5. **Pre-warm cache** with common questions

### Metrics to Monitor

```
High latency? Check:
  - LLM response time (/metrics under generate_sql)
  - DuckDB execution time (/metrics under execute_query)
  - Chroma search latency (/metrics under retrieve_schema)

High error rate? Check:
  - SQL generation failures in /metrics
  - Repair attempts in query responses
  - Error breakdown in /metrics
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure logging and metrics are integrated
5. Submit pull request

## 📝 License

MIT License - See LICENSE file for details

## 🆘 Troubleshooting

### "Could not connect to backend"
- Ensure backend is running: `python -m uvicorn backend.api.main:app --reload`
- Check BACKEND_URL in frontend/.env

### "No relevant schema found"
- Run `python ingestion/embed_schema.py` to generate embeddings
- Check Chroma directory exists and contains data

### "Schema retrieval failed"
- Verify Ollama is running: `ollama serve`
- Check nomic-embed-text model is available: `ollama pull nomic-embed-text`

### High LLM latency
- Check Ollama is running
- Try running: `ollama pull llama3`
- Monitor system resources (CPU/memory)

### Cache not working
- Check LOG_LEVEL=DEBUG to see cache hits
- Verify TTL settings in .env
- Run `/metrics/reset` if needed

## 📚 Documentation

- [Architecture Overview](/memories/repo/architecture.md)
- [System Overview](/memories/repo/system-overview.md)
- [Project Assessment](/memories/repo/project-assessment.md)

---

**Last Updated**: July 2, 2026
**Version**: 1.0.0
