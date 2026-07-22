"""Backward-compatible entrypoint for RAG schema indexing.

Use this when DuckDB tables are already loaded and you only want to rebuild the
schema vector index.
"""

import json

import duckdb

from ingestion.duckdb_loader import DEFAULT_DATA_DIR, DEFAULT_DUCKDB_PATH, discover_csv_sources
from ingestion.rag_indexer import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_COLLECTION,
    DEFAULT_EMBED_MODEL,
    fetch_table_row_counts,
    rebuild_full_index,
)


if __name__ == "__main__":
    table_to_csv = discover_csv_sources(DEFAULT_DATA_DIR)
    connection = duckdb.connect(DEFAULT_DUCKDB_PATH)
    try:
        row_counts = fetch_table_row_counts(connection, list(table_to_csv.keys()))
    finally:
        connection.close()
    result = rebuild_full_index(
        db_path=DEFAULT_DUCKDB_PATH,
        chroma_dir=DEFAULT_CHROMA_DIR,
        collection_name=DEFAULT_COLLECTION,
        table_to_csv=table_to_csv,
        table_row_counts=row_counts,
        chunk_size=900,
        embed_model=DEFAULT_EMBED_MODEL,
    )
    print(json.dumps(result, indent=2))