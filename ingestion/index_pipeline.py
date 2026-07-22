"""
Connected ingestion pipeline for loading CSVs into DuckDB and indexing schema chunks in Chroma.

Design goals:
- One command for full ingestion + indexing
- Deterministic chunk IDs for safe re-indexing
- Contextual and proposition chunking for better retrieval quality
- Manifest-based fingerprinting so indexing is one-time unless data changes
"""


import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional

import chromadb
import duckdb
import ollama
"""Thin orchestration entrypoint for full ingestion: raw tables -> RAG index."""

import argparse
import json
import os

from ingestion.duckdb_loader import (
    DEFAULT_DATA_DIR,
    DEFAULT_DUCKDB_PATH,
    discover_csv_sources,
    load_csvs_into_duckdb,
    load_single_csv_into_duckdb,
)
from ingestion.rag_indexer import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_COLLECTION,
    DEFAULT_EMBED_MODEL,
    read_manifest,
    rebuild_full_index,
    index_existing_duckdb,
)


def run_pipeline(
    data_dir: str,
    db_path: str,
    chroma_dir: str,
    collection_name: str,
    embed_model: str,
    chunk_size: int,
    force: bool,
):
    table_to_csv = discover_csv_sources(data_dir)
    existing_manifest = read_manifest(os.getenv("INGESTION_MANIFEST_PATH", "./ingestion/index_manifest.json"))

    if force or not existing_manifest:
        row_counts = load_csvs_into_duckdb(db_path, table_to_csv)
        return rebuild_full_index(
            db_path=db_path,
            chroma_dir=chroma_dir,
            collection_name=collection_name,
            table_to_csv=table_to_csv,
            table_row_counts=row_counts,
            chunk_size=chunk_size,
            embed_model=embed_model,
        )

    return index_existing_duckdb(
        db_path=db_path,
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        table_to_csv=table_to_csv,
        chunk_size=chunk_size,
        embed_model=embed_model,
        existing_manifest=existing_manifest,
        load_table_fn=load_single_csv_into_duckdb,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full ingestion: CSVs into DuckDB, schema chunks into Chroma")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Directory containing CSV files")
    parser.add_argument("--db-path", default=DEFAULT_DUCKDB_PATH, help="DuckDB database path")
    parser.add_argument("--chroma-dir", default=DEFAULT_CHROMA_DIR, help="Chroma persistence directory")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION, help="Chroma collection name")
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL, help="Ollama embedding model")
    parser.add_argument("--chunk-size", type=int, default=900, help="Max chars per schema chunk")
    parser.add_argument("--force", action="store_true", help="Force a full rebuild")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_pipeline(
        data_dir=args.data_dir,
        db_path=args.db_path,
        chroma_dir=args.chroma_dir,
        collection_name=args.collection,
        embed_model=args.embed_model,
        chunk_size=args.chunk_size,
        force=args.force,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
    """Read table/column/type metadata from DuckDB's information schema."""
