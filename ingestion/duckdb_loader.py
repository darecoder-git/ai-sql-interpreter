"""DuckDB ingestion utilities.

This module owns raw table ingestion only:
- discover CSV sources
- load CSV files into DuckDB tables
- reload a single table during incremental ingestion
"""

import os
from pathlib import Path
from typing import Dict

import duckdb


DEFAULT_DUCKDB_PATH = os.getenv("DUCKDB_PATH", "./data/ecommerce.duckdb")
DEFAULT_DATA_DIR = os.getenv("DATA_DIR", "./data")


def discover_csv_sources(data_dir: str) -> Dict[str, str]:
    """Find CSV files and map them to normalized DuckDB table names."""
    base = Path(data_dir)
    if not base.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    csv_files = sorted(base.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in: {data_dir}")

    table_map: Dict[str, str] = {}
    for csv_path in csv_files:
        table_name = csv_path.stem.lower().replace("-", "_").replace(" ", "_")
        table_map[table_name] = str(csv_path.resolve())
    return table_map


def load_csvs_into_duckdb(db_path: str, table_to_csv: Dict[str, str]) -> Dict[str, int]:
    """Load all CSV files into DuckDB tables and return row counts."""
    conn = duckdb.connect(db_path)
    row_counts: Dict[str, int] = {}
    try:
        for table_name, csv_path in table_to_csv.items():
            conn.execute(
                f"""
                CREATE OR REPLACE TABLE {table_name} AS
                SELECT *
                FROM read_csv_auto('{csv_path}')
                """
            )
            row_count = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
            row_counts[table_name] = int(row_count)
            print(f"Loaded table '{table_name}' ({row_count} rows)")
    finally:
        conn.close()

    return row_counts


def load_single_csv_into_duckdb(db_path: str, table_name: str, csv_path: str) -> int:
    """Reload a single CSV into DuckDB and return its row count."""
    conn = duckdb.connect(db_path)
    try:
        conn.execute(
            f"""
            CREATE OR REPLACE TABLE {table_name} AS
            SELECT *
            FROM read_csv_auto('{csv_path}')
            """
        )
        row_count = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
        print(f"Loaded table '{table_name}' ({row_count} rows)")
        return int(row_count)
    finally:
        conn.close()
