"""Backward-compatible entrypoint for loading CSVs into DuckDB."""

import json
from ingestion.index_pipeline import discover_csv_sources, load_csvs_into_duckdb, DEFAULT_DATA_DIR, DEFAULT_DUCKDB_PATH


def main() -> None:
    table_to_csv = discover_csv_sources(DEFAULT_DATA_DIR)
    row_counts = load_csvs_into_duckdb(DEFAULT_DUCKDB_PATH, table_to_csv)
    print(json.dumps({"status": "loaded", "row_counts": row_counts}, indent=2))


if __name__ == "__main__":
    main()