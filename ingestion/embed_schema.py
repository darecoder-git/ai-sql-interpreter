"""
Backward-compatible entrypoint for schema indexing.

Runs the connected ingestion pipeline that:
- loads CSVs into DuckDB
- builds contextual + proposition chunks
- embeds and indexes into Chroma
"""

from ingestion.index_pipeline import main


if __name__ == "__main__":
    main()