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
from typing import Dict, List, Any, Tuple

import chromadb
import duckdb
import ollama


DEFAULT_DUCKDB_PATH = os.getenv("DUCKDB_PATH", "./data/ecommerce.duckdb")
DEFAULT_CHROMA_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma")
DEFAULT_COLLECTION = os.getenv("CHROMA_COLLECTION", "schema_metadata")
DEFAULT_DATA_DIR = os.getenv("DATA_DIR", "./data")
DEFAULT_EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
DEFAULT_MANIFEST_PATH = os.getenv("INGESTION_MANIFEST_PATH", "./ingestion/index_manifest.json")


@dataclass
class ColumnInfo:
    table_name: str
    column_name: str
    data_type: str


def discover_csv_sources(data_dir: str) -> Dict[str, str]:
    """Find CSV files and map them to DuckDB table names."""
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


def fetch_schema(conn: duckdb.DuckDBPyConnection) -> List[ColumnInfo]:
    """Read table/column/type metadata from DuckDB's information schema."""
    rows = conn.execute(
        """
        SELECT table_name, column_name, data_type
        FROM information_schema.columns
        WHERE table_schema = 'main'
        ORDER BY table_name, ordinal_position
        """
    ).fetchall()

    return [ColumnInfo(table_name=r[0], column_name=r[1], data_type=r[2]) for r in rows]


def group_columns_by_table(schema: List[ColumnInfo]) -> Dict[str, List[ColumnInfo]]:
    grouped: Dict[str, List[ColumnInfo]] = {}
    for col in schema:
        grouped.setdefault(col.table_name, []).append(col)
    return grouped


def infer_table_relationships(grouped_schema: Dict[str, List[ColumnInfo]]) -> List[Tuple[str, str, str]]:
    """Infer likely FK-like relationships using *_id column naming convention."""
    table_names = set(grouped_schema.keys())
    relations: List[Tuple[str, str, str]] = []

    for table_name, cols in grouped_schema.items():
        col_names = {c.column_name for c in cols}
        for col_name in col_names:
            if not col_name.endswith("_id") or col_name == "id":
                continue

            candidate_root = col_name[:-3]
            candidates = [candidate_root, f"{candidate_root}s"]
            for parent_table in candidates:
                if parent_table in table_names and parent_table != table_name and "id" in {
                    c.column_name for c in grouped_schema[parent_table]
                }:
                    relations.append((table_name, col_name, parent_table))
                    break

    return relations


def build_contextual_chunks(
    grouped_schema: Dict[str, List[ColumnInfo]],
    table_row_counts: Dict[str, int],
    chunk_size: int,
) -> List[Dict[str, Any]]:
    """
    Build table-level contextual chunks by aggregating related schema facts.
    Chunks are split by max character size to keep embedding inputs bounded.
    """
    chunks: List[Dict[str, Any]] = []

    for table_name, cols in grouped_schema.items():
        lines = [
            f"Table: {table_name}",
            f"Estimated Rows: {table_row_counts.get(table_name, 0)}",
            "Columns:",
        ]
        for col in cols:
            lines.append(f"- {col.column_name} ({col.data_type})")

        # Split long table context into bounded chunks.
        current: List[str] = []
        current_len = 0
        for line in lines:
            line_len = len(line) + 1
            if current and current_len + line_len > chunk_size:
                text = "\n".join(current)
                chunks.append(
                    {
                        "chunk_type": "contextual",
                        "table": table_name,
                        "text": text,
                    }
                )
                current = [line]
                current_len = line_len
            else:
                current.append(line)
                current_len += line_len

        if current:
            chunks.append(
                {
                    "chunk_type": "contextual",
                    "table": table_name,
                    "text": "\n".join(current),
                }
            )

    return chunks


def build_proposition_chunks(
    grouped_schema: Dict[str, List[ColumnInfo]],
    relationships: List[Tuple[str, str, str]],
) -> List[Dict[str, Any]]:
    """
    Build proposition chunks: compact, query-oriented facts.
    This is a lightweight alternative to full LLM proposition extraction.
    """
    chunks: List[Dict[str, Any]] = []

    for table_name, cols in grouped_schema.items():
        col_names = [c.column_name for c in cols]
        chunks.append(
            {
                "chunk_type": "proposition",
                "table": table_name,
                "text": (
                    f"{table_name} contains {len(cols)} columns. "
                    f"Important fields include: {', '.join(col_names[:12])}."
                ),
            }
        )

        time_columns = [c.column_name for c in cols if any(x in c.column_name.lower() for x in ["date", "time", "year", "month"])]
        metric_columns = [
            c.column_name
            for c in cols
            if any(x in c.column_name.lower() for x in ["price", "amount", "total", "qty", "quantity", "revenue", "sales"])
        ]
        if time_columns:
            chunks.append(
                {
                    "chunk_type": "proposition",
                    "table": table_name,
                    "text": f"{table_name} supports time filtering with columns: {', '.join(time_columns)}.",
                }
            )
        if metric_columns:
            chunks.append(
                {
                    "chunk_type": "proposition",
                    "table": table_name,
                    "text": f"{table_name} contains measurable metrics: {', '.join(metric_columns)}.",
                }
            )

    for child_table, child_key, parent_table in relationships:
        chunks.append(
            {
                "chunk_type": "proposition",
                "table": child_table,
                "text": (
                    f"Join relationship: {child_table}.{child_key} likely references "
                    f"{parent_table}.id."
                ),
            }
        )

    return chunks


def stable_chunk_id(text: str, chunk_type: str, table: str) -> str:
    seed = f"{chunk_type}::{table}::{text}".encode("utf-8")
    return hashlib.sha256(seed).hexdigest()[:20]


def embed_and_index_chunks(
    chunks: List[Dict[str, Any]],
    chroma_dir: str,
    collection_name: str,
    embed_model: str,
    reset_collection: bool,
) -> int:
    """Embed chunks with Ollama and write them to Chroma."""
    client = chromadb.PersistentClient(path=chroma_dir)

    if reset_collection:
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass

    collection = client.get_or_create_collection(name=collection_name)

    ids: List[str] = []
    documents: List[str] = []
    embeddings: List[List[float]] = []
    metadatas: List[Dict[str, Any]] = []

    for chunk in chunks:
        text = chunk["text"]
        chunk_id = stable_chunk_id(text, chunk["chunk_type"], chunk["table"])
        embedding = ollama.embeddings(model=embed_model, prompt=text)["embedding"]

        ids.append(chunk_id)
        documents.append(text)
        embeddings.append(embedding)
        metadatas.append(
            {
                "chunk_type": chunk["chunk_type"],
                "table": chunk["table"],
                "embedded_at": datetime.now(timezone.utc).isoformat(),
            }
        )

    if ids:
        collection.add(ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas)

    return len(ids)


def source_fingerprint(table_to_csv: Dict[str, str], chunk_size: int, embed_model: str) -> str:
    """Build deterministic fingerprint to detect if ingestion/index is up to date."""
    material: List[str] = [f"chunk_size={chunk_size}", f"embed_model={embed_model}"]
    for table_name, csv_path in sorted(table_to_csv.items()):
        stat = os.stat(csv_path)
        material.append(
            f"{table_name}|{csv_path}|size={stat.st_size}|mtime={int(stat.st_mtime)}"
        )
    payload = "\n".join(material).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_manifest(manifest_path: str) -> Dict[str, Any]:
    path = Path(manifest_path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_manifest(manifest_path: str, payload: Dict[str, Any]) -> None:
    path = Path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_pipeline(
    data_dir: str,
    db_path: str,
    chroma_dir: str,
    collection_name: str,
    embed_model: str,
    chunk_size: int,
    force: bool,
) -> Dict[str, Any]:
    """Run full one-time ingestion pipeline if source fingerprint changed."""
    table_to_csv = discover_csv_sources(data_dir)
    fingerprint = source_fingerprint(table_to_csv, chunk_size, embed_model)

    existing_manifest = read_manifest(DEFAULT_MANIFEST_PATH)
    if not force and existing_manifest.get("fingerprint") == fingerprint:
        print("Ingestion/index is up to date. Use --force to rebuild.")
        return {"status": "skipped", "reason": "up_to_date", "fingerprint": fingerprint}

    table_row_counts = load_csvs_into_duckdb(db_path, table_to_csv)

    conn = duckdb.connect(db_path)
    try:
        schema = fetch_schema(conn)
    finally:
        conn.close()

    grouped_schema = group_columns_by_table(schema)
    relationships = infer_table_relationships(grouped_schema)
    contextual_chunks = build_contextual_chunks(grouped_schema, table_row_counts, chunk_size)
    proposition_chunks = build_proposition_chunks(grouped_schema, relationships)
    all_chunks = contextual_chunks + proposition_chunks

    chunk_count = embed_and_index_chunks(
        chunks=all_chunks,
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        embed_model=embed_model,
        reset_collection=True,
    )

    manifest_payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "fingerprint": fingerprint,
        "db_path": db_path,
        "chroma_dir": chroma_dir,
        "collection_name": collection_name,
        "embed_model": embed_model,
        "chunk_size": chunk_size,
        "table_count": len(grouped_schema),
        "column_count": len(schema),
        "relationship_count": len(relationships),
        "contextual_chunk_count": len(contextual_chunks),
        "proposition_chunk_count": len(proposition_chunks),
        "indexed_chunk_count": chunk_count,
        "row_counts": table_row_counts,
    }
    write_manifest(DEFAULT_MANIFEST_PATH, manifest_payload)

    return {"status": "rebuilt", **manifest_payload}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one-time ingestion + schema indexing pipeline")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Directory containing CSV files")
    parser.add_argument("--db-path", default=DEFAULT_DUCKDB_PATH, help="DuckDB database path")
    parser.add_argument("--chroma-dir", default=DEFAULT_CHROMA_DIR, help="Chroma persistence directory")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION, help="Chroma collection name")
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL, help="Ollama embedding model")
    parser.add_argument("--chunk-size", type=int, default=900, help="Max chars for contextual chunks")
    parser.add_argument("--force", action="store_true", help="Force rebuild even if fingerprint is unchanged")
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
