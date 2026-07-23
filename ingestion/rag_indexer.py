"""RAG schema indexing utilities.

This module owns schema-document construction, embedding, and Chroma indexing.
It intentionally does not load CSV files; raw table ingestion lives in duckdb_loader.py.
"""

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
import duckdb
import ollama

from ingestion.duckdb_loader import DEFAULT_DUCKDB_PATH


logger = logging.getLogger(__name__)


DEFAULT_CHROMA_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma")
DEFAULT_COLLECTION = os.getenv("CHROMA_COLLECTION", "schema_metadata")
DEFAULT_EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
DEFAULT_MANIFEST_PATH = os.getenv("INGESTION_MANIFEST_PATH", "./ingestion/index_manifest.json")
DEFAULT_TABLE_DOC_WARN_CHARS = int(os.getenv("TABLE_DOC_WARN_CHARS", "6000"))
DEFAULT_TABLE_DOC_MAX_CHARS = int(os.getenv("TABLE_DOC_MAX_CHARS", "12000"))


@dataclass
class ColumnInfo:
    table_name: str
    column_name: str
    data_type: str


@dataclass
class TableIndexState:
    table_name: str
    csv_path: str
    fingerprint: str
    row_count: int
    chunk_ids: List[str]
    column_count: int
    contextual_chunk_count: int
    document_length: int
    oversized_document: bool


def fetch_schema(conn: duckdb.DuckDBPyConnection) -> List[ColumnInfo]:
    """Read schema metadata from DuckDB information_schema."""
    rows = conn.execute(
        """
        SELECT table_name, column_name, data_type
        FROM information_schema.columns
        WHERE table_schema = 'main'
        ORDER BY table_name, ordinal_position
        """
    ).fetchall()
    return [ColumnInfo(table_name=row[0], column_name=row[1], data_type=row[2]) for row in rows]


def fetch_schema_for_tables(conn: duckdb.DuckDBPyConnection, table_names: List[str]) -> List[ColumnInfo]:
    """Read schema metadata for a subset of tables."""
    if not table_names:
        return []

    placeholders = ",".join([f"'{table_name}'" for table_name in table_names])
    rows = conn.execute(
        f"""
        SELECT table_name, column_name, data_type
        FROM information_schema.columns
        WHERE table_schema = 'main'
          AND table_name IN ({placeholders})
        ORDER BY table_name, ordinal_position
        """
    ).fetchall()
    return [ColumnInfo(table_name=row[0], column_name=row[1], data_type=row[2]) for row in rows]


def group_columns_by_table(schema: List[ColumnInfo]) -> Dict[str, List[ColumnInfo]]:
    grouped: Dict[str, List[ColumnInfo]] = {}
    for column in schema:
        grouped.setdefault(column.table_name, []).append(column)
    return grouped


def fetch_table_row_counts(conn: duckdb.DuckDBPyConnection, table_names: List[str]) -> Dict[str, int]:
    """Read row counts for the provided tables from DuckDB."""
    row_counts: Dict[str, int] = {}
    for table_name in table_names:
        row_count = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
        row_counts[table_name] = int(row_count)
    return row_counts


def build_schema_document(table_name: str, columns: List[ColumnInfo], row_count: int) -> str:
    """Create one complete schema document per table."""
    lines = [
        f"Table: {table_name}",
        f"Estimated Rows: {row_count}",
        "Columns:",
    ]
    for column in columns:
        lines.append(f"- {column.column_name} ({column.data_type})")
    return "\n".join(lines)


def build_table_document_chunk(table_name: str, columns: List[ColumnInfo], row_count: int) -> Dict[str, Any]:
    """Create a single contextual chunk for the full table document."""
    text = build_schema_document(table_name, columns, row_count)
    return {
        "chunk_type": "contextual",
        "table": table_name,
        "text": text,
        "document_length": len(text),
    }


def stable_chunk_id(text: str, chunk_type: str, table: str) -> str:
    """Create a deterministic chunk id from chunk_type + table + text."""
    seed = f"{chunk_type}::{table}::{text}".encode("utf-8")
    return hashlib.sha256(seed).hexdigest()[:20]


def add_chunk_ids(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Attach deterministic ids to chunk payloads."""
    chunks_with_ids: List[Dict[str, Any]] = []
    for chunk in chunks:
        payload = dict(chunk)
        payload["id"] = stable_chunk_id(chunk["text"], chunk["chunk_type"], chunk["table"])
        chunks_with_ids.append(payload)
    return chunks_with_ids


def upsert_chunks(
    chunks: List[Dict[str, Any]],
    chroma_dir: str,
    collection_name: str,
    embed_model: str,
) -> int:
    """Embed schema documents with Ollama and upsert them into Chroma."""
    client = chromadb.PersistentClient(path=chroma_dir)
    collection = client.get_or_create_collection(name=collection_name)

    ids: List[str] = []
    documents: List[str] = []
    embeddings: List[List[float]] = []
    metadatas: List[Dict[str, Any]] = []

    for chunk in chunks:
        text = chunk["text"]
        embedding_response = ollama.embeddings(model=embed_model, prompt=text)
        embedding = embedding_response["embedding"]

        ids.append(chunk["id"])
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
        collection.upsert(ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas)

    return len(ids)


def delete_table_chunks(chroma_dir: str, collection_name: str, chunk_ids: List[str]) -> None:
    """Delete all previously indexed chunks for one table."""
    if not chunk_ids:
        return

    client = chromadb.PersistentClient(path=chroma_dir)
    collection = client.get_or_create_collection(name=collection_name)
    collection.delete(ids=chunk_ids)


def table_fingerprint(csv_path: str, embed_model: str) -> str:
    """Fingerprint table source plus embedding-model choice."""
    stat = os.stat(csv_path)
    payload = f"{csv_path}|size={stat.st_size}|mtime={int(stat.st_mtime)}|embed_model={embed_model}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_manifest(manifest_path: str) -> Dict[str, Any]:
    path = Path(manifest_path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_manifest(manifest_path: str, payload: Dict[str, Any]) -> None:
    path = Path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_manifest_table_states(manifest: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return manifest.get("tables", {}) if isinstance(manifest, dict) else {}


def build_table_index_state(
    table_name: str,
    csv_path: str,
    row_count: int,
    columns: List[ColumnInfo],
    embed_model: str,
) -> TableIndexState:
    chunk = build_table_document_chunk(table_name, columns, row_count)
    chunk_with_id = add_chunk_ids([chunk])[0]
    document_length = len(chunk["text"])
    oversized_document = document_length > DEFAULT_TABLE_DOC_WARN_CHARS

    if document_length > DEFAULT_TABLE_DOC_MAX_CHARS:
        logger.error(
            "Table document exceeds hard size limit",
            extra={
                "table": table_name,
                "document_length": document_length,
                "warn_limit": DEFAULT_TABLE_DOC_WARN_CHARS,
                "hard_limit": DEFAULT_TABLE_DOC_MAX_CHARS,
            },
        )
    elif oversized_document:
        logger.warning(
            "Table document exceeds recommended size threshold",
            extra={
                "table": table_name,
                "document_length": document_length,
                "warn_limit": DEFAULT_TABLE_DOC_WARN_CHARS,
            },
        )
    return TableIndexState(
        table_name=table_name,
        csv_path=csv_path,
        fingerprint=table_fingerprint(csv_path, embed_model),
        row_count=row_count,
        chunk_ids=[chunk_with_id["id"]],
        column_count=len(columns),
        contextual_chunk_count=1,
        document_length=document_length,
        oversized_document=oversized_document,
    )


def index_existing_duckdb(
    db_path: str,
    chroma_dir: str,
    collection_name: str,
    table_to_csv: Dict[str, str],
    embed_model: str,
    existing_manifest: Optional[Dict[str, Any]],
    load_table_fn,
) -> Dict[str, Any]:
    """Index schema documents incrementally from already-loaded DuckDB tables."""
    existing_tables = load_manifest_table_states(existing_manifest or {})
    changed_tables: List[str] = []
    removed_tables = sorted(set(existing_tables.keys()) - set(table_to_csv.keys()))
    added_tables = sorted(set(table_to_csv.keys()) - set(existing_tables.keys()))

    for table_name, csv_path in table_to_csv.items():
        new_fingerprint = table_fingerprint(csv_path, embed_model)
        old_state = existing_tables.get(table_name, {})
        if old_state.get("fingerprint") != new_fingerprint:
            changed_tables.append(table_name)

    if removed_tables:
        client = chromadb.PersistentClient(path=chroma_dir)
        collection = client.get_or_create_collection(name=collection_name)
        for table_name in removed_tables:
            delete_ids = existing_tables.get(table_name, {}).get("chunk_ids", [])
            if delete_ids:
                collection.delete(ids=delete_ids)

        conn = duckdb.connect(db_path)
        try:
            for table_name in removed_tables:
                conn.execute(f"DROP TABLE IF EXISTS {table_name}")
        finally:
            conn.close()

    if not changed_tables and not added_tables and not removed_tables:
        print("RAG index is up to date. Use --force to rebuild.")
        return {"status": "skipped", "reason": "up_to_date", "tables": existing_tables}

    indexed_states: Dict[str, Dict[str, Any]] = {
        table_name: state for table_name, state in existing_tables.items() if table_name not in removed_tables
    }

    for table_name in sorted(set(changed_tables + added_tables)):
        csv_path = table_to_csv[table_name]
        row_count = load_table_fn(db_path, table_name, csv_path)

        conn = duckdb.connect(db_path)
        try:
            columns = fetch_schema_for_tables(conn, [table_name])
        finally:
            conn.close()

        chunk = build_table_document_chunk(table_name, columns, row_count)
        chunk_with_id = add_chunk_ids([chunk])[0]

        delete_table_chunks(chroma_dir, collection_name, existing_tables.get(table_name, {}).get("chunk_ids", []))
        upsert_chunks([chunk_with_id], chroma_dir, collection_name, embed_model)

        table_state = build_table_index_state(
            table_name=table_name,
            csv_path=csv_path,
            row_count=row_count,
            columns=columns,
            embed_model=embed_model,
        )
        indexed_states[table_name] = {
            "csv_path": csv_path,
            "fingerprint": table_state.fingerprint,
            "row_count": row_count,
            "chunk_ids": table_state.chunk_ids,
            "column_count": table_state.column_count,
            "contextual_chunk_count": table_state.contextual_chunk_count,
            "document_length": table_state.document_length,
            "oversized_document": table_state.oversized_document,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

    manifest_payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "db_path": db_path,
        "chroma_dir": chroma_dir,
        "collection_name": collection_name,
        "embed_model": embed_model,
        "table_count": len(indexed_states),
        "indexed_chunk_count": sum(len(state.get("chunk_ids", [])) for state in indexed_states.values()),
        "tables": indexed_states,
    }
    write_manifest(DEFAULT_MANIFEST_PATH, manifest_payload)

    return {
        "status": "incremental_rebuilt",
        "changed_tables": changed_tables,
        "added_tables": added_tables,
        "removed_tables": removed_tables,
        **manifest_payload,
    }


def rebuild_full_index(
    db_path: str,
    chroma_dir: str,
    collection_name: str,
    table_to_csv: Dict[str, str],
    table_row_counts: Dict[str, int],
    embed_model: str,
) -> Dict[str, Any]:
    """Rebuild the full RAG schema index from all DuckDB tables."""
    conn = duckdb.connect(db_path)
    try:
        schema = fetch_schema(conn)
    finally:
        conn.close()

    grouped_schema = group_columns_by_table(schema)
    chunks: List[Dict[str, Any]] = []
    for table_name, columns in grouped_schema.items():
        chunks.append(build_table_document_chunk(table_name, columns, table_row_counts.get(table_name, 0)))

    chunks_with_ids = add_chunk_ids(chunks)

    client = chromadb.PersistentClient(path=chroma_dir)
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    chunk_count = upsert_chunks(chunks_with_ids, chroma_dir, collection_name, embed_model)

    table_states: Dict[str, Dict[str, Any]] = {}
    for table_name, columns in grouped_schema.items():
        table_state = build_table_index_state(
            table_name=table_name,
            csv_path=table_to_csv.get(table_name, ""),
            row_count=table_row_counts.get(table_name, 0),
            columns=columns,
            embed_model=embed_model,
        )
        table_states[table_name] = {
            "csv_path": table_to_csv.get(table_name, ""),
            "fingerprint": table_state.fingerprint,
            "row_count": table_row_counts.get(table_name, 0),
            "chunk_ids": table_state.chunk_ids,
            "column_count": len(columns),
            "contextual_chunk_count": table_state.contextual_chunk_count,
            "document_length": table_state.document_length,
            "oversized_document": table_state.oversized_document,
            "document_length": table_state.document_length,
            "oversized_document": table_state.oversized_document,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

    manifest_payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "db_path": db_path,
        "chroma_dir": chroma_dir,
        "collection_name": collection_name,
        "embed_model": embed_model,
        "table_count": len(grouped_schema),
        "column_count": len(schema),
        "contextual_chunk_count": len(chunks_with_ids),
        "indexed_chunk_count": chunk_count,
        "row_counts": table_row_counts,
        "tables": table_states,
    }
    write_manifest(DEFAULT_MANIFEST_PATH, manifest_payload)
    return {"status": "rebuilt", **manifest_payload}


def main() -> None:
    raise SystemExit("Run ingestion/index_pipeline.py for full ingestion or import rag_indexer functions directly.")
