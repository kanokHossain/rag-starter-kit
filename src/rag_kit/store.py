"""Vector stores: in-memory for tests and demos, Postgres + pgvector for real use."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    source: str
    ordinal: int
    content: str


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # cosine similarity, 1.0 = identical direction


class VectorStore(Protocol):
    def add(self, source: str, chunks: list[str], embeddings: list[list[float]]) -> str: ...

    def search(self, embedding: list[float], k: int) -> list[Hit]: ...

    def count(self) -> int: ...

    def clear(self) -> None: ...


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


class MemoryStore:
    """A list and a linear scan. Fine for a few thousand chunks, tests and demos."""

    def __init__(self) -> None:
        self._rows: list[tuple[Chunk, list[float]]] = []

    def add(self, source: str, chunks: list[str], embeddings: list[list[float]]) -> str:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        document_id = str(uuid.uuid4())
        for ordinal, (content, vector) in enumerate(zip(chunks, embeddings, strict=True)):
            chunk = Chunk(str(uuid.uuid4()), document_id, source, ordinal, content)
            self._rows.append((chunk, vector))
        return document_id

    def search(self, embedding: list[float], k: int) -> list[Hit]:
        scored = [Hit(chunk, _cosine(embedding, vector)) for chunk, vector in self._rows]
        scored.sort(key=lambda hit: hit.score, reverse=True)
        return scored[:k]

    def count(self) -> int:
        return len(self._rows)

    def clear(self) -> None:
        self._rows.clear()


_SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS rag_documents (
    id          uuid PRIMARY KEY,
    source      text NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS rag_chunks (
    id           uuid PRIMARY KEY,
    document_id  uuid NOT NULL REFERENCES rag_documents(id) ON DELETE CASCADE,
    ordinal      integer NOT NULL,
    content      text NOT NULL,
    embedding    vector({dim}) NOT NULL
);
CREATE INDEX IF NOT EXISTS rag_chunks_embedding_hnsw
    ON rag_chunks USING hnsw (embedding vector_cosine_ops);
"""


class PgVectorStore:
    """Postgres + pgvector with an HNSW cosine index and a small connection pool."""

    def __init__(self, dsn: str, dim: int, *, min_size: int = 1, max_size: int = 5) -> None:
        import numpy as np
        import psycopg
        from pgvector.psycopg import register_vector
        from psycopg_pool import ConnectionPool

        self._np = np
        self.dim = dim
        with psycopg.connect(dsn, autocommit=True) as conn:
            conn.execute(_SCHEMA.format(dim=int(dim)))
            row = conn.execute(
                "SELECT atttypmod FROM pg_attribute "
                "WHERE attrelid = 'rag_chunks'::regclass AND attname = 'embedding'"
            ).fetchone()
            if row and row[0] != dim:
                raise ValueError(
                    f"rag_chunks.embedding has {row[0]} dimensions but RAG_EMBED_DIM is {dim}. "
                    "Use a fresh database or drop the rag_* tables."
                )
        self._pool = ConnectionPool(
            dsn, min_size=min_size, max_size=max_size, configure=register_vector, open=True
        )

    def _vec(self, values: list[float]):
        return self._np.asarray(values, dtype=self._np.float32)

    def add(self, source: str, chunks: list[str], embeddings: list[list[float]]) -> str:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        document_id = uuid.uuid4()
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(
                "INSERT INTO rag_documents (id, source) VALUES (%s, %s)", (document_id, source)
            )
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO rag_chunks (id, document_id, ordinal, content, embedding) "
                    "VALUES (%s, %s, %s, %s, %s)",
                    [
                        (uuid.uuid4(), document_id, i, content, self._vec(vector))
                        for i, (content, vector) in enumerate(zip(chunks, embeddings, strict=True))
                    ],
                )
        return str(document_id)

    def search(self, embedding: list[float], k: int) -> list[Hit]:
        query = self._vec(embedding)
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT c.id, c.document_id, d.source, c.ordinal, c.content, "
                "       1 - (c.embedding <=> %s) AS score "
                "FROM rag_chunks c JOIN rag_documents d ON d.id = c.document_id "
                "ORDER BY c.embedding <=> %s LIMIT %s",
                (query, query, k),
            ).fetchall()
        return [Hit(Chunk(str(r[0]), str(r[1]), r[2], r[3], r[4]), float(r[5])) for r in rows]

    def count(self) -> int:
        with self._pool.connection() as conn:
            return conn.execute("SELECT count(*) FROM rag_chunks").fetchone()[0]

    def clear(self) -> None:
        with self._pool.connection() as conn:
            conn.execute("DELETE FROM rag_documents")

    def close(self) -> None:
        self._pool.close()
