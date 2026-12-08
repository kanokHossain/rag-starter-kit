"""Runs against a real Postgres + pgvector when RAG_TEST_DATABASE_URL is set."""

import os

import pytest

from rag_kit.pipeline import RagPipeline
from rag_kit.providers import FakeChat, FakeEmbedder

DSN = os.environ.get("RAG_TEST_DATABASE_URL")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not DSN, reason="RAG_TEST_DATABASE_URL not set"),
]


@pytest.fixture
def store():
    from rag_kit.store import PgVectorStore

    store = PgVectorStore(DSN, FakeEmbedder.dim)
    store.clear()
    yield store
    store.clear()
    store.close()


def test_pgvector_round_trip(store):
    pipeline = RagPipeline(FakeEmbedder(), FakeChat(), store, min_score=0.1)
    pipeline.ingest("pricing.md", "The Team plan costs 8 euros per user per month.")
    pipeline.ingest("security.md", "Data is encrypted at rest with AES-256.")
    assert store.count() == 2

    answer = pipeline.ask("How is data encrypted?")
    assert answer.citations[0].source == "security.md"
    assert "AES-256" in answer.text


def test_dimension_mismatch_is_reported(store):
    from rag_kit.store import PgVectorStore

    with pytest.raises(ValueError, match="dimensions"):
        PgVectorStore(DSN, FakeEmbedder.dim + 1)
