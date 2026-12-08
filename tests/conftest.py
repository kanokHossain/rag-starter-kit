from pathlib import Path

import pytest

from rag_kit.pipeline import RagPipeline
from rag_kit.providers import FakeChat, FakeEmbedder
from rag_kit.store import MemoryStore

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample"


@pytest.fixture
def pipeline() -> RagPipeline:
    return RagPipeline(FakeEmbedder(), FakeChat(), MemoryStore(), top_k=4, min_score=0.1)


@pytest.fixture
def loaded(pipeline: RagPipeline) -> RagPipeline:
    for file in sorted(SAMPLE.glob("*.md")):
        pipeline.ingest(file.name, file.read_text(encoding="utf-8"))
    return pipeline
