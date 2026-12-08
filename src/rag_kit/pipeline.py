"""Ingest -> retrieve -> answer with citations."""

from __future__ import annotations

from dataclasses import dataclass, field

from .chunking import chunk_text
from .config import Settings
from .providers import ChatModel, Embedder, build_providers
from .store import Hit, MemoryStore, PgVectorStore, VectorStore

SYSTEM_PROMPT = (
    "You answer questions using only the numbered sources below. "
    "Cite every claim with its source number in square brackets, like [1]. "
    "If the sources do not contain the answer, reply exactly: "
    '"I don\'t know based on the provided sources."'
)
NO_ANSWER = "I don't know based on the provided sources."


@dataclass(frozen=True)
class Citation:
    number: int
    source: str
    chunk_id: str
    score: float
    snippet: str


@dataclass(frozen=True)
class Answer:
    question: str
    text: str
    citations: list[Citation]
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass(frozen=True)
class IngestResult:
    document_id: str
    source: str
    chunks: int


@dataclass
class RagPipeline:
    embedder: Embedder
    chat: ChatModel
    store: VectorStore
    top_k: int = 4
    min_score: float = 0.2
    chunk_size: int = 800
    chunk_overlap: int = 120
    system_prompt: str = field(default=SYSTEM_PROMPT)

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> RagPipeline:
        settings = settings or Settings()
        embedder, chat = build_providers(settings)
        store: VectorStore
        if settings.store == "pgvector":
            store = PgVectorStore(settings.database_url, embedder.dim)
        else:
            store = MemoryStore()
        return cls(
            embedder=embedder,
            chat=chat,
            store=store,
            top_k=settings.top_k,
            min_score=settings.min_score
            if settings.min_score is not None
            else (0.05 if settings.provider == "fake" else 0.2),
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

    def ingest(self, source: str, text: str) -> IngestResult:
        chunks = chunk_text(text, self.chunk_size, self.chunk_overlap)
        if not chunks:
            raise ValueError(f"{source}: no text to index")
        embeddings = self.embedder.embed(chunks)
        document_id = self.store.add(source, chunks, embeddings)
        return IngestResult(document_id, source, len(chunks))

    def retrieve(self, question: str, k: int | None = None) -> list[Hit]:
        [query] = self.embedder.embed([question])
        hits = self.store.search(query, k or self.top_k)
        return [hit for hit in hits if hit.score >= self.min_score]

    def ask(self, question: str, k: int | None = None) -> Answer:
        hits = self.retrieve(question, k)
        if not hits:
            return Answer(question, NO_ANSWER, [])
        result = self.chat.complete(self.system_prompt, build_prompt(question, hits))
        citations = [
            Citation(
                n, hit.chunk.source, hit.chunk.id, round(hit.score, 4), hit.chunk.content[:240]
            )
            for n, hit in enumerate(hits, start=1)
        ]
        return Answer(
            question,
            result.text,
            citations,
            result.prompt_tokens,
            result.completion_tokens,
        )


def build_prompt(question: str, hits: list[Hit]) -> str:
    sources = "\n\n---\n\n".join(
        f"[{n}] source: {hit.chunk.source}\n{hit.chunk.content}"
        for n, hit in enumerate(hits, start=1)
    )
    return f"Sources:\n\n{sources}\n\nQuestion: {question.strip()}\nAnswer:"
