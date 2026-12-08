"""Settings, read from environment variables prefixed with RAG_ (or a .env file)."""

from __future__ import annotations

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAG_", extra="ignore")

    # "fake" runs fully offline (deterministic embeddings + extractive answers).
    # "openai" talks to any OpenAI-compatible API: OpenAI, Ollama, vLLM, LM Studio...
    provider: Literal["fake", "openai"] = "fake"
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    chat_model: str = "gpt-4o-mini"
    embed_model: str = "text-embedding-3-small"
    embed_dim: int = 1536

    store: Literal["memory", "pgvector"] = "memory"
    database_url: str = "postgresql://postgres:postgres@localhost:5432/rag"

    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 4
    # Chunks scoring below this cosine similarity are ignored. Empty = 0.05 for the
    # offline provider (its scores run low) and 0.2 for real embedding models.
    min_score: float | None = None
