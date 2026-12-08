"""Embedding and chat providers.

Two implementations share the same small interface:

* ``OpenAICompatible`` calls any OpenAI-compatible HTTP API (OpenAI, Ollama, vLLM, ...).
* ``FakeEmbedder`` / ``FakeChat`` run offline and deterministically, so tests, CI and
  first-time users need no API key.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Protocol

import httpx

from .config import Settings


@dataclass(frozen=True)
class ChatResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class ChatModel(Protocol):
    def complete(self, system: str, user: str) -> ChatResult: ...


# --------------------------------------------------------------------------- offline

_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "my",
        "of",
        "on",
        "or",
        "our",
        "the",
        "their",
        "this",
        "to",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)


def tokens(text: str) -> list[str]:
    """Lower-cased content words with a light plural strip (``plans`` -> ``plan``)."""
    out = []
    for word in _WORD.findall(text.lower()):
        if word in _STOPWORDS:
            continue
        if len(word) > 5 and word.endswith("ing"):
            word = word[:-3]
        elif len(word) > 4 and word.endswith("ed"):
            word = word[:-2]
        elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        out.append(word)
    return out


class FakeEmbedder:
    """Hashed bag-of-words vectors: crude, but deterministic and good enough to test retrieval."""

    dim = 256

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(text) for text in texts]

    def _one(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for word in tokens(text):
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim
            vector[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]


_SOURCE_HEADER = re.compile(r"^\[(\d+)\] source: .*$", re.MULTILINE)
_SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")


class FakeChat:
    """Extractive stand-in for an LLM: returns the source sentence that best matches the question.

    Each sentence is scored by the question words it shares, counting the words of the
    Markdown heading above it, so "Yearly plans" lends context to the lines beneath it.
    Ties go to the shorter, more specific sentence.
    """

    def complete(self, system: str, user: str) -> ChatResult:
        sources_part, _, question = user.rpartition("Question:")
        question = question.rsplit("Answer:", 1)[0]
        wanted = set(tokens(question))
        best: tuple[tuple[int, int], str, str] = ((0, 0), "", "")
        headers = list(_SOURCE_HEADER.finditer(sources_part))
        for i, header in enumerate(headers):
            end = headers[i + 1].start() if i + 1 < len(headers) else len(sources_part)
            heading: set[str] = set()
            for line in sources_part[header.end() : end].splitlines():
                line = line.strip()
                if not line or line == "---":
                    continue
                if line.startswith("#"):
                    heading = set(tokens(line))
                    continue
                for sentence in _SENTENCES.split(line):
                    sentence = sentence.strip(" *-")
                    words = set(tokens(sentence))
                    if not words:
                        continue
                    score = (len(wanted & (words | heading)), -len(words))
                    if score[0] and score > best[0]:
                        best = (score, sentence, header.group(1))
        if best[1]:
            text = f"{best[1]} [{best[2]}]"
        else:
            text = "I don't know based on the provided sources."
        return ChatResult(text, prompt_tokens=len(user) // 4, completion_tokens=len(text) // 4)


# --------------------------------------------------------------------------- HTTP


class OpenAICompatible:
    """Embeddings and chat completions over an OpenAI-compatible API."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        chat_model: str,
        embed_model: str,
        dim: int,
        timeout: float = 60.0,
        client: httpx.Client | None = None,
        batch_size: int = 64,
    ) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = client or httpx.Client(base_url=base_url, headers=headers, timeout=timeout)
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.dim = dim
        self.batch_size = batch_size

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            payload = {"model": self.embed_model, "input": batch}
            response = self._http.post("/embeddings", json=payload)
            response.raise_for_status()
            data = sorted(response.json()["data"], key=lambda item: item["index"])
            vectors.extend(item["embedding"] for item in data)
        for vector in vectors:
            if len(vector) != self.dim:
                raise ValueError(
                    f"Model {self.embed_model} returned {len(vector)} dimensions; "
                    f"set RAG_EMBED_DIM={len(vector)}"
                )
        return vectors

    def complete(self, system: str, user: str) -> ChatResult:
        response = self._http.post(
            "/chat/completions",
            json={
                "model": self.chat_model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        response.raise_for_status()
        body = response.json()
        usage = body.get("usage") or {}
        return ChatResult(
            text=body["choices"][0]["message"]["content"].strip(),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
        )


def build_providers(settings: Settings) -> tuple[Embedder, ChatModel]:
    if settings.provider == "fake":
        return FakeEmbedder(), FakeChat()
    client = OpenAICompatible(
        base_url=settings.base_url,
        api_key=settings.api_key,
        chat_model=settings.chat_model,
        embed_model=settings.embed_model,
        dim=settings.embed_dim,
    )
    return client, client
