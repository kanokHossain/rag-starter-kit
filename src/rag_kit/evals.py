"""Measure a RAG pipeline against a small YAML dataset.

Each case names the question, the source file(s) that should be retrieved and, optionally,
keywords the answer should contain. The report gives:

* retrieval hit rate: share of cases where an expected source is among the retrieved chunks
* keyword recall: share of expected keywords found in the answer (case-insensitive)
* latency p50 / p95 and token totals
"""

from __future__ import annotations

import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from .loaders import iter_files, read_bytes
from .pipeline import RagPipeline


@dataclass
class Case:
    question: str
    expected_sources: list[str] = field(default_factory=list)
    expected_keywords: list[str] = field(default_factory=list)


@dataclass
class CaseResult:
    question: str
    answer: str
    retrieved: list[str]
    hit: bool
    keyword_recall: float
    latency_ms: float
    tokens: int


@dataclass
class Report:
    cases: list[CaseResult]
    hit_rate: float
    keyword_recall: float
    latency_p50_ms: float
    latency_p95_ms: float
    total_tokens: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Dataset:
    cases: list[Case]
    documents: Path | None = None

    @classmethod
    def load(cls, path: Path) -> Dataset:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        cases = [Case(**case) for case in raw.get("cases", [])]
        if not cases:
            raise ValueError(f"{path}: no cases")
        documents = raw.get("documents")
        return cls(cases, (path.parent / documents).resolve() if documents else None)


def ingest_dir(pipeline: RagPipeline, directory: Path) -> int:
    count = 0
    for file in iter_files([directory]):
        pipeline.ingest(file.name, read_bytes(file.name, file.read_bytes()))
        count += 1
    return count


def _percentile(values: list[float], pct: float) -> float:
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(pct) - 1]


def run(pipeline: RagPipeline, dataset: Dataset) -> Report:
    results: list[CaseResult] = []
    for case in dataset.cases:
        started = time.perf_counter()
        answer = pipeline.ask(case.question)
        latency = (time.perf_counter() - started) * 1000
        retrieved = [c.source for c in answer.citations]
        hit = not case.expected_sources or any(s in retrieved for s in case.expected_sources)
        text = answer.text.lower()
        found = sum(1 for kw in case.expected_keywords if kw.lower() in text)
        recall = found / len(case.expected_keywords) if case.expected_keywords else 1.0
        results.append(
            CaseResult(
                case.question,
                answer.text,
                retrieved,
                hit,
                round(recall, 3),
                round(latency, 1),
                answer.prompt_tokens + answer.completion_tokens,
            )
        )
    latencies = [r.latency_ms for r in results]
    return Report(
        cases=results,
        hit_rate=round(sum(r.hit for r in results) / len(results), 3),
        keyword_recall=round(statistics.fmean(r.keyword_recall for r in results), 3),
        latency_p50_ms=round(_percentile(latencies, 50), 1),
        latency_p95_ms=round(_percentile(latencies, 95), 1),
        total_tokens=sum(r.tokens for r in results),
    )
