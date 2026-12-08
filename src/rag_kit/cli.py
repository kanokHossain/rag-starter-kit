"""Command line: ingest files, ask questions, run evals, start the API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from .config import Settings
from .evals import Dataset, ingest_dir, run
from .loaders import iter_files, read_bytes
from .pipeline import RagPipeline

app = typer.Typer(add_completion=False, help="RAG Starter Kit command line.")


def _pipeline() -> RagPipeline:
    return RagPipeline.from_settings(Settings())


@app.command()
def ingest(paths: Annotated[list[Path], typer.Argument(exists=True)]) -> None:
    """Index .md, .txt and .pdf files (directories are searched recursively)."""
    settings = Settings()
    if settings.store == "memory":
        typer.secho(
            "Note: RAG_STORE=memory keeps nothing after this command. Use RAG_STORE=pgvector.",
            fg="yellow",
        )
    pipeline = _pipeline()
    for file in iter_files(paths):
        result = pipeline.ingest(str(file), read_bytes(file.name, file.read_bytes()))
        typer.echo(f"indexed {result.source} ({result.chunks} chunks)")


@app.command()
def ask(
    question: str,
    top_k: Annotated[int | None, typer.Option(help="Chunks to retrieve")] = None,
) -> None:
    """Answer a question from the indexed documents."""
    answer = _pipeline().ask(question, top_k)
    typer.echo(answer.text)
    for c in answer.citations:
        typer.secho(f"  [{c.number}] {c.source}  (score {c.score:.2f})", fg="cyan")


@app.command("eval")
def evaluate(
    dataset: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    min_hit_rate: Annotated[
        float, typer.Option(help="Fail (exit 1) below this retrieval hit rate")
    ] = 0.0,
    output: Annotated[Path | None, typer.Option(help="Write the full report as JSON")] = None,
) -> None:
    """Run an eval dataset and print a report."""
    data = Dataset.load(dataset)
    pipeline = _pipeline()
    if data.documents:
        pipeline.store.clear()
        typer.echo(f"indexed {ingest_dir(pipeline, data.documents)} files from {data.documents}")
    report = run(pipeline, data)
    for r in report.cases:
        mark = typer.style("PASS" if r.hit else "MISS", fg="green" if r.hit else "red")
        typer.echo(f"{mark}  recall {r.keyword_recall:.2f}  {r.latency_ms:7.1f} ms  {r.question}")
    typer.echo(
        f"\nhit rate {report.hit_rate:.0%} · keyword recall {report.keyword_recall:.0%} · "
        f"p50 {report.latency_p50_ms} ms · p95 {report.latency_p95_ms} ms · "
        f"tokens {report.total_tokens}"
    )
    if output:
        output.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    if report.hit_rate < min_hit_rate:
        typer.secho(f"hit rate below {min_hit_rate:.0%}", fg="red", err=True)
        raise typer.Exit(1)


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start the HTTP API."""
    import uvicorn

    uvicorn.run("rag_kit.api:app", host=host, port=port)


if __name__ == "__main__":
    app()
