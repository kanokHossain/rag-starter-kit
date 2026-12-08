"""HTTP API: ingest documents and ask questions."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from . import __version__
from .loaders import read_bytes
from .pipeline import RagPipeline


class DocumentIn(BaseModel):
    source: str = Field(..., min_length=1, max_length=300, examples=["handbook/refunds.md"])
    text: str = Field(..., min_length=1)


class QuestionIn(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(None, ge=1, le=20)


def create_app(pipeline: RagPipeline | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "pipeline", None) is None:
            app.state.pipeline = RagPipeline.from_settings()
        yield

    app = FastAPI(title="RAG Starter Kit", version=__version__, lifespan=lifespan)
    app.state.pipeline = pipeline

    def get(request: Request) -> RagPipeline:
        return request.app.state.pipeline

    @app.get("/health")
    def health(request: Request) -> dict:
        return {"status": "ok", "chunks": get(request).store.count()}

    @app.post("/documents", status_code=201)
    def add_document(body: DocumentIn, request: Request) -> dict:
        try:
            return asdict(get(request).ingest(body.source, body.text))
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/documents/upload", status_code=201)
    async def upload(request: Request, file: Annotated[UploadFile, File()]) -> dict:
        data = await file.read()
        try:
            text = read_bytes(file.filename or "upload.txt", data)
            return asdict(get(request).ingest(file.filename or "upload", text))
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/ask")
    def ask(body: QuestionIn, request: Request) -> dict:
        return asdict(get(request).ask(body.question, body.top_k))

    return app


app = create_app()
