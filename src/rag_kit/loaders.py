"""Read .md, .txt and .pdf files into plain text."""

from __future__ import annotations

import io
from collections.abc import Iterator
from pathlib import Path

SUPPORTED = {".md", ".markdown", ".txt", ".pdf"}


def read_bytes(name: str, data: bytes) -> str:
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"{name}: unsupported file type (use {', '.join(sorted(SUPPORTED))})")
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join((page.extract_text() or "").strip() for page in reader.pages)
    return data.decode("utf-8", errors="replace")


def iter_files(paths: list[Path]) -> Iterator[Path]:
    """Yield supported files from a mix of files and directories, sorted for stable output."""
    for path in paths:
        if path.is_dir():
            yield from sorted(p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED)
        elif path.suffix.lower() in SUPPORTED:
            yield path
        else:
            raise ValueError(f"{path}: unsupported file type")
