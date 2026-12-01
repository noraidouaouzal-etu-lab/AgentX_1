"""Extraction et decoupage des documents juridiques (PDF, TXT, MD)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from legal_rag.schemas import SOURCE_TYPES

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}
HEADER_PATTERN = re.compile(
    r"(?m)(?=^(?:Article\s+\d+[a-zA-Z]*|Section\s+\d+(?:\.\d+)*|Clause\s+\d+(?:\.\d+)*)\b)"
)
LOCATION_PATTERN = re.compile(
    r"^(Article\s+\d+[a-zA-Z]*|Section\s+\d+(?:\.\d+)*|Clause\s+\d+(?:\.\d+)*)"
)


@dataclass(frozen=True)
class LegalChunk:
    """Morceau de texte juridique pret a etre indexe."""

    chunk_id: str
    source_id: str
    title: str
    location: str
    text: str
    source_type: str = "unknown"
    language: str = "unknown"
    jurisdiction: str = "unknown"
    page: int | None = None

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("Le texte du morceau ne peut pas etre vide.")
        if self.source_type not in SOURCE_TYPES:
            raise ValueError(f"source_type invalide : {self.source_type!r}")


def _split_long_text(text: str, max_chars: int, overlap: int) -> list[str]:
    """Decoupe un texte long en fenetres qui se chevauchent."""
    clean = " ".join(text.split())
    if len(clean) <= max_chars:
        return [clean] if clean else []

    parts: list[str] = []
    start = 0
    step = max(1, max_chars - overlap)
    while start < len(clean):
        end = start + max_chars
        if end < len(clean):
            space_idx = clean.rfind(" ", start, end)
            if space_idx > start + (max_chars // 2):
                end = space_idx
        piece = clean[start:end].strip()
        if piece:
            parts.append(piece)
        if end >= len(clean):
            break
        start += step
    return parts


def chunk_legal_text(
    text: str,
    *,
    source_id: str,
    title: str,
    source_type: str = "unknown",
    language: str = "unknown",
    jurisdiction: str = "unknown",
    page: int | None = None,
    max_chars: int = 1000,
    overlap: int = 150,
    min_chars: int = 20,
) -> list[LegalChunk]:
    """Decoupe un texte en morceaux juridiques avec metadonnees."""
    if not text or not text.strip():
        return []

    raw_blocks = HEADER_PATTERN.split(text.strip())
    chunks: list[LegalChunk] = []

    for block in raw_blocks:
        stripped = block.strip()
        if len(stripped) < min_chars:
            continue

        loc_match = LOCATION_PATTERN.match(stripped)
        base_location = (
            loc_match.group(1)
            if loc_match
            else (f"Page {page}" if page is not None else "Section 1")
        )

        sub_parts = _split_long_text(stripped, max_chars=max_chars, overlap=overlap)
        for sub_idx, part in enumerate(sub_parts, start=1):
            if len(part) < min_chars:
                continue
            location = (
                base_location
                if len(sub_parts) == 1
                else f"{base_location} (part {sub_idx})"
            )
            page_tag = f"p{page}" if page is not None else "txt"
            chunk_id = f"{source_id}__{page_tag}__{len(chunks) + 1}"
            chunks.append(
                LegalChunk(
                    chunk_id=chunk_id,
                    source_id=source_id,
                    title=title,
                    location=location,
                    text=part,
                    source_type=source_type,
                    language=language,
                    jurisdiction=jurisdiction,
                    page=page,
                )
            )

    return chunks


def ingest_file(
    path: str | Path,
    *,
    source_type: str = "unknown",
    language: str = "unknown",
    jurisdiction: str = "unknown",
    title: str | None = None,
    max_chars: int = 1000,
    overlap: int = 150,
) -> list[LegalChunk]:
    """Lit un fichier PDF, TXT ou MD et retourne ses morceaux."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {file_path}")

    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Extension non supportee : {ext}")

    source_id = file_path.stem
    doc_title = title or file_path.stem.replace("_", " ")

    if ext == ".pdf":
        all_chunks: list[LegalChunk] = []
        with pymupdf.open(file_path) as doc:
            for page_num, page in enumerate(doc, start=1):
                page_text = page.get_text()
                all_chunks.extend(
                    chunk_legal_text(
                        page_text,
                        source_id=source_id,
                        title=doc_title,
                        source_type=source_type,
                        language=language,
                        jurisdiction=jurisdiction,
                        page=page_num,
                        max_chars=max_chars,
                        overlap=overlap,
                    )
                )
        return all_chunks

    content = file_path.read_text(encoding="utf-8")
    return chunk_legal_text(
        content,
        source_id=source_id,
        title=doc_title,
        source_type=source_type,
        language=language,
        jurisdiction=jurisdiction,
        page=None,
        max_chars=max_chars,
        overlap=overlap,
    )


def ingest_directory(
    directory: str | Path,
    *,
    source_type: str = "unknown",
    language: str = "unknown",
    jurisdiction: str = "unknown",
    max_chars: int = 1000,
    overlap: int = 150,
) -> list[LegalChunk]:
    """Ingere tous les fichiers supportes d'un dossier (recursivement)."""
    dir_path = Path(directory)
    if not dir_path.exists():
        raise FileNotFoundError(f"Dossier introuvable : {dir_path}")

    chunks: list[LegalChunk] = []
    for file_path in sorted(dir_path.rglob("*")):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            chunks.extend(
                ingest_file(
                    file_path,
                    source_type=source_type,
                    language=language,
                    jurisdiction=jurisdiction,
                    max_chars=max_chars,
                    overlap=overlap,
                )
            )
    return chunks