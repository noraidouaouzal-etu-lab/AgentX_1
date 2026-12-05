"""Extraction et decoupage des documents juridiques (PDF, TXT, MD)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from legal_rag.schemas import SOURCE_TYPES


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}

# Reconnaissance de Article Premier, Article 6, Article 618-1, Article 618-20...
ARTICLE_NUMBER = r"(?:Premier|\d+(?:[-.]\d+)*(?:[a-zA-Z])?)"

HEADER_PATTERN = re.compile(
    rf"(?m)(?=^[ \t]*(?:Article\s+{ARTICLE_NUMBER}|"
    r"Section\s+\d+(?:\.\d+)*|"
    r"Clause\s+\d+(?:[-.]\d+)*)\b)",
    re.IGNORECASE,
)

LOCATION_PATTERN = re.compile(
    rf"^[ \t]*(Article\s+{ARTICLE_NUMBER}|"
    r"Section\s+\d+(?:\.\d+)*|"
    r"Clause\s+\d+(?:[-.]\d+)*)\b",
    re.IGNORECASE,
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

    if max_chars <= 0:
        raise ValueError("max_chars doit etre positif.")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap doit etre positif et inferieur a max_chars.")

    clean = " ".join(text.split())

    if len(clean) <= max_chars:
        return [clean] if clean else []

    parts: list[str] = []
    start = 0
    step = max_chars - overlap

    while start < len(clean):
        end = min(start + max_chars, len(clean))

        if end < len(clean):
            space_idx = clean.rfind(" ", start, end)
            if space_idx > start + (max_chars // 2):
                end = space_idx

        piece = clean[start:end].strip()

        if piece:
            parts.append(piece)

        if end >= len(clean):
            break

        start = max(start + 1, end - overlap)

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

        if loc_match:
            base_location = " ".join(loc_match.group(1).split())
        else:
            base_location = f"Page {page}" if page is not None else "Section 1"

        sub_parts = _split_long_text(
            stripped,
            max_chars=max_chars,
            overlap=overlap,
        )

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


def _merge_page_continuation(
    previous_chunks: list[LegalChunk],
    current_chunks: list[LegalChunk],
) -> list[LegalChunk]:
    """
    Rattache le premier bloc d'une page a l'article precedent
    lorsqu'il s'agit manifestement d'une continuation sans nouveau titre.
    """

    if not previous_chunks or not current_chunks:
        return current_chunks

    first = current_chunks[0]
    previous = previous_chunks[-1]

    is_page_continuation = first.location.startswith("Page ")
    previous_is_article = previous.location.lower().startswith("article ")

    if not (is_page_continuation and previous_is_article):
        return current_chunks

    merged_text = f"{previous.text} {first.text}"

    previous_chunks[-1] = LegalChunk(
        chunk_id=previous.chunk_id,
        source_id=previous.source_id,
        title=previous.title,
        location=previous.location,
        text=merged_text,
        source_type=previous.source_type,
        language=previous.language,
        jurisdiction=previous.jurisdiction,
        page=first.page,
    )

    return current_chunks[1:]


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

    if not file_path.is_file():
        raise ValueError(f"Le chemin n'est pas un fichier : {file_path}")

    ext = file_path.suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Extension non supportee : {ext}")

    source_id = file_path.stem
    doc_title = title or file_path.stem.replace("_", " ")

    if ext == ".pdf":
        all_chunks: list[LegalChunk] = []

        with pymupdf.open(file_path) as doc:
            for page_num, pdf_page in enumerate(doc, start=1):
                page_text = pdf_page.get_text()

                current_chunks = chunk_legal_text(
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

                current_chunks = _merge_page_continuation(
                    all_chunks,
                    current_chunks,
                )

                all_chunks.extend(current_chunks)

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

    if not dir_path.is_dir():
        raise ValueError(f"Le chemin n'est pas un dossier : {dir_path}")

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