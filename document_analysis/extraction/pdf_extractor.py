
from pathlib import Path
import re
import pymupdf


ARTICLE_HEADER_RE = re.compile(r"^\s*Article\s+\d+(?:[-.]\d+)*\s*$", re.IGNORECASE)


def _extract_page_text(page) -> str:
    """
    Extract text from PDF spans while preventing a superscript footnote
    marker from being merged into an article number.

    Example:
        Article 11 + superscript 1 + ": Le père..."
        -> Article 11 : Le père...

    Other small-font text, including footnotes, is preserved.
    """
    blocks = page.get_text("dict")["blocks"]
    extracted_lines = []

    for block in blocks:
        if "lines" not in block:
            continue

        for line in block["lines"]:
            spans = line["spans"]

            if not spans:
                continue

            cleaned_spans = []
            i = 0

            while i < len(spans):
                current = spans[i]

                # Detect only a small numeric superscript immediately
                # after an article header, before its colon.
                if (
                    i > 0
                    and i + 1 < len(spans)
                    and re.fullmatch(r"\d+", current["text"].strip())
                    and current["size"] < spans[i - 1]["size"] * 0.8
                    and ARTICLE_HEADER_RE.fullmatch(
                        spans[i - 1]["text"].strip()
                    )
                    and spans[i + 1]["text"].lstrip().startswith(":")
                ):
                    previous = spans[i - 1]
                    next_span = spans[i + 1]

                    # Check that the superscript is physically attached
                    # to the article header and elevated above its baseline.
                    horizontal_gap = (
                        current["bbox"][0] - previous["bbox"][2]
                    )
                    vertical_difference = (
                        previous["bbox"][1] - current["bbox"][1]
                    )

                    if (
                        -1 <= horizontal_gap <= 2
                        and vertical_difference > 0
                    ):
                        i += 1
                        continue

                cleaned_spans.append(current)
                i += 1

            line_text = "".join(span["text"] for span in cleaned_spans)
            extracted_lines.append(line_text)

    return "\n".join(extracted_lines).strip()


def extract_text_from_pdf(pdf_path: str) -> dict:
    """
    Extract text from a PDF while preserving page numbers.
    Detect PDFs that contain no extractable text.
    """

    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError("The provided file is not a PDF.")

    pages = []
    full_text_parts = []

    with pymupdf.open(path) as pdf:
        for page_index, page in enumerate(pdf):
            text = _extract_page_text(page)

            pages.append({
                "page_number": page_index + 1,
                "text": text
            })

            full_text_parts.append(text)

        total_pages = len(pdf)

    full_text = "\n\n".join(full_text_parts)

    is_scanned = not any(page["text"] for page in pages)

    return {
        "filename": path.name,
        "total_pages": total_pages,
        "pages": pages,
        "full_text": full_text,
        "is_scanned": is_scanned
    }


if __name__ == "__main__":
    pdf_path = input("Enter PDF path: ")

    try:
        result = extract_text_from_pdf(pdf_path)

        print("\n===== PDF INFORMATION =====")
        print("Filename:", result["filename"])
        print("Total pages:", result["total_pages"])
        print("Scanned PDF:", result["is_scanned"])

        print("\n===== EXTRACTED TEXT =====")
        print(result["full_text"][:2000])

    except Exception as error:
        print("Error:", error)
