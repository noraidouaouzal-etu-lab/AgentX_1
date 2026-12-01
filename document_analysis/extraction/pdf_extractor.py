
from pathlib import Path
import pymupdf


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
            text = page.get_text("text").strip()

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
