
import pymupdf
import pytest
from pathlib import Path

from document_analysis.extraction.pdf_extractor import extract_text_from_pdf


def create_test_pdf(path: Path):
    pdf = pymupdf.open()

    page1 = pdf.new_page()
    page1.insert_text(
        (72, 72),
        "CONTRACT TEST\nThe agreement starts on January 1, 2026."
    )

    page2 = pdf.new_page()
    page2.insert_text(
        (72, 72),
        "TERMINATION CLAUSE\nEither party may terminate this agreement."
    )

    pdf.save(path)
    pdf.close()


def test_extract_text_from_pdf(tmp_path):
    test_pdf = tmp_path / "sample_contract.pdf"
    create_test_pdf(test_pdf)

    result = extract_text_from_pdf(str(test_pdf))

    assert result["total_pages"] == 2
    assert result["is_scanned"] is False
    assert "CONTRACT TEST" in result["pages"][0]["text"]
    assert "TERMINATION CLAUSE" in result["pages"][1]["text"]
    assert result["pages"][0]["page_number"] == 1
    assert result["pages"][1]["page_number"] == 2


def test_file_not_found():
    with pytest.raises(FileNotFoundError):
        extract_text_from_pdf("missing_contract.pdf")


def test_invalid_file_extension(tmp_path):
    invalid_file = tmp_path / "contract.txt"
    invalid_file.write_text("This is not a PDF.")

    with pytest.raises(ValueError):
        extract_text_from_pdf(str(invalid_file))


def test_empty_pdf(tmp_path):
    empty_pdf = tmp_path / "empty.pdf"

    pdf = pymupdf.open()
    pdf.new_page()
    pdf.save(empty_pdf)
    pdf.close()

    result = extract_text_from_pdf(str(empty_pdf))

    assert result["total_pages"] == 1
    assert result["full_text"] == ""
    assert result["is_scanned"] is True


def test_multiple_pages_are_preserved(tmp_path):
    test_pdf = tmp_path / "multi_page.pdf"
    create_test_pdf(test_pdf)

    result = extract_text_from_pdf(str(test_pdf))

    assert len(result["pages"]) == 2
    assert all("page_number" in page for page in result["pages"])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
