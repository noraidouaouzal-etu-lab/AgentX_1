
import pytest

from document_analysis.understanding.contract_analyzer import (
    detect_language,
    extract_parties,
    extract_dates,
    extract_amounts,
    extract_obligations,
    extract_clauses,
    analyze_contract,
)


def test_detect_english():
    assert detect_language(
        "This agreement is between two parties."
    ) == "en"


def test_detect_french():
    assert detect_language(
        "Le contrat est conclu entre les deux parties."
    ) == "fr"


def test_extract_parties():
    result = extract_parties(
        "This agreement is between Company A and Company B."
    )

    assert len(result) == 2
    assert result[0]["name"] == "Company A"
    assert result[1]["name"] == "Company B"


def test_extract_dates():
    pages = [{
        "page_number": 1,
        "text": "The agreement starts on January 1, 2026."
    }]

    result = extract_dates(pages)

    assert len(result) == 1
    assert result[0]["value"] == "January 1, 2026"
    assert result[0]["page"] == 1


def test_extract_amounts():
    pages = [{
        "page_number": 2,
        "text": "The total price is 5000 MAD."
    }]

    result = extract_amounts(pages)

    assert len(result) == 1
    assert "5000 MAD" in result[0]["amount"]
    assert result[0]["page"] == 2


def test_extract_obligations():
    result = extract_obligations(
        "The supplier shall deliver the products. "
        "The client may request changes."
    )

    assert len(result) == 1
    assert "shall deliver" in result[0]


def test_extract_clauses():
    pages = [{
        "page_number": 3,
        "text": (
            "1. Termination\n"
            "Either party may terminate this agreement.\n"
            "2. Payment\n"
            "The client shall pay the amount."
        )
    }]

    result = extract_clauses(pages)

    assert len(result) == 2
    assert result[0]["title"] == "1. Termination"
    assert result[0]["page"] == 3
    assert "terminate" in result[0]["text"]


def test_analyze_contract():
    extraction_result = {
        "filename": "contract.pdf",
        "total_pages": 1,
        "full_text": (
            "This agreement is between Company A and Company B. "
            "The agreement starts on January 1, 2026. "
            "The supplier shall deliver the products."
        ),
        "pages": [{
            "page_number": 1,
            "text": (
                "This agreement is between Company A and Company B. "
                "The agreement starts on January 1, 2026. "
                "The supplier shall deliver the products."
            )
        }]
    }

    result = analyze_contract(extraction_result)

    assert result["metadata"]["filename"] == "contract.pdf"
    assert result["metadata"]["total_pages"] == 1
    assert result["metadata"]["language"] == "en"
    assert len(result["parties"]) == 2
    assert len(result["dates"]) == 1
    assert len(result["obligations"]) == 1
    assert isinstance(result["clauses"], list)
def test_extract_french_article_clause():
    pages = [{
        "page_number": 1,
        "text": (
            "Article 5 : Le prestataire doit livrer le service "
            "dans un délai de trente jours."
        )
    }]

    result = extract_clauses(pages)

    assert len(result) == 1
    assert result[0]["title"] == "Article 5"
    assert "livrer le service" in result[0]["text"]
    assert result[0]["page"] == 1
def test_extract_clause_continues_across_pages():
    pages = [
        {
            "page_number": 1,
            "text": (
                "Article 5 : Le prestataire doit livrer "
                "les documents nécessaires"
            )
        },
        {
            "page_number": 2,
            "text": (
                "dans un délai de trente jours. "
                "Le client doit payer la prestation."
            )
        },
        {
            "page_number": 3,
            "text": "Article 6 : Le contrat prend fin."
        }
    ]

    result = extract_clauses(pages)

    assert len(result) == 2
    assert result[0]["title"] == "Article 5"
    assert result[0]["page"] == 1
    assert result[0]["page_end"] == 2
    assert "documents nécessaires" in result[0]["text"]
    assert "trente jours" in result[0]["text"]
    assert "payer la prestation" in result[0]["text"]

    assert result[1]["title"] == "Article 6"
    assert result[1]["page"] == 3
def test_extract_amounts_detects_currency():
    pages = [{
        "page_number": 1,
        "text": (
            "Prix: 5000 MAD. "
            "Total: 200 EUR. "
            "Fee: 100 USD."
        )
    }]

    result = extract_amounts(pages)

    assert len(result) == 3
    assert result[0]["currency"] == "MAD"
    assert result[1]["currency"] == "EUR"
    assert result[2]["currency"] == "USD"

def test_extract_french_dates():
    pages = [{
        "page_number": 2,
        "text": (
            "Le contrat est signé le 15 janvier 2026. "
            "Il prend effet le 3 février 2025. "
            "La fin est prévue le 12 décembre 2024."
        )
    }]

    result = extract_dates(pages)

    assert len(result) == 3
    assert result[0]["value"] == "15 janvier 2026"
    assert result[1]["value"] == "3 février 2025"
    assert result[2]["value"] == "12 décembre 2024"
    assert all(date["page"] == 2 for date in result)