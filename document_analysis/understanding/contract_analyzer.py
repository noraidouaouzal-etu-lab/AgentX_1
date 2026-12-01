
import re
import uuid
from pathlib import Path

from document_analysis.schemas.contract_schema import ContractAnalysis


def detect_language(text: str) -> str:
    """Basic language detection using common words."""
    lower_text = text.lower()

    french_words = ["le ", "la ", "les ", "de ", "et ", "contrat", "entre "]
    english_words = ["the ", "and ", "agreement", "between ", "shall "]

    fr_score = sum(word in lower_text for word in french_words)
    en_score = sum(word in lower_text for word in english_words)

    if fr_score > en_score:
        return "fr"
    if en_score > fr_score:
        return "en"
    return "unknown"



def extract_parties(text: str) -> list:
    """Extract parties from French and English contract introductions."""
    parties = []

    patterns = [
        (
            r"Le Prestataire\s*\n(.*?)(?=\nLe Client\b)",
            "provider"
        ),
        (
            r"Le Client\s*\n(.*?)(?=\n\d+\.\s|$)",
            "client"
        ),
    ]

    for pattern, role in patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)

        if match:
            block = match.group(1).strip()
            lines = [
                line.strip()
                for line in block.splitlines()
                if line.strip()
            ]

            name = lines[0] if lines else None

            parties.append({
                "name": name,
                "role": role
            })

    if parties:
        return parties

    english_pattern = (
        r"between\s+(.+?)\s+and\s+(.+?)(?:,|\n|\.|$)"
    )
    french_pattern = (
        r"entre\s+(.+?)\s+et\s+(.+?)(?:,|\n|\.|$)"
    )

    for pattern in [english_pattern, french_pattern]:
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)

        if match:
            parties = [
                {"name": match.group(1).strip(), "role": "first_party"},
                {"name": match.group(2).strip(), "role": "second_party"}
            ]
            break

    return parties



def extract_dates(pages: list) -> list:
    """Extract dates while preserving page numbers."""
    dates = []
    date_pattern = (
        r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"
        r"|\b\d{4}-\d{2}-\d{2}\b"
        r"|\b(?:January|February|March|April|May|June|July|August|"
        r"September|October|November|December)\s+\d{1,2},?\s+\d{4}\b"
    )

    for page in pages:
        for match in re.finditer(date_pattern, page["text"], re.IGNORECASE):
            dates.append({
                "date_type": "mentioned_date",
                "value": match.group(0),
                "page": page["page_number"]
            })

    return dates



def extract_amounts(pages: list) -> list:
    """Extract monetary amounts and their context."""
    amounts = []

    pattern = re.compile(
        r"(?:USD|EUR|MAD|DH|DHS|\$|\u20ac)\s?\d[\d\s,.]*"
        r"|\d[\d\s,.]*\s?(?:USD|EUR|MAD|DH|DHS)",
        re.IGNORECASE
    )

    for page in pages:
        page_text = page["text"]

        for match in pattern.finditer(page_text):
            value = match.group(0).strip()

            amounts.append({
                "amount": value,
                "currency": None,
                "context": page_text[
                    max(0, match.start() - 60):match.end() + 60
                ],
                "page": page["page_number"]
            })

    return amounts


def extract_obligations(text: str) -> list:
    """Find sentences containing common obligation keywords."""
    obligations = []
    keywords = [
        "shall", "must", "is required to", "undertakes to",
        "doit", "devra", "s'engage \u00e0", "est tenu de"
    ]

    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)

    for sentence in sentences:
        cleaned = sentence.strip()
        if cleaned and any(k in cleaned.lower() for k in keywords):
            obligations.append(cleaned)

    return obligations



def extract_clauses(pages: list) -> list:
    """Extract numbered clauses while preserving original numbering."""
    clauses = []

    clause_pattern = re.compile(
        r"^\s*(\d+(?:\.\d+)*)\.\s+(.+)$"
    )

    for page in pages:
        lines = page["text"].splitlines()
        current_clause = None

        for line in lines:
            cleaned = line.strip()

            match = clause_pattern.match(cleaned)

            if match:
                if current_clause:
                    current_clause["text"] = " ".join(
                        current_clause["_body"]
                    ).strip()
                    current_clause["page_end"] = page["page_number"]
                    current_clause.pop("_body")
                    clauses.append(current_clause)

                number = match.group(1)
                title_and_text = match.group(2)

                # Separate heading from its description at the first period.
                parts = re.split(r"\.\s+", title_and_text, maxsplit=1)

                if len(parts) == 2:
                    title = parts[0].strip()
                    first_body = parts[1].strip()
                else:
                    title = title_and_text.strip()
                    first_body = ""

                current_clause = {
                    "clause_id": f"clause_{len(clauses) + 1:03d}",
                    "title": f"{number}. {title}",
                    "clause_type": "general",
                    "text": "",
                    "page": page["page_number"],
                    "page_end": page["page_number"],
                    "risk_level": "LOW",
                    "reason": "No risk evaluation performed yet.",
                    "risk_indicators": [],
                    "_body": [first_body] if first_body else []
                }

            elif current_clause and cleaned:
                current_clause["_body"].append(cleaned)

        if current_clause:
            current_clause["text"] = " ".join(
                current_clause["_body"]
            ).strip()
            current_clause["page_end"] = page["page_number"]
            current_clause.pop("_body")
            clauses.append(current_clause)

    return clauses



def analyze_contract(extraction_result: dict) -> ContractAnalysis:
    """
    Analyze extracted PDF text and return structured contract information.
    This is a basic rule-based analyzer, not a legal decision system.
    """
    pages = extraction_result["pages"]
    full_text = extraction_result["full_text"]

    
    return {
        "metadata": {
            "contract_id": str(uuid.uuid4()),
            "filename": extraction_result["filename"],
            "language": detect_language(full_text),
            "jurisdiction": "unknown",
            "total_pages": extraction_result["total_pages"]
        },
        "parties": extract_parties(full_text),
        "dates": extract_dates(pages),
        "amounts": extract_amounts(pages),
        "obligations": extract_obligations(full_text),
        "clauses": extract_clauses(pages)
    }



if __name__ == "__main__":
    print("Contract Analyzer module is ready.")
