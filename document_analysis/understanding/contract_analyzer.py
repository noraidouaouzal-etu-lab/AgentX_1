import re
import uuid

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
            "provider",
        ),
        (
            r"Le Client\s*\n(.*?)(?=\n\d+\.\s|$)",
            "client",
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
                "role": role,
            })

    if parties:
        return parties

    english_pattern = (
        r"between\s+(.+?)\s+and\s+(.+?)(?:,|\n|\.|$)"
    )
    french_pattern = (
        r"entre\s+(.+?)\s+et\s+(.+?)(?:\s+pour\b|,|\n|\.|$)"
    )

    for pattern in [english_pattern, french_pattern]:
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)

        if match:
            parties = [
                {
                    "name": match.group(1).strip(),
                    "role": "first_party",
                },
                {
                    "name": match.group(2).strip(),
                    "role": "second_party",
                },
            ]
            break

    return parties



def extract_dates(pages: list) -> list:
    """Extract numeric, English, and French dates while preserving page numbers."""
    dates = []

    french_months = (
        r"janvier|février|fevrier|mars|avril|mai|juin|"
        r"juillet|août|aout|septembre|octobre|novembre|"
        r"décembre|decembre"
    )

    english_months = (
        r"January|February|March|April|May|June|July|August|"
        r"September|October|November|December"
    )

    date_pattern = (
        r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"
        r"|\b\d{4}-\d{2}-\d{2}\b"
        r"|\b\d{1,2}\s+(?:" + french_months + r")\s+\d{4}\b"
        r"|\b(?:" + english_months + r")\s+\d{1,2},?\s+\d{4}\b"
    )

    for page in pages:
        for match in re.finditer(date_pattern, page["text"], re.IGNORECASE):
            dates.append({
                "date_type": "mentioned_date",
                "value": match.group(0),
                "page": page["page_number"],
            })

    return dates


def extract_amounts(pages: list) -> list:
    """Extract monetary amounts, currencies, context, and page numbers."""
    amounts = []

    pattern = re.compile(
        r"(?P<currency_before>USD|EUR|MAD|DHS|DH|\$|\u20ac)\s*"
        r"(?P<amount_before>\d[\d\s,.]*)"
        r"|"
        r"(?P<amount_after>\d[\d\s,.]*)\s*"
        r"(?P<currency_after>USD|EUR|MAD|DHS|DH)",
        re.IGNORECASE,
    )

    currency_map = {
        "USD": "USD",
        "EUR": "EUR",
        "MAD": "MAD",
        "DH": "MAD",
        "DHS": "MAD",
        "$": "USD",
        "\u20ac": "EUR",
    }

    for page in pages:
        page_text = page["text"]

        for match in pattern.finditer(page_text):
            if match.group("currency_before"):
                raw_currency = match.group("currency_before")
                raw_amount = match.group("amount_before")
            else:
                raw_currency = match.group("currency_after")
                raw_amount = match.group("amount_after")

            currency = currency_map[raw_currency.upper() if raw_currency.isalpha() else raw_currency]

            value = f"{raw_amount.strip()} {raw_currency.upper()}"

            amounts.append({
                "amount": value,
                "currency": currency,
                "context": page_text[
                    max(0, match.start() - 60):
                    match.end() + 60
                ],
                "page": page["page_number"],
            })

    return amounts



def extract_obligations(text: str) -> list:
    """Find sentences containing common French and English obligation keywords."""
    obligations = []

    keywords = [
        "shall",
        "must",
        "is required to",
        "undertakes to",
        "doit",
        "devra",
        "s'engage a",
        "s'engage à",
        "est tenu de",
        "sont a la charge",
        "sont à la charge",
        "incombent au",
        "incombent a",
        "incombent à",
        "réalise",
        "fournit",
        "valide",
        "informe",
        "désigne",
        "transmet",
        "respecte",
        "assure",
        "effectue",
        "met en œuvre",
        "livre",
        "paie",
        "payer",
    ]

    sentences = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))

    for sentence in sentences:
        cleaned = sentence.strip()

        if cleaned and any(
            re.search(r"\b" + re.escape(keyword) + r"\b", cleaned.lower())
            for keyword in keywords
        ):
            obligations.append(cleaned)

    return obligations


def extract_clauses(pages: list) -> list:
    """Extract numbered clauses and French legal articles across pages."""
    clauses = []

    numbered_clause_pattern = re.compile(
        r"^\s*(\d+(?:\.\d+)*)\.\s+(.+)$"
    )

    article_pattern = re.compile(
        r"^\s*Article\s+(Premier|\d+(?:[-.]\d+)*(?:[a-zA-Z])?)"
        r"\s*[:.]?\s*(.*)$",
        re.IGNORECASE,
    )

    page_header_pattern = re.compile(
        r"TEXTE FICTIF DE TEST\s*-\s*Page\s+\d+",
        re.IGNORECASE,
    )

    current_clause = None

    def finalize_clause(clause):
        if clause is None:
            return None

        clause["text"] = " ".join(clause["_body"]).strip()
        clause.pop("_body")
        clauses.append(clause)

        return None

    for page in pages:
        page_number = page["page_number"]

        for line in page["text"].splitlines():
            cleaned = line.strip()

            if not cleaned:
                continue

            if page_header_pattern.fullmatch(cleaned):
                continue

            article_match = article_pattern.match(cleaned)
            numbered_match = numbered_clause_pattern.match(cleaned)

            if article_match or numbered_match:
                current_clause = finalize_clause(current_clause)

                if article_match:
                    article_number = article_match.group(1)
                    article_body = article_match.group(2).strip()

                    current_clause = {
                        "clause_id": f"clause_{len(clauses) + 1:03d}",
                        "title": f"Article {article_number}",
                        "clause_type": "general",
                        "text": "",
                        "page": page_number,
                        "page_end": page_number,
                        "risk_level": "LOW",
                        "reason": "No risk evaluation performed yet.",
                        "risk_indicators": [],
                        "_body": [article_body] if article_body else [],
                    }

                else:
                    number = numbered_match.group(1)
                    title_and_text = numbered_match.group(2)

                    parts = re.split(
                        r"\.\s+",
                        title_and_text,
                        maxsplit=1,
                    )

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
                        "page": page_number,
                        "page_end": page_number,
                        "risk_level": "LOW",
                        "reason": "No risk evaluation performed yet.",
                        "risk_indicators": [],
                        "_body": [first_body] if first_body else [],
                    }

            elif current_clause:
                current_clause["_body"].append(cleaned)
                current_clause["page_end"] = page_number

    finalize_clause(current_clause)

    return clauses


def analyze_contract(
    extraction_result: dict,
) -> ContractAnalysis:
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
            "total_pages": extraction_result["total_pages"],
        },
        "parties": extract_parties(full_text),
        "dates": extract_dates(pages),
        "amounts": extract_amounts(pages),
        "obligations": extract_obligations(full_text),
        "clauses": extract_clauses(pages),
    }


if __name__ == "__main__":
    print("Contract Analyzer module is ready.")