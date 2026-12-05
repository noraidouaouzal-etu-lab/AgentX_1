import re
import unicodedata


RISK_PATTERNS = {
    "ambiguous_wording": [
        r"\bas soon as possible\b",
        r"\breasonable time\b",
        r"\bat its discretion\b",
        r"\bif necessary\b",
        r"\bsi necessaire\b",
        r"\bdans un delai raisonnable\b",
        r"\ble plus tot possible\b",
        r"\bdans les meilleurs delais\b",
        r"\bdans un delai convenable\b",
    ],
    "unilateral_termination": [
        r"\bone party may terminate\b",
        r"\bcompany may terminate\b",
        r"\bthe supplier may terminate\b",
        r"\bune partie peut resilier\b",
        r"\ble fournisseur peut resilier\b",
        r"\ble bailleur peut resilier\b",
        r"\ble locataire peut resilier\b",
        r"\b(?:le bailleur|le locataire|une partie)\s+peut\s+mettre fin\b",
        r"\bpeut resilier le contrat\b",
        r"\bpeut mettre fin au contrat\b",
    ],
    "unlimited_liability": [
        r"\bunlimited liability\b",
        r"\bwithout limitation of liability\b",
        r"\bresponsabilite illimitee\b",
        r"\bresponsabilite sans limite\b",
    ],
    "unbalanced_penalty": [
        r"\bexcessive penalties?\b",
        r"\bdisproportionate penalties?\b",
        r"\bunilateral penalties?\b",
        r"\bpenalites? excessives?\b",
        r"\bpenalites? disproportionnees?\b",
        r"\bpenalites? abusives?\b",
        r"\bpenalites? unilaterales?\b",
        r"\bpenalty without limitation\b",
    ],
    "missing_termination_conditions": [
        r"\bterminate at any time\b",
        r"\bresilier a tout moment\b",
        r"\bmettre fin au contrat a tout moment\b",
    ],
}


def normalize_text(text: str) -> str:
    """
    Normalize text by removing accents and converting it to lowercase.
    This helps matching French words despite encoding variations.
    """
    text = text.lower()
    text = unicodedata.normalize("NFKD", text)

    return "".join(
        char
        for char in text
        if not unicodedata.combining(char)
    )


def detect_clause_risks(clause: dict) -> dict:
    """
    Detect potential textual risk indicators in a contract clause.
    This is preliminary screening, not a legal conclusion.
    """
    text = clause.get("text", "")
    title = clause.get("title", "")

    content = normalize_text(f"{title} {text}")

    detected_indicators = []

    for indicator, patterns in RISK_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, content, re.IGNORECASE):
                detected_indicators.append(indicator)
                break

    return {
        "contract_id": clause.get("contract_id", "unknown"),
        "clause_id": clause.get("clause_id", "unknown"),
        "title": title,
        "text": text,
        "page": clause.get("page"),
        "risk_indicators": detected_indicators,
        "has_potential_risk": bool(detected_indicators),
    }


def detect_contract_risks(clauses: list) -> list:
    """Detect potential risks in all clauses of a contract."""
    return [
        detect_clause_risks(clause)
        for clause in clauses
    ]