
import re


RISK_PATTERNS = {
    "ambiguous_wording": [
        r"\bas soon as possible\b",
        r"\breasonable time\b",
        r"\bat its discretion\b",
        r"\bif necessary\b",
        r"\bsi nécessaire\b",
        r"\bdans un délai raisonnable\b",
        r"\ble plus tôt possible\b",
    ],
    "unilateral_termination": [
        r"\bone party may terminate\b",
        r"\bcompany may terminate\b",
        r"\bthe supplier may terminate\b",
        r"\bune partie peut résilier\b",
        r"\ble fournisseur peut résilier\b",
    ],
    "unlimited_liability": [
        r"\bunlimited liability\b",
        r"\bwithout limitation of liability\b",
        r"\bresponsabilité illimitée\b",
    ],
    "unbalanced_penalty": [
        r"\bexcessive penalties?\b",
        r"\bdisproportionate penalties?\b",
        r"\bunilateral penalties?\b",
        r"\bpénalités? excessives?\b",
        r"\bpénalités? disproportionnées?\b",
        r"\bpénalités? abusives?\b",
        r"\bpénalités? unilatérales?\b",
        r"\bpenalty without limitation\b",
    ],
    "missing_termination_conditions": [
        r"\bterminate at any time\b",
        r"\brésilier à tout moment\b",
    ],
}


def detect_clause_risks(clause: dict) -> dict:
    """
    Detect potential risk indicators in a contract clause.
    This function identifies textual signals only.
    It does not provide a legal conclusion.
    """
    text = clause.get("text", "")
    title = clause.get("title", "")
    content = f"{title} {text}".lower()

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
