
"""Deterministic risk scoring for contract clauses."""

from typing import Any


RISK_WEIGHTS = {
    "ambiguous_wording": 1,
    "unilateral_termination": 2,
    "unlimited_liability": 3,
    "general_waiver_of_claims": 2,
    "unbalanced_penalty": 2,
    "missing_termination_conditions": 2,
    "unilateral_modification": 2,
    "missing_deposit_return_deadline": 1,
    "vague_charge_allocation": 1,
    "ambiguous_renewal_terms": 1,
    "vague_termination_procedure": 1,
    "incomplete_dispute_resolution": 1,
}


def evaluate_clause_risk(detected_clause: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a detected clause while preserving its identity and indicators."""

    if not isinstance(detected_clause, dict):
        raise TypeError("detected_clause must be a dictionary")

    indicators = detected_clause.get("risk_indicators", [])

    if not isinstance(indicators, list):
        indicators = []

    # Keep only string indicators and avoid counting duplicates twice.
    indicators = list(dict.fromkeys(
        item for item in indicators if isinstance(item, str)
    ))

    score = sum(RISK_WEIGHTS.get(indicator, 0) for indicator in indicators)

    if score >= 3:
        risk_level = "HIGH"
    elif score >= 2:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    if indicators:
        reason = (
            "Potential risk indicators detected: "
            + ", ".join(indicators)
        )
    else:
        reason = "No recognized risk indicators detected."

    return {
        # Identity and context.
        "contract_id": detected_clause.get("contract_id", "unknown"),
        "clause_id": detected_clause.get("clause_id", "unknown"),
        "title": detected_clause.get("title", ""),
        "clause_type": detected_clause.get("clause_type", "unknown"),
        "page": detected_clause.get("page"),
        "page_end": detected_clause.get("page_end"),

        # Detection information.
        "risk_indicators": indicators,
        "has_potential_risk": bool(indicators),

        # Existing evaluation fields: kept for backward compatibility.
        "risk_level": risk_level,
        "risk_score": score,
        "reason": reason,
    }


def evaluate_contract_risks(
    detected_clauses: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Evaluate all detected clauses independently."""

    if not isinstance(detected_clauses, list):
        raise TypeError("detected_clauses must be a list")

    return [
        evaluate_clause_risk(clause)
        for clause in detected_clauses
    ]
