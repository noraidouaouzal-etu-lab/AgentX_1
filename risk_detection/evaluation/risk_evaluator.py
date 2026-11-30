
RISK_WEIGHTS = {
    "ambiguous_wording": 1,
    "unilateral_termination": 2,
    "unlimited_liability": 3,
    "unbalanced_penalty": 2,
    "missing_termination_conditions": 2,
}


def evaluate_clause_risk(detected_clause: dict) -> dict:
    """
    Assign a preliminary risk level based on detected indicators.
    This is a rule-based screening, not legal advice.
    """
    indicators = detected_clause.get("risk_indicators", [])

    score = sum(
        RISK_WEIGHTS.get(indicator, 0)
        for indicator in indicators
    )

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
            + f". Preliminary risk score: {score}."
        )
    else:
        reason = (
            "No predefined risk indicators detected. "
            "This does not guarantee that the clause is safe."
        )

    return {
        **detected_clause,
        "risk_level": risk_level,
        "risk_score": score,
        "reason": reason,
    }


def evaluate_contract_risks(detected_clauses: list) -> list:
    """Evaluate risk levels for all detected clauses."""
    return [
        evaluate_clause_risk(clause)
        for clause in detected_clauses
    ]
