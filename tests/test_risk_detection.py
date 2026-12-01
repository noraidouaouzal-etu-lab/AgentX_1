
from risk_detection.detectors.risk_detector import (
    detect_clause_risks,
    detect_contract_risks,
)

from risk_detection.evaluation.risk_evaluator import (
    evaluate_clause_risk,
    evaluate_contract_risks,
)


def test_detect_ambiguous_wording():
    clause = {
        "clause_id": "clause_001",
        "title": "Delivery",
        "text": "The supplier shall deliver the products within a reasonable time.",
        "page": 1,
    }

    result = detect_clause_risks(clause)

    assert "ambiguous_wording" in result["risk_indicators"]
    assert result["has_potential_risk"] is True


def test_detect_unlimited_liability():
    clause = {
        "clause_id": "clause_002",
        "title": "Liability",
        "text": "The supplier accepts unlimited liability.",
        "page": 2,
    }

    result = detect_clause_risks(clause)

    assert "unlimited_liability" in result["risk_indicators"]


def test_no_risk_detected():
    clause = {
        "clause_id": "clause_003",
        "title": "Payment",
        "text": "Payment is due within 30 calendar days.",
        "page": 3,
    }

    result = detect_clause_risks(clause)

    assert result["risk_indicators"] == []
    assert result["has_potential_risk"] is False


def test_detect_contract_risks():
    clauses = [
        {
            "clause_id": "clause_001",
            "title": "Termination",
            "text": "One party may terminate the contract.",
            "page": 1,
        },
        {
            "clause_id": "clause_002",
            "title": "Liability",
            "text": "The supplier accepts unlimited liability.",
            "page": 2,
        },
    ]

    results = detect_contract_risks(clauses)

    assert len(results) == 2
    assert results[0]["has_potential_risk"] is True
    assert results[1]["has_potential_risk"] is True


def test_evaluate_high_risk():
    clause = {
        "clause_id": "clause_001",
        "risk_indicators": [
            "unlimited_liability",
            "unilateral_termination",
        ],
    }

    result = evaluate_clause_risk(clause)

    assert result["risk_level"] == "HIGH"
    assert result["risk_score"] == 5
    assert result["reason"]


def test_evaluate_medium_risk():
    clause = {
        "clause_id": "clause_002",
        "risk_indicators": ["unilateral_termination"],
    }

    result = evaluate_clause_risk(clause)

    assert result["risk_level"] == "MEDIUM"
    assert result["risk_score"] == 2


def test_evaluate_low_risk():
    clause = {
        "clause_id": "clause_003",
        "risk_indicators": ["ambiguous_wording"],
    }

    result = evaluate_clause_risk(clause)

    assert result["risk_level"] == "LOW"
    assert result["risk_score"] == 1


def test_evaluate_no_indicators():
    clause = {
        "clause_id": "clause_004",
        "risk_indicators": [],
    }

    result = evaluate_clause_risk(clause)

    assert result["risk_level"] == "LOW"
    assert result["risk_score"] == 0


def test_evaluate_contract_risks():
    clauses = [
        {
            "clause_id": "clause_001",
            "risk_indicators": ["unlimited_liability"],
        },
        {
            "clause_id": "clause_002",
            "risk_indicators": [],
        },
    ]

    results = evaluate_contract_risks(clauses)

    assert len(results) == 2
    assert results[0]["risk_level"] == "HIGH"
    assert results[1]["risk_level"] == "LOW"
