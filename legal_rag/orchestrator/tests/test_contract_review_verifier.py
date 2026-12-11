"""Tests for deterministic contract-review verification."""

from legal_rag.orchestrator.contract_review_verifier import (
    verify_contract_review,
)


def make_valid_review():
    return {
        "status": "completed",
        "coverage": {
            "complete": True,
            "total_clauses": 2,
            "reviewed_clauses": 2,
            "risk": {
                "complete": True,
                "errors": [],
            },
            "legal": {
                "complete": True,
                "errors": [],
            },
        },
        "risk_assessment": [
            {"clause_id": "C1", "risk_level": "LOW"},
            {"clause_id": "C2", "risk_level": "MEDIUM"},
        ],
        "legal_assessment": [
            {"clause_id": "C1", "status": "ok"},
            {"clause_id": "C2", "status": "ok"},
        ],
        "human_review_required": False,
        "contract_analysis": {
            "clauses": [
                {"clause_id": "C1"},
                {"clause_id": "C2"},
            ],
        },
    }


def test_verifier_accepts_consistent_completed_review():
    result = verify_contract_review(make_valid_review())

    assert result["is_contract_review"] is True
    assert result["valid"] is True
    assert result["findings"] == []
    assert result["human_review_required"] is False


def test_verifier_detects_incomplete_coverage():
    review = make_valid_review()
    review["coverage"]["complete"] = False
    review["coverage"]["reviewed_clauses"] = 1
    review["coverage"]["legal"]["complete"] = False
    review["human_review_required"] = True

    result = verify_contract_review(review)

    assert result["valid"] is False
    assert result["human_review_required"] is True
    assert any(
        "incomplete" in finding.lower()
        for finding in result["findings"]
    )


def test_verifier_detects_insufficient_legal_sources():
    review = make_valid_review()
    review["legal_assessment"][1]["status"] = "insufficient_sources"
    review["status"] = "completed_with_warnings"
    review["human_review_required"] = True

    result = verify_contract_review(review)

    assert result["valid"] is False
    assert result["human_review_required"] is True
    assert any(
        "insufficient_sources" in finding
        for finding in result["findings"]
    )


def test_verifier_detects_high_risk():
    review = make_valid_review()
    review["risk_assessment"][0]["risk_level"] = "HIGH"
    review["status"] = "completed_with_warnings"
    review["human_review_required"] = True

    result = verify_contract_review(review)

    assert result["valid"] is False
    assert result["human_review_required"] is True
    assert any(
        "High risk" in finding
        for finding in result["findings"]
    )


def test_verifier_detects_false_clean_completion():
    review = make_valid_review()
    review["coverage"]["complete"] = False
    review["coverage"]["reviewed_clauses"] = 1
    review["coverage"]["legal"]["complete"] = False
    review["status"] = "completed"
    review["human_review_required"] = False

    result = verify_contract_review(review)

    assert result["valid"] is False
    assert result["human_review_required"] is True
    assert any(
        "despite verification findings" in finding
        for finding in result["findings"]
    )

def test_verifier_requires_human_review_for_grounding_warnings():
    review = make_valid_review()

    review["legal_assessment"][0]["limitations"] = [
    "Avertissement de fiabilite : montant financier "
    "non justifie directement par le contrat ou les sources (5000 MAD)."
]

    result = verify_contract_review(review)

    assert result["valid"] is False
    assert result["human_review_required"] is True
    assert any(
        "grounding" in finding.lower()
        or "limitation" in finding.lower()
        for finding in result["findings"]
    )


def test_verifier_detects_missing_risk_clause_id():
    review = make_valid_review()
    review["risk_assessment"] = [
        {"clause_id": "C1", "risk_level": "LOW"},
    ]

    result = verify_contract_review(review)

    assert result["valid"] is False
    assert result["human_review_required"] is True
    assert any(
        "missing clause IDs" in finding
        and "C2" in finding
        for finding in result["findings"]
    )


def test_verifier_detects_unexpected_legal_clause_id():
    review = make_valid_review()
    review["legal_assessment"][1]["clause_id"] = "C3"

    result = verify_contract_review(review)

    assert result["valid"] is False
    assert result["human_review_required"] is True
    assert any(
        "unexpected clause IDs" in finding
        and "C3" in finding
        for finding in result["findings"]
    )


def test_verifier_detects_duplicate_risk_clause_id():
    review = make_valid_review()
    review["risk_assessment"][1]["clause_id"] = "C1"

    result = verify_contract_review(review)

    assert result["valid"] is False
    assert result["human_review_required"] is True
    assert any(
        "duplicate clause_id" in finding
        for finding in result["findings"]
    )