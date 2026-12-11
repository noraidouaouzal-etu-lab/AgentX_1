import pytest

from legal_rag.orchestrator import contract_review as review_module


def setup_review(monkeypatch, legal_status="ok", risk_results=None):
    clauses = [
        {
            "clause_id": "CL001",
            "title": "Liability",
            "clause_type": "liability",
            "text": "The supplier accepts unlimited liability.",
            "page": 1,
            "page_end": 1,
        },
        {
            "clause_id": "CL002",
            "title": "Payment",
            "clause_type": "payment",
            "text": "Payment is due within 30 days.",
            "page": 2,
            "page_end": 2,
        },
    ]

    monkeypatch.setattr(
        review_module,
        "extract_text_from_pdf",
        lambda path: {
            "full_text": "Contract text",
            "filename": "contract.pdf",
            "total_pages": 2,
        },
    )

    monkeypatch.setattr(
        review_module,
        "analyze_contract",
        lambda extraction: {
            "metadata": {
                "contract_id": "C001",
                "language": "en",
            },
            "clauses": clauses,
        },
    )

    class FakeSemanticContractAgent:
        def analyze_contract(
            self,
            clauses,
            language="unknown",
            jurisdiction="unknown",
        ):
            return [
                {
                    "clause_id": clause["clause_id"],
                    "meaning": "Fake semantic understanding.",
                    "rights": [],
                    "obligations": [],
                    "conditions": [],
                    "exceptions": [],
                    "deadlines": [],
                    "amounts": [],
                    "procedures": [],
                    "confidence": 0.9,
                    "human_review_required": False,
                    "limitations": [],
                }
                for clause in clauses
            ]

    monkeypatch.setattr(
        review_module,
        "SemanticContractAgent",
        FakeSemanticContractAgent,
    )

    detected = [
        {
            "contract_id": "C001",
            "clause_id": "CL001",
            "page": 1,
            "risk_indicators": ["unlimited_liability"],
            "has_potential_risk": True,
        },
        {
            "contract_id": "C001",
            "clause_id": "CL002",
            "page": 2,
            "risk_indicators": [],
            "has_potential_risk": False,
        },
    ]

    monkeypatch.setattr(
        review_module,
        "detect_contract_risks",
        lambda prepared: detected,
    )

    if risk_results is None:
        risk_results = [
            {
                **item,
                "risk_level": (
                    "HIGH" if item["clause_id"] == "CL001" else "LOW"
                ),
                "risk_score": (
                    3 if item["clause_id"] == "CL001" else 0
                ),
                "reason": "Test assessment",
            }
            for item in detected
        ]

    monkeypatch.setattr(
        review_module,
        "evaluate_contract_risks",
        lambda results: risk_results,
    )

    class FakeLegalOrchestrator:
        def analyze(self, clause):
            return {
                "status": legal_status,
                "limitations": (
                    ["No sufficient sources"]
                    if legal_status == "insufficient_sources"
                    else []
                ),
            }

    monkeypatch.setattr(
        review_module,
        "LegalOrchestrator",
        FakeLegalOrchestrator,
    )


def test_full_contract_review_verifies_all_coverages(monkeypatch):
    setup_review(monkeypatch)

    result = review_module.review_contract(
        "contract.pdf",
        jurisdiction="MA",
    )

    assert result["status"] == "completed_with_warnings"

    assert result["coverage"]["complete"] is True
    assert result["coverage"]["semantic"]["complete"] is True
    assert result["coverage"]["risk"]["complete"] is True
    assert result["coverage"]["legal"]["complete"] is True

    assert result["coverage"]["total_clauses"] == 2
    assert result["coverage"]["reviewed_clauses"] == 2

    assert result["human_review_required"] is True

    first_clause = result["contract_analysis"]["clauses"][0]

    assert first_clause["clause_id"] == "CL001"
    assert first_clause["risk_level"] == "HIGH"
    assert first_clause["risk_score"] == 3

    assert first_clause["semantic_analysis"]["meaning"] == (
        "Fake semantic understanding."
    )


def test_missing_risk_assessment_makes_review_incomplete(monkeypatch):
    setup_review(monkeypatch, risk_results=[])

    result = review_module.review_contract(
        "contract.pdf",
        jurisdiction="MA",
    )

    assert result["coverage"]["risk"]["complete"] is False
    assert result["coverage"]["complete"] is False
    assert result["status"] == "incomplete"
    assert result["human_review_required"] is True


def test_duplicate_risk_assessment_is_detected(monkeypatch):
    duplicate_results = [
        {
            "contract_id": "C001",
            "clause_id": "CL001",
            "page": 1,
            "risk_indicators": ["unlimited_liability"],
            "risk_level": "HIGH",
            "risk_score": 3,
            "reason": "Test",
        },
        {
            "contract_id": "C001",
            "clause_id": "CL001",
            "page": 1,
            "risk_indicators": ["unlimited_liability"],
            "risk_level": "HIGH",
            "risk_score": 3,
            "reason": "Duplicate",
        },
    ]

    setup_review(monkeypatch, risk_results=duplicate_results)

    result = review_module.review_contract(
        "contract.pdf",
        jurisdiction="MA",
    )

    assert result["coverage"]["risk"]["complete"] is False
    assert "CL001" in result["coverage"]["risk"]["duplicate_clause_ids"]
    assert result["status"] == "incomplete"


def test_insufficient_legal_sources_require_human_review(monkeypatch):
    setup_review(
        monkeypatch,
        legal_status="insufficient_sources",
    )

    result = review_module.review_contract(
        "contract.pdf",
        jurisdiction="MA",
    )

    assert result["coverage"]["risk"]["complete"] is True
    assert result["coverage"]["legal"]["complete"] is False
    assert result["coverage"]["complete"] is False
    assert result["status"] == "incomplete"
    assert result["human_review_required"] is True


def test_quota_error_stops_remaining_legal_api_calls(monkeypatch):
    from legal_rag.llm import LLMQuotaExceededError

    calls = {"count": 0}

    class QuotaFailingLegalOrchestrator:
        def analyze(self, clause):
            calls["count"] += 1
            raise LLMQuotaExceededError(
                "Gemini daily quota exceeded"
            )

    setup_review(monkeypatch)

    monkeypatch.setattr(
        review_module,
        "LegalOrchestrator",
        QuotaFailingLegalOrchestrator,
    )

    result = review_module.review_contract(
        "contract.pdf",
        jurisdiction="MA",
    )

    assert calls["count"] == 1

    assert result["coverage"]["risk"]["complete"] is True
    assert result["coverage"]["legal"]["complete"] is False
    assert result["coverage"]["complete"] is False

    clauses = result["contract_analysis"]["clauses"]

    assert clauses[0]["legal_analysis"]["status"] == "error"
    assert clauses[1]["legal_analysis"]["status"] == "skipped"

    assert result["legal_assessment"][0]["status"] == "error"
    assert result["legal_assessment"][1]["status"] == "skipped"

    assert "quota" in " ".join(
        clauses[1]["legal_analysis"]["limitations"]
    ).lower()

    assert result["status"] == "incomplete"
    assert result["human_review_required"] is True


def test_semantic_quota_stops_legal_api_calls(monkeypatch):
    from legal_rag.llm import LLMQuotaExceededError

    setup_review(monkeypatch)

    class QuotaFailingSemanticAgent:
        def analyze_contract(
            self,
            clauses,
            language="unknown",
            jurisdiction="unknown",
        ):
            raise LLMQuotaExceededError(
                "Gemini daily quota exceeded"
            )

    legal_calls = {"count": 0}

    class InspectingLegalOrchestrator:
        def analyze(self, clause):
            legal_calls["count"] += 1
            return {
                "status": "ok",
                "limitations": [],
            }

    monkeypatch.setattr(
        review_module,
        "SemanticContractAgent",
        QuotaFailingSemanticAgent,
    )

    monkeypatch.setattr(
        review_module,
        "LegalOrchestrator",
        InspectingLegalOrchestrator,
    )

    result = review_module.review_contract(
        "contract.pdf",
        jurisdiction="MA",
    )

    assert legal_calls["count"] == 0

    assert result["coverage"]["semantic"]["complete"] is False
    assert result["coverage"]["complete"] is False
    assert result["human_review_required"] is True
    assert result["status"] == "incomplete"

    assert all(
        clause["semantic_analysis"]["human_review_required"]
        for clause in result["contract_analysis"]["clauses"]
    )


def test_invalid_pdf_extraction_is_rejected(monkeypatch):
    monkeypatch.setattr(
        review_module,
        "extract_text_from_pdf",
        lambda path: {"full_text": ""},
    )

    with pytest.raises(review_module.ContractReviewError):
        review_module.review_contract("empty.pdf")


def test_full_clause_content_is_passed_to_legal_agent(monkeypatch):
    setup_review(monkeypatch)

    received_clauses = []

    class InspectingLegalOrchestrator:
        def analyze(self, clause):
            received_clauses.append(clause.copy())

            return {
                "status": "ok",
                "limitations": [],
            }

    monkeypatch.setattr(
        review_module,
        "LegalOrchestrator",
        InspectingLegalOrchestrator,
    )

    result = review_module.review_contract(
        "contract.pdf",
        jurisdiction="MA",
    )

    assert len(received_clauses) == 2

    first = received_clauses[0]

    assert first["clause_id"] == "CL001"
    assert first["title"] == "Liability"
    assert first["text"] == "The supplier accepts unlimited liability."
    assert first["clause_type"] is not None
    assert first["jurisdiction"] == "MA"
    assert "semantic_analysis" in first

    second = received_clauses[1]

    assert second["title"] == "Payment"
    assert second["text"] == "Payment is due within 30 days."

    assert result["coverage"]["legal"]["complete"] is True


def test_semantic_missing_clause_makes_coverage_incomplete(monkeypatch):
    setup_review(monkeypatch)

    class PartialSemanticAgent:
        def analyze_contract(
            self,
            clauses,
            language="unknown",
            jurisdiction="unknown",
        ):
            return [
                {
                    "clause_id": "CL001",
                    "meaning": "Meaning of clause one",
                    "rights": [],
                    "obligations": [],
                    "conditions": [],
                    "exceptions": [],
                    "deadlines": [],
                    "amounts": [],
                    "procedures": [],
                    "confidence": 0.9,
                    "human_review_required": False,
                    "limitations": [],
                }
            ]

    monkeypatch.setattr(
        review_module,
        "SemanticContractAgent",
        PartialSemanticAgent,
    )

    result = review_module.review_contract(
        "contract.pdf",
        jurisdiction="MA",
    )

    assert result["coverage"]["semantic"]["complete"] is False
    assert result["coverage"]["semantic"]["missing_clause_ids"] == [
        "CL002"
    ]
    assert result["coverage"]["complete"] is False
    assert result["status"] == "incomplete"

    second_clause = result["contract_analysis"]["clauses"][1]

    assert second_clause["semantic_analysis"]["human_review_required"] is True


def test_semantic_duplicate_clause_is_detected(monkeypatch):
    setup_review(monkeypatch)

    class DuplicateSemanticAgent:
        def analyze_contract(
            self,
            clauses,
            language="unknown",
            jurisdiction="unknown",
        ):
            result = {
                "clause_id": "CL001",
                "meaning": "Duplicate test",
                "rights": [],
                "obligations": [],
                "conditions": [],
                "exceptions": [],
                "deadlines": [],
                "amounts": [],
                "procedures": [],
                "confidence": 0.8,
                "human_review_required": False,
                "limitations": [],
            }

            return [result, result]

    monkeypatch.setattr(
        review_module,
        "SemanticContractAgent",
        DuplicateSemanticAgent,
    )

    result = review_module.review_contract(
        "contract.pdf",
        jurisdiction="MA",
    )

    assert result["coverage"]["semantic"]["complete"] is False
    assert "CL001" in (
        result["coverage"]["semantic"]["duplicate_clause_ids"]
    )
    assert result["status"] == "incomplete"