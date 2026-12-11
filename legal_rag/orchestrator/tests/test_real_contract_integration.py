
from pathlib import Path

from legal_rag.orchestrator import contract_review as review_module


def test_real_pdf_review_uses_real_extraction_analysis_and_risk_pipeline(
    monkeypatch,
):
    pdf_path = Path("tests/pipeline_contract.pdf")
    assert pdf_path.exists()

    # Mock only the LLM-dependent semantic stage.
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
                    "meaning": "Test semantic result.",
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

    # Mock only the Legal RAG stage.
    class FakeLegalOrchestrator:
        def analyze(self, clause):
            return {
                "status": "ok",
                "limitations": [],
            }

    monkeypatch.setattr(
        review_module,
        "SemanticContractAgent",
        FakeSemanticContractAgent,
    )
    monkeypatch.setattr(
        review_module,
        "LegalOrchestrator",
        FakeLegalOrchestrator,
    )

    # These remain REAL:
    # extract_text_from_pdf
    # analyze_contract
    # detect_contract_risks
    # evaluate_contract_risks

    result = review_module.review_contract(
        str(pdf_path),
        jurisdiction="MA",
    )

    assert result["extraction"]["full_text"].strip()
    assert result["contract_analysis"]["metadata"]["contract_id"]

    clauses = result["contract_analysis"]["clauses"]
    assert len(clauses) >= 1

    risky_clauses = [
        clause
        for clause in clauses
        if "unlimited_liability" in clause.get("risk_indicators", [])
    ]

    assert risky_clauses, "Unlimited liability was not detected."

    risky_clause = risky_clauses[0]

    assert risky_clause["risk_level"] == "HIGH"
    assert risky_clause["risk_score"] == 3
    assert risky_clause["contract_id"] == (
        result["contract_analysis"]["metadata"]["contract_id"]
    )
    assert risky_clause["clause_type"]
    assert risky_clause["page"] == 1
    assert risky_clause["page_end"] == 1

    assert result["coverage"]["risk"]["complete"] is True
    assert result["coverage"]["complete"] is True
