
from unittest.mock import patch

from document_analysis.pipeline import analyze_pdf_contract


def make_review_result(legal_statuses):
    return {
        "status": "completed",
        "extraction": {"filename": "test.pdf", "total_pages": 2},
        "contract_analysis": {"metadata": {"language": "fr"}},
        "risk_assessment": [],
        "legal_assessment": [
            {"status": status} for status in legal_statuses
        ],
        "coverage": {
            "total_clauses": len(legal_statuses),
            "reviewed_clauses": len(legal_statuses),
            "unreviewed_clause_ids": [],
            "complete": True,
        },
        "human_review_required": False,
    }


def make_agent_result(review_result):
    return {
        "status": "completed",
        "answer": "Review executed",
        "iterations": 2,
        "tool_calls": 1,
        "human_review_required": False,
        "observations": [
            {
                "tool_name": "contract_review",
                "artifact_ref": "artifact_1",
            }
        ],
        "artifacts": {"artifact_1": review_result},
    }


@patch("document_analysis.pipeline.AgentLoop")
def test_incomplete_legal_assessments_return_warnings(mock_agent):
    review = make_review_result(["ok", "insufficient_sources", "ok"])
    mock_agent.return_value.run.return_value = make_agent_result(review)

    result = analyze_pdf_contract("test.pdf", jurisdiction="MA")

    assert result["status"] == "completed_with_warnings"
    assert result["human_review_required"] is True


@patch("document_analysis.pipeline.AgentLoop")
def test_complete_legal_assessments_return_completed(mock_agent):
    review = make_review_result(["ok", "ok", "ok"])
    mock_agent.return_value.run.return_value = make_agent_result(review)

    result = analyze_pdf_contract("test.pdf", jurisdiction="MA")

    assert result["status"] == "completed"
    assert result["human_review_required"] is False
