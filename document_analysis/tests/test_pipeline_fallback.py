from unittest.mock import patch

import pytest

from document_analysis.pipeline import analyze_pdf_contract


def make_review_result(
    status="completed",
    legal_status="ok",
    coverage_complete=True,
):
    return {
        "status": status,
        "extraction": {"filename": "test.pdf"},
        "contract_analysis": {"metadata": {"language": "fr"}},
        "risk_assessment": [{"risk_level": "HIGH"}],
        "legal_assessment": [
            {"status": legal_status}
        ],
        "coverage": {
            "complete": coverage_complete,
            "total_clauses": 1,
            "reviewed_clauses": 1 if coverage_complete else 0,
        },
        "human_review_required": legal_status != "ok",
    }


def make_agent_result(status="agent_error"):
    return {
        "status": status,
        "answer": "Planner failed",
        "clarification": "",
        "iterations": 1,
        "tool_calls": [],
        "observations": [],
        "artifacts": {},
        "decision_trace": [],
        "human_review_required": True,
    }


def test_fallback_runs_when_planner_fails():
    with (
        patch("document_analysis.pipeline.AgentLoop") as mock_agent,
        patch(
            "document_analysis.pipeline.review_contract"
        ) as mock_review,
    ):
        mock_agent.return_value.run.return_value = (
            make_agent_result()
        )

        mock_review.return_value = make_review_result(
            status="completed_with_warnings",
            legal_status="insufficient_sources",
        )

        result = analyze_pdf_contract(
            "test.pdf",
            jurisdiction="MA",
        )

    assert result["status"] == "completed_with_warnings"
    assert result["agent"]["fallback_used"] is True
    assert result["human_review_required"] is True
    assert result["coverage"]["complete"] is True

    mock_review.assert_called_once_with(
        pdf_path="test.pdf",
        jurisdiction="MA",
    )


def test_fallback_is_not_used_when_planner_succeeds():
    review = make_review_result()

    agent_result = {
        "status": "completed",
        "answer": "Review completed",
        "iterations": 2,
        "tool_calls": ["contract_review"],
        "observations": [
            {
                "tool_name": "contract_review",
                "artifact_ref": "artifact_1",
            }
        ],
        "artifacts": {
            "artifact_1": review,
        },
        "decision_trace": [],
        "human_review_required": False,
    }

    with (
        patch("document_analysis.pipeline.AgentLoop") as mock_agent,
        patch(
            "document_analysis.pipeline.review_contract"
        ) as mock_review,
    ):
        mock_agent.return_value.run.return_value = agent_result

        result = analyze_pdf_contract(
            "test.pdf",
            jurisdiction="MA",
        )

    assert result["status"] == "completed"
    assert result["agent"]["fallback_used"] is False
    assert result["human_review_required"] is False

    mock_review.assert_not_called()


def test_fallback_failure_raises_runtime_error():
    with (
        patch("document_analysis.pipeline.AgentLoop") as mock_agent,
        patch(
            "document_analysis.pipeline.review_contract"
        ) as mock_review,
    ):
        mock_agent.return_value.run.return_value = (
            make_agent_result()
        )

        mock_review.side_effect = RuntimeError(
            "Fake fallback failure"
        )

        with pytest.raises(
            RuntimeError,
            match="controlled fallback also failed",
        ):
            analyze_pdf_contract(
                "test.pdf",
                jurisdiction="MA",
            )


def test_incomplete_coverage_returns_incomplete_status():
    with (
        patch("document_analysis.pipeline.AgentLoop") as mock_agent,
        patch(
            "document_analysis.pipeline.review_contract"
        ) as mock_review,
    ):
        mock_agent.return_value.run.return_value = (
            make_agent_result()
        )

        mock_review.return_value = make_review_result(
            status="completed",
            coverage_complete=False,
        )

        result = analyze_pdf_contract(
            "test.pdf",
            jurisdiction="MA",
        )

    assert result["status"] == "incomplete"
    assert result["agent"]["fallback_used"] is True
    assert result["human_review_required"] is True