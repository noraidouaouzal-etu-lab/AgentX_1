
import pytest

from legal_rag.orchestrator.planner import (
    AgentPlanner,
    PlannerError,
)


class FakeLLM:
    def __init__(self, response):
        self.response = response
        self.last_prompt = None

    def generate_json(self, prompt):
        self.last_prompt = prompt
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def make_planner(response):
    fake_llm = FakeLLM(response)
    return AgentPlanner(llm_client=fake_llm), fake_llm


def test_planner_accepts_valid_tool_call():
    planner, _ = make_planner({
        "action": "tool_call",
        "tool_name": "pdf_extract",
        "arguments": {"pdf_path": "contract.pdf"},
        "answer": "",
        "reason": "PDF extraction is required",
    })

    result = planner.plan(
        task="Review this contract",
        tools=["pdf_extract"],
    )

    assert result["action"] == "tool_call"
    assert result["tool_name"] == "pdf_extract"
    assert result["arguments"]["pdf_path"] == "contract.pdf"


def test_planner_rejects_unauthorized_tool():
    planner, _ = make_planner({
        "action": "tool_call",
        "tool_name": "unknown_tool",
        "arguments": {"value": "test"},
    })

    with pytest.raises(PlannerError, match="Unauthorized tool"):
        planner.plan(
            task="Review contract",
            tools=["pdf_extract"],
        )


def test_planner_rejects_invalid_action():
    planner, _ = make_planner({
        "action": "delete_everything",
        "tool_name": "",
        "arguments": {},
        "answer": "",
    })

    with pytest.raises(PlannerError, match="Invalid planner action"):
        planner.plan(
            task="Review contract",
            tools=["pdf_extract"],
        )


def test_planner_rejects_non_object_response():
    planner, _ = make_planner(["invalid", "response"])

    with pytest.raises(PlannerError, match="JSON object"):
        planner.plan(
            task="Review contract",
            tools=["pdf_extract"],
        )


def test_planner_rejects_empty_final_answer():
    planner, _ = make_planner({
        "action": "final_answer",
        "tool_name": "",
        "arguments": {},
        "answer": " ",
        "reason": "No result",
    })

    with pytest.raises(PlannerError, match="Final answer"):
        planner.plan(
            task="Review contract",
            tools=["pdf_extract"],
        )


def test_planner_accepts_clarification_request():
    planner, _ = make_planner({
        "action": "request_clarification",
        "tool_name": "",
        "arguments": {},
        "answer": "Which jurisdiction applies?",
        "reason": "Jurisdiction is missing",
    })

    result = planner.plan(
        task="Review contract",
        tools=["pdf_extract"],
    )

    assert result["action"] == "request_clarification"
    assert result["answer"] == "Which jurisdiction applies?"
    assert result["tool_name"] == ""
    assert result["arguments"] == {}


def test_planner_rejects_empty_tool_arguments():
    planner, _ = make_planner({
        "action": "tool_call",
        "tool_name": "pdf_extract",
        "arguments": {},
        "answer": "",
    })

    with pytest.raises(PlannerError, match="non-empty arguments"):
        planner.plan(
            task="Review contract",
            tools=["pdf_extract"],
        )


def test_planner_rejects_empty_task():
    planner, _ = make_planner({
        "action": "final_answer",
        "answer": "Done",
    })

    with pytest.raises(PlannerError, match="non-empty string"):
        planner.plan(
            task=" ",
            tools=["pdf_extract"],
        )


def test_planner_rejects_invalid_llm_response():
    planner, _ = make_planner(RuntimeError("LLM unavailable"))

    with pytest.raises(PlannerError, match="LLM planner failed"):
        planner.plan(
            task="Review contract",
            tools=["pdf_extract"],
        )


def test_planner_requests_final_answer_when_budget_exhausted():
    planner, fake_llm = make_planner({
        "action": "final_answer",
        "answer": "Should not be used",
    })

    result = planner.plan(
        task="Review contract",
        tools=["pdf_extract"],
        iteration=4,
        max_iterations=3,
    )

    assert result["action"] == "final_answer"
    assert "maximum iteration budget" in result["answer"]
    assert fake_llm.last_prompt is None


def test_planner_prompt_contains_legal_safety_rules():
    planner, fake_llm = make_planner({
        "action": "request_clarification",
        "answer": "Which jurisdiction applies?",
    })

    planner.plan(
        task="Review contract",
        tools=["contract_review"],
        observations=[
            {
                "status": "insufficient_sources",
                "result": {"status": "insufficient_sources"},
            }
        ],
    )

    assert "If sources are insufficient, abstain" in fake_llm.last_prompt
    assert "Do not claim legal certainty" in fake_llm.last_prompt
    assert "coverage.complete" in fake_llm.last_prompt
