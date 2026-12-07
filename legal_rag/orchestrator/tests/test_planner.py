
import pytest

from legal_rag.orchestrator.planner import (
    AgentPlanner,
    PlannerError,
)


class FakeLLM:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.last_prompt = ""

    def generate_json(self, prompt):
        self.last_prompt = prompt

        if self.error:
            raise self.error

        return self.response


TOOLS = ["pdf_extract", "legal_research"]


def make_planner(response=None, error=None):
    return AgentPlanner(
        llm_client=FakeLLM(response=response, error=error)
    )


def test_planner_accepts_valid_tool_call():
    planner = make_planner({
        "action": "tool_call",
        "tool_name": "pdf_extract",
        "arguments": {"pdf_path": "contract.pdf"},
        "answer": "",
        "reason": "Extract the PDF first.",
    })

    result = planner.plan(
        task="Analyze contract.pdf",
        tools=TOOLS,
    )

    assert result["action"] == "tool_call"
    assert result["tool_name"] == "pdf_extract"
    assert result["arguments"]["pdf_path"] == "contract.pdf"


def test_planner_accepts_final_answer():
    planner = make_planner({
        "action": "final_answer",
        "tool_name": "",
        "arguments": {},
        "answer": "Analysis completed.",
        "reason": "Sufficient information.",
    })

    result = planner.plan(
        task="Analyze contract",
        tools=TOOLS,
    )

    assert result["action"] == "final_answer"
    assert result["answer"] == "Analysis completed."


def test_planner_accepts_clarification():
    planner = make_planner({
        "action": "request_clarification",
        "tool_name": "",
        "arguments": {},
        "answer": "Which jurisdiction applies?",
        "reason": "Jurisdiction is missing.",
    })

    result = planner.plan(
        task="Research this clause",
        tools=TOOLS,
    )

    assert result["action"] == "request_clarification"
    assert result["answer"] == "Which jurisdiction applies?"


def test_planner_rejects_unauthorized_tool():
    planner = make_planner({
        "action": "tool_call",
        "tool_name": "delete_database",
        "arguments": {"confirm": True},
        "answer": "",
        "reason": "Unauthorized.",
    })

    with pytest.raises(PlannerError, match="Unauthorized tool"):
        planner.plan(
            task="Analyze contract",
            tools=TOOLS,
        )


def test_planner_rejects_invalid_action():
    planner = make_planner({
        "action": "execute_shell",
        "tool_name": "",
        "arguments": {},
        "answer": "",
        "reason": "Invalid action.",
    })

    with pytest.raises(PlannerError, match="Invalid planner action"):
        planner.plan(
            task="Analyze contract",
            tools=TOOLS,
        )


def test_planner_rejects_empty_final_answer():
    planner = make_planner({
        "action": "final_answer",
        "tool_name": "",
        "arguments": {},
        "answer": "",
        "reason": "Empty answer.",
    })

    with pytest.raises(PlannerError, match="non-empty answer"):
        planner.plan(
            task="Analyze contract",
            tools=TOOLS,
        )


def test_planner_handles_llm_failure():
    planner = make_planner(
        error=RuntimeError("Simulated LLM failure")
    )

    with pytest.raises(PlannerError, match="LLM planner failed"):
        planner.plan(
            task="Analyze contract",
            tools=TOOLS,
        )


def test_planner_rejects_empty_task():
    planner = make_planner({
        "action": "final_answer",
        "tool_name": "",
        "arguments": {},
        "answer": "Done.",
        "reason": "Finished.",
    })

    with pytest.raises(PlannerError, match="non-empty string"):
        planner.plan(
            task="",
            tools=TOOLS,
        )


def test_planner_stops_at_iteration_limit():
    planner = make_planner()

    result = planner.plan(
        task="Analyze contract",
        tools=TOOLS,
        iteration=9,
        max_iterations=8,
    )

    assert result["action"] == "final_answer"
    assert result["tool_name"] == ""
    assert "maximum iteration" in result["answer"].lower()
def test_planner_prompt_contains_tool_recovery_policy():
    planner = make_planner({
        "action": "request_clarification",
        "tool_name": "",
        "arguments": {},
        "answer": "Please provide a valid PDF path.",
        "reason": "The previous PDF extraction failed.",
    })

    error_observation = {
        "tool_name": "pdf_extract",
        "status": "error",
        "error": "FileNotFoundError",
    }

    result = planner.plan(
        task="Review contract.pdf",
        tools=TOOLS,
        observations=[error_observation],
    )

    prompt = planner.llm_client.last_prompt.lower()

    assert result["action"] == "request_clarification"
    assert "tool failure and recovery policy" in prompt
    assert "do not blindly repeat" in prompt
    assert "file not found" not in prompt
    assert "filenotfounderror" in prompt