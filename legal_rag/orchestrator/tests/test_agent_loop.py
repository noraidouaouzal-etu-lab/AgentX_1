"""Tests for the autonomous AgentLoop."""

from legal_rag.orchestrator.agent_loop import AgentLoop


class FakePlanner:
    """Planner mock that returns predefined actions."""

    def __init__(self, actions):
        self.actions = list(actions)
        self.calls = []

    def plan(self, **kwargs):
        self.calls.append(kwargs)

        if not self.actions:
            raise RuntimeError("No more fake planner actions")

        return self.actions.pop(0)


class FakeToolRegistry:
    """Tool registry mock for isolated AgentLoop tests."""

    tool_names = ["fake_tool"]

    def __init__(self, result=None, should_raise=False):
        self.result = result or {"message": "tool executed"}
        self.should_raise = should_raise
        self.calls = []

    def execute(self, tool_name, arguments):
        self.calls.append(
            {
                "tool_name": tool_name,
                "arguments": arguments,
            }
        )

        if self.should_raise:
            raise RuntimeError("Fake tool failure")

        return self.result


def test_agent_loop_executes_tool_then_returns_final_answer():
    planner = FakePlanner(
        [
            {
                "action": "tool_call",
                "tool_name": "fake_tool",
                "arguments": {"input": "contract"},
                "answer": "",
                "reason": "Need to execute a tool",
            },
            {
                "action": "final_answer",
                "tool_name": "",
                "arguments": {},
                "answer": "Contract analysis completed",
                "reason": "The tool returned the required information",
            },
        ]
    )

    registry = FakeToolRegistry(
        result={"risk_level": "HIGH"}
    )

    agent = AgentLoop(
        planner=planner,
        tool_registry=registry,
    )

    result = agent.run("Analyze this contract")

    assert result["status"] == "completed_with_warnings"
    assert result["human_review_required"] is True
    assert len(planner.calls) == 2
    assert len(registry.calls) == 1
    assert registry.calls[0]["tool_name"] == "fake_tool"


def test_agent_loop_requests_clarification():
    planner = FakePlanner(
        [
            {
                "action": "request_clarification",
                "tool_name": "",
                "arguments": {},
                "answer": "Please specify the jurisdiction.",
                "reason": "Jurisdiction is missing",
            }
        ]
    )

    registry = FakeToolRegistry()

    agent = AgentLoop(
        planner=planner,
        tool_registry=registry,
    )

    result = agent.run("Analyze a legal clause")

    assert result["status"] == "needs_clarification"
    assert len(registry.calls) == 0


def test_agent_loop_stops_at_max_iterations():
    planner = FakePlanner(
        [
            {
                "action": "tool_call",
                "tool_name": "fake_tool",
                "arguments": {"step": 1},
                "answer": "",
                "reason": "First step",
            },
            {
                "action": "tool_call",
                "tool_name": "fake_tool",
                "arguments": {"step": 2},
                "answer": "",
                "reason": "Second step",
            },
        ]
    )

    registry = FakeToolRegistry()

    agent = AgentLoop(
        planner=planner,
        tool_registry=registry,
    )

    result = agent.run(
        "Perform a task",
        max_iterations=2,
    )

    assert result["status"] == "max_iterations_reached"
    assert len(registry.calls) == 2


def test_agent_loop_handles_tool_failure():
    planner = FakePlanner(
        [
            {
                "action": "tool_call",
                "tool_name": "fake_tool",
                "arguments": {"input": "contract"},
                "answer": "",
                "reason": "Execute the tool",
            },
            {
                "action": "final_answer",
                "tool_name": "",
                "arguments": {},
                "answer": "I could not execute the tool.",
                "reason": "The tool returned an error",
            },
        ]
    )

    registry = FakeToolRegistry(
        should_raise=True,
    )

    agent = AgentLoop(
        planner=planner,
        tool_registry=registry,
    )

    result = agent.run("Analyze the contract")

    assert result["status"] == "completed_with_warnings"
    assert result["human_review_required"] is True
    assert len(registry.calls) == 1


def test_agent_loop_handles_planner_failure():
    class FailingPlanner:
        def plan(self, **kwargs):
            raise RuntimeError("Fake planner failure")

    registry = FakeToolRegistry()

    agent = AgentLoop(
        planner=FailingPlanner(),
        tool_registry=registry,
    )

    result = agent.run("Analyze the contract")

    assert result["status"] == "agent_error"
    assert len(registry.calls) == 0
def test_agent_loop_marks_insufficient_sources_for_human_review():
    planner = FakePlanner(
        [
            {
                "action": "tool_call",
                "tool_name": "fake_tool",
                "arguments": {"clause": "termination"},
                "answer": "",
                "reason": "Search legal sources",
            },
            {
                "action": "final_answer",
                "tool_name": "",
                "arguments": {},
                "answer": (
                    "Insufficient legal sources for a reliable conclusion."
                ),
                "reason": "No sufficient sources found",
            },
        ]
    )

    registry = FakeToolRegistry(
        result={
            "status": "insufficient_sources",
            "limitations": ["No applicable legal sources found"],
        }
    )

    agent = AgentLoop(
        planner=planner,
        tool_registry=registry,
    )

    result = agent.run("Review a termination clause")

    assert result["status"] == "completed_with_warnings"
    assert result["human_review_required"] is True
    assert len(result["observations"]) == 1
    assert result["observations"][0]["status"] == "insufficient_sources"

def test_agent_loop_marks_high_risk_for_human_review():
    planner = FakePlanner(
        [
            {
                "action": "tool_call",
                "tool_name": "fake_tool",
                "arguments": {"clause": "unlimited liability"},
                "answer": "",
                "reason": "Evaluate legal risk",
            },
            {
                "action": "final_answer",
                "tool_name": "",
                "arguments": {},
                "answer": "Review completed.",
                "reason": "Tool returned the risk assessment",
            },
        ]
    )

    registry = FakeToolRegistry(
        result={
            "risk_level": "HIGH",
            "risk_score": 5,
        }
    )

    agent = AgentLoop(
        planner=planner,
        tool_registry=registry,
    )

    result = agent.run("Review a high-risk clause")

    assert result["status"] == "completed_with_warnings"
    assert result["human_review_required"] is True


def test_agent_loop_does_not_report_clean_completion_after_tool_error():
    planner = FakePlanner(
        [
            {
                "action": "tool_call",
                "tool_name": "fake_tool",
                "arguments": {"input": "contract"},
                "answer": "",
                "reason": "Execute the tool",
            },
            {
                "action": "final_answer",
                "tool_name": "",
                "arguments": {},
                "answer": "The review is complete.",
                "reason": "Planner returned a final answer",
            },
        ]
    )

    registry = FakeToolRegistry(should_raise=True)

    agent = AgentLoop(
        planner=planner,
        tool_registry=registry,
    )

    result = agent.run("Review the contract")

    assert result["status"] == "completed_with_warnings"
    assert result["human_review_required"] is True
def test_agent_loop_recovers_after_tool_failure():
    class RecoveringFakeToolRegistry:
        tool_names = ["primary_tool", "fallback_tool"]

        def __init__(self):
            self.calls = []

        def execute(self, tool_name, arguments):
            self.calls.append({
                "tool_name": tool_name,
                "arguments": arguments,
            })

            if tool_name == "primary_tool":
                raise RuntimeError("Primary service unavailable")

            if tool_name == "fallback_tool":
                return {
                    "status": "success",
                    "message": "Fallback execution succeeded",
                }

            raise ValueError("Unexpected tool")

    planner = FakePlanner([
        {
            "action": "tool_call",
            "tool_name": "primary_tool",
            "arguments": {"input": "contract"},
            "answer": "",
            "reason": "Try the primary tool",
        },
        {
            "action": "tool_call",
            "tool_name": "fallback_tool",
            "arguments": {"input": "contract"},
            "answer": "",
            "reason": "Recover using an alternative tool",
        },
        {
            "action": "final_answer",
            "tool_name": "",
            "arguments": {},
            "answer": (
                "The fallback tool succeeded, "
                "but the primary tool failed."
            ),
            "reason": "Recovery completed with a recorded warning",
        },
    ])

    registry = RecoveringFakeToolRegistry()

    agent = AgentLoop(
        planner=planner,
        tool_registry=registry,
    )

    result = agent.run(
        "Analyze the contract",
        max_iterations=3,
    )

    # The primary tool failed and the fallback succeeded.
    assert len(registry.calls) == 2
    assert registry.calls[0]["tool_name"] == "primary_tool"
    assert registry.calls[1]["tool_name"] == "fallback_tool"

    # The planner must receive the first failure.
    assert len(planner.calls) == 3

    second_observations = planner.calls[1]["observations"]

    assert second_observations[0]["status"] == "error"
    assert "Primary service unavailable" in (
        second_observations[0]["error"]
    )

    # Both attempts must remain in the final observations.
    assert len(result["observations"]) == 2
    assert result["observations"][0]["status"] == "error"
    assert result["observations"][1]["status"] == "success"

    # Recovery does not erase the earlier failure.
    assert result["status"] == "completed_with_warnings"
    assert result["human_review_required"] is True

    # The decision trace must preserve the execution history.
    assert len(result["decision_trace"]) == 5

    assert result["decision_trace"][1]["tool_status"] == "error"
    assert result["decision_trace"][3]["tool_status"] == "success"
    assert result["decision_trace"][4]["action"] == "final_answer"

def test_agent_loop_blocks_repeated_failed_tool_call():
    class LoopProtectionFakeToolRegistry:
        tool_names = ["primary_tool", "fallback_tool"]

        def __init__(self):
            self.calls = []

        def execute(self, tool_name, arguments):
            self.calls.append({
                "tool_name": tool_name,
                "arguments": arguments,
            })

            if tool_name == "primary_tool":
                raise RuntimeError("Primary service unavailable")

            if tool_name == "fallback_tool":
                return {
                    "status": "success",
                    "message": "Fallback execution succeeded",
                }

            raise ValueError("Unexpected tool")

    repeated_arguments = {"input": "same contract"}

    planner = FakePlanner([
        {
            "action": "tool_call",
            "tool_name": "primary_tool",
            "arguments": repeated_arguments,
            "answer": "",
            "reason": "Try primary tool",
        },
        {
            "action": "tool_call",
            "tool_name": "primary_tool",
            "arguments": repeated_arguments,
            "answer": "",
            "reason": "Retry the same primary tool",
        },
        {
            "action": "tool_call",
            "tool_name": "fallback_tool",
            "arguments": repeated_arguments,
            "answer": "",
            "reason": "Use fallback after repeated call was blocked",
        },
        {
            "action": "final_answer",
            "tool_name": "",
            "arguments": {},
            "answer": "Fallback succeeded after loop protection.",
            "reason": "Task completed with a recorded warning",
        },
    ])

    registry = LoopProtectionFakeToolRegistry()

    agent = AgentLoop(
        planner=planner,
        tool_registry=registry,
    )

    result = agent.run(
        "Analyze the contract",
        max_iterations=4,
    )

    # The failed primary tool must execute only once.
    assert len(registry.calls) == 2
    assert registry.calls[0]["tool_name"] == "primary_tool"
    assert registry.calls[1]["tool_name"] == "fallback_tool"

    # The planner must receive all four decisions.
    assert len(planner.calls) == 4

    # The repeated call must be recorded as blocked.
    assert len(result["observations"]) == 3
    assert result["observations"][0]["execution_status"] == "error"
    assert result["observations"][1]["execution_status"] == "blocked"
    assert result["observations"][2]["status"] == "success"

    assert "Repeated tool call blocked" in (
        result["observations"][1]["error"]
    )

    # Only actual tool executions count as tool calls.
    assert result["tool_calls"] == 2

    # The original failure remains visible for human review.
    assert result["status"] == "completed_with_warnings"
    assert result["human_review_required"] is True

    # The trace preserves the blocked retry and fallback execution.
    assert any(
        item.get("decision") == "tool_call_blocked"
        for item in result["decision_trace"]
    )
def test_agent_loop_marks_incomplete_contract_review():
    review_result = {
        "status": "completed",
        "coverage": {
            "complete": False,
            "total_clauses": 5,
            "reviewed_clauses": 3,
        },
        "risk_assessment": [],
        "legal_assessment": [],
        "human_review_required": True,
    }

    planner = FakePlanner([
        {
            "action": "tool_call",
            "tool_name": "fake_tool",
            "arguments": {},
            "answer": "",
            "reason": "Review the contract",
        },
        {
            "action": "final_answer",
            "tool_name": "",
            "arguments": {},
            "answer": "Review completed",
            "reason": "Tool executed",
        },
    ])

    registry = FakeToolRegistry(result=review_result)

    agent = AgentLoop(
        planner=planner,
        tool_registry=registry,
    )

    result = agent.run("Review the full contract")

    assert result["human_review_required"] is True


def test_agent_loop_preserves_insufficient_legal_sources():
    review_result = {
        "status": "completed_with_warnings",
        "coverage": {
            "complete": True,
            "total_clauses": 2,
            "reviewed_clauses": 2,
        },
        "risk_assessment": [
            {"risk_level": "MEDIUM"},
            {"risk_level": "LOW"},
        ],
        "legal_assessment": [
            {"status": "ok"},
            {"status": "insufficient_sources"},
        ],
        "human_review_required": True,
    }

    planner = FakePlanner([
        {
            "action": "tool_call",
            "tool_name": "fake_tool",
            "arguments": {},
            "answer": "",
            "reason": "Review the contract",
        },
        {
            "action": "final_answer",
            "tool_name": "",
            "arguments": {},
            "answer": "Review completed",
            "reason": "Tool executed",
        },
    ])

    registry = FakeToolRegistry(result=review_result)

    agent = AgentLoop(
        planner=planner,
        tool_registry=registry,
    )

    result = agent.run("Review the full contract")

    assert result["human_review_required"] is True
    assert result["status"] == "completed_with_warnings"


def test_agent_loop_resolves_nested_artifact_refs_between_tools():
    class ChainedFakeToolRegistry:
        tool_names = ["pdf_extract", "contract_understanding"]

        def __init__(self):
            self.calls = []

        def execute(self, tool_name, arguments):
            self.calls.append({
                "tool_name": tool_name,
                "arguments": arguments,
            })

            if tool_name == "pdf_extract":
                return {
                    "status": "ok",
                    "text": "Contract extracted successfully",
                    "pages": 3,
                }

            if tool_name == "contract_understanding":
                return {
                    "status": "ok",
                    "parties": ["Company A", "Company B"],
                }

            raise AssertionError(f"Unexpected tool: {tool_name}")

    planner = FakePlanner([
        {
            "action": "tool_call",
            "tool_name": "pdf_extract",
            "arguments": {"pdf_path": "contract.pdf"},
            "answer": "",
            "reason": "Extract the PDF first.",
        },
        {
            "action": "tool_call",
            "tool_name": "contract_understanding",
            "arguments": {
                "extraction_result": {
                    "full_result": {"$ref": "artifact_1"},
                    "metadata": {"source": "pdf"},
                },
                "previous_results": [
                    {"$ref": "artifact_1"}
                ],
            },
            "answer": "",
            "reason": "Understand the extracted contract.",
        },
        {
            "action": "final_answer",
            "tool_name": "",
            "arguments": {},
            "answer": "Contract understanding completed.",
            "reason": "Both tools completed successfully.",
        },
    ])

    registry = ChainedFakeToolRegistry()

    agent = AgentLoop(
        planner=planner,
        tool_registry=registry,
    )

    result = agent.run(
        "Extract and understand contract.pdf",
        max_iterations=3,
    )

    assert result["status"] == "completed"
    assert result["human_review_required"] is False
    assert result["tool_calls"] == 2

    assert len(registry.calls) == 2

    second_call = registry.calls[1]

    assert second_call["tool_name"] == "contract_understanding"

    extracted_result = registry.calls[0]["arguments"]
    assert extracted_result == {"pdf_path": "contract.pdf"}

    resolved = second_call["arguments"]

    assert resolved["extraction_result"]["full_result"] == {
        "status": "ok",
        "text": "Contract extracted successfully",
        "pages": 3,
    }

    assert resolved["extraction_result"]["metadata"] == {
        "source": "pdf"
    }

    assert resolved["previous_results"][0] == {
        "status": "ok",
        "text": "Contract extracted successfully",
        "pages": 3,
    }

    assert planner.calls[1]["observations"][0]["artifact_ref"] == "artifact_1"
    assert "artifact_1" in result["artifacts"]

def test_agent_loop_honors_verifier_human_review_without_findings(
    monkeypatch,
):
    from legal_rag.orchestrator import agent_loop as agent_loop_module

    planner = FakePlanner(
        [
            {
                "action": "tool_call",
                "tool_name": "fake_tool",
                "arguments": {"input": "contract"},
                "answer": "",
                "reason": "Review contract",
            },
            {
                "action": "final_answer",
                "tool_name": "",
                "arguments": {},
                "answer": "Review completed.",
                "reason": "Review result received",
            },
        ]
    )

    review_artifact = {
        "coverage": {"complete": True},
        "risk_assessment": [],
        "legal_assessment": [],
        "status": "completed_with_warnings",
        "human_review_required": True,
    }

    registry = FakeToolRegistry(result=review_artifact)

    monkeypatch.setattr(
        agent_loop_module,
        "verify_contract_review",
        lambda artifact: {
            "is_contract_review": True,
            "valid": True,
            "findings": [],
            "human_review_required": True,
        },
    )

    agent = AgentLoop(
        planner=planner,
        tool_registry=registry,
    )

    result = agent.run("Analyze this contract")

    assert result["status"] == "completed_with_warnings"
    assert result["human_review_required"] is True
    assert result["verification_findings"] == []


def test_agent_loop_preserves_contract_review_when_planner_fails():
    review_artifact = {
        "status": "incomplete",
        "coverage": {
            "complete": False,
            "total_clauses": 2,
            "reviewed_clauses": 1,
        },
        "contract_analysis": {
            "clauses": [
                {"clause_id": "clause_1"},
                {"clause_id": "clause_2"},
            ],
        },
        "risk_assessment": [
            {"clause_id": "clause_1"},
        ],
        "legal_assessment": [
            {"clause_id": "clause_1"},
        ],
        "human_review_required": True,
    }

    planner = FakePlanner([
        {
            "action": "tool_call",
            "tool_name": "fake_tool",
            "arguments": {"input": "contract"},
            "answer": "",
            "reason": "Review the contract",
        },
    ])

    registry = FakeToolRegistry(result=review_artifact)
    agent = AgentLoop(planner=planner, tool_registry=registry)

    result = agent.run("Review the full contract")

    assert result["status"] == "incomplete"
    assert result["human_review_required"] is True
    assert result["tool_calls"] == 1
    assert result["artifacts"]["artifact_1"] == review_artifact
    assert result["decision_trace"][-1]["decision"] == "planner_error"
