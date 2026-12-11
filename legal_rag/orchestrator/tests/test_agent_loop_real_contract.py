from pathlib import Path

from legal_rag.orchestrator.agent_loop import AgentLoop
from legal_rag.orchestrator.tool_registry import ToolRegistry
from legal_rag.orchestrator import contract_review as review_module


class FakePlanner:
    def __init__(self):
        self.actions = [
            {
                "action": "tool_call",
                "tool_name": "contract_review",
                "arguments": {
                    "pdf_path": "tests/pipeline_contract.pdf",
                    "jurisdiction": "MA",
                },
                "answer": "",
                "reason": "Run the full contract review.",
            },
            {
                "action": "final_answer",
                "tool_name": "",
                "arguments": {},
                "answer": "Contract review executed.",
                "reason": "The review tool returned its structured result.",
            },
        ]
        self.calls = []

    def plan(self, **kwargs):
        self.calls.append(kwargs)
        return self.actions.pop(0)


def test_real_agent_loop_executes_real_contract_review(monkeypatch):
    pdf_path = Path("tests/pipeline_contract.pdf")
    assert pdf_path.exists()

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

    class FakeLegalOrchestrator:
        def analyze(self, clause):
            return {"status": "ok", "limitations": []}

    class FakeResearchAgent:
        pass

    class FakeDraftingAgent:
        pass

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

    planner = FakePlanner()
    registry = ToolRegistry(
        research_agent=FakeResearchAgent(),
        drafting_agent=FakeDraftingAgent(),
    )

    agent = AgentLoop(
        planner=planner,
        tool_registry=registry,
    )

    result = agent.run(
        "Review the complete contract PDF.",
        max_iterations=3,
    )

    assert result["tool_calls"] == 1
    assert len(planner.calls) == 1
    assert result["artifacts"]

    review = result["artifacts"]["artifact_1"]

    assert review["extraction"]["full_text"].strip()
    assert review["contract_analysis"]["metadata"]["contract_id"]

    clauses = review["contract_analysis"]["clauses"]
    assert clauses

    risky_clauses = [
        clause
        for clause in clauses
        if "unlimited_liability" in clause.get("risk_indicators", [])
    ]
    assert risky_clauses

    risky_clause = risky_clauses[0]
    assert risky_clause["risk_level"] == "HIGH"
    assert risky_clause["risk_score"] == 3

    assert review["coverage"]["risk"]["complete"] is True
    assert review["coverage"]["complete"] is True

    assert result["human_review_required"] is True
    assert result["status"] == "completed_with_warnings"
