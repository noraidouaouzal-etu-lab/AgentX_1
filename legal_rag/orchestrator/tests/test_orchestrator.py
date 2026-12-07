import pytest

from legal_rag.llm import LLMQuotaExceededError
from legal_rag.orchestrator import LegalOrchestrator
from legal_rag.research_agent import ResearchResult


CLAUSE = {
    "contract_id": "contract_001",
    "clause_id": "clause_001",
    "title": "Termination",
    "clause_type": "termination",
    "text": "Either party may terminate this agreement.",
    "risk_level": "LOW",
    "reason": "",
    "risk_indicators": [],
    "language": "en",
    "jurisdiction": "MA",
}


class FakeResearchAgent:
    def __init__(self, result=None):
        self.called = False
        self.result = result or ResearchResult(
            query="termination conditions",
            sources=[{"source_id": "law_1"}],
            limitations=[],
        )

    def research(self, clause):
        self.called = True
        return self.result


class FakeDraftResult:
    def __init__(self, data):
        self.data = data

    def to_dict(self):
        return self.data


class FakeDraftingAgent:
    def __init__(self, result=None):
        self.called = False
        self.result = result or {
            "contract_id": "contract_001",
            "clause_id": "clause_001",
            "query": "termination conditions",
            "status": "ok",
            "retrieved_sources": [
                {"source_id": "law_1", "source_type": "legal_text"}
            ],
            "explanation": "Analysis based on a legal source.",
            "suggested_revision": "",
            "changes_explanation": "",
            "limitations": [],
            "disclaimer": "Cette proposition ne constitue pas un avis juridique.",
        }

    def draft(self, clause, research):
        self.called = True
        return FakeDraftResult(self.result)


def make_orchestrator(research_result=None, draft_result=None):
    research_agent = FakeResearchAgent(research_result)
    drafting_agent = FakeDraftingAgent(draft_result)

    orchestrator = LegalOrchestrator(
        research_agent=research_agent,
        drafting_agent=drafting_agent,
    )

    return orchestrator, research_agent, drafting_agent


def test_orchestrator_demande_juridiction_si_inconnue():
    orchestrator, research, drafting = make_orchestrator()

    clause = {**CLAUSE, "jurisdiction": "unknown"}
    result = orchestrator.analyze(clause)

    assert not research.called
    assert not drafting.called
    assert result["status"] == "insufficient_sources"
    assert result["orchestration"]["next_action"] == "request_jurisdiction"


def test_orchestrator_appelle_research_puis_drafting():
    orchestrator, research, drafting = make_orchestrator()

    result = orchestrator.analyze(CLAUSE)

    assert research.called
    assert drafting.called
    assert result["status"] == "ok"
    assert result["orchestration"]["research_sources_count"] == 1
    assert result["orchestration"]["next_action"] == "analysis_completed"


def test_orchestrator_demande_revue_humaine_pour_risque_high():
    orchestrator, _, _ = make_orchestrator()

    clause = {**CLAUSE, "risk_level": "HIGH"}
    result = orchestrator.analyze(clause)

    assert result["orchestration"]["human_review_required"] is True
    assert result["orchestration"]["next_action"] == "human_legal_review"


def test_orchestrator_demande_revue_si_sources_insuffisantes():
    research_result = ResearchResult(
        query="termination",
        sources=[],
        limitations=["No relevant legal source found."],
    )

    draft_result = {
        "contract_id": "contract_001",
        "clause_id": "clause_001",
        "query": "termination",
        "status": "insufficient_sources",
        "retrieved_sources": [],
        "explanation": "Sources insuffisantes.",
        "suggested_revision": "",
        "changes_explanation": "",
        "limitations": ["No relevant legal source found."],
        "disclaimer": "Cette proposition ne constitue pas un avis juridique.",
    }

    orchestrator, research, drafting = make_orchestrator(
        research_result,
        draft_result,
    )

    result = orchestrator.analyze(CLAUSE)

    assert research.called
    assert drafting.called
    assert result["orchestration"]["human_review_required"] is True
    assert (
       result["orchestration"]["next_action"]
       == "request_legal_sources_or_expert_review"
    )


def test_orchestrator_detecte_avertissement_de_grounding():
    draft_result = {
        "contract_id": "contract_001",
        "clause_id": "clause_001",
        "query": "termination",
        "status": "ok",
        "retrieved_sources": [
            {"source_id": "law_1", "source_type": "legal_text"}
        ],
        "explanation": "Analysis with a warning.",
        "suggested_revision": "",
        "changes_explanation": "",
        "limitations": [
            "Avertissement de tracabilite : reference non verifiee."
        ],
        "disclaimer": "Cette proposition ne constitue pas un avis juridique.",
    }

    orchestrator, _, _ = make_orchestrator(draft_result=draft_result)
    result = orchestrator.analyze(CLAUSE)

    assert result["orchestration"]["human_review_required"] is True
    assert result["orchestration"]["next_action"] == "human_legal_review"


def test_orchestrator_detecte_source_benchmark():
    draft_result = {
        "contract_id": "contract_001",
        "clause_id": "clause_001",
        "query": "termination",
        "status": "ok",
        "retrieved_sources": [
            {"source_id": "benchmark_1", "source_type": "benchmark_dataset"}
        ],
        "explanation": "Analysis based on benchmark data.",
        "suggested_revision": "",
        "changes_explanation": "",
        "limitations": [],
        "disclaimer": "Cette proposition ne constitue pas un avis juridique.",
    }

    orchestrator, _, _ = make_orchestrator(draft_result=draft_result)
    result = orchestrator.analyze(CLAUSE)

    assert result["orchestration"]["human_review_required"] is True
    assert result["orchestration"]["next_action"] == "human_legal_review"


def test_orchestrator_enregistre_les_decisions():
    orchestrator, _, _ = make_orchestrator()

    result = orchestrator.analyze(CLAUSE)
    trace = result["orchestration"]["decision_trace"]

    steps = [item["step"] for item in trace]

    assert steps[0] == "input_validation"
    assert "jurisdiction_check" in steps
    assert "legal_research" in steps
    assert "legal_drafting" in steps
    assert "risk_check" in steps
    assert steps[-1] == "next_action"

def test_orchestrator_handles_research_failure():
    class FailingResearchAgent:
        def research(self, clause):
            raise RuntimeError("ChromaDB connection failed")

    drafting = FakeDraftingAgent()

    orchestrator = LegalOrchestrator(
        research_agent=FailingResearchAgent(),
        drafting_agent=drafting,
    )

    result = orchestrator.analyze(CLAUSE)

    assert result["status"] == "insufficient_sources"
    assert result["retrieved_sources"] == []
    assert not drafting.called

    assert result["orchestration"]["human_review_required"] is True
    assert (
        result["orchestration"]["next_action"]
        == "retry_research_or_expert_review"
    )

    trace = result["orchestration"]["decision_trace"]
    assert any(
        item["decision"] == "research_failed"
        for item in trace
    )


def test_orchestrator_handles_drafting_failure():
    class FailingDraftingAgent:
        def draft(self, clause, research):
            raise RuntimeError("LLM service unavailable")

    research = FakeResearchAgent()

    orchestrator = LegalOrchestrator(
        research_agent=research,
        drafting_agent=FailingDraftingAgent(),
    )

    result = orchestrator.analyze(CLAUSE)

    assert research.called
    assert result["status"] == "insufficient_sources"
    assert result["retrieved_sources"] == []
    assert result["orchestration"]["human_review_required"] is True

    assert (
        result["orchestration"]["next_action"]
        == "retry_drafting_or_expert_review"
    )

    trace = result["orchestration"]["decision_trace"]
    assert any(
        item["decision"] == "drafting_failed"
        for item in trace
    )

def test_orchestrator_retries_research_and_recovers():
    class FlakyResearchAgent:
        def __init__(self):
            self.calls = 0

        def research(self, clause):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("Temporary ChromaDB failure")

            return ResearchResult(
                query="termination conditions",
                sources=[{"source_id": "law_1"}],
                limitations=[],
            )

    research = FlakyResearchAgent()
    drafting = FakeDraftingAgent()
    orchestrator = LegalOrchestrator(
        research_agent=research,
        drafting_agent=drafting,
    )

    result = orchestrator.analyze(CLAUSE)

    assert research.calls == 2
    assert drafting.called is True
    assert result["status"] == "ok"
    assert result["orchestration"]["research_attempts"] == 2
    assert result["orchestration"]["next_action"] == "analysis_completed"
    assert any(
        step.get("step") == "research_retry"
        for step in result["orchestration"]["decision_trace"]
    )


def test_orchestrator_retries_drafting_and_recovers():
    class FlakyDraftingAgent:
        def __init__(self):
            self.calls = 0
            self.delegate = FakeDraftingAgent()

        def draft(self, clause, research):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("Temporary LLM failure")

            return self.delegate.draft(clause, research)

    research = FakeResearchAgent()
    drafting = FlakyDraftingAgent()
    orchestrator = LegalOrchestrator(
        research_agent=research,
        drafting_agent=drafting,
    )

    result = orchestrator.analyze(CLAUSE)

    assert drafting.calls == 2
    assert result["status"] == "ok"
    assert result["orchestration"]["drafting_attempts"] == 2
    assert result["orchestration"]["next_action"] == "analysis_completed"
    assert any(
        step.get("step") == "drafting_retry"
        for step in result["orchestration"]["decision_trace"]
    )


def test_research_quota_error_is_propagated_without_retry():
    class QuotaFailingResearchAgent:
        def __init__(self):
            self.calls = 0

        def research(self, clause):
            self.calls += 1
            raise LLMQuotaExceededError("Gemini quota exceeded")

    research = QuotaFailingResearchAgent()
    drafting = FakeDraftingAgent()

    orchestrator = LegalOrchestrator(
        research_agent=research,
        drafting_agent=drafting,
    )

    with pytest.raises(LLMQuotaExceededError):
        orchestrator.analyze(CLAUSE)

    assert research.calls == 1
    assert drafting.called is False


def test_drafting_quota_error_is_propagated_without_retry():
    class QuotaFailingDraftingAgent:
        def __init__(self):
            self.calls = 0

        def draft(self, clause, research):
            self.calls += 1
            raise LLMQuotaExceededError("Gemini quota exceeded")

    research = FakeResearchAgent()
    drafting = QuotaFailingDraftingAgent()

    orchestrator = LegalOrchestrator(
        research_agent=research,
        drafting_agent=drafting,
    )

    with pytest.raises(LLMQuotaExceededError):
        orchestrator.analyze(CLAUSE)

    assert research.called is True
    assert drafting.calls == 1
