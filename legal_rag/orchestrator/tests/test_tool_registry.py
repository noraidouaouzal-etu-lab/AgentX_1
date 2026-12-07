
from types import SimpleNamespace

import pytest

import legal_rag.orchestrator.tool_registry as registry_module
from legal_rag.orchestrator.tool_registry import (
    ToolRegistry,
    ToolRegistryError,
)


class FakeResearchAgent:
    def __init__(self):
        self.called_with = None

    def research(self, clause):
        self.called_with = clause
        return SimpleNamespace(
            query="contract termination",
            sources=[],
            limitations=["Limited available sources"],
        )


class FakeDraftingAgent:
    def __init__(self):
        self.called_with = None

    def draft(self, clause, research):
        self.called_with = (clause, research)
        return SimpleNamespace(
            to_dict=lambda: {
                "status": "ok",
                "explanation": "Test explanation",
                "suggested_revision": "Test revision",
            }
        )


@pytest.fixture
def registry():
    return ToolRegistry(
        research_agent=FakeResearchAgent(),
        drafting_agent=FakeDraftingAgent(),
    )


def test_registry_exposes_nine_tools(registry):
    expected = {
    "pdf_extract",
    "contract_understanding",
    "detect_clause_risks",
    "detect_contract_risks",
    "evaluate_clause_risk",
    "evaluate_contract_risks",
    "legal_research",
    "legal_drafting",
    "contract_review",
}

    assert set(registry.tool_names) == expected
    assert len(registry.tool_names) == 9


def test_registry_rejects_unknown_tool(registry):
    with pytest.raises(ToolRegistryError, match="Unknown"):
        registry.execute("delete_database", {})


def test_registry_rejects_non_dictionary_arguments(registry):
    with pytest.raises(ToolRegistryError, match="dictionary"):
        registry.execute("detect_clause_risks", [])


def test_pdf_extract_calls_extractor(monkeypatch, registry):
    expected = {"full_text": "Contract text"}

    def fake_extract(path):
        assert path == "contract.pdf"
        return expected

    monkeypatch.setattr(
        registry_module,
        "extract_text_from_pdf",
        fake_extract,
    )

    result = registry.execute(
        "pdf_extract",
        {"pdf_path": "contract.pdf"},
    )

    assert result == expected


def test_pdf_extract_rejects_empty_path(registry):
    with pytest.raises(ToolRegistryError, match="pdf_path"):
        registry.execute("pdf_extract", {"pdf_path": ""})


def test_contract_understanding_validates_input(registry):
    with pytest.raises(ToolRegistryError, match="Missing extraction fields"):
        registry.execute(
            "contract_understanding",
            {
                "extraction_result": {
                    "full_text": "Some text"
                }
            },
        )


def test_contract_understanding_calls_analyzer(monkeypatch, registry):
    expected = {"clauses": []}

    def fake_analyze(data):
        return expected

    monkeypatch.setattr(
        registry_module,
        "analyze_contract",
        fake_analyze,
    )

    extraction = {
        "filename": "contract.pdf",
        "pages": [],
        "full_text": "Contract text",
        "total_pages": 1,
    }

    result = registry.execute(
        "contract_understanding",
        {"extraction_result": extraction},
    )

    assert result == expected


def test_detect_clause_risks_calls_detector(monkeypatch, registry):
    expected = {"risk_indicators": ["ambiguous_wording"]}

    monkeypatch.setattr(
        registry_module,
        "detect_clause_risks",
        lambda clause: expected,
    )

    result = registry.execute(
        "detect_clause_risks",
        {"clause": {"text": "Payment soon"}},
    )

    assert result == expected


def test_detect_contract_risks_calls_detector(monkeypatch, registry):
    expected = [{"risk_indicators": []}]

    monkeypatch.setattr(
        registry_module,
        "detect_contract_risks",
        lambda clauses: expected,
    )

    result = registry.execute(
        "detect_contract_risks",
        {"clauses": [{"text": "Test clause"}]},
    )

    assert result == expected


def test_evaluate_clause_risk_calls_evaluator(monkeypatch, registry):
    expected = {"risk_level": "HIGH", "risk_score": 3}

    monkeypatch.setattr(
        registry_module,
        "evaluate_clause_risk",
        lambda clause: expected,
    )

    result = registry.execute(
        "evaluate_clause_risk",
        {"detected_clause": {"text": "Test clause"}},
    )

    assert result == expected


def test_evaluate_contract_risks_calls_evaluator(monkeypatch, registry):
    expected = [{"risk_level": "MEDIUM"}]

    monkeypatch.setattr(
        registry_module,
        "evaluate_contract_risks",
        lambda clauses: expected,
    )

    result = registry.execute(
        "evaluate_contract_risks",
        {"detected_clauses": [{"text": "Test clause"}]},
    )

    assert result == expected


def test_legal_research_calls_research_agent(registry):
    result = registry.execute(
        "legal_research",
        {
            "clause": {
                "contract_id": "C1",
                "clause_id": "CL1",
                "text": "The contract may be terminated.",
                "jurisdiction": "MA",
            }
        },
    )

    assert result["query"] == "contract termination"
    assert result["sources"] == []
    assert result["limitations"] == [
        "Limited available sources"
    ]
    assert registry.research_agent.called_with is not None


def test_legal_drafting_calls_drafting_agent(registry):
    result = registry.execute(
        "legal_drafting",
        {
            "clause": {
                "contract_id": "C1",
                "clause_id": "CL1",
                "text": "The contract may be terminated.",
                "jurisdiction": "MA",
            },
            "research_result": {
                "query": "termination",
                "sources": [],
                "limitations": [],
            },
        },
    )

    assert result["status"] == "ok"
    assert result["explanation"] == "Test explanation"
    assert registry.drafting_agent.called_with is not None


def test_detect_clause_risks_rejects_invalid_clause(registry):
    with pytest.raises(ToolRegistryError, match="clause"):
        registry.execute(
            "detect_clause_risks",
            {"clause": "not a dictionary"},
        )


def test_detect_contract_risks_rejects_invalid_clauses(registry):
    with pytest.raises(ToolRegistryError, match="clauses"):
        registry.execute(
            "detect_contract_risks",
            {"clauses": "not a list"},
        )
def test_legal_drafting_preserves_source_type(registry):
    registry.execute(
        "legal_drafting",
        {
            "clause": {
                "contract_id": "C1",
                "clause_id": "CL1",
                "text": "The contract may be terminated.",
                "jurisdiction": "MA",
            },
            "research_result": {
                "query": "termination",
                "sources": [
                    {
                        "source_id": "S1",
                        "title": "Moroccan legal text",
                        "location": "Article 230",
                        "passage": "Legal passage",
                        "score": 0.9,
                        "source_type": "legal_text",
                    }
                ],
                "limitations": [],
            },
        },
    )

    _, research = registry.drafting_agent.called_with

    assert len(research.sources) == 1
    assert research.sources[0].source_type == "legal_text"