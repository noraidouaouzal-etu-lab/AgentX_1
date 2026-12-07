
"""Allowlisted tool registry for the AgentX Legal autonomous agent."""
from __future__ import annotations

from typing import Any, Callable

from document_analysis.extraction.pdf_extractor import extract_text_from_pdf
from document_analysis.understanding.contract_analyzer import analyze_contract

from risk_detection.detectors.risk_detector import (
    detect_clause_risks,
    detect_contract_risks,
)
from risk_detection.evaluation.risk_evaluator import (
    evaluate_clause_risk,
    evaluate_contract_risks,
)

from legal_rag.research_agent import LegalResearchAgent, ResearchResult
from legal_rag.drafting_agent import LegalDraftingAgent
from legal_rag.schemas import ClauseInput, RetrievedSource
from legal_rag.orchestrator.contract_review import review_contract

class ToolRegistryError(ValueError):
    """Raised when a tool call is invalid."""


class ToolRegistry:
    """A strict registry of approved AgentX Legal tools."""

    def __init__(
        self,
        research_agent: LegalResearchAgent | None = None,
        drafting_agent: LegalDraftingAgent | None = None,
    ) -> None:
        self.research_agent = research_agent or LegalResearchAgent()
        self.drafting_agent = drafting_agent or LegalDraftingAgent()

        self._tools: dict[str, Callable[..., Any]] = {
            "pdf_extract": self.pdf_extract,
            "contract_understanding": self.contract_understanding,
            "detect_clause_risks": self.detect_clause_risks,
            "detect_contract_risks": self.detect_contract_risks,
            "evaluate_clause_risk": self.evaluate_clause_risk,
            "evaluate_contract_risks": self.evaluate_contract_risks,
            "legal_research": self.legal_research,
            "legal_drafting": self.legal_drafting,
            "contract_review": self.contract_review,
        }

    @property
    def tool_names(self) -> list[str]:
        """Return the names of available tools."""
        return sorted(self._tools.keys())

    def execute(self, tool_name: str, arguments: dict) -> Any:
        """Execute one allowlisted tool after validating its arguments."""

        if not isinstance(tool_name, str) or tool_name not in self._tools:
            raise ToolRegistryError(
                f"Unknown or unauthorized tool: {tool_name!r}"
            )

        if not isinstance(arguments, dict):
            raise ToolRegistryError("Tool arguments must be a dictionary.")

        return self._tools[tool_name](**arguments)

    @staticmethod
    def _require_dict(value: Any, name: str) -> dict:
        if not isinstance(value, dict):
            raise ToolRegistryError(f"{name} must be a dictionary.")
        return value

    @staticmethod
    def _require_list(value: Any, name: str) -> list:
        if not isinstance(value, list):
            raise ToolRegistryError(f"{name} must be a list.")
        return value

    @staticmethod
    def pdf_extract(pdf_path: str) -> dict:
        """Extract text and page metadata from a PDF."""

        if not isinstance(pdf_path, str) or not pdf_path.strip():
            raise ToolRegistryError("pdf_path must be a non-empty string.")

        return extract_text_from_pdf(pdf_path)

    @staticmethod
    def contract_understanding(extraction_result: dict) -> dict:
        """Extract parties, dates, amounts, obligations and clauses."""

        if not isinstance(extraction_result, dict):
            raise ToolRegistryError(
                "extraction_result must be a dictionary."
            )

        required = ("filename", "pages", "full_text", "total_pages")
        missing = [
            key for key in required
            if key not in extraction_result
        ]

        if missing:
            raise ToolRegistryError(
                f"Missing extraction fields: {missing}"
            )

        return analyze_contract(extraction_result)

    @staticmethod
    def detect_clause_risks(clause: dict) -> dict:
        """Detect preliminary risk indicators in one clause."""

        clause = ToolRegistry._require_dict(clause, "clause")
        return detect_clause_risks(clause)

    @staticmethod
    def detect_contract_risks(clauses: list) -> list:
        """Detect preliminary risk indicators across clauses."""

        clauses = ToolRegistry._require_list(clauses, "clauses")
        return detect_contract_risks(clauses)

    @staticmethod
    def evaluate_clause_risk(detected_clause: dict) -> dict:
        """Evaluate the preliminary risk level of one detected clause."""

        detected_clause = ToolRegistry._require_dict(
            detected_clause,
            "detected_clause",
        )
        return evaluate_clause_risk(detected_clause)

    @staticmethod
    def evaluate_contract_risks(detected_clauses: list) -> list:
        """Evaluate preliminary risk levels across detected clauses."""

        detected_clauses = ToolRegistry._require_list(
            detected_clauses,
            "detected_clauses",
        )
        return evaluate_contract_risks(detected_clauses)

    def legal_research(self, clause: dict) -> dict:
        """Retrieve compatible legal sources for a clause."""

        clause_input = ClauseInput.from_dict(clause)
        result: ResearchResult = self.research_agent.research(clause_input)

        return {
            "query": result.query,
            "sources": [
                {
                    "source_id": source.source_id,
                    "title": source.title,
                    "location": source.location,
                    "passage": source.passage,
                    "score": source.score,
                    "source_type": source.source_type,
                }
                for source in result.sources
            ],
            "limitations": list(result.limitations),
        }

    def legal_drafting(
        self,
        clause: dict,
        research_result: dict,
    ) -> dict:
        """Draft a grounded legal analysis from retrieved sources."""

        clause_input = ClauseInput.from_dict(clause)
        research_result = self._require_dict(
            research_result,
            "research_result",
        )

        raw_sources = self._require_list(
            research_result.get("sources", []),
            "research_result.sources",
        )

        sources = []

        for item in raw_sources:
            if not isinstance(item, dict):
                raise ToolRegistryError(
                    "Each research source must be a dictionary."
                )

            sources.append(
                RetrievedSource(
                    source_id=str(item["source_id"]),
                    title=str(item["title"]),
                    location=str(item["location"]),
                    passage=str(item["passage"]),
                    score=float(item["score"]),
                    source_type=str(item.get("source_type", "unknown")),
                )
            )

        research = ResearchResult(
            query=str(research_result.get("query", "")),
            sources=sources,
            limitations=list(research_result.get("limitations", [])),
        )

        result = self.drafting_agent.draft(clause_input, research)

        return result.to_dict()
    @staticmethod
    def contract_review(
        pdf_path: str,
        jurisdiction: str = "unknown",
    ) -> dict:
        """Run a complete agentic review of a contract PDF."""

        if not isinstance(pdf_path, str) or not pdf_path.strip():
            raise ToolRegistryError(
                "pdf_path must be a non-empty string."
            )

        if not isinstance(jurisdiction, str):
            raise ToolRegistryError(
                "jurisdiction must be a string."
            )

        return review_contract(
            pdf_path=pdf_path,
            jurisdiction=jurisdiction,
        )