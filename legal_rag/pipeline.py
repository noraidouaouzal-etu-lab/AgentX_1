"""Point d'entrée principal du module Legal RAG."""
from __future__ import annotations

from legal_rag.drafting_agent import LegalDraftingAgent
from legal_rag.research_agent import LegalResearchAgent
from legal_rag.schemas import ClauseInput

_DEFAULT_PIPELINE: LegalRAGPipeline | None = None


class LegalRAGPipeline:
    """Pipeline classique : ResearchAgent puis DraftingAgent."""

    def __init__(
        self,
        research_agent: LegalResearchAgent | None = None,
        drafting_agent: LegalDraftingAgent | None = None,
    ) -> None:
        self.research_agent = research_agent or LegalResearchAgent()
        self.drafting_agent = drafting_agent or LegalDraftingAgent()

    def analyze(self, clause: dict) -> dict:
        """Valide la clause, effectue la recherche et rédige l'analyse."""
        clause_input = ClauseInput.from_dict(clause)

        research = self.research_agent.research(clause_input)
        analysis = self.drafting_agent.draft(clause_input, research)

        return analysis.to_dict()


def analyser_clause(
    clause: dict,
    *,
    pipeline: LegalRAGPipeline | None = None,
) -> dict:
    """Point d'entrée classique compatible avec les anciens appels."""
    global _DEFAULT_PIPELINE

    if pipeline is not None:
        return pipeline.analyze(clause)

    if _DEFAULT_PIPELINE is None:
        _DEFAULT_PIPELINE = LegalRAGPipeline()

    return _DEFAULT_PIPELINE.analyze(clause)


def orchestrer_clause(
    clause: dict,
    *,
    orchestrator=None,
) -> dict:
    """Point d'entrée agentique pour l'analyse juridique."""
    if orchestrator is None:
        from legal_rag.orchestrator import LegalOrchestrator

        orchestrator = LegalOrchestrator()

    return orchestrator.analyze(clause)