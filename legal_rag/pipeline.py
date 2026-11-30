"""Point d'entree principal du module Legal RAG pour l'integration avec Nora."""
from __future__ import annotations

from legal_rag.drafting_agent import LegalDraftingAgent
from legal_rag.research_agent import LegalResearchAgent
from legal_rag.schemas import ClauseInput

_DEFAULT_PIPELINE: LegalRAGPipeline | None = None


class LegalRAGPipeline:
    """Orchestre ResearchAgent puis DraftingAgent pour une clause."""

    def __init__(
        self,
        research_agent: LegalResearchAgent | None = None,
        drafting_agent: LegalDraftingAgent | None = None,
    ) -> None:
        self.research_agent = research_agent or LegalResearchAgent()
        self.drafting_agent = drafting_agent or LegalDraftingAgent()

    def analyze(self, clause: dict) -> dict:
        """Valide la clause d'entree, execute le RAG et retourne le dict JSON."""
        clause_input = ClauseInput.from_dict(clause)
        research = self.research_agent.research(clause_input)
        analysis = self.drafting_agent.draft(clause_input, research)
        return analysis.to_dict()


def analyser_clause(
    clause: dict,
    *,
    pipeline: LegalRAGPipeline | None = None,
) -> dict:
    """Fonction publique d'integration : analyser_clause(clause: dict) -> dict."""
    global _DEFAULT_PIPELINE
    if pipeline is not None:
        return pipeline.analyze(clause)
    if _DEFAULT_PIPELINE is None:
        _DEFAULT_PIPELINE = LegalRAGPipeline()
    return _DEFAULT_PIPELINE.analyze(clause)