"""Agent de recherche juridique : requete, filtrage juridiction et domaine d'application."""
from __future__ import annotations

from dataclasses import dataclass, field

from legal_rag.research_agent.domain_filter import is_source_domain_compatible
from legal_rag.retriever import LegalRetriever
from legal_rag.schemas import ClauseInput, RetrievedSource


@dataclass(frozen=True)
class ResearchResult:
    """Resultat de l'etape de recherche pour une clause."""

    query: str
    sources: list[RetrievedSource] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)


def build_search_query(clause: ClauseInput) -> str:
    """Construit une requete semantique riche a partir de la clause."""
    parts: list[str] = []
    if clause.title.strip():
        parts.append(clause.title.strip())
    if clause.clause_type.strip():
        parts.append(clause.clause_type.strip())
    if clause.reason.strip():
        parts.append(clause.reason.strip())
    if clause.risk_indicators:
        parts.append(" ".join(ind.replace("_", " ") for ind in clause.risk_indicators))
    parts.append(clause.text.strip()[:400])
    return " | ".join(p for p in parts if p)


class LegalResearchAgent:
    """Recherche les sources juridiques compatibles avec la clause et sa juridiction."""

    def __init__(
        self,
        retriever: LegalRetriever | None = None,
        *,
        filter_by_language: bool = False,
        filter_by_jurisdiction: bool = True,
        filter_by_domain: bool = True,
    ) -> None:
        self.retriever = retriever or LegalRetriever()
        self.filter_by_language = filter_by_language
        self.filter_by_jurisdiction = filter_by_jurisdiction
        self.filter_by_domain = filter_by_domain

    def research(self, clause: ClauseInput) -> ResearchResult:
        """Execute la recherche, filtre par juridiction et domaine, puis retourne les limites."""
        query = build_search_query(clause)
        language = clause.language if self.filter_by_language else None
        jurisdiction = (
            clause.jurisdiction
            if self.filter_by_jurisdiction and clause.jurisdiction != "unknown"
            else None
        )

        target_k = getattr(self.retriever, "top_k", 3)
        fetch_k = target_k * 4 if self.filter_by_domain else target_k

        raw_sources = self.retriever.retrieve(
            query,
            top_k=fetch_k,
            language=language,
            jurisdiction=jurisdiction,
        )

        limitations: list[str] = []
        compatible_sources: list[RetrievedSource] = []
        rejected_reasons: list[str] = []

        if self.filter_by_domain:
            for src in raw_sources:
                ok, reason = is_source_domain_compatible(clause, src)
                if ok:
                    compatible_sources.append(src)
                elif reason:
                    rejected_reasons.append(reason)
            sources = compatible_sources[:target_k]
        else:
            sources = raw_sources[:target_k]

        if not sources:
            if raw_sources and rejected_reasons:
                limitations.append(
                    "Des articles ont ete trouves mais ecartes car leur regime juridique "
                    "ne correspond pas au type de contrat analyse."
                )
                limitations.extend(rejected_reasons[:2])
            elif jurisdiction:
                limitations.append(
                    f"Aucune source juridique pertinente n'a ete trouvee pour la juridiction '{jurisdiction}'."
                )
            else:
                limitations.append(
                    "Aucune source juridique suffisamment pertinente n'a ete trouvee dans la base."
                )
        elif any(s.source_type == "benchmark_dataset" for s in sources):
            limitations.append(
                "Certaines sources proviennent d'un dataset de benchmark et non d'un texte juridique officiel."
            )

        return ResearchResult(query=query, sources=sources, limitations=limitations)