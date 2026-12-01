"""Agent de recherche juridique : formule la requete et selectionne les sources."""
from __future__ import annotations

from dataclasses import dataclass, field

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
    """Recherche les sources juridiques pertinentes pour une ClauseInput."""

    def __init__(
        self,
        retriever: LegalRetriever | None = None,
        *,
        filter_by_language: bool = False,
        filter_by_jurisdiction: bool = True,
    ) -> None:
        self.retriever = retriever or LegalRetriever()
        self.filter_by_language = filter_by_language
        self.filter_by_jurisdiction = filter_by_jurisdiction

    def research(self, clause: ClauseInput) -> ResearchResult:
        """Execute la recherche et retourne sources + limites eventuelles."""
        query = build_search_query(clause)
        language = clause.language if self.filter_by_language else None
        jurisdiction = (
            clause.jurisdiction
            if self.filter_by_jurisdiction and clause.jurisdiction != "unknown"
            else None
        )

        sources = self.retriever.retrieve(
            query,
            language=language,
            jurisdiction=jurisdiction,
        )

        limitations: list[str] = []
        if not sources:
            if jurisdiction:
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