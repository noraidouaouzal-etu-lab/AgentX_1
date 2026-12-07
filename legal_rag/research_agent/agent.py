
"""Adaptive legal research agent with strict source validation."""
from __future__ import annotations

from dataclasses import dataclass, field
import unicodedata
from typing import Protocol

from legal_rag.research_agent.domain_filter import (
    is_source_domain_compatible,
)
from legal_rag.research_agent.relevance_evaluator import (
    LLMSourceRelevanceEvaluator,
    RelevanceAssessment,
)
from legal_rag.retriever import LegalRetriever
from legal_rag.schemas import ClauseInput, RetrievedSource
from legal_rag.llm import LLMQuotaExceededError

@dataclass(frozen=True)
class ResearchResult:
    """Result of legal research for one clause."""

    query: str
    sources: list[RetrievedSource] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)


class _EvaluatorProtocol(Protocol):
    def evaluate(
        self,
        clause: ClauseInput,
        source: RetrievedSource,
    ) -> RelevanceAssessment:
        ...


def _normalize_query_text(text: str) -> str:
    """Normalize text to simplify French and English term matching."""

    normalized = unicodedata.normalize("NFKD", text.lower())

    return "".join(
        char
        for char in normalized
        if not unicodedata.combining(char)
    )


def source_identity(source: RetrievedSource) -> tuple[str, str, str]:
    """Identify a passage rather than its parent PDF."""

    return (
        source.source_id.strip(),
        source.location.strip(),
        source.passage.strip(),
    )


def build_search_query(clause: ClauseInput) -> str:
    """Build an enriched semantic search query."""

    parts: list[str] = []

    if clause.title.strip():
        parts.append(clause.title.strip())

    if clause.clause_type.strip():
        parts.append(clause.clause_type.strip())

    if clause.reason.strip():
        parts.append(clause.reason.strip())

    if clause.risk_indicators:
        parts.append(
            " ".join(
                indicator.replace("_", " ")
                for indicator in clause.risk_indicators
            )
        )

    parts.append(clause.text.strip()[:400])

    normalized_text = _normalize_query_text(" ".join(parts))

    if any(
        term in normalized_text
        for term in (
            "exoneration de responsabilite",
            "exclusion de responsabilite",
            "limitation de responsabilite",
            "faute lourde",
            "dol",
        )
    ):
        parts.append(
            "Clause d'exoneration ou d'exclusion de responsabilite. "
            "Faute lourde et dol. "
            "On ne peut stipuler d'avance qu'on ne sera pas tenu "
            "de sa faute lourde ou de son dol."
        )

    return " | ".join(
        part for part in parts if part
    )


def build_retry_query(clause: ClauseInput) -> str:
    """Build a broader second query based on the clause type."""

    clause_type = _normalize_query_text(clause.clause_type)

    expansions = {
        "termination": (
            "resiliation rupture resolution du contrat "
            "preavis mise en demeure conditions et effets"
        ),
        "liability": (
            "responsabilite contractuelle dommages reparation "
            "exoneration limitation faute lourde dol"
        ),
        "payment": (
            "paiement obligations echeances retard penalites "
            "interets moratoires"
        ),
        "confidentiality": (
            "confidentialite secret professionnel divulgation "
            "protection des informations"
        ),
    }

    extra_terms = expansions.get(
        clause_type,
        "obligations contractuelles execution validite "
        "conditions sanctions responsabilite",
    )

    return " ".join(
        part
        for part in (
            clause.title,
            clause.clause_type,
            clause.text[:300],
            extra_terms,
        )
        if part
    ).strip()


def build_adaptive_retry_query(
    clause: ClauseInput,
    rejection_reasons: list[str],
) -> str:
    """Build a targeted retry query using previous rejection feedback."""

    base_query = build_retry_query(clause)

    rejection_text = _normalize_query_text(
        " ".join(rejection_reasons)
    )

    clause_text = _normalize_query_text(
        f"{clause.title} {clause.clause_type} "
        f"{clause.reason} {clause.text} "
        f"{' '.join(clause.risk_indicators)}"
    )

    adaptive_terms: list[str] = []

    if "contextual" in rejection_text:
        adaptive_terms.extend(
            [
                "regle juridique specifique",
                "conditions legales d'application",
                "champ d'application de la regle",
            ]
        )

    if "irrelevant" in rejection_text:
        adaptive_terms.extend(
            [
                "disposition legale directement applicable",
                "nature juridique du contrat",
                "mecanisme juridique precis",
            ]
        )

    if "evaluation failed" in rejection_text:
        adaptive_terms.extend(
            [
                "source juridique officielle",
                "texte legal applicable",
                "disposition pertinente",
            ]
        )

    # French and English termination wording.
    if any(
        term in clause_text
        for term in (
            "termination",
            "resiliation",
            "resilier",
            "resilie",
            "resilient",
            "rupture",
            "resolution du contrat",
        )
    ):
        adaptive_terms.extend(
            [
                "resiliation unilaterale",
                "faculte de resiliation",
                "resiliation pour inexecution",
                "resolution du contrat",
                "preavis",
                "mise en demeure",
                "conditions de rupture du contrat",
            ]
        )

    # Absence of notice.
    if any(
        term in clause_text
        for term in (
            "sans preavis",
            "without notice",
            "no notice",
            "absence de preavis",
        )
    ):
        adaptive_terms.extend(
            [
                "absence de preavis",
                "conditions legales de notification",
                "delai de notification",
            ]
        )

    # Compensation and damages.
    if any(
        term in clause_text
        for term in (
            "indemnite",
            "indemnisation",
            "compensation",
            "dommages",
            "damages",
        )
    ):
        adaptive_terms.extend(
            [
                "dommages et interets",
                "reparation du prejudice",
                "indemnisation contractuelle",
            ]
        )

    unique_terms = list(dict.fromkeys(adaptive_terms))

    return " ".join(
        part
        for part in (
            base_query,
            " ".join(unique_terms),
        )
        if part
    ).strip()


class LegalResearchAgent:
    """Legal research with adaptive retrieval and strict validation."""

    def __init__(
        self,
        retriever: LegalRetriever | None = None,
        *,
        relevance_evaluator: _EvaluatorProtocol | None = None,
        filter_by_language: bool = False,
        filter_by_jurisdiction: bool = True,
        filter_by_domain: bool = True,
    ) -> None:

        self.retriever = retriever or LegalRetriever()

        self.relevance_evaluator = (
            relevance_evaluator or LLMSourceRelevanceEvaluator()
        )

        self.filter_by_language = filter_by_language
        self.filter_by_jurisdiction = filter_by_jurisdiction
        self.filter_by_domain = filter_by_domain

    def _filter_sources(
        self,
        clause: ClauseInput,
        raw_sources: list[RetrievedSource],
        target_k: int,
    ) -> tuple[list[RetrievedSource], list[str]]:
        """Filter retrieved sources by legal domain."""

        if not self.filter_by_domain:
            return raw_sources[:target_k], []

        accepted: list[RetrievedSource] = []
        rejected_reasons: list[str] = []

        for source in raw_sources:
            compatible, reason = is_source_domain_compatible(
                clause,
                source,
            )

            if compatible:
                accepted.append(source)

            elif reason:
                rejected_reasons.append(reason)

        return accepted[:target_k], rejected_reasons

    def _evaluate_sources(
        self,
        clause: ClauseInput,
        candidates: list[RetrievedSource],
    ) -> tuple[list[RetrievedSource], list[str]]:
        """Evaluate the legal relevance of each candidate."""

        accepted: list[RetrievedSource] = []
        rejected: list[str] = []

        for source in candidates:
            try:
                assessment = self.relevance_evaluator.evaluate(
                    clause,
                    source,
                )

            except LLMQuotaExceededError:
                # Do not classify quota exhaustion as source rejection.
                raise

            except Exception as exc:
                rejected.append(
                    f"Source '{source.source_id}' rejected: "
                    f"relevance evaluation failed "
                    f"({type(exc).__name__})."
                )
                continue

            if assessment.is_acceptable:
                accepted.append(source)
            else:
                rejected.append(
                    f"Source '{source.source_id}' rejected as "
                    f"'{assessment.relevance}': "
                    f"{assessment.reason}"
                )

        return accepted, rejected

    def research(self, clause: ClauseInput) -> ResearchResult:
        """Research a clause with one feedback-driven retry."""

        query = build_search_query(clause)

        language = (
            clause.language
            if self.filter_by_language
            else None
        )

        jurisdiction = (
            clause.jurisdiction
            if self.filter_by_jurisdiction
            and clause.jurisdiction != "unknown"
            else None
        )

        target_k = getattr(self.retriever, "top_k", 3)

        fetch_k = (
            target_k * 4
            if self.filter_by_domain
            else target_k
        )

        # First retrieval attempt.
        raw_sources = self.retriever.retrieve(
            query,
            top_k=fetch_k,
            language=language,
            jurisdiction=jurisdiction,
        )

        domain_sources, domain_rejections = self._filter_sources(
            clause,
            raw_sources,
            fetch_k,
        )

        accepted_sources, relevance_rejections = (
            self._evaluate_sources(
                clause,
                domain_sources,
            )
        )

        # Adaptive retry based on rejection feedback.
        if not accepted_sources:

            rejection_feedback = (
                domain_rejections + relevance_rejections
            )

            retry_query = build_adaptive_retry_query(
                clause,
                rejection_feedback,
            )

            retry_sources = self.retriever.retrieve(
                retry_query,
                top_k=fetch_k * 2,
                language=language,
                jurisdiction=jurisdiction,
            )

            # Deduplicate identical passages, not entire documents.
            seen_sources = {
                source_identity(source)
                for source in raw_sources
            }

            new_sources = [
                source
                for source in retry_sources
                if source_identity(source) not in seen_sources
            ]

            retry_domain_sources, retry_domain_rejections = (
                self._filter_sources(
                    clause,
                    new_sources,
                    fetch_k * 2,
                )
            )

            domain_rejections.extend(
                retry_domain_rejections
            )

            retry_accepted, retry_relevance_rejections = (
                self._evaluate_sources(
                    clause,
                    retry_domain_sources,
                )
            )

            accepted_sources.extend(retry_accepted)

            relevance_rejections.extend(
                retry_relevance_rejections
            )

        # Final validation and limitations.
        accepted_sources = accepted_sources[:target_k]

        limitations: list[str] = []

        if not accepted_sources:

            limitations.append(
                "Aucune source n'a passe la validation de pertinence "
                "juridique apres deux tentatives de recherche. "
                "La redaction juridique doit s'abstenir."
            )

            if relevance_rejections:
                limitations.append(
                    "Sources rejetees apres evaluation de pertinence: "
                    + " | ".join(relevance_rejections[:3])
                )

            if domain_rejections:
                limitations.append(
                    "Certaines sources ont egalement ete ecartees "
                    "par le filtre de domaine juridique."
                )

            if jurisdiction:
                limitations.append(
                    f"Juridiction ciblee: {jurisdiction}."
                )

        elif any(
            source.source_type == "benchmark_dataset"
            for source in accepted_sources
        ):
            limitations.append(
                "Certaines sources proviennent d'un dataset de benchmark "
                "et non d'un texte juridique officiel."
            )

        return ResearchResult(
            query=query,
            sources=accepted_sources,
            limitations=limitations,
        )
