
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
    """Build a focused legal search query for the clause."""

    clause_type = _normalize_query_text(clause.clause_type)
    clause_text = _normalize_query_text(clause.text)
    indicators = set(clause.risk_indicators or [])

    parts = [
        clause.title.strip(),
        clause.clause_type.strip(),
    ]

    # Termination: Moroccan DOC contractual rules.
    if clause_type == "termination" or "unilateral_termination" in indicators:
        parts.extend([
            "louage de services",
            "resiliation du contrat de services",
            "resolution du contrat",
            "clause resolutoire",
            "inexecution des obligations",
            "motifs graves",
            "resiliation unilaterale",
        ])

    # Payment and agreed damages.
    if clause_type == "payment":
        has_penalty_or_delay = any(
            term in clause_text
            for term in (
                "penalite",
                "penalites",
                "retard",
                "clause penale",
                "dommages",
                "indemnite",
            )
        )

        if has_penalty_or_delay:
            # These expressions closely match the actual DOC wording.
            parts.extend([
                "dommages interets convenus",
                "dommages interets dus a raison du retard dans l execution",
                "inexecution totale ou partielle de l obligation",
                "le tribunal peut reduire le montant des dommages interets convenu",
            ])
        else:
            parts.extend([
                "obligation de paiement",
                "retard de paiement",
                "mise en demeure du debiteur",
                "interets moratoires",
            ])

    # Liability.
    if clause_type == "liability" or any(
        term in clause_text
        for term in (
            "exclut toute responsabilite",
            "exclusion de responsabilite",
            "exoneration de responsabilite",
            "exoneration totale",
            "exoneration",
            "limitation de responsabilite",
            "faute lourde",
            "dol",
        )
    ):
        parts.extend([
            "responsabilite contractuelle",
            "clause d exclusion de responsabilite",
            "clause limitative de responsabilite",
            "reparation du prejudice",
            "dommages et interets",
            "faute lourde",
            "dol",
            "On ne peut stipuler d'avance",
            "on ne peut exclure la responsabilite pour dol ou faute lourde",
        ])

    # Confidentiality.
    if clause_type == "confidentiality":
        parts.extend([
            "obligation de confidentialite",
            "informations confidentielles",
            "secret professionnel",
            "divulgation d informations",
            "obligation de discretion",
        ])

    if clause.reason.strip():
        parts.append(clause.reason.strip())

    if indicators:
        parts.append(
            " ".join(
                indicator.replace("_", " ")
                for indicator in sorted(indicators)
            )
        )

    if clause.text.strip():
        parts.append(clause.text.strip()[:200])

    return " | ".join(part for part in parts if part)


def build_retry_query(clause: ClauseInput) -> str:
    """Build a focused second query using official DOC terminology."""

    clause_type = _normalize_query_text(clause.clause_type)
    clause_text = _normalize_query_text(clause.text)

    if clause_type == "payment":
        if any(
            term in clause_text
            for term in (
                "penalite",
                "penalites",
                "retard",
                "clause penale",
                "dommages",
                "indemnite",
            )
        ):
            extra_terms = (
                "dommages interets convenus "
                "dommages interets a raison du retard dans execution "
                "inexecution totale ou partielle de obligation "
                "tribunal reduire montant dommages interets convenu "
                "article 263 article 264 DOC"
            )
        else:
            extra_terms = (
                "obligation de paiement "
                "mise en demeure du debiteur "
                "retard dans execution de obligation "
                "dommages interets article 263 DOC"
            )

    elif clause_type == "termination":
        extra_terms = (
            "louage de services fin du contrat "
            "resolution judiciaire clause resolutoire "
            "inexecution des obligations motifs graves "
            "resiliation abusive sans motifs plausibles"
        )

    elif clause_type == "liability":
        extra_terms = (
            "responsabilite contractuelle "
            "reparation du prejudice dommages et interets "
            "faute lourde dol "
            "clause exclusion limitation responsabilite"
        )

    elif clause_type == "confidentiality":
        extra_terms = (
            "secret professionnel obligation de discretion "
            "divulgation non autorisee informations confidentielles "
            "responsabilite en cas de divulgation"
        )

    else:
        extra_terms = (
            "obligations contractuelles execution "
            "inexecution sanctions responsabilite"
        )

    if any(
        term in clause_text
        for term in (
            "exclut toute responsabilite",
            "exclusion de responsabilite",
            "exoneration de responsabilite",
        )
    ):
        extra_terms += (
            " exclusion de responsabilite "
            "limitation de responsabilite faute lourde dol"
        )

    return " ".join(
        part
        for part in (
            clause.title,
            clause.clause_type,
            extra_terms,
            clause.text[:160],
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
        max_evaluations_per_attempt: int = 6,
    ) -> None:

        if (
            isinstance(max_evaluations_per_attempt, bool)
            or not isinstance(max_evaluations_per_attempt, int)
            or max_evaluations_per_attempt <= 0
        ):
            raise ValueError(
                "max_evaluations_per_attempt must be a positive integer."
            )

        self.retriever = retriever or LegalRetriever()

        self.relevance_evaluator = (
            relevance_evaluator or LLMSourceRelevanceEvaluator()
        )

        self.filter_by_language = filter_by_language
        self.filter_by_jurisdiction = filter_by_jurisdiction
        self.filter_by_domain = filter_by_domain
        self.max_evaluations_per_attempt = max_evaluations_per_attempt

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
    ) -> tuple[list[RetrievedSource], list[str], list[str], int]:
        """Evaluate candidates and distinguish technical failures from rejections."""

        accepted: list[RetrievedSource] = []
        rejected: list[str] = []
        evaluation_failures: list[str] = []

        evaluation_limit = self.max_evaluations_per_attempt
        candidates_to_evaluate = candidates[:evaluation_limit]

        unevaluated_count = max(
            0,
            len(candidates) - len(candidates_to_evaluate),
        )

        for source in candidates_to_evaluate:
            try:
                assessment = self.relevance_evaluator.evaluate(
                    clause,
                    source,
                )

            except LLMQuotaExceededError:
                raise

            except Exception as exc:
                evaluation_failures.append(
                    f"Source '{source.source_id}': "
                    f"relevance evaluation failed ({type(exc).__name__})."
                )
                continue

            if assessment.is_acceptable:
                accepted.append(source)
            else:
                rejected.append(
                    f"Source '{source.source_id}' rejected as "
                    f"'{assessment.relevance}': {assessment.reason}"
                )

        return (
            accepted,
            rejected,
            evaluation_failures,
            unevaluated_count,
        )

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

        # Track unevaluated sources across both attempts.
        total_unevaluated = 0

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

        (
            accepted_sources,
            relevance_rejections,
            evaluation_failures,
            first_unevaluated_count,
        ) = self._evaluate_sources(
            clause,
            domain_sources,
        )

        total_unevaluated += first_unevaluated_count

        # Do not retry when relevance evaluation failed technically.
        if not accepted_sources and not evaluation_failures:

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

            domain_rejections.extend(retry_domain_rejections)

            (
                retry_accepted,
                retry_relevance_rejections,
                retry_evaluation_failures,
                retry_unevaluated_count,
            ) = self._evaluate_sources(
                clause,
                retry_domain_sources,
            )

            accepted_sources.extend(retry_accepted)
            relevance_rejections.extend(retry_relevance_rejections)
            evaluation_failures.extend(retry_evaluation_failures)
            total_unevaluated += retry_unevaluated_count

        # Final validation and limitations.
        accepted_sources = accepted_sources[:target_k]

        limitations: list[str] = []

        if total_unevaluated > 0:
            limitations.append(
                f"Évaluation partielle : {total_unevaluated} "
                "source(s) non évaluée(s) en raison de la limite "
                "configurée par tentative. Ces sources ne sont pas "
                "considérées comme juridiquement non pertinentes."
            )

        if evaluation_failures:
            limitations.append(
                "Évaluation de pertinence interrompue : une erreur "
                "technique a empêché la validation de certaines sources. "
                "Leur pertinence juridique n'a pas pu être établie."
            )
            limitations.append(
                "Détails des erreurs : "
                + " | ".join(evaluation_failures[:3])
            )

        if not accepted_sources and not evaluation_failures:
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

        if any(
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
