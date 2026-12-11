"""Agent de redaction juridique : explique la clause et verifie l'ancrage dans les sources."""
from __future__ import annotations

import re

from legal_rag.llm import get_llm_client, LLMClient, LLMError
from legal_rag.research_agent import ResearchResult
from legal_rag.schemas import DISCLAIMER, ClauseAnalysis, ClauseInput, RetrievedSource

ARTICLE_REF_PATTERN = re.compile(
    r"\bArticle\s+(\d+(?:-\d+)?)\b",
    re.IGNORECASE,
)

PERCENT_PATTERN = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*%",
)

DELAY_PATTERN = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*"
    r"(?:jours?|j|mois|ans?|annees?|heures?|semaines?|"
    r"days?|months?|years?|hours?|weeks?)\b",
    re.IGNORECASE,
)

MONEY_PATTERN = re.compile(
    r"(?<!\w)"
    r"(?:"
    r"\d{1,3}(?:[\s\u00A0]\d{3})+(?:[.,]\d+)?"
    r"|"
    r"\d+(?:[.,]\d+)?"
    r")"
    r"\s*"
    r"(?:MAD|DHS?|D\.H\.|dirhams?|EUR|euros?|USD|dollars?|\$|€)",
    re.IGNORECASE,
)


def build_drafting_prompt(
    clause: ClauseInput,
    research: ResearchResult,
) -> str:
    """Construit un prompt strict fonde uniquement sur les sources fournies."""

    sources_bloc = "\n".join(
        (
            f"- [{s.source_id} | {s.title} | {s.location} "
            f"| type={s.source_type} | score={s.score}] {s.passage}"
        )
        for s in research.sources
    )

    indicators = (
        ", ".join(clause.risk_indicators)
        if clause.risk_indicators
        else "aucun"
    )

    return f"""Tu es un assistant juridique rigoureux.
Analyse la clause contractuelle ci-dessous en t'appuyant UNIQUEMENT sur les sources fournies.

Regles strictes :
1. Cite explicitement les sources utilisees avec le titre et le numero d'article exact.
2. N'invente AUCUNE loi, AUCUN article, AUCUN pourcentage, AUCUN delai,
   AUCUN montant financier et AUCUNE penalite absents des sources.
3. Verifie le champ d'application de chaque source (ex: bail, vente immobiliere,
   cautionnement). Si un article ne s'applique pas directement au type de contrat,
   ne l'impose pas comme une regle obligatoire et signale-le dans "limitations".
4. Si les sources ne justifient pas une modification chiffree (taux, delai,
   montant ou penalite), propose une formulation prudente et generale sans
   inventer de chiffres.
5. Distingue clairement les dispositions legales des recommandations.
6. Si les sources sont insuffisantes, indique explicitement cette insuffisance.
7. Ne presente jamais une hypothese comme une regle juridique certaine.
8. Reponds UNIQUEMENT avec un objet JSON valide, sans texte autour,
   contenant exactement ces 4 cles :
   - "explanation": explication juridique claire fondee sur les sources
   - "suggested_revision": proposition de reformulation prudente
   - "changes_explanation": explication des modifications proposees
   - "limitations": liste de chaines decrivant les limites ou incertitudes restantes

CLAUSE A ANALYSER :
- Titre : {clause.title or 'Non specifie'}
- Type : {clause.clause_type or 'Non specifie'}
- Niveau de risque : {clause.risk_level or 'Non specifie'}
- Raison du risque : {clause.reason or 'Non specifiee'}
- Indicateurs : {indicators}
- Langue : {clause.language} | Juridiction : {clause.jurisdiction}
- Texte : {clause.text}

SOURCES RETROUVEES :
{sources_bloc}
"""


def _normalize_numeric_value(value: str) -> str:
    """Normalise les espaces et les separateurs numeriques."""
    value = value.strip().replace(",", ".")
    value = re.sub(r"[\s\u00A0]+", "", value)
    return value


def _normalize_match(value: str) -> str:
    """Normalise une expression detectee pour comparer les valeurs."""
    return re.sub(r"\s+", " ", value.lower()).strip()


def validate_grounding(
    clause: ClauseInput,
    sources: list[RetrievedSource],
    explanation: str,
    suggested_revision: str,
    changes_explanation: str = "",
) -> list[str]:
    """Detecte les references et valeurs numeriques non presentes dans le contrat ou les sources."""

    warnings: list[str] = []

    sources_text = " ".join(
        f"{source.location} {source.passage}"
        for source in sources
    )

    original_text = f"{clause.text} {sources_text}"

    generated_text = (
        f"{explanation} {suggested_revision} {changes_explanation}"
    )

    # 1. Verification des references aux articles

    allowed_articles = {
        article.lower()
        for article in ARTICLE_REF_PATTERN.findall(sources_text)
    }

    generated_articles = {
        article.lower()
        for article in ARTICLE_REF_PATTERN.findall(generated_text)
    }

    ungrounded_articles = sorted(
        generated_articles - allowed_articles
    )

    if ungrounded_articles:
        warnings.append(
            "Avertissement de tracabilite : reference(s) aux articles "
            "non presente(s) dans les sources ("
            + ", ".join(
                f"Article {article}"
                for article in ungrounded_articles
            )
            + ")."
        )

    # 2. Verification des pourcentages

    allowed_percents = {
        _normalize_numeric_value(value)
        for value in PERCENT_PATTERN.findall(original_text)
    }

    generated_percents = {
        _normalize_numeric_value(value)
        for value in PERCENT_PATTERN.findall(generated_text)
    }

    ungrounded_percents = sorted(
        generated_percents - allowed_percents
    )

    if ungrounded_percents:
        warnings.append(
            "Avertissement de fiabilite : pourcentage(s) non justifie(s) "
            "directement par le contrat ou les sources ("
            + ", ".join(
                f"{value} %"
                for value in ungrounded_percents
            )
            + ")."
        )

    # 3. Verification des delais

    allowed_delays = {
        _normalize_match(value)
        for value in DELAY_PATTERN.findall(original_text)
    }

    generated_delays = {
        _normalize_match(value)
        for value in DELAY_PATTERN.findall(generated_text)
    }

    ungrounded_delays = sorted(
        generated_delays - allowed_delays
    )

    if ungrounded_delays:
        warnings.append(
            "Avertissement de fiabilite : delai(s) non justifie(s) "
            "directement par le contrat ou les sources ("
            + ", ".join(ungrounded_delays)
            + ")."
        )

    # 4. Verification des montants financiers

    allowed_money = {
        _normalize_match(value)
        for value in MONEY_PATTERN.findall(original_text)
    }

    generated_money = {
        _normalize_match(value)
        for value in MONEY_PATTERN.findall(generated_text)
    }

    ungrounded_money = sorted(
        generated_money - allowed_money
    )

    if ungrounded_money:
        warnings.append(
            "Avertissement de fiabilite : montant(s) financier(s) "
            "non justifie(s) directement par le contrat ou les sources ("
            + ", ".join(ungrounded_money)
            + ")."
        )

    return warnings


def _merge_limitations(*lists: list[str]) -> list[str]:
    """Fusionne les limitations en supprimant les doublons."""

    merged: list[str] = []

    for items in lists:
        for item in items:
            clean = str(item).strip()

            if clean and clean not in merged:
                merged.append(clean)

    return merged


class LegalDraftingAgent:
    """Genere une analyse et une reformulation structurees."""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.llm_client = (
    llm_client if llm_client is not None else get_llm_client()
)

    def draft(
        self,
        clause: ClauseInput,
        research: ResearchResult,
    ) -> ClauseAnalysis:
        """Redige une analyse fondee sur les sources disponibles."""

        if not research.sources:
            return ClauseAnalysis(
                contract_id=clause.contract_id,
                clause_id=clause.clause_id,
                query=research.query,
                status="insufficient_sources",
                retrieved_sources=[],
                explanation=(
                    "Les sources disponibles dans la base juridique sont "
                    "insuffisantes pour analyser cette clause de maniere fiable."
                ),
                suggested_revision="",
                changes_explanation="",
                limitations=list(research.limitations),
                disclaimer=DISCLAIMER,
            )

        prompt = build_drafting_prompt(
            clause,
            research,
        )

        try:
            payload = self.llm_client.generate_json(prompt)

        except LLMError as exc:
            return ClauseAnalysis(
                contract_id=clause.contract_id,
                clause_id=clause.clause_id,
                query=research.query,
                status="insufficient_sources",
                retrieved_sources=[],
                explanation="",
                suggested_revision="",
                changes_explanation="",
                limitations=_merge_limitations(
                    research.limitations,
                    [f"Echec de la generation LLM : {exc}"],
                ),
                disclaimer=DISCLAIMER,
            )

        explanation = str(
            payload.get("explanation", "")
        ).strip()

        suggested_revision = str(
            payload.get("suggested_revision", "")
        ).strip()

        changes_explanation = str(
            payload.get("changes_explanation", "")
        ).strip()

        raw_lims = payload.get("limitations", [])

        llm_lims = (
            [str(item) for item in raw_lims]
            if isinstance(raw_lims, list)
            else []
        )

        grounding_warnings = validate_grounding(
            clause=clause,
            sources=research.sources,
            explanation=explanation,
            suggested_revision=suggested_revision,
            changes_explanation=changes_explanation,
        )

        return ClauseAnalysis(
            contract_id=clause.contract_id,
            clause_id=clause.clause_id,
            query=research.query,
            status="ok",
            retrieved_sources=research.sources,
            explanation=explanation,
            suggested_revision=suggested_revision,
            changes_explanation=changes_explanation,
            limitations=_merge_limitations(
                research.limitations,
                llm_lims,
                grounding_warnings,
            ),
            disclaimer=DISCLAIMER,
        )
