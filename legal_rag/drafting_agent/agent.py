"""Agent de redaction juridique : explique la clause et verifie l'ancrage dans les sources."""
from __future__ import annotations

import re

from legal_rag.llm import GeminiClient, LLMClient, LLMError
from legal_rag.research_agent import ResearchResult
from legal_rag.schemas import DISCLAIMER, ClauseAnalysis, ClauseInput, RetrievedSource

ARTICLE_REF_PATTERN = re.compile(r"\bArticle\s+(\d+(?:-\d+)?)\b", re.IGNORECASE)
PERCENT_PATTERN = re.compile(r"(\d+(?:[.,]\d+)?)\s*%")


def build_drafting_prompt(clause: ClauseInput, research: ResearchResult) -> str:
    """Construit le prompt strict forceant une reponse JSON ancree dans les sources."""
    sources_bloc = "\n".join(
        (
            f"- [{s.source_id} | {s.title} | {s.location} | type={s.source_type} | score={s.score}] "
            f"{s.passage}"
        )
        for s in research.sources
    )
    indicators = ", ".join(clause.risk_indicators) if clause.risk_indicators else "aucun"

    return f"""Tu es un assistant juridique rigoureux.
Analyse la clause contractuelle ci-dessous en t'appuyant UNIQUEMENT sur les sources fournies.
Regles strictes :
1. Cite explicitement les sources utilisees (titre et numero d'article exact).
2. N'invente AUCUNE loi, AUCUN article, AUCUN pourcentage, AUCUN delai et AUCUNE penalite absents des sources.
3. Verifie le champ d'application de chaque source (ex: bail, vente immobiliere, cautionnement) : si un article ne s'applique pas directement au type de contrat, ne l'impose pas comme une regle obligatoire et signale-le dans "limitations".
4. Si les sources ne justifient pas une modification chiffree (taux, delai), propose une formulation prudente et generale sans inventer de chiffres.
5. Reponds UNIQUEMENT avec un objet JSON valide (sans texte autour), contenant exactement ces 4 cles :
   - "explanation": explication juridique claire fondee sur les sources
   - "suggested_revision": proposition de reformulation plus equilibree et securisee de la clause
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


def validate_grounding(
    clause: ClauseInput,
    sources: list[RetrievedSource],
    explanation: str,
    suggested_revision: str,
) -> list[str]:
    """Verifie de maniere deterministe que la reponse reste ancree dans les sources."""
    warnings: list[str] = []
    sources_text = " ".join(f"{s.location} {s.passage}" for s in sources)
    allowed_articles = {m.lower() for m in ARTICLE_REF_PATTERN.findall(sources_text)}

    cited_articles = {
        m.lower()
        for m in ARTICLE_REF_PATTERN.findall(f"{explanation} {suggested_revision}")
    }
    ungrounded_articles = sorted(cited_articles - allowed_articles)
    if ungrounded_articles:
        warnings.append(
            "Avertissement de tracabilite : reference(s) non presente(s) dans les sources ("
            + ", ".join(f"Article {a}" for a in ungrounded_articles)
            + ")."
        )

    allowed_percents = {
        p.replace(",", ".")
        for p in PERCENT_PATTERN.findall(f"{clause.text} {sources_text}")
    }
    revision_percents = {
        p.replace(",", ".") for p in PERCENT_PATTERN.findall(suggested_revision)
    }
    ungrounded_percents = sorted(revision_percents - allowed_percents)
    if ungrounded_percents:
        warnings.append(
            "Avertissement de fiabilite : pourcentage(s) propose(s) sans justification directe dans les sources ("
            + ", ".join(f"{p} %" for p in ungrounded_percents)
            + ")."
        )

    return warnings


def _merge_limitations(*lists: list[str]) -> list[str]:
    merged: list[str] = []
    for items in lists:
        for item in items:
            clean = str(item).strip()
            if clean and clean not in merged:
                merged.append(clean)
    return merged


class LegalDraftingAgent:
    """Genere la reponse structuree ClauseAnalysis a partir de la recherche."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client or GeminiClient()

    def draft(self, clause: ClauseInput, research: ResearchResult) -> ClauseAnalysis:
        """Redige l'analyse et la reformulation si les sources sont suffisantes."""
        if not research.sources:
            return ClauseAnalysis(
                contract_id=clause.contract_id,
                clause_id=clause.clause_id,
                query=research.query,
                status="insufficient_sources",
                retrieved_sources=[],
                explanation=(
                    "Les sources disponibles dans la base juridique sont insuffisantes "
                    "pour analyser cette clause de maniere fiable."
                ),
                suggested_revision="",
                changes_explanation="",
                limitations=list(research.limitations),
                disclaimer=DISCLAIMER,
            )

        prompt = build_drafting_prompt(clause, research)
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

        explanation = str(payload.get("explanation", "")).strip()
        suggested_revision = str(payload.get("suggested_revision", "")).strip()
        changes_explanation = str(payload.get("changes_explanation", "")).strip()
        raw_lims = payload.get("limitations", [])
        llm_lims = [str(x) for x in raw_lims] if isinstance(raw_lims, list) else []

        grounding_warnings = validate_grounding(
            clause, research.sources, explanation, suggested_revision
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
                research.limitations, llm_lims, grounding_warnings
            ),
            disclaimer=DISCLAIMER,
        )