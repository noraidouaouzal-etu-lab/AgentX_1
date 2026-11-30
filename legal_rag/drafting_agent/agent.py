"""Agent de redaction juridique : explique la clause et propose une reformulation."""
from __future__ import annotations

from legal_rag.llm import GeminiClient, LLMClient, LLMError
from legal_rag.research_agent import ResearchResult
from legal_rag.schemas import DISCLAIMER, ClauseAnalysis, ClauseInput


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
1. Cite explicitement les sources utilisees (titre et article/section).
2. N'invente AUCUNE loi, AUCUN article et AUCUN fait absent des sources.
3. Verifie le champ d'application de chaque source (ex: bail, vente immobiliere, cautionnement) : si un article ne s'applique qu'a un regime particulier, ne le presente pas comme une obligation generale et signale cette reserve dans "limitations".
4. Reponds UNIQUEMENT avec un objet JSON valide (sans texte autour), contenant exactement ces 4 cles :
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

        raw_lims = payload.get("limitations", [])
        llm_lims = [str(x) for x in raw_lims] if isinstance(raw_lims, list) else []

        return ClauseAnalysis(
            contract_id=clause.contract_id,
            clause_id=clause.clause_id,
            query=research.query,
            status="ok",
            retrieved_sources=research.sources,
            explanation=str(payload.get("explanation", "")).strip(),
            suggested_revision=str(payload.get("suggested_revision", "")).strip(),
            changes_explanation=str(payload.get("changes_explanation", "")).strip(),
            limitations=_merge_limitations(research.limitations, llm_lims),
            disclaimer=DISCLAIMER,
        )