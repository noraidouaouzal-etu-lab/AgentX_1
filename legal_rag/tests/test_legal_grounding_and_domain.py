
from legal_rag.drafting_agent import LegalDraftingAgent
from legal_rag.research_agent import (
    LegalResearchAgent,
    ResearchResult,
    RelevanceAssessment,
)
from legal_rag.research_agent.domain_filter import is_source_domain_compatible
from legal_rag.schemas import ClauseInput, RetrievedSource


class FakeRetrieverList:
    def __init__(self, sources: list[RetrievedSource]) -> None:
        self._sources = sources
        self.top_k = 3

    def retrieve(self, query: str, **kwargs) -> list[RetrievedSource]:
        return list(self._sources)


class FakeRelevanceEvaluator:
    def evaluate(self, clause, source):
        return RelevanceAssessment(
            relevance="directly_relevant",
            evidence=source.passage,
            reason="Source is relevant to the clause.",
        )


class FakeLLMFixed:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def generate(self, prompt: str) -> str:
        return ""

    def generate_json(self, prompt: str) -> dict:
        return dict(self.payload)


def test_ecarte_vente_immobiliere_pour_prestation_services():
    clause = ClauseInput.from_dict({
        "contract_id": "c_service",
        "clause_id": "cl_6",
        "title": "Facturation et paiement",
        "clause_type": "general",
        "text": "Les factures sont payables a 30 jours par virement bancaire.",
        "language": "fr",
        "jurisdiction": "MA",
    })

    source_vefa = RetrievedSource(
        source_id="doc_maroc",
        title="doc maroc",
        location="Article 618",
        passage=(
            "Article 618-12 : En cas de retard dans les paiements pour la vente "
            "d'immeuble en l'etat futur d'achevement et travaux de construction, "
            "l'acquereur est passible de 10%."
        ),
        score=0.73,
        source_type="legal_text",
    )

    ok, reason = is_source_domain_compatible(clause, source_vefa)

    assert not ok
    assert "real_estate_sale" in reason


def test_conserve_article_bail_pour_contrat_bail():
    clause = ClauseInput.from_dict({
        "contract_id": "c_bail",
        "clause_id": "cl_1",
        "title": "Resiliation du bail",
        "clause_type": "termination",
        "text": "Le bailleur peut resilier en cas de non-paiement du loyer.",
        "language": "fr",
        "jurisdiction": "MA",
    })

    source_bail = RetrievedSource(
        source_id="doc_maroc",
        title="doc maroc",
        location="Article 692",
        passage=(
            "Le bailleur peut demander la resiliation si le preneur "
            "ne paie pas le loyer."
        ),
        score=0.78,
        source_type="legal_text",
    )

    ok, reason = is_source_domain_compatible(clause, source_bail)

    assert ok
    assert reason is None


def test_research_passe_en_insufficient_si_toutes_sources_hors_domaine():
    clause = ClauseInput.from_dict({
        "contract_id": "c_service",
        "clause_id": "cl_1",
        "title": "Confidentialite NDA",
        "clause_type": "confidentiality",
        "text": "Chaque partie garde confidentielles les informations echangees.",
        "language": "fr",
        "jurisdiction": "MA",
    })

    source_gage = RetrievedSource(
        source_id="doc_maroc",
        title="doc maroc",
        location="Article 1230",
        passage=(
            "Le gage delivre pour surete d'une obligation future "
            "par le creancier gagiste."
        ),
        score=0.65,
        source_type="legal_text",
    )

    agent = LegalResearchAgent(
        retriever=FakeRetrieverList([source_gage]),
        relevance_evaluator=FakeRelevanceEvaluator(),
    )

    res = agent.research(clause)

    assert res.sources == []
    assert any(
       "pertinence juridique" in limitation
       for limitation in res.limitations
    )


def test_drafting_detecte_article_invente_et_pourcentage_non_source():
    clause = ClauseInput.from_dict({
        "contract_id": "c1",
        "clause_id": "cl_1",
        "text": "Paiement a 30 jours sans penalite excessive.",
        "language": "fr",
        "jurisdiction": "MA",
    })

    source = RetrievedSource(
        source_id="doc_maroc",
        title="doc maroc",
        location="Article 230",
        passage=(
            "Les obligations contractuelles valablement formees "
            "tiennent lieu de loi."
        ),
        score=0.72,
        source_type="legal_text",
    )

    research = ResearchResult(
        query="q",
        sources=[source],
        limitations=[],
    )

    llm = FakeLLMFixed({
        "explanation": "Selon Article 999 et Article 230, le taux est limite.",
        "suggested_revision": "Paiement a 30 jours avec penalite de 15 % par an.",
        "changes_explanation": "Plafond fixe.",
        "limitations": [],
    })

    agent = LegalDraftingAgent(llm_client=llm)
    out = agent.draft(clause, research)

    assert any("Article 999" in limitation for limitation in out.limitations)
    assert any("15" in limitation for limitation in out.limitations)


def test_drafting_detecte_delai_invente_non_present_dans_clause_ou_sources():
    clause = ClauseInput.from_dict({
        "contract_id": "c2",
        "clause_id": "cl_2",
        "title": "Resiliation",
        "clause_type": "termination",
        "text": "Chaque partie peut resilier le contrat.",
        "language": "fr",
        "jurisdiction": "MA",
    })

    source = RetrievedSource(
        source_id="doc_maroc",
        title="Code juridique",
        location="Article 230",
        passage=(
            "Les obligations contractuelles valablement formees "
            "tiennent lieu de loi."
        ),
        score=0.72,
        source_type="legal_text",
    )

    research = ResearchResult(query="q", sources=[source], limitations=[])

    llm = FakeLLMFixed({
        "explanation": "La clause permet la resiliation.",
        "suggested_revision": (
            "Chaque partie peut resilier le contrat avec un preavis de 30 jours."
        ),
        "changes_explanation": "Ajout d'un preavis.",
        "limitations": [],
    })

    agent = LegalDraftingAgent(llm_client=llm)
    out = agent.draft(clause, research)

    assert any(
        "delai" in limitation.lower() or "jour" in limitation.lower()
        for limitation in out.limitations
    )


def test_drafting_detecte_montant_financier_invente():
    clause = ClauseInput.from_dict({
        "contract_id": "c3",
        "clause_id": "cl_3",
        "title": "Penalite de retard",
        "clause_type": "payment",
        "text": "Une penalite peut etre appliquee en cas de retard.",
        "language": "fr",
        "jurisdiction": "MA",
    })

    source = RetrievedSource(
        source_id="doc_maroc",
        title="Code juridique",
        location="Article 230",
        passage=(
            "Les obligations contractuelles valablement formees "
            "tiennent lieu de loi."
        ),
        score=0.72,
        source_type="legal_text",
    )

    research = ResearchResult(
        query="q",
        sources=[source],
        limitations=[],
    )

    llm = FakeLLMFixed({
        "explanation": "Une penalite peut etre envisagee.",
        "suggested_revision": (
            "Une penalite forfaitaire de 5000 MAD sera appliquee "
            "en cas de retard."
        ),
        "changes_explanation": "Ajout d'une penalite chiffree.",
        "limitations": [],
    })

    agent = LegalDraftingAgent(llm_client=llm)
    out = agent.draft(clause, research)

    assert any(
        "5000" in limitation
        or "montant" in limitation.lower()
        for limitation in out.limitations
    )
