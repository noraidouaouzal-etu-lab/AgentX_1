from legal_rag.research_agent import LegalResearchAgent, build_search_query
from legal_rag.schemas import ClauseInput, RetrievedSource


class FakeRetriever:
    def __init__(self, sources: list[RetrievedSource]) -> None:
        self._sources = sources
        self.last_query = None

    def retrieve(self, query: str, **kwargs) -> list[RetrievedSource]:
        self.last_query = query
        return list(self._sources)


def _sample_clause() -> ClauseInput:
    return ClauseInput.from_dict({
        "contract_id": "contract_001",
        "clause_id": "clause_001",
        "title": "Termination Clause",
        "clause_type": "termination",
        "text": "Either party may terminate this agreement without notice.",
        "risk_level": "HIGH",
        "reason": "Resiliation sans preavis",
        "risk_indicators": ["unbalanced_obligation"],
        "language": "en",
        "jurisdiction": "unknown",
    })


def test_build_search_query_contient_champs_cles():
    query = build_search_query(_sample_clause())
    assert "Termination Clause" in query
    assert "termination" in query
    assert "unbalanced obligation" in query


def test_research_avec_sources_legales():
    source = RetrievedSource(
        source_id="loi_1",
        title="Code des obligations",
        location="Article 4",
        passage="La resiliation exige un preavis raisonnable.",
        score=0.88,
        source_type="legal_text",
    )
    agent = LegalResearchAgent(retriever=FakeRetriever([source]))
    res = agent.research(_sample_clause())
    assert len(res.sources) == 1
    assert res.limitations == []


def test_research_signale_sources_benchmark():
    source = RetrievedSource(
        source_id="cuad_1",
        title="CUAD Contract",
        location="Clause 2",
        passage="Sample termination clause.",
        score=0.81,
        source_type="benchmark_dataset",
    )
    agent = LegalResearchAgent(retriever=FakeRetriever([source]))
    res = agent.research(_sample_clause())
    assert len(res.sources) == 1
    assert any("benchmark" in lim.lower() for lim in res.limitations)


def test_research_sans_sources_explique_limitation():
    agent = LegalResearchAgent(retriever=FakeRetriever([]))
    res = agent.research(_sample_clause())
    assert res.sources == []
    assert len(res.limitations) == 1
def test_research_filtre_juridiction_et_signale_absence():
    class JurisdictionAwareRetriever:
        def __init__(self) -> None:
            self.last_jurisdiction = None

        def retrieve(self, query: str, **kwargs) -> list[RetrievedSource]:
            self.last_jurisdiction = kwargs.get("jurisdiction")
            return []

    retriever = JurisdictionAwareRetriever()
    agent = LegalResearchAgent(retriever=retriever)
    clause = ClauseInput.from_dict({
        "contract_id": "c1",
        "clause_id": "cl1",
        "text": "Clause soumise au droit francais.",
        "jurisdiction": "FR",
    })
    res = agent.research(clause)
    assert retriever.last_jurisdiction == "FR"
    assert res.sources == []
    assert any("FR" in lim for lim in res.limitations)
def test_build_search_query_enrichit_exoneration_faute_lourde():
    clause = ClauseInput.from_dict({
        "contract_id": "contract_test",
        "clause_id": "clause_test",
        "text": (
            "Exoneration totale de responsabilite "
            "meme en cas de faute lourde ou dol."
        ),
        "language": "fr",
        "jurisdiction": "MA",
    })

    query = build_search_query(clause)

    assert "Exoneration totale" in query
    assert "faute lourde" in query.lower()
    assert "dol" in query.lower()
    assert "On ne peut stipuler d'avance" in query