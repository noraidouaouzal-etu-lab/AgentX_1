import pytest

from legal_rag.llm import LLMQuotaExceededError
from legal_rag.research_agent import (
    LegalResearchAgent,
    RelevanceAssessment,
    build_search_query,
)
from legal_rag.schemas import ClauseInput, RetrievedSource


class FakeRetriever:
    def __init__(self, sources):
        self._sources = sources
        self.last_query = None
        self.calls = []

    def retrieve(self, query, **kwargs):
        self.last_query = query
        self.calls.append({
            "query": query,
            "jurisdiction": kwargs.get("jurisdiction"),
        })
        return list(self._sources)


class FakeRelevanceEvaluator:
    def __init__(self, decisions=None, failures=None):
        self.decisions = decisions or {}
        self.failures = set(failures or [])
        self.calls = []

    def evaluate(self, clause, source):
        self.calls.append(source.source_id)

        if source.source_id in self.failures:
            raise RuntimeError("Simulated evaluator failure")

        relevance = self.decisions.get(
            source.source_id,
            "directly_relevant",
        )

        return RelevanceAssessment(
            relevance=relevance,
            evidence=source.passage[:100],
            reason=f"Fake assessment: {relevance}",
        )


def _sample_clause():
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


def _source(
    source_id="loi_1",
    source_type="legal_text",
):
    return RetrievedSource(
        source_id=source_id,
        title="Code des obligations",
        location="Article 4",
        passage="La resiliation exige un preavis raisonnable.",
        score=0.88,
        source_type=source_type,
    )


def test_build_search_query_contient_champs_cles():
    query = build_search_query(_sample_clause())

    assert "Termination Clause" in query
    assert "termination" in query
    assert "unbalanced obligation" in query


def test_research_avec_sources_legales():
    source = _source()
    evaluator = FakeRelevanceEvaluator()

    agent = LegalResearchAgent(
        retriever=FakeRetriever([source]),
        relevance_evaluator=evaluator,
    )

    result = agent.research(_sample_clause())

    assert result.sources == [source]
    assert result.limitations == []
    assert evaluator.calls == ["loi_1"]


def test_research_signale_sources_benchmark():
    source = _source("cuad_1", "benchmark_dataset")

    agent = LegalResearchAgent(
        retriever=FakeRetriever([source]),
        relevance_evaluator=FakeRelevanceEvaluator(),
    )

    result = agent.research(_sample_clause())

    assert result.sources == [source]
    assert any(
        "benchmark" in limitation.lower()
        for limitation in result.limitations
    )


def test_research_sans_sources_explique_limitation():
    agent = LegalResearchAgent(
        retriever=FakeRetriever([]),
        relevance_evaluator=FakeRelevanceEvaluator(),
    )

    result = agent.research(_sample_clause())

    assert result.sources == []
    assert len(result.limitations) == 1


def test_research_filtre_juridiction_et_signale_absence():
    class JurisdictionAwareRetriever:
        def __init__(self):
            self.last_jurisdiction = None

        def retrieve(self, query, **kwargs):
            self.last_jurisdiction = kwargs.get("jurisdiction")
            return []

    retriever = JurisdictionAwareRetriever()

    agent = LegalResearchAgent(
        retriever=retriever,
        relevance_evaluator=FakeRelevanceEvaluator(),
    )

    clause = ClauseInput.from_dict({
        "contract_id": "c1",
        "clause_id": "cl1",
        "text": "Clause soumise au droit francais.",
        "jurisdiction": "FR",
    })

    result = agent.research(clause)

    assert retriever.last_jurisdiction == "FR"
    assert result.sources == []
    assert any("FR" in limitation for limitation in result.limitations)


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


def test_research_retry_recupere_sources_apres_premiere_tentative_vide():
    source = _source("loi_retry")

    class RetryRetriever:
        top_k = 3

        def __init__(self):
            self.calls = []

        def retrieve(self, query, **kwargs):
            self.calls.append(query)
            if len(self.calls) == 1:
                return []
            return [source]

    retriever = RetryRetriever()

    agent = LegalResearchAgent(
        retriever=retriever,
        relevance_evaluator=FakeRelevanceEvaluator(),
        filter_by_domain=False,
    )

    result = agent.research(_sample_clause())

    assert len(retriever.calls) == 2
    assert result.sources == [source]
    assert result.limitations == []
    assert retriever.calls[0] != retriever.calls[1]


def test_research_signale_benchmark_meme_avec_sources_legales():
    legal_source = _source("loi_1")
    benchmark_source = _source("benchmark_1", "benchmark_dataset")

    agent = LegalResearchAgent(
        retriever=FakeRetriever([legal_source, benchmark_source]),
        relevance_evaluator=FakeRelevanceEvaluator(),
    )

    result = agent.research(_sample_clause())

    assert result.sources == [legal_source, benchmark_source]
    assert any(
        "benchmark" in limitation.lower()
        for limitation in result.limitations
    )


def test_rejette_source_contextual():
    source = _source()
    evaluator = FakeRelevanceEvaluator({
        "loi_1": "contextual",
    })

    agent = LegalResearchAgent(
        retriever=FakeRetriever([source]),
        relevance_evaluator=evaluator,
    )

    result = agent.research(_sample_clause())

    assert result.sources == []
    assert any(
        "contextual" in limitation
        for limitation in result.limitations
    )


def test_rejette_source_irrelevant():
    source = _source()
    evaluator = FakeRelevanceEvaluator({
        "loi_1": "irrelevant",
    })

    agent = LegalResearchAgent(
        retriever=FakeRetriever([source]),
        relevance_evaluator=evaluator,
    )

    result = agent.research(_sample_clause())

    assert result.sources == []
    assert any(
        "irrelevant" in limitation
        for limitation in result.limitations
    )


def test_rejette_source_si_evaluation_echoue():
    source = _source()
    evaluator = FakeRelevanceEvaluator(
        failures={"loi_1"},
    )

    agent = LegalResearchAgent(
        retriever=FakeRetriever([source]),
        relevance_evaluator=evaluator,
    )

    result = agent.research(_sample_clause())

    assert result.sources == []
    assert any(
        "evaluation failed" in limitation.lower()
        for limitation in result.limitations
    )


def test_retry_apres_source_non_pertinente():
    irrelevant_source = _source("irrelevant")
    relevant_source = _source("relevant")

    class RetryRetriever:
        top_k = 3

        def __init__(self):
            self.calls = []

        def retrieve(self, query, **kwargs):
            self.calls.append(query)

            if len(self.calls) == 1:
                return [irrelevant_source]

            return [relevant_source]

    retriever = RetryRetriever()

    evaluator = FakeRelevanceEvaluator({
        "irrelevant": "irrelevant",
        "relevant": "directly_relevant",
    })

    agent = LegalResearchAgent(
        retriever=retriever,
        relevance_evaluator=evaluator,
        filter_by_domain=False,
    )

    result = agent.research(_sample_clause())

    assert len(retriever.calls) == 2
    assert result.sources == [relevant_source]
    assert irrelevant_source not in result.sources


def test_toutes_les_sources_rejetees_apres_retry():
    source = _source()

    class SameSourceRetryRetriever:
        top_k = 3

        def __init__(self):
            self.calls = 0

        def retrieve(self, query, **kwargs):
            self.calls += 1
            return [source]

    retriever = SameSourceRetryRetriever()

    evaluator = FakeRelevanceEvaluator({
        "loi_1": "irrelevant",
    })

    agent = LegalResearchAgent(
        retriever=retriever,
        relevance_evaluator=evaluator,
        filter_by_domain=False,
    )

    result = agent.research(_sample_clause())

    assert retriever.calls == 2
    assert result.sources == []
    assert any(
        "validation de pertinence" in limitation
        for limitation in result.limitations
    )

def test_adaptive_retry_francais_resiliation_sans_preavis_et_juridiction_ma():
    """Verify adaptive retry terms, jurisdiction and source deduplication."""

    first_source = _source("source_rejetee")
    new_source = _source("source_nouvelle")

    clause = ClauseInput.from_dict({
        "contract_id": "contract_ma",
        "clause_id": "clause_resiliation",
        "title": "Résiliation du contrat",
        "clause_type": "termination",
        "text": (
            "Le prestataire peut résilier le présent contrat "
            "à tout moment, sans préavis et sans indemnité, "
            "à sa seule discrétion."
        ),
        "risk_level": "HIGH",
        "reason": "Risque de résiliation unilatérale",
        "risk_indicators": ["unilateral_termination"],
        "language": "fr",
        "jurisdiction": "MA",
    })

    class AdaptiveRetryRetriever:
        top_k = 3

        def __init__(self):
            self.calls = []

        def retrieve(self, query, **kwargs):
            self.calls.append({
                "query": query,
                "jurisdiction": kwargs.get("jurisdiction"),
            })

            if len(self.calls) == 1:
                return [first_source]

            # Return the old source again to verify deduplication.
            return [first_source, new_source]

    retriever = AdaptiveRetryRetriever()

    evaluator = FakeRelevanceEvaluator({
        "source_rejetee": "irrelevant",
        "source_nouvelle": "directly_relevant",
    })

    agent = LegalResearchAgent(
        retriever=retriever,
        relevance_evaluator=evaluator,
        filter_by_domain=False,
    )

    result = agent.research(clause)

    assert len(retriever.calls) == 2

    first_call = retriever.calls[0]
    second_call = retriever.calls[1]

    assert first_call["query"] != second_call["query"]

    # The Moroccan jurisdiction must be preserved in both attempts.
    assert first_call["jurisdiction"] == "MA"
    assert second_call["jurisdiction"] == "MA"

    retry_query = second_call["query"].lower()

    # French termination wording must activate adaptive terms.
    assert "resiliation unilaterale" in retry_query
    assert "preavis" in retry_query
    assert "conditions de rupture du contrat" in retry_query

    # The old source must not be evaluated twice.
    assert evaluator.calls.count("source_rejetee") == 1
    assert evaluator.calls.count("source_nouvelle") == 1

    assert result.sources == [new_source]
    assert result.limitations == []


def test_adaptive_retry_s_abstient_si_aucune_source_n_est_pertinente():
    """The agent must abstain when both retrieval attempts fail validation."""

    source = _source("source_non_pertinente")

    class RepeatedSourceRetriever:
        top_k = 3

        def __init__(self):
            self.calls = []

        def retrieve(self, query, **kwargs):
            self.calls.append(query)
            return [source]

    retriever = RepeatedSourceRetriever()

    evaluator = FakeRelevanceEvaluator({
        "source_non_pertinente": "irrelevant",
    })

    agent = LegalResearchAgent(
        retriever=retriever,
        relevance_evaluator=evaluator,
        filter_by_domain=False,
    )

    result = agent.research(_sample_clause())

    assert len(retriever.calls) == 2
    assert retriever.calls[0] != retriever.calls[1]

    # Same source must not be evaluated twice.
    assert evaluator.calls == ["source_non_pertinente"]

    # No unsupported legal conclusion may be returned.
    assert result.sources == []
    assert any(
        "doit s'abstenir" in limitation
        for limitation in result.limitations
    )


def test_quota_error_stops_research_without_adaptive_retry():
    source = _source()
    retriever = FakeRetriever([source])

    class QuotaEvaluator:
        def __init__(self):
            self.calls = []

        def evaluate(self, clause, source):
            self.calls.append(source.source_id)
            raise LLMQuotaExceededError("Gemini quota exceeded")

    evaluator = QuotaEvaluator()

    agent = LegalResearchAgent(
        retriever=retriever,
        relevance_evaluator=evaluator,
    )

    with pytest.raises(LLMQuotaExceededError):
        agent.research(_sample_clause())

    assert len(retriever.calls) == 1
    assert evaluator.calls == ["loi_1"]

@pytest.mark.parametrize(
    "invalid_limit",
    [0, -1, 1.5, True, None],
)
def test_rejects_invalid_max_evaluations_per_attempt(invalid_limit):
    with pytest.raises(ValueError):
        LegalResearchAgent(
            retriever=FakeRetriever([]),
            relevance_evaluator=FakeRelevanceEvaluator(),
            max_evaluations_per_attempt=invalid_limit,
        )


def test_evaluation_limit_is_six_per_attempt_and_twelve_total():
    first_sources = [
        _source(f"first_{index}")
        for index in range(10)
    ]

    retry_sources = [
        _source(f"retry_{index}")
        for index in range(10)
    ]

    class ManySourceRetriever:
        top_k = 10

        def __init__(self):
            self.calls = []

        def retrieve(self, query, **kwargs):
            self.calls.append(query)

            if len(self.calls) == 1:
                return list(first_sources)

            return list(first_sources) + list(retry_sources)

    retriever = ManySourceRetriever()

    evaluator = FakeRelevanceEvaluator({
        source.source_id: "irrelevant"
        for source in first_sources + retry_sources
    })

    agent = LegalResearchAgent(
        retriever=retriever,
        relevance_evaluator=evaluator,
        filter_by_domain=False,
        max_evaluations_per_attempt=6,
    )

    result = agent.research(_sample_clause())

    # The first attempt evaluates only six sources.
    first_attempt_ids = {
        source.source_id
        for source in first_sources[:6]
    }

    # The retry evaluates only six new sources.
    retry_attempt_ids = {
        source.source_id
        for source in retry_sources[:6]
    }

    assert len(retriever.calls) == 2
    assert len(evaluator.calls) == 12

    assert set(evaluator.calls[:6]) == first_attempt_ids
    assert set(evaluator.calls[6:]) == retry_attempt_ids

    assert len(evaluator.calls) <= 12
    assert result.sources == []

    assert any(
        "8 source(s) non évaluée(s)" in limitation
        for limitation in result.limitations
    )


def test_partial_evaluation_is_reported_when_sources_are_accepted():
    sources = [
        _source(f"accepted_{index}")
        for index in range(8)
    ]

    retriever = FakeRetriever(sources)
    retriever.top_k = 8

    evaluator = FakeRelevanceEvaluator()

    agent = LegalResearchAgent(
        retriever=retriever,
        relevance_evaluator=evaluator,
        filter_by_domain=False,
        max_evaluations_per_attempt=6,
    )

    result = agent.research(_sample_clause())

    # Only six sources are evaluated and accepted.
    assert evaluator.calls == [
        f"accepted_{index}"
        for index in range(6)
    ]

    assert result.sources == sources[:6]

    # No adaptive retry is needed because accepted sources exist.
    assert len(retriever.calls) == 1

    # The two unevaluated sources must be explicitly reported.
    assert any(
        "2 source(s) non évaluée(s)" in limitation
        for limitation in result.limitations
    )


def test_unevaluated_sources_are_not_marked_as_rejected():
    sources = [
        _source(f"candidate_{index}")
        for index in range(8)
    ]

    retriever = FakeRetriever(sources)
    retriever.top_k = 8

    evaluator = FakeRelevanceEvaluator({
        f"candidate_{index}": "irrelevant"
        for index in range(8)
    })

    agent = LegalResearchAgent(
        retriever=retriever,
        relevance_evaluator=evaluator,
        filter_by_domain=False,
        max_evaluations_per_attempt=6,
    )

    result = agent.research(_sample_clause())

    assert evaluator.calls == [
        f"candidate_{index}"
        for index in range(6)
    ]

    rejection_limitations = [
        limitation
        for limitation in result.limitations
        if "Sources rejetees apres evaluation" in limitation
    ]

    assert len(rejection_limitations) == 1

    # The rejection report must not claim that candidate_6 or
    # candidate_7 were evaluated and rejected.
    assert "candidate_6" not in rejection_limitations[0]
    assert "candidate_7" not in rejection_limitations[0]

    assert any(
        "2 source(s) non évaluée(s)" in limitation
        for limitation in result.limitations
    )

def test_evaluation_failure_does_not_trigger_adaptive_retry():
    source = _source()

    class CountingRetriever:
        top_k = 3

        def __init__(self):
            self.calls = 0

        def retrieve(self, query, top_k, language=None, jurisdiction=None):
            self.calls += 1
            return [source]

    retriever = CountingRetriever()
    evaluator = FakeRelevanceEvaluator(
        failures={"loi_1"},
    )

    agent = LegalResearchAgent(
        retriever=retriever,
        relevance_evaluator=evaluator,
    )

    result = agent.research(_sample_clause())

    assert result.sources == []
    assert retriever.calls == 1
    assert any(
        "evaluation failed" in limitation.lower()
        for limitation in result.limitations
    )
    assert not any(
        "apres deux tentatives" in limitation.lower()
        for limitation in result.limitations
    )
