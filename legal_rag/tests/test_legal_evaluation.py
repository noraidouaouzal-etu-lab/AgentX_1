
from legal_rag.evaluation import EvalCase, evaluate_retrieval
from legal_rag.research_agent import (
    LegalResearchAgent,
    RelevanceAssessment,
)
from legal_rag.schemas import RetrievedSource


class FakeRetrieverByKeyword:
    def retrieve(self, query: str, **kwargs) -> list[RetrievedSource]:
        if "loyer" in query.lower():
            return [
                RetrievedSource(
                    source_id="loi",
                    title="Loi",
                    location="Article 4",
                    passage="Passage loyer.",
                    score=0.82,
                    source_type="legal_text",
                )
            ]
        return []


class FakeRelevanceEvaluator:
    def evaluate(self, clause, source):
        return RelevanceAssessment(
            relevance="directly_relevant",
            evidence=source.passage,
            reason="Source is relevant to the clause.",
        )


def test_evaluate_retrieval_calcule_metriques():
    agent = LegalResearchAgent(
        retriever=FakeRetrieverByKeyword(),
        relevance_evaluator=FakeRelevanceEvaluator(),
    )

    cases = [
        EvalCase(
            case_id="c1",
            clause={
                "contract_id": "ct1",
                "clause_id": "1",
                "text": "Non-paiement du loyer.",
            },
            expected_locations=["Article 4"],
            expect_sufficient=True,
        ),
        EvalCase(
            case_id="c2",
            clause={
                "contract_id": "ct1",
                "clause_id": "2",
                "text": "Clause sur les brevets logiciels.",
            },
            expected_locations=[],
            expect_sufficient=False,
        ),
    ]

    report = evaluate_retrieval(cases, agent)

    assert report.passed == 2
    assert report.recall_at_k == 1.0
    assert report.abstention_accuracy == 1.0
    assert report.overall_accuracy == 1.0
    assert report.precision_at_k == 1.0


def test_evaluate_retrieval_liste_vide():
    agent = LegalResearchAgent(
        retriever=FakeRetrieverByKeyword(),
        relevance_evaluator=FakeRelevanceEvaluator(),
    )

    report = evaluate_retrieval([], agent)

    assert report.total == 0
    assert report.overall_accuracy == 0.0
    assert report.precision_at_k == 0.0
