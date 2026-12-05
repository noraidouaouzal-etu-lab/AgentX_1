
"""Evaluation quantitative du retriever, du filtre de domaine et de l'abstention."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from legal_rag.research_agent import LegalResearchAgent
from legal_rag.schemas import ClauseInput


@dataclass(frozen=True)
class EvalCase:
    """Cas de test pour evaluer la recherche et le filtrage par seuil."""

    case_id: str
    clause: dict
    expected_locations: list[str]
    expect_sufficient: bool = True


@dataclass(frozen=True)
class EvalCaseResult:
    case_id: str
    expect_sufficient: bool
    found_sufficient: bool
    retrieved_locations: list[str]
    top_score: float
    passed: bool


@dataclass(frozen=True)
class EvalReport:
    total: int
    passed: int
    recall_at_k: float
    precision_at_k: float
    abstention_accuracy: float
    overall_accuracy: float
    results: list[EvalCaseResult]

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_retrieval(
    cases: list[EvalCase],
    research_agent: LegalResearchAgent,
) -> EvalReport:
    """Evalue le ResearchAgent sans appeler le LLM."""
    if not cases:
        return EvalReport(
            total=0,
            passed=0,
            recall_at_k=0.0,
            precision_at_k=0.0,
            abstention_accuracy=0.0,
            overall_accuracy=0.0,
            results=[],
        )

    results: list[EvalCaseResult] = []
    positive_recalls: list[float] = []
    positive_precisions: list[float] = []
    neg_total = 0
    neg_hits = 0

    for case in cases:
        clause_input = ClauseInput.from_dict(case.clause)
        res = research_agent.research(clause_input)

        locations = [s.location for s in res.sources]
        top_score = max((s.score for s in res.sources), default=0.0)
        found_sufficient = bool(res.sources)

        if case.expect_sufficient:
            expected = set(case.expected_locations)
            retrieved = set(locations)
            relevant_retrieved = retrieved & expected

            recall = (
                len(relevant_retrieved) / len(expected)
                if expected else 0.0
            )
            precision = (
                len(relevant_retrieved) / len(retrieved)
                if retrieved else 0.0
            )

            positive_recalls.append(recall)
            positive_precisions.append(precision)

            passed = found_sufficient and bool(relevant_retrieved)

        else:
            neg_total += 1
            passed = not found_sufficient
            if passed:
                neg_hits += 1

        results.append(
            EvalCaseResult(
                case_id=case.case_id,
                expect_sufficient=case.expect_sufficient,
                found_sufficient=found_sufficient,
                retrieved_locations=locations,
                top_score=top_score,
                passed=passed,
            )
        )

    total = len(cases)
    passed_count = sum(1 for result in results if result.passed)

    return EvalReport(
        total=total,
        passed=passed_count,
        recall_at_k=(
            round(sum(positive_recalls) / len(positive_recalls), 4)
            if positive_recalls else 1.0
        ),
        precision_at_k=(
            round(sum(positive_precisions) / len(positive_precisions), 4)
            if positive_precisions else 1.0
        ),
        abstention_accuracy=(
            round(neg_hits / neg_total, 4) if neg_total else 1.0
        ),
        overall_accuracy=round(passed_count / total, 4),
        results=results,
    )


DEFAULT_BENCHMARK_CASES: list[EvalCase] = [
    EvalCase(
        case_id="doc_01_force_obligatoire",
        clause={
            "contract_id": "eval_doc",
            "clause_id": "cl_01",
            "text": "Modification unilaterale du contrat sans accord",
            "language": "fr",
            "jurisdiction": "MA",
        },
        expected_locations=["Article 1110", "Article 611", "Article 260"],
        expect_sufficient=True,
    ),
    EvalCase(
        case_id="doc_02_faute_lourde",
        clause={
            "contract_id": "eval_doc",
            "clause_id": "cl_02",
            "text": "Exoneration totale de responsabilite meme en cas de faute lourde ou dol",
            "language": "fr",
            "jurisdiction": "MA",
        },
        expected_locations=["Article 232"],
        expect_sufficient=True,
    ),
    EvalCase(
        case_id="doc_03_clause_penale",
        clause={
            "contract_id": "eval_doc",
            "clause_id": "cl_03",
            "text": "Penalite excessive en cas de retard d execution",
            "language": "fr",
            "jurisdiction": "MA",
        },
        expected_locations=["Article 421", "Article 106", "Article 915"],
        expect_sufficient=True,
    ),
    EvalCase(
        case_id="doc_04_ambiguite",
        clause={
            "contract_id": "eval_doc",
            "clause_id": "cl_04",
            "text": "Interpretation dune clause ambigue ou obscure",
            "language": "fr",
            "jurisdiction": "MA",
        },
        expected_locations=["Article 464", "Article 465"],
        expect_sufficient=True,
    ),
    EvalCase(
        case_id="doc_05_resiliation",
        clause={
            "contract_id": "eval_doc",
            "clause_id": "cl_05",
            "title": "Resiliation pour non-paiement",
            "clause_type": "termination",
            "text": (
                "En cas de retard de paiement du loyer, le bailleur peut resilier "
                "immediatement le contrat sans preavis ni mise en demeure."
            ),
            "risk_level": "HIGH",
            "reason": "Resiliation immediate sans mise en demeure ni delai",
            "risk_indicators": ["unbalanced_obligation", "missing_notice_period"],
            "language": "fr",
            "jurisdiction": "MA",
        },
        expected_locations=["Article 397", "Article 796", "Article 645"],
        expect_sufficient=True,
    ),
    EvalCase(
        case_id="doc_06_hors_sujet_rgpd",
        clause={
            "contract_id": "eval_doc",
            "clause_id": "cl_06",
            "text": "Transfert de donnees biometriques RGPD hors Union europeenne",
            "language": "fr",
            "jurisdiction": "MA",
        },
        expected_locations=[],
        expect_sufficient=False,
    ),
    EvalCase(
        case_id="doc_07_hors_sujet_brevets",
        clause={
            "contract_id": "eval_doc",
            "clause_id": "cl_07",
            "text": "Cession de brevets logiciels et propriete intellectuelle SaaS cloud",
            "language": "fr",
            "jurisdiction": "MA",
        },
        expected_locations=[],
        expect_sufficient=False,
    ),
    EvalCase(
        case_id="doc_08_juridiction_non_couverte_fr",
        clause={
            "contract_id": "eval_doc",
            "clause_id": "cl_08",
            "text": "Penalites de retard et indemnite forfaitaire de 40 euros",
            "language": "fr",
            "jurisdiction": "FR",
        },
        expected_locations=[],
        expect_sufficient=False,
    ),
]
