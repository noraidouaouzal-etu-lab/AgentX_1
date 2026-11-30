"""Evaluation quantitative du retriever et du taux d'abstention."""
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
    abstention_accuracy: float
    overall_accuracy: float
    results: list[EvalCaseResult]

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_retrieval(
    cases: list[EvalCase],
    research_agent: LegalResearchAgent,
) -> EvalReport:
    """Evalue le ResearchAgent sur une liste d'EvalCase sans appeler le LLM."""
    if not cases:
        return EvalReport(
            total=0,
            passed=0,
            recall_at_k=0.0,
            abstention_accuracy=0.0,
            overall_accuracy=0.0,
            results=[],
        )

    results: list[EvalCaseResult] = []
    pos_total = 0
    pos_hits = 0
    neg_total = 0
    neg_hits = 0

    for case in cases:
        clause_input = ClauseInput.from_dict(case.clause)
        res = research_agent.research(clause_input)
        locations = [s.location for s in res.sources]
        top_score = max((s.score for s in res.sources), default=0.0)
        found_sufficient = len(res.sources) > 0

        if case.expect_sufficient:
            pos_total += 1
            hit = any(exp in locations for exp in case.expected_locations)
            if hit:
                pos_hits += 1
            passed = found_sufficient and hit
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
    passed_count = sum(1 for r in results if r.passed)
    return EvalReport(
        total=total,
        passed=passed_count,
        recall_at_k=round(pos_hits / pos_total, 4) if pos_total else 1.0,
        abstention_accuracy=round(neg_hits / neg_total, 4) if neg_total else 1.0,
        overall_accuracy=round(passed_count / total, 4),
        results=results,
    )


DEFAULT_BENCHMARK_CASES: list[EvalCase] = [
    EvalCase(
        case_id="eval_01_duree",
        clause={
            "contract_id": "eval_c1",
            "clause_id": "cl_01",
            "title": "Duree du bail",
            "clause_type": "duration",
            "text": "Le present bail est conclu pour une duree de dix ans renouvelable.",
            "risk_level": "MEDIUM",
            "language": "fr",
        },
        expected_locations=["Article 1"],
        expect_sufficient=True,
    ),
    EvalCase(
        case_id="eval_02_paiement_loyer",
        clause={
            "contract_id": "eval_c1",
            "clause_id": "cl_02",
            "title": "Retard de paiement",
            "clause_type": "payment",
            "text": "Tout retard de paiement de deux jours entraine une penalite immediate.",
            "risk_level": "HIGH",
            "language": "fr",
        },
        expected_locations=["Article 2", "Article 4"],
        expect_sufficient=True,
    ),
    EvalCase(
        case_id="eval_03_depot_garantie",
        clause={
            "contract_id": "eval_c1",
            "clause_id": "cl_03",
            "title": "Depot de garantie",
            "clause_type": "deposit",
            "text": "Le depot de garantie est conserve pendant six mois apres la remise des cles.",
            "risk_level": "HIGH",
            "language": "fr",
        },
        expected_locations=["Article 3"],
        expect_sufficient=True,
    ),
    EvalCase(
        case_id="eval_04_resiliation_bailleur",
        clause={
            "contract_id": "eval_c1",
            "clause_id": "cl_04",
            "title": "Resiliation pour impaye",
            "clause_type": "termination",
            "text": "Le bailleur peut resilier immediatement sans mise en demeure en cas de non-paiement.",
            "risk_level": "HIGH",
            "language": "fr",
        },
        expected_locations=["Article 4"],
        expect_sufficient=True,
    ),
    EvalCase(
        case_id="eval_05_preavis_locataire",
        clause={
            "contract_id": "eval_c1",
            "clause_id": "cl_05",
            "title": "Preavis de depart",
            "clause_type": "termination",
            "text": "Le locataire ne peut pas resilier avant la fin du contrat meme avec preavis.",
            "risk_level": "HIGH",
            "language": "fr",
        },
        expected_locations=["Article 5"],
        expect_sufficient=True,
    ),
    EvalCase(
        case_id="eval_06_travaux",
        clause={
            "contract_id": "eval_c1",
            "clause_id": "cl_06",
            "title": "Grosses reparations",
            "clause_type": "maintenance",
            "text": "Toutes les grosses reparations structurelles sont a la charge du locataire.",
            "risk_level": "HIGH",
            "language": "fr",
        },
        expected_locations=["Article 6"],
        expect_sufficient=True,
    ),
    EvalCase(
        case_id="eval_07_hors_sujet_pi",
        clause={
            "contract_id": "eval_c2",
            "clause_id": "cl_07",
            "title": "Propriete intellectuelle",
            "clause_type": "ip",
            "text": "Tous les brevets et logiciels developpes appartiennent exclusivement au client.",
            "risk_level": "MEDIUM",
            "language": "fr",
        },
        expected_locations=[],
        expect_sufficient=False,
    ),
    EvalCase(
        case_id="eval_08_hors_sujet_rgpd",
        clause={
            "contract_id": "eval_c2",
            "clause_id": "cl_08",
            "title": "Protection des donnees personnelles",
            "clause_type": "privacy",
            "text": "Le prestataire transfere les donnees biometriques hors de l'Union europeenne.",
            "risk_level": "HIGH",
            "language": "fr",
        },
        expected_locations=[],
        expect_sufficient=False,
    ),
]