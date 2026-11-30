import json

import pytest

from legal_rag.schemas import ClauseAnalysis, ClauseInput, RetrievedSource, SchemaError

CLAUSE_NORA = {
    "contract_id": "contract_001",
    "clause_id": "clause_001",
    "title": "Termination Clause",
    "clause_type": "termination",
    "page": 4,
    "page_end": 4,
    "text": "Either party may terminate this agreement at any time.",
    "risk_level": "HIGH",
    "reason": "Justification du risque detecte",
    "risk_indicators": ["ambiguous_wording", "unbalanced_obligation"],
    "language": "en",
    "jurisdiction": "unknown",
}


def make_source():
    return RetrievedSource(
        source_id="source_001",
        title="Source de test",
        location="Article 1",
        passage="Passage de test.",
        score=0.87,
        source_type="legal_text",
    )


def make_analysis(**overrides):
    base = dict(
        contract_id="contract_001",
        clause_id="clause_001",
        query="Analyse de cette clause",
        status="ok",
        retrieved_sources=[make_source()],
        explanation="Explication de test.",
        suggested_revision="Reformulation de test.",
        changes_explanation="Changements de test.",
        limitations=[],
    )
    base.update(overrides)
    return ClauseAnalysis(**base)


def test_clause_input_valide():
    clause = ClauseInput.from_dict(CLAUSE_NORA)
    assert clause.clause_id == "clause_001"
    assert clause.risk_level == "HIGH"
    assert clause.risk_indicators == ["ambiguous_wording", "unbalanced_obligation"]


def test_clause_input_champ_obligatoire_manquant():
    data = dict(CLAUSE_NORA)
    del data["text"]
    with pytest.raises(SchemaError):
        ClauseInput.from_dict(data)


def test_clause_input_risk_level_invalide():
    with pytest.raises(SchemaError):
        ClauseInput.from_dict({**CLAUSE_NORA, "risk_level": "EXTREME"})


def test_clause_input_ignore_champs_inconnus():
    clause = ClauseInput.from_dict({**CLAUSE_NORA, "champ_futur": 123})
    assert not hasattr(clause, "champ_futur")


def test_analysis_ok_serialisable_en_json():
    data = make_analysis().to_dict()
    json.dumps(data)
    assert data["status"] == "ok"
    assert data["retrieved_sources"][0]["source_id"] == "source_001"
    assert "avis juridique" in data["disclaimer"]


def test_analysis_statut_invalide():
    with pytest.raises(SchemaError):
        make_analysis(status="peut-etre")


def test_analysis_insufficient_sources_avec_sources_interdit():
    with pytest.raises(SchemaError):
        make_analysis(status="insufficient_sources", limitations=["Aucune source."])


def test_analysis_insufficient_sources_exige_limitations():
    with pytest.raises(SchemaError):
        make_analysis(status="insufficient_sources", retrieved_sources=[], limitations=[])


def test_analysis_insufficient_sources_valide():
    analysis = make_analysis(
        status="insufficient_sources",
        retrieved_sources=[],
        limitations=["Aucune source fiable dans la base."],
    )
    assert analysis.to_dict()["retrieved_sources"] == []