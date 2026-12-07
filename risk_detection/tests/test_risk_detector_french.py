
from risk_detection.detectors.risk_detector import detect_clause_risks
from risk_detection.evaluation.risk_evaluator import evaluate_clause_risk


def analyze(text):
    detected = detect_clause_risks({
        "contract_id": "test",
        "clause_id": "test_clause",
        "title": "Test",
        "text": text,
    })
    return evaluate_clause_risk({
        **detected,
        "text": text,
    })


def test_unilateral_modification_is_detected():
    result = analyze(
        "Le Prestataire peut modifier seul le périmètre, "
        "les délais et le prix sans accord préalable du Client."
    )
    assert "unilateral_modification" in result["risk_indicators"]


def test_unlimited_liability_exclusion_is_detected():
    result = analyze(
        "Le Prestataire ne pourra être tenu responsable "
        "d'aucun dommage, même en cas de faute lourde ou de dol."
    )
    assert "unlimited_liability" in result["risk_indicators"]


def test_excessive_daily_penalty_is_detected():
    result = analyze(
        "Une pénalité forfaitaire de 25 000 MAD par jour "
        "sera due quel que soit le montant du préjudice."
    )
    assert "unbalanced_penalty" in result["risk_indicators"]


def test_unilateral_termination_is_detected():
    result = analyze(
        "Le Prestataire peut résilier immédiatement le contrat "
        "à tout moment, sans notification ni préavis."
    )
    assert "unilateral_termination" in result["risk_indicators"]
    assert "missing_termination_conditions" in result["risk_indicators"]


def test_normal_clause_has_no_risk():
    result = analyze(
        "Les parties organisent une réunion de suivi chaque mois."
    )
    assert result["risk_indicators"] == []
    assert result["risk_level"] == "LOW"
