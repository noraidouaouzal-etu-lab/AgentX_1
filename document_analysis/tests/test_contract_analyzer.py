
import pytest

from document_analysis.understanding.contract_analyzer import (
    classify_clause_type,
    extract_clauses,
    extract_parties,
    extract_obligations,
)


@pytest.mark.parametrize(
    ("title", "text", "expected"),
    [
        ("Confidentialité", "Les parties s'engagent à garder les informations secrètes.", "confidentiality"),
        ("Prix", "Le client doit payer le montant convenu.", "payment"),
        (
            "Dépôt de garantie",
            "Le locataire verse un dépôt de garantie équivalent à deux mois de loyer.",
            "guarantee",
        ),
        (
            "Loyer mensuel",
            "Le locataire verse un loyer mensuel de 4500 DH.",
            "payment",
        ),
        (
            "Livraison des prestations",
            "Le prestataire doit livrer le service dans un délai de trente jours.",
            "delivery",
        ),
        (
            "Garantie des travaux",
            "Le prestataire garantit les travaux réalisés pendant une année.",
            "guarantee",
        ),
        (
            "Résiliation",
            "Chaque partie peut mettre fin au contrat selon les conditions prévues.",
            "termination",
        ),
        ("Responsabilité", "Chaque partie est responsable des dommages causés.", "liability"),
        ("Résiliation", "Le contrat peut être résilié par notification écrite.", "termination"),
        ("Durée", "Le présent contrat est conclu pour une durée de deux ans.", "duration"),
        ("Force majeure", "Aucune partie ne sera responsable en cas de force majeure.", "force_majeure"),
        ("Litiges", "Tout différend sera soumis à la juridiction compétente.", "dispute_resolution"),
        ("Article 8", "Les parties conviennent de respecter leurs obligations.", "obligations"),
        ("Article 99", "Les parties organisent une réunion chaque mois.", "general"),
    ],
)
def test_clause_classification(title, text, expected):
    assert classify_clause_type(title, text) == expected


def test_clause_type_is_assigned_after_full_text_is_collected():
    pages = [
        {
            "page_number": 1,
            "text": (
                "1. Dispositions générales\n"
                "Les parties s'engagent à garder les informations confidentielles.\n"
                "Le présent engagement reste applicable après la fin du contrat."
            ),
        }
    ]

    clauses = extract_clauses(pages)

    assert len(clauses) == 1
    assert clauses[0]["clause_type"] == "confidentiality"
    assert "informations confidentielles" in clauses[0]["text"]
def test_extract_parties_with_entre_les_parties():
    text = (
        "Entre les parties\n"
        "Mme Salma Exemple, propriétaire fictive, "
        "ci-après « le Bailleur », "
        "et la société Pixel Démo SARL, locataire fictif, "
        "ci-après « le Preneur »."
    )

    parties = extract_parties(text)

    assert len(parties) == 2
    assert parties[0]["name"] == "Mme Salma Exemple"
    assert parties[0]["role"] == "Bailleur"
    assert "Pixel Démo SARL" in parties[1]["name"]
    assert parties[1]["role"] == "Preneur"


def test_extract_obligations_excludes_document_disclaimer():
    text = (
        "AVERTISSEMENT : document fictif. "
        "Ce document ne doit pas être utilisé ni signé comme contrat réel. "
        "Le Preneur doit payer le loyer chaque mois."
    )

    obligations = extract_obligations(text)

    assert len(obligations) == 1
    assert "payer le loyer" in obligations[0]


def test_extract_obligations_keeps_contractual_negative_obligation():
    text = "Le Prestataire ne doit pas divulguer les informations confidentielles."

    obligations = extract_obligations(text)

    assert len(obligations) == 1
    assert "ne doit pas divulguer" in obligations[0]


def test_extract_obligations_detects_payment_obligation():
    text = (
        "Article 3 — Loyer. "
        "Le loyer mensuel est fixé à 8 500 MAD, "
        "payable le premier jour de chaque mois."
    )

    obligations = extract_obligations(text)

    assert len(obligations) == 1
    assert "payable" in obligations[0].lower()

def test_extract_clauses_separates_annexes_from_articles():
    pages = [
        {
            "page_number": 1,
            "text": (
                "Article 22 – ÉLECTION DE DOMICILE\n"
                "Les parties élisent domicile.\n"
                "ANNEXE 1 – CONDITIONS FINANCIÈRES\n"
                "Montant mensuel : 10 000 MAD.\n"
                "ANNEXE 2 – SLA\n"
                "Disponibilité garantie : 99 %.\n"
            ),
        }
    ]

    clauses = extract_clauses(pages)

    article_22 = next(
        clause for clause in clauses
        if clause["title"].startswith("Article 22")
    )

    assert "Les parties élisent domicile." in article_22["text"]
    assert "CONDITIONS FINANCIÈRES" not in article_22["text"]
    assert "Disponibilité garantie" not in article_22["text"]