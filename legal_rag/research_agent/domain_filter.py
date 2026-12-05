"""Filtrage par domaine d'application juridique entre une clause et une source."""
from __future__ import annotations

import re

from legal_rag.schemas import ClauseInput, RetrievedSource

# Domaines speciaux du D.O.C. qui ne doivent pas etre appliques hors de leur contexte.
SPECIAL_SOURCE_DOMAINS: dict[str, tuple[str, ...]] = {
    "real_estate_sale": (
        "vente d'immeuble",
        "en l'etat futur d'achevement",
        "etat futur d'achevement",
        "travaux de construction",
        "article 618-",
        "promoteur",
        "acquereur",
    ),
    "pledge_collateral": (
        "nantissement",
        "du gage",
        "le gage",
        "creancier gagiste",
        "chose donnee en gage",
    ),
    "suretyship": (
        "cautionnement",
        "de la caution",
        "la caution",
        "fidejusseur",
    ),
    "lease": (
        "louage de choses",
        "bailleur",
        "preneur",
        "loyer",
        "sous-location",
    ),
    "loan": (
        "pret a usage",
        "commodat",
        "emprunteur",
        "chose pretee",
    ),
}

CLAUSE_DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "real_estate_sale": ("immeuble", "construction", "vefa", "promoteur", "foncier"),
    "pledge_collateral": ("gage", "nantissement", "garantie reelle"),
    "suretyship": ("caution", "cautionnement", "garant"),
    "lease": ("bail", "loyer", "locataire", "bailleur", "preneur", "location"),
    "loan": ("pret", "emprunt", "emprunteur"),
}


def _normalize(text: str) -> str:
    lowered = text.lower()
    for src, dst in (
        ("é", "e"),
        ("è", "e"),
        ("ê", "e"),
        ("à", "a"),
        ("â", "a"),
        ("î", "i"),
        ("ï", "i"),
        ("ô", "o"),
        ("ù", "u"),
        ("û", "u"),
        ("ç", "c"),
        ("’", "'"),
    ):
        lowered = lowered.replace(src, dst)
    return lowered


def detect_source_special_domains(source: RetrievedSource) -> set[str]:
    """Identifie si une source releve d'un regime juridique special."""
    haystack = _normalize(f"{source.title} {source.location} {source.passage}")
    found: set[str] = set()
    for domain, markers in SPECIAL_SOURCE_DOMAINS.items():
        if any(m in haystack for m in markers):
            found.add(domain)
    return found


def detect_clause_domains(clause: ClauseInput) -> set[str]:
    """Identifie les domaines speciaux explicitement presents dans la clause."""
    haystack = _normalize(f"{clause.title} {clause.clause_type} {clause.text}")
    found: set[str] = set()
    for domain, markers in CLAUSE_DOMAIN_KEYWORDS.items():
        if any(re.search(rf"\b{re.escape(m)}\b", haystack) for m in markers):
            found.add(domain)
    return found


def is_source_domain_compatible(
    clause: ClauseInput,
    source: RetrievedSource,
) -> tuple[bool, str | None]:
    """Verifie si le champ d'application de la source est compatible avec la clause.

    Retourne (True, None) si compatible, ou (False, raison) si la source releve
    d'un regime special etranger a la clause analysee.
    """
    source_domains = detect_source_special_domains(source)
    if not source_domains:
        return True, None

    clause_domains = detect_clause_domains(clause)
    if source_domains & clause_domains:
        return True, None

    domains_str = ", ".join(sorted(source_domains))
    return (
        False,
        f"Source '{source.location}' ecartee : regime special ({domains_str}) non applicable a cette clause.",
    )