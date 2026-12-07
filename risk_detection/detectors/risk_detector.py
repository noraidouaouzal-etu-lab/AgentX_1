
"""Detect potential contractual risks using French and English patterns.

This module performs preliminary textual screening, not legal advice.
"""
from __future__ import annotations

import re
import unicodedata


RISK_PATTERNS = {
    "ambiguous_wording": [
        r"\bas soon as possible\b",
        r"\breasonable time\b",
        r"\bat its discretion\b",
        r"\bif necessary\b",
        r"\bsi necessaire\b",
        r"\bdans un delai raisonnable\b",
        r"\ble plus tot possible\b",
        r"\bdans les meilleurs delais\b",
        r"\bdans un delai convenable\b",
        r"\bsous reserve des dispositions legales\b",
        r"\bdans les conditions et delais prevus par la loi\b",
        r"\bselon les conditions legales\b",
    ],

    "unilateral_termination": [
        r"\bone party may terminate\b",
        r"\bcompany may terminate\b",
        r"\bthe supplier may terminate\b",
        r"\bune partie peut resilier\b",
        r"\ble fournisseur peut resilier\b",
        r"\ble bailleur peut resilier\b",
        r"\ble locataire peut resilier\b",
        r"\bprestataire peut resilier\b",
        r"\bprestataire peut mettre fin\b",
        r"\bpeut resilier le contrat\b",
        r"\bpeut mettre fin au contrat\b",
        r"\bpeut resilier immediatement\b",
        r"\bresilier immediatement le contrat\b",
    ],

    "unlimited_liability": [
        r"\bunlimited liability\b",
        r"\bwithout limitation of liability\b",
        r"\bresponsabilite illimitee\b",
        r"\bresponsabilite sans limite\b",
        r"\bne pourra etre tenu responsable d['']aucun dommage\b",
        r"\bne sera pas responsable d['']aucun dommage\b",
        r"\bmeme en cas de faute lourde\b",
        r"\bmeme en cas de dol\b",
        r"\bexclusion totale de responsabilite\b",
        r"\bsans limite de montant\b",
        r"\bsans plafond de responsabilite\b",
        r"\bresponsable de toute divulgation\b",
    ],

    # Broad waivers of claims or remedies.
    "general_waiver_of_claims": [
        r"\brenonce(?:r)? a toute reclamation\b",
        r"\brenonce(?:r)? a toutes reclamations\b",
        r"\brenonce(?:r)? a tout recours\b",
        r"\brenonce(?:r)? a toute action\b",
        r"\brenonce(?:r)? a toute demande\b",
        r"\bwaives? all claims\b",
        r"\bwaives? any and all claims\b",
        r"\bwaiver of all claims\b",
        r"\bno right to claim any damages\b",
    ],

    "unbalanced_penalty": [
        r"\bexcessive penalties?\b",
        r"\bdisproportionate penalties?\b",
        r"\bunilateral penalties?\b",
        r"\bpenalites? excessives?\b",
        r"\bpenalites? disproportionnees?\b",
        r"\bpenalites? abusives?\b",
        r"\bpenalites? unilaterales?\b",
        r"\bpenalty without limitation\b",
        r"\bpenalite forfaitaire de [\d\s.,]+\s*(?:mad|dh|eur)\s*par jour\b",
        r"\bpenalite de [\d\s.,]+\s*(?:mad|dh|eur)\s*par jour\b",
        r"\bquel que soit le montant du prejudice\b",
        r"\bsans rapport avec le prejudice\b",
        r"\bpayer automatiquement [\d\s.,]+\s*(?:mad|dh|eur)\s*pour chaque incident\b",
        r"\b(?:indemnite|penalite) forfaitaire de [\d\s.,]+\s*(?:mad|dh|eur)\s*pour chaque incident\b",
        r"\bsans evaluation du prejudice\b",
        r"\bsans evaluer le prejudice\b",
    ],

    "missing_termination_conditions": [
        r"\bterminate at any time\b",
        r"\bresilier a tout moment\b",
        r"\bmettre fin au contrat a tout moment\b",
        r"\bsans delai de preavis\b",
        r"\bsans notification\b",
        r"\bsans justification\b",
        r"\bsans mise en demeure\b",
        r"\bsans delai de regularisation\b",
        r"\bsans procedure\b",
    ],

    "unilateral_modification": [
        r"\bmodifier seul(?:e)?\b",
        r"\bmodifier unilateralement\b",
        r"\bmodification unilaterale\b",
        r"\bsans obtenir l['']accord prealable\b",
        r"\bsans accord prealable\b",
        r"\bmay unilaterally modify\b",
    ],

    "vague_termination_procedure": [
        r"\bresiliation s'effectue dans les conditions\b",
        r"\bresiliation dans les conditions et delais prevus par la loi\b",
        r"\btermination under applicable legal conditions\b",
    ],
}


def normalize_text(text: str) -> str:
    """Normalize accents and case for robust French/English matching."""
    text = str(text or "").lower()
    text = unicodedata.normalize("NFKD", text)

    return "".join(
        char
        for char in text
        if not unicodedata.combining(char)
    )


def matches_any(text: str, patterns: list[str]) -> bool:
    """Return True if at least one pattern matches."""
    return any(
        re.search(pattern, text, re.IGNORECASE)
        for pattern in patterns
    )


def detect_clause_risks(clause: dict) -> dict:
    """
    Detect potential textual risk indicators.

    Results are preliminary indicators, not legal conclusions.
    """
    text = clause.get("text", "")
    title = clause.get("title", "")
    content = normalize_text(f"{title} {text}")

    detected_indicators = []

    # Standard pattern-based indicators.
    for indicator, patterns in RISK_PATTERNS.items():
        if matches_any(content, patterns):
            detected_indicators.append(indicator)

    # Deposit: flag for review only when no explicit return deadline exists.
    has_deposit = matches_any(content, [
        r"\bdepot de garantie\b",
        r"\bcaution\b",
        r"\bsecurity deposit\b",
    ])

    has_return_deadline = matches_any(content, [
        r"\bdans un delai de \d+\s*(?:jours?|mois)\b",
        r"\bsous \d+\s*(?:jours?|mois)\b",
        r"\bau plus tard dans \d+\s*(?:jours?|mois)\b",
        r"\bwithin \d+\s*(?:days?|months?)\b",
        r"\bno later than \d+\s*(?:days?|months?)\b",
    ])

    if has_deposit and not has_return_deadline:
        detected_indicators.append("missing_deposit_return_deadline")

    # Charges: flag generic allocation when no specific charges are identified.
    has_generic_charges = matches_any(content, [
        r"\bcharges locatives sont a la charge\b",
        r"\bcharges sont a la charge\b",
        r"\bcharges diverses a la charge\b",
    ])

    has_specific_charges = matches_any(content, [
        r"\beau\b",
        r"\belectricite\b",
        r"\bgaz\b",
        r"\btelephone\b",
        r"\binternet\b",
        r"\bentretien\b",
        r"\btaxes?\b",
        r"\bwater\b",
        r"\belectricity\b",
        r"\bmaintenance\b",
    ])

    if has_generic_charges and not has_specific_charges:
        detected_indicators.append("vague_charge_allocation")

    # Tacit renewal is not automatically risky.
    # Flag it for review only when no notice or termination details are given.
    has_tacit_renewal = matches_any(content, [
        r"\btacite reconduction\b",
        r"\brenouvelable par tacite reconduction\b",
        r"\bautomatically renew(?:ed|al)?\b",
    ])

    has_notice_details = matches_any(content, [
        r"\bpreavis\b",
        r"\bnotification\b",
        r"\bnotifier\b",
        r"\bavant l'echeance\b",
        r"\bavant la date d'expiration\b",
        r"\b\d+\s*(?:jours?|mois)\s*(?:avant|de preavis)\b",
        r"\bnotice period\b",
        r"\b\d+\s*(?:days?|months?) notice\b",
    ])

    if has_tacit_renewal and not has_notice_details:
        detected_indicators.append("ambiguous_renewal_terms")

    return {
        "contract_id": clause.get("contract_id", "unknown"),
        "clause_id": clause.get("clause_id", "unknown"),
        "title": title,
        "page": clause.get("page"),
        "risk_indicators": detected_indicators,
        "has_potential_risk": bool(detected_indicators),
    }


def detect_contract_risks(clauses: list) -> list:
    """Detect potential risks in all clauses of a contract."""
    return [
        detect_clause_risks(clause)
        for clause in clauses
    ]
