import re
import uuid

from document_analysis.schemas.contract_schema import ContractAnalysis

import unicodedata


CLAUSE_TYPE_PATTERNS = {
    "confidentiality": [
        r"\bconfidentialite\b", r"\bsecret professionnel\b",
        r"\bnon divulgation\b", r"\bdivulguer\b",
        r"\bconfidential information\b", r"\bnon disclosure\b",
        r"\bnda\b",
        r"Ø§Ù„Ø³Ø±ÙŠØ©", r"Ø³Ø±ÙŠØ© Ø§Ù„Ù…Ø¹Ù„ÙˆÙ…Ø§Øª", r"Ø¹Ø¯Ù… Ø§Ù„Ø¥ÙØ´Ø§Ø¡",
        r"\binformations confidentielles\b",
        r"\binformation confidentielle\b",
        r"\bconfidential information\b",
    ],
    "data_protection": [
        r"\bdonnees personnelles\b", r"\bprotection des donnees\b",
        r"\btraitement des donnees\b", r"\bdata protection\b",
        r"\bpersonal data\b", r"\bprivacy\b",
        r"Ø§Ù„Ù…Ø¹Ø·ÙŠØ§Øª Ø§Ù„Ø´Ø®ØµÙŠØ©", r"Ø­Ù…Ø§ÙŠØ© Ø§Ù„Ø¨ÙŠØ§Ù†Ø§Øª",
    ],
    "intellectual_property": [
        r"\bpropriete intellectuelle\b", r"\bdroits d'auteur\b",
        r"\bmarque\b", r"\bbrevet\b", r"\blicence\b",
        r"\bintellectual property\b", r"\bcopyright\b",
        r"Ø§Ù„Ù…Ù„ÙƒÙŠØ© Ø§Ù„ÙÙƒØ±ÙŠØ©", r"Ø­Ù‚ÙˆÙ‚ Ø§Ù„Ù…Ø¤Ù„Ù",
    ],
    "termination": [
        r"\bresiliation\b", r"\bresilier\b", r"\bresolution du contrat\b",
        r"\brupture du contrat\b", r"\bmettre fin au contrat\b",
        r"\btermination\b", r"\bterminate\b", r"\bexpiration\b",
        r"ÙØ³Ø® Ø§Ù„Ø¹Ù‚Ø¯", r"Ø¥Ù†Ù‡Ø§Ø¡ Ø§Ù„Ø¹Ù‚Ø¯", r"Ø§Ù†ØªÙ‡Ø§Ø¡ Ø§Ù„Ø¹Ù‚Ø¯",
    ],
    "duration": [
        r"\bduree du contrat\b", r"\bduree\b", r"\bprise d'effet\b",
        r"\bdate d'effet\b", r"\brenouvellement\b",
        r"\bterm of agreement\b", r"\beffective date\b",
        r"Ù…Ø¯Ø© Ø§Ù„Ø¹Ù‚Ø¯", r"ØªØ¬Ø¯ÙŠØ¯ Ø§Ù„Ø¹Ù‚Ø¯",
    ],
    "payment": [
        r"\bmodalites de paiement\b", r"\bconditions de paiement\b",
        r"\bprix\b", r"\bremuneration\b", r"\bfacturation\b",
        r"\becheance\b", r"\breglement\b", r"\bversement\b",
        r"\bpayment\b", r"\bfee\b", r"\binvoice\b",
        r"\bmontant\b", r"Ø§Ù„Ø£Ø¯Ø§Ø¡", r"Ø§Ù„Ø¯ÙØ¹", r"Ø§Ù„Ø«Ù…Ù†", r"Ø§Ù„Ù…Ù‚Ø§Ø¨Ù„ Ø§Ù„Ù…Ø§Ù„ÙŠ",
        r"\bloyer\b", r"\bcharges locatives\b",
        r"\bquittance\b", r"\bmensualite\b",
        r"\bmensuel\b", r"\bprix de location\b",
    ],
    "force_majeure": [
        r"\bforce majeure\b",
        r"\bcas fortuit\b",
        r"\bcirconstances exceptionnelles\b",
        r"Ø§Ù„Ù‚ÙˆØ© Ø§Ù„Ù‚Ø§Ù‡Ø±Ø©",
        r"Ø§Ù„Ø­Ø§Ø¯Ø« Ø§Ù„ÙØ¬Ø§Ø¦ÙŠ",
    ],
    "liability": [
        r"\bresponsabilite\b", r"\bresponsable\b",
        r"\bdommages et interets\b", r"\bindemnisation\b",
        r"\blimitation de responsabilite\b", r"\bliability\b",
        r"\bindemnity\b", r"\bdamages\b",
        r"Ø§Ù„Ù…Ø³Ø¤ÙˆÙ„ÙŠØ©", r"Ø§Ù„ØªØ¹ÙˆÙŠØ¶", r"Ø§Ù„Ø£Ø¶Ø±Ø§Ø±",
    ],
    "penalties": [
        r"\bpenalite\b", r"\bpenalites\b", r"\bclause penale\b",
        r"\bretard de paiement\b", r"\bpenalty\b",
        r"\blate payment\b", r"Ø§Ù„ØºØ±Ø§Ù…Ø©", r"ØºØ±Ø§Ù…Ø§Øª Ø§Ù„ØªØ£Ø®ÙŠØ±",
    ],

    "dispute_resolution": [
        r"\blitige\b", r"\breglement des differends\b",
        r"\bresolution des conflits\b", r"\bmediation\b",
        r"\barbitrage\b", r"\bjuridiction competente\b",
        r"\bdispute resolution\b", r"\bgoverning law\b",
        r"Ø§Ù„Ù†Ø²Ø§Ø¹Ø§Øª", r"ØªØ³ÙˆÙŠØ© Ø§Ù„Ù…Ù†Ø§Ø²Ø¹Ø§Øª", r"Ø§Ù„ØªØ­ÙƒÙŠÙ…",
        r"Ø§Ù„Ù…Ø­ÙƒÙ…Ø© Ø§Ù„Ù…Ø®ØªØµØ©",
        r"\blitiges?\b",
        r"\btribunal competent\b",
        r"\btribunal saisi\b",
        r"\breglement amiable\b",
    ],
    "governing_law": [
        r"\bloi applicable\b", r"\bdroit applicable\b",
        r"\blegislation applicable\b", r"\bapplicable law\b",
        r"Ø§Ù„Ù‚Ø§Ù†ÙˆÙ† Ø§Ù„ÙˆØ§Ø¬Ø¨ Ø§Ù„ØªØ·Ø¨ÙŠÙ‚", r"Ø§Ù„ØªØ´Ø±ÙŠØ¹ Ø§Ù„Ù…Ø·Ø¨Ù‚",
    ],
    "delivery": [
        r"\blivraison\b", r"\breception des travaux\b",
        r"\bdelai de livraison\b", r"\bremise des livrables\b",
        r"\bdelivery\b", r"\bdeliverables\b",
        r"Ø§Ù„ØªØ³Ù„ÙŠÙ…", r"Ø§Ø³ØªÙ„Ø§Ù… Ø§Ù„Ø£Ø´ØºØ§Ù„",
        r"\blivrer\b",
        r"\blivre\b",
        r"\bprestations a realiser\b",
        r"\bexecution des prestations\b",
    ],
    "obligations": [
        r"\bobligations des parties\b", r"\bengagements des parties\b",
        r"\bobligations\b", r"\bengagements\b",
        r"\bduties\b", r"\bresponsibilities of the parties\b",
        r"Ø§Ù„ØªØ²Ø§Ù…Ø§Øª Ø§Ù„Ø£Ø·Ø±Ø§Ù", r"Ø§Ù„Ø§Ù„ØªØ²Ø§Ù…Ø§Øª",
    ],
    "guarantee": [
        r"\bgarantie\b", r"\bcaution\b",
        r"\bdepot de garantie\b", r"\bwarranty\b",
        r"\bsecurity deposit\b",
        r"Ø§Ù„Ø¶Ù…Ø§Ù†", r"Ø§Ù„ÙˆØ¯ÙŠØ¹Ø©",
    ],
    "insurance": [
        r"\bassurance\b", r"\bpolice d'assurance\b",
        r"\binsurance\b", r"Ø§Ù„ØªØ£Ù…ÙŠÙ†",
    ],
    "subletting": [
       r"\bsous-location\b",
       r"\bsous location\b",
       r"\bsous-louer\b",
       r"\bcession du bail\b",
       r"\bsubletting\b",
       r"\bsublease\b",
],
    "subcontracting": [
        r"\bsous-traitance\b", r"\bsous traitance\b",
        r"\bsous-traitant\b", r"\bsubcontracting\b",
        r"\bsubcontractor\b", r"Ø§Ù„Ù…Ù†Ø§ÙˆÙ„Ø©", r"Ø§Ù„Ù…Ù‚Ø§ÙˆÙ„Ø© Ù…Ù† Ø§Ù„Ø¨Ø§Ø·Ù†",
    ],
    "notices": [
        r"\bnotification\b", r"\bnotifications\b",
        r"\bnotification ecrite\b", r"\bnotices\b",
        r"\bcorrespondance\b", r"Ø§Ù„Ø¥Ø´Ø¹Ø§Ø±", r"Ø§Ù„ØªØ¨Ù„ÙŠØº",
    ],
}


def _normalize_clause_text(text: str) -> str:
    """Normalize accents and case without changing the original clause."""
    text = str(text or "").lower()
    text = unicodedata.normalize("NFKD", text)
    return "".join(
        char for char in text
        if not unicodedata.combining(char)
    )



def classify_clause_type(title: str, text: str) -> str:
    """
    Classify a contract clause using title priorities
    and weighted textual evidence.
    """
    normalized_title = _normalize_clause_text(title or "")
    normalized_text = _normalize_clause_text(text or "")

    # --------------------------------------------------
    # 1. Clear legal-title priorities
    # --------------------------------------------------

    # Applicable law and dispute resolution
    if (
        "loi applicable" in normalized_title
        and any(
            term in normalized_title
            for term in ["litige", "reglement", "differend"]
        )
    ):
        return "dispute_resolution"

    if "reglement des litiges" in normalized_title:
        return "dispute_resolution"

    if "reglement des differends" in normalized_title:
        return "dispute_resolution"

    # Liability cap / plafond de responsabilité
    if (
        "plafond" in normalized_title
        and any(
            term in normalized_text
            for term in [
                "responsabilite",
                "responsabilite totale",
                "limitee a",
                "dommages et interets",
            ]
        )
    ):
        return "liability"

    # Reception / acceptance of deliverables
    if (
        "reception" in normalized_title
        and any(
            term in normalized_text
            for term in [
                "acceptation tacite",
                "proces verbal de reception",
                "reception expresse",
                "delai de recette",
                "livrables",
            ]
        )
    ):
        return "delivery"

    # Payment deadline
    if any(
        term in normalized_title
        for term in [
            "delai de paiement",
            "conditions de paiement",
            "modalites de paiement",
        ]
    ):
        return "payment"

    # Renewal and duration
    if (
        "renouvelable" in normalized_title
        or "renouvellement" in normalized_title
    ):
        return "duration"

    # --------------------------------------------------
    # 2. Weighted textual scoring
    # --------------------------------------------------

    scores = {}

    for clause_type, patterns in CLAUSE_TYPE_PATTERNS.items():
        title_matches = sum(
            bool(re.search(pattern, normalized_title, re.IGNORECASE))
            for pattern in patterns
        )

        text_matches = sum(
            bool(re.search(pattern, normalized_text, re.IGNORECASE))
            for pattern in patterns
        )

        # Titles are more important than incidental body words.
        scores[clause_type] = (title_matches * 5) + text_matches

    if not scores:
        return "general"

    best_type = max(scores, key=scores.get)

    if scores[best_type] == 0:
        return "general"

    return best_type



def detect_language(text: str) -> str:
    """Basic language detection using common words."""
    lower_text = text.lower()

    french_words = ["le ", "la ", "les ", "de ", "et ", "contrat", "entre "]
    english_words = ["the ", "and ", "agreement", "between ", "shall "]

    fr_score = sum(word in lower_text for word in french_words)
    en_score = sum(word in lower_text for word in english_words)

    if fr_score > en_score:
        return "fr"
    if en_score > fr_score:
        return "en"

    return "unknown"




def extract_parties(text: str) -> list:
    """
    Extract contract parties and their declared roles from French
    and English contract introductions.
    """
    if not text:
        return []

    parties = []

    role_pattern = re.compile(
        r"""ci-apr[eè]s\s*
        (?:d[eé]nomm[eé](?:e)?|d[eé]sign[eé](?:e)?)?\s*
        [«"']
        (?:(?:le|la|les|l['’])\s*)?
        (?P<role>[^»"']+?)
        \s*[»"']""",
        re.IGNORECASE | re.VERBOSE,
    )

    details_pattern = re.compile(
        r"""(?:,\s*|\s+)
        (?:
            CIN\b
            | C\.?N\.?I\.?\b
            | demeurant\b
            | domicili[eé](?:e)?\b
            | ayant\s+son\s+si[eè]ge\b
            | immatricul[eé](?:e)?\b
            | titulaire\b
            | repr[eé]sent[eé](?:e)?\s+par\b
            | propri[eé]taire\b
            | locataire\b
            | preneur\b
            | bailleur\b
        )""",
        re.IGNORECASE | re.VERBOSE,
    )


    # Limit party extraction to the introductory section.
    # Collective references later in the contract are not parties.
    preamble_match = re.search(
        r"\bPR[ÉE]AMBULE\b",
        text,
        re.IGNORECASE,
    )
    intro_text = text[:preamble_match.start()] if preamble_match else text

    role_matches = list(role_pattern.finditer(intro_text))

    if role_matches:
        for index, match in enumerate(role_matches):
            role = re.sub(
                r"^\s*(?:le|la|les|l['’])\s*",
                "",
                match.group("role"),
                flags=re.IGNORECASE,
            ).strip()

            if role.casefold() in {"partie", "parties"}:
                continue

            previous_end = (
                role_matches[index - 1].end()
                if index > 0
                else 0
            )
            segment = intro_text[previous_end:match.start()]

            if index == 0:
                intro_match = re.search(
                    r"\bEntre\s+les\s+(?:soussign[eé]s?|parties)\b",
                    segment,
                    re.IGNORECASE,
                )
                if not intro_match:
                    continue
                segment = segment[intro_match.end():]

            segment = re.sub(
                r"^\s*(?:(?:D['’]UNE|D['’]AUTRE)\s+PART\s*,?\s*)?(?:ET\s+)?",
                "",
                segment,
                count=1,
                flags=re.IGNORECASE,
            )

            segment = re.sub(r"\s+", " ", segment).strip(" \t\r\n,;")

            details_match = details_pattern.search(segment)
            if details_match:
                segment = segment[:details_match.start()]

            name = segment.strip(" \t\r\n,;.")


            name = re.sub(
               r"^\s*(?:(?:D['’]UNE|D['’]AUTRE)\s+PART\s*,?\s*)?(?:ET\s+)?",
               "",
               name,
               flags=re.IGNORECASE,
            ).strip(" ,;:-")

            if name and role:
                parties.append({
                    "name": name,
                    "role": role,
                })

        if parties:
            return parties


    # Backward compatibility with the previous Prestataire / Client format.
    legacy_patterns = [
        (
            r"Le Prestataire\s*\n(.*?)(?=\nLe Client\b)",
            "provider",
        ),
        (
            r"Le Client\s*\n(.*?)(?=\n\d+\.\s|$)",
            "client",
        ),
    ]

    for pattern, role in legacy_patterns:
        match = re.search(
            pattern,
            text,
            re.IGNORECASE | re.DOTALL,
        )

        if match:
            lines = [
                line.strip()
                for line in match.group(1).splitlines()
                if line.strip()
            ]

            if lines:
                parties.append({
                    "name": lines[0],
                    "role": role,
                })

    if parties:
        return parties

    # Generic fallback when explicit role declarations are unavailable.
    generic_patterns = [
        r"between\s+(.+?)\s+and\s+(.+?)(?:,|\n|\.|$)",
        r"entre\s+(.+?)\s+et\s+(.+?)(?:\s+pour\b|,|\n|\.|$)",
    ]

    for pattern in generic_patterns:
        match = re.search(
            pattern,
            text,
            re.IGNORECASE | re.DOTALL,
        )

        if match:
            return [
                {
                    "name": match.group(1).strip(),
                    "role": "first_party",
                },
                {
                    "name": match.group(2).strip(),
                    "role": "second_party",
                },
            ]

    return parties





def extract_dates(pages: list) -> list:
    """Extract dates and infer their type from nearby contractual context."""
    dates = []

    french_months = (
        r"janvier|février|fevrier|fÃ©vrier|mars|avril|mai|juin|"
        r"juillet|août|aout|aoÃ»t|septembre|octobre|novembre|"
        r"décembre|decembre|dÃ©cembre"
    )

    english_months = (
        r"January|February|March|April|May|June|July|August|"
        r"September|October|November|December"
    )

    date_pattern = (
        r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"
        r"|\b\d{4}-\d{2}-\d{2}\b"
        r"|\b(?:1er|\d{1,2})\s+(?:" + french_months + r")\s+\d{4}(?!\d)"
        r"|\b(?:" + english_months + r")\s+\d{1,2},?\s+\d{4}\b"
    )


    context_rules = [
        (
            "signature_date",
            r"\b(signé|signée|signature|date de signature|"
            r"fait à|signed|signature date)\b",
        ),
        (
            "effective_date",
            r"\b(prise d'effet|prend effet|entrée en vigueur|"
            r"date d'effet|effective date|comes into force)\b",
        ),
        (
            "start_date",
            r"\b(date de début|début des prestations|commencement|"
            r"commence le|à compter du|starting date|start date)\b",
        ),
        (
            "milestone_date",
            r"\b(jalon|livrable|planning|mise en production|"
            r"recette finale|milestone|deliverable)\b",
        ),
        (
            "end_date",
            r"\b(date de fin|prend fin|expire le|expiration|"
            r"terme du contrat|jusqu'au|jusqu’à|jusqu'a|"
            r"end date|expiry date)\b",
        ),
        (
            "renewal_date",
            r"\b(renouvellement|reconduction|renouvelé|renewal)\b",
        ),
        (
            "deadline",
            r"\b(au plus tard|avant le|date limite|délai jusqu'au|"
            r"échéance|deadline|no later than)\b",
        ),
    ]


    for page in pages:
        page_text = page.get("text", "")
        page_number = page.get("page_number")

        for match in re.finditer(date_pattern, page_text, re.IGNORECASE):
            start = max(0, match.start() - 100)
            end = min(len(page_text), match.end() + 100)
            context = page_text[start:end]

            detected_type = "mentioned_date"

            for date_type, pattern in context_rules:
                if re.search(pattern, context, re.IGNORECASE):
                    detected_type = date_type
                    break

            dates.append({
                "date_type": detected_type,
                "value": match.group(0),
                "page": page_number,
                "context": re.sub(r"\s+", " ", context).strip(),
            })

    return dates




def extract_amounts(pages: list) -> list:
    """Extract monetary amounts, currencies, context, and page numbers."""
    amounts = []

    # Accept integers, grouped thousands and decimals, but not article numbers.
    number = (
        r"(?<![\w.])"
        r"(?:\d{1,3}(?:[ \u00a0]\d{3})+|\d+)"
        r"(?:[,.]\d{1,2})?"
        r"(?![\w.])"
    )

    currency_pattern = re.compile(
        rf"(?P<currency_before>USD|EUR|MAD|DHS|DH|\$|€)\s*"
        rf"(?P<amount_before>{number})"
        rf"|"
        rf"(?P<amount_after>{number})\s*"
        rf"(?P<currency_after>USD|EUR|MAD|DHS|DH)\b",
        re.IGNORECASE,
    )

    spelled_out_pattern = re.compile(
        rf"(?P<amount>{number})\s+"
        r"dirhams?\b"
        r"(?:\s+hors\s+taxes)?"
        r"\s*\(\s*MAD\s*HT\s*\)",
        re.IGNORECASE,
    )

    currency_map = {
        "USD": "USD",
        "EUR": "EUR",
        "MAD": "MAD",
        "DH": "MAD",
        "DHS": "MAD",
        "$": "USD",
        "€": "EUR",
    }

    for page in pages:
        page_text = page["text"]
        page_number = page["page_number"]

        # Standard currency formats: 60 000 MAD, EUR 500, etc.
        for match in currency_pattern.finditer(page_text):
            if match.group("currency_before"):
                raw_currency = match.group("currency_before")
                raw_amount = match.group("amount_before")
            else:
                raw_currency = match.group("currency_after")
                raw_amount = match.group("amount_after")

            currency_key = (
                raw_currency.upper()
                if raw_currency.isalpha()
                else raw_currency
            )

            amounts.append({
                "amount": f"{raw_amount.strip()} {raw_currency.upper()}",
                "currency": currency_map[currency_key],
                "context": page_text[
                    max(0, match.start() - 60):
                    match.end() + 60
                ],
                "page": page_number,
            })

        # Explicit amounts written with the word "dirhams".
        for match in spelled_out_pattern.finditer(page_text):
            raw_amount = match.group("amount").strip()

            amounts.append({
                "amount": f"{raw_amount} MAD",
                "currency": "MAD",
                "context": page_text[
                    max(0, match.start() - 60):
                    match.end() + 60
                ],
                "page": page_number,
            })

    return amounts





def extract_obligations(text: str) -> list:
    """Extract contractual obligations while excluding document disclaimers."""
    obligations = []

    keywords = [
        "shall",
        "must",
        "is required to",
        "undertakes to",
        "doit",
        "devra",
        "s'engage a",
        "est tenu de",
        "sont a la charge",
        "incombent au",
        "incombent a",
        "realise",
        "fournit",
        "valide",
        "informe",
        "designe",
        "transmet",
        "respecte",
        "assure",
        "effectue",
        "met en oeuvre",
        "livre",
        "paie",
        "payer",
        "restitue",
                # Payment obligations
        "payable",
        "a payer",
        "doit payer",
        "verse",
        "verser",
        "regle",
        "regler",
        "s'acquitte de",
        "procede au paiement",
        "effectue le paiement",

        # General contractual commitments
        "s'engagent a",
        "s'oblige a",
        "s'obligent a",
        "est tenue de",
        "sont tenues de",
        "tentent",
        "s'efforcent de",
    ]

    disclaimer_patterns = [
        r"\bavertissement\b",
        r"\bdisclaimer\b",
        r"\bce document\b.*\b(?:fictif|simulation|test)\b",
        r"\bce document\b.*\bne doit pas etre utilise\b",
        r"\bne constitue pas un conseil juridique\b",
        r"\bnot legal advice\b",
        r"\bfor testing purposes only\b",
        r"\bnot intended to be used as a real contract\b",
    ]

    def normalize_text(value: str) -> str:
        value = unicodedata.normalize("NFKD", value.lower())
        return "".join(
            char for char in value
            if not unicodedata.combining(char)
        )

    sentences = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))

    for sentence in sentences:
        cleaned = sentence.strip()
        if not cleaned:
            continue

        normalized = normalize_text(cleaned)

        if any(
            re.search(pattern, normalized, re.IGNORECASE)
            for pattern in disclaimer_patterns
        ):
            continue

        if any(
            re.search(
                r"\b" + re.escape(normalize_text(keyword)) + r"\b",
                normalized,
                re.IGNORECASE,
            )
            for keyword in keywords
        ):
            obligations.append(cleaned)

    return obligations




def extract_clauses(pages: list) -> list:
    """
    Extract numbered clauses, French legal articles and annexes.
    Preserve headings, inline content, and page boundaries.
    """
    clauses = []

    numbered_clause_pattern = re.compile(
        r"^\s*(\d+(?:\.\d+)*)\.\s+(.+)$"
    )

    article_pattern = re.compile(
        r"^\s*Article\s+"
        r"(Premier|\d+(?:[-.]\d+)*(?:[a-zA-Z])?)"
        r"(?:\s*[:：]\s*(?P<inline_body>.*)"
        r"|\s*[–—-]\s*(?P<heading>.*))?\s*$",
        re.IGNORECASE,
    )

    annex_pattern = re.compile(
        r"^\s*ANNEXE?"
        r"(?:\s+(?P<number>\d+|[IVXLCDM]+|[A-Z]))?"
        r"(?:\s*[–—:-]\s*(?P<heading>.*))?\s*$",
        re.IGNORECASE,
    )

    page_header_pattern = re.compile(
        r"TEXTE FICTIF DE TEST\s*-\s*Page\s+\d+",
        re.IGNORECASE,
    )

    boilerplate_patterns = [
        r"SPÉCIMEN\s*[–—-]\s*DONNÉES FICTIVES\s*[–—-]\s*SANS VALEUR JURIDIQUE",
        r"\(SPÉCIMEN\s*[–—-]\s*NE PAS SIGNER\)",
    ]

    current_clause = None

    def clean_line(line: str) -> str:
        cleaned = line

        for pattern in boilerplate_patterns:
            cleaned = re.sub(
                pattern,
                "",
                cleaned,
                flags=re.IGNORECASE,
            )

        return cleaned.strip(" \t–—-")

    def finalize_clause(clause):
        if clause is None:
            return

        clause["text"] = " ".join(clause["_body"]).strip()
        clause["clause_type"] = classify_clause_type(
            clause.get("title", ""),
            clause["text"],
        )
        clause.pop("_body")
        clauses.append(clause)

    for page in pages:
        page_number = page["page_number"]

        for line in page["text"].splitlines():
            cleaned = line.strip()

            if not cleaned:
                continue

            if page_header_pattern.fullmatch(cleaned):
                continue

            cleaned = clean_line(cleaned)

            if not cleaned:
                continue

            annex_match = annex_pattern.match(cleaned)
            article_match = article_pattern.match(cleaned)
            numbered_match = numbered_clause_pattern.match(cleaned)

            current_clause_is_article = (
                current_clause is not None
                and current_clause.get("title", "")
                .strip()
                .lower()
                .startswith("article ")
            )

            starts_new_clause = (
                annex_match is not None
                or article_match is not None
                or (
                    numbered_match is not None
                    and not current_clause_is_article
                )
            )

            if starts_new_clause:
                finalize_clause(current_clause)

                if annex_match:
                    number = annex_match.group("number")
                    heading = (
                        annex_match.group("heading") or ""
                    ).strip()

                    title = "ANNEXE"
                    if number:
                        title += f" {number}"
                    if heading:
                        title += f" – {heading}"

                    initial_body = []

                elif article_match:
                    article_number = article_match.group(1)
                    heading = (
                        article_match.group("heading") or ""
                    ).strip()
                    inline_body = (
                        article_match.group("inline_body") or ""
                    ).strip()

                    title = f"Article {article_number}"
                    if heading:
                        title += f" – {heading}"

                    initial_body = (
                        [inline_body] if inline_body else []
                    )

                else:
                    number = numbered_match.group(1)
                    title_and_text = numbered_match.group(2).strip()

                    parts = re.split(
                        r"\.\s+",
                        title_and_text,
                        maxsplit=1,
                    )

                    if len(parts) == 2:
                        title = f"{number}. {parts[0].strip()}"
                        initial_body = [parts[1].strip()]
                    else:
                        title = f"{number}. {title_and_text}"
                        initial_body = []

                current_clause = {
                    "clause_id": f"clause_{len(clauses) + 1:03d}",
                    "title": title,
                    "clause_type": "general",
                    "text": "",
                    "page": page_number,
                    "page_end": page_number,
                    "risk_level": "LOW",
                    "reason": "No risk evaluation performed yet.",
                    "risk_indicators": [],
                    "_body": initial_body,
                }

            elif current_clause is not None:
                current_clause["_body"].append(cleaned)
                current_clause["page_end"] = page_number

    finalize_clause(current_clause)

    return clauses




def detect_jurisdiction(text: str) -> str:
    """
    Detect the governing law only when the contract contains
    an explicit and unambiguous reference to that law.
    """
    if not isinstance(text, str) or not text.strip():
        return "unknown"

    normalized = unicodedata.normalize("NFKD", text)
    normalized = "".join(
        char for char in normalized
        if not unicodedata.combining(char)
    ).lower()

    morocco_patterns = [
        r"\bdroit marocain\b",
        r"\bdroit du maroc\b",
        r"\blegislation marocaine\b",
        r"\blois marocaines\b",
        r"\blois du royaume du maroc\b",
        r"\blaw of morocco\b",
        r"\bmoroccan law\b",
    ]

    france_patterns = [
        r"\bdroit francais\b",
        r"\blegislation francaise\b",
        r"\blois francaises\b",
        r"\blaw of france\b",
        r"\bfrench law\b",
    ]

    morocco_found = any(
        re.search(pattern, normalized)
        for pattern in morocco_patterns
    )
    france_found = any(
        re.search(pattern, normalized)
        for pattern in france_patterns
    )

    if morocco_found and not france_found:
        return "MA"

    if france_found and not morocco_found:
        return "FR"

    return "unknown"


def analyze_contract(
    extraction_result: dict,
) -> ContractAnalysis:
    """
    Analyze extracted PDF text and return structured contract information.
    This is a rule-based analyzer, not a legal decision system.
    """

    pages = extraction_result["pages"]
    full_text = extraction_result["full_text"]

    return {
        "metadata": {
            "contract_id": str(uuid.uuid4()),
            "filename": extraction_result["filename"],
            "language": detect_language(full_text),
            "jurisdiction": detect_jurisdiction(full_text),
            "total_pages": extraction_result["total_pages"],
        },
        "parties": extract_parties(full_text),
        "dates": extract_dates(pages),
        "amounts": extract_amounts(pages),
        "obligations": extract_obligations(full_text),
        "clauses": extract_clauses(pages),
    }


if __name__ == "__main__":
    print("Contract Analyzer module is ready.")
