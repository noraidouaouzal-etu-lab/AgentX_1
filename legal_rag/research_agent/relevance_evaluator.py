
"""Evaluate whether retrieved legal sources are relevant to a contract clause."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from legal_rag.llm import (
    get_llm_client,
    LLMClient,
    LLMError,
    LLMQuotaExceededError,
)
from legal_rag.schemas import ClauseInput, RetrievedSource


RELEVANCE_LEVELS = (
    "directly_relevant",
    "contextual",
    "irrelevant",
)


@dataclass(frozen=True)
class RelevanceAssessment:
    relevance: str
    evidence: str
    reason: str

    @property
    def is_acceptable(self) -> bool:
        return self.relevance == "directly_relevant"


class RelevanceEvaluator(Protocol):
    """Interface for legal-source relevance evaluators."""

    def evaluate(
        self,
        clause: ClauseInput,
        source: RetrievedSource,
    ) -> RelevanceAssessment:
        prompt = self._build_prompt(clause, source)

        try:
            payload: dict[str, Any] = self.llm_client.generate_json(prompt)
        except LLMQuotaExceededError:
            raise
        except Exception as exc:
            raise LLMError(
                f"Source relevance evaluation failed: {type(exc).__name__}"
            ) from exc

        if not isinstance(payload, dict):
            raise LLMError(
                "Source relevance evaluation returned an invalid JSON object."
            )

        relevance = payload.get("relevance")
        evidence = payload.get("evidence")
        reason = payload.get("reason")

        if relevance not in RELEVANCE_LEVELS:
            raise LLMError(
                "Source relevance evaluation returned an invalid relevance level."
            )

        if not isinstance(evidence, str) or not evidence.strip():
            raise LLMError(
                "Source relevance evaluation returned missing evidence."
            )

        if not isinstance(reason, str) or not reason.strip():
            raise LLMError(
                "Source relevance evaluation returned a missing reason."
            )

        return RelevanceAssessment(
            relevance=relevance,
            evidence=evidence.strip(),
            reason=reason.strip(),
        )



class LLMSourceRelevanceEvaluator:
    """Use an LLM to assess topical and legal applicability."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = (
    llm_client if llm_client is not None else get_llm_client()
)

    @staticmethod
    def _build_prompt(
        clause: ClauseInput,
        source: RetrievedSource,
    ) -> str:
        return f"""
You are a cautious legal-source relevance evaluator.

Your task is ONLY to assess whether the source is relevant to the
specific contract clause. Do not provide legal advice and do not
invent facts or legal rules.

====================
CLAUSE TO ANALYSE
====================

Title: {clause.title}
Type: {clause.clause_type}
Text: {clause.text}
Jurisdiction: {clause.jurisdiction}
Language: {clause.language}

====================
LEGAL SOURCE
====================

Title: {source.title}
Location: {source.location}
Type: {source.source_type}
Passage: {source.passage}

====================
CRITICAL FACTUAL ACCURACY RULES
====================

1. The CLAUSE is the only authoritative description of the
   contractual facts and circumstances being evaluated.

2. Never attribute an event, reason, condition, breach, payment
   default, intention, or contractual obligation to the clause
   unless it is explicitly stated in the clause.

3. Do NOT describe the clause as concerning non-payment,
   late payment, breach, or default unless the clause explicitly
   mentions one of these circumstances.

4. Never transfer facts mentioned in the SOURCE into the CLAUSE.

5. Clearly distinguish:
   - What the clause actually says.
   - What the legal source actually discusses.
   - Whether both concern the same legal issue.

6. If the source discusses a different factual situation,
   do not pretend that the situations are identical.

7. The evidence must be based on the actual source passage.
   Never invent an article, legal rule, quotation, or reference.

8. The reason must accurately describe the actual clause.
   Do not introduce facts that are absent from its text.

9. If the clause does not specify why termination occurs,
   describe the termination as unspecified or discretionary.
   Do not invent a reason for termination.

====================
RELEVANCE EVALUATION
====================

Evaluate the following:

1. Does the source address the same legal subject as the clause?

2. Does it concern the same kind of legal relationship,
   contractual right, or obligation?

3. Is the passage sufficiently specific to support an analysis
   of this particular clause?

4. Is there an apparent mismatch in contract type,
   factual circumstances, or legal domain?

5. Does the source provide a specific legal basis, or only
   general background information?

====================
CLASSIFICATION
====================

Choose exactly one classification:

- directly_relevant
- contextual
- irrelevant

Classification rules:

- A shared keyword alone does not establish relevance.

- Evaluate the core legal mechanism separately from procedural
  details and secondary consequences.

- A source may be directly_relevant when it addresses the
  same core legal mechanism and a sufficiently matching
  contractual relationship, even if it does not mention
  every procedural detail contained in the clause.

- Missing details such as notice periods, notification methods,
  cure periods, or indemnity calculations do NOT by themselves
  make an otherwise directly relevant source merely contextual.

- Specific resolution mechanism:
  When the clause expressly provides for resolution de plein droit
  following a serious breach or non-performance of contractual
  obligations, a source addressing resolution de plein droit
  following non-performance under an agreed resolutory clause
  should be classified as directly_relevant to the core mechanism,
  provided the source is not limited to a materially different
  special contractual regime.

  The source may remain directly_relevant even if it does not
  specify the clause's notice period, formal notice method,
  cure period, or serious-breach threshold.

  This classification establishes relevance to the core legal
  mechanism only. It does NOT establish that every contractual
  condition is legally valid or that the source fully governs
  the clause.


- Do not assume that two contractual labels describe the same
  legal relationship. Check the actual source passage and the
  clause context.

- Moroccan legal terminology:
  In the Moroccan DOC, "louage de services" refers to the
  hiring or provision of services. It must NOT automatically
  be interpreted as a residential or commercial lease
  ("bail" or "location").

  Distinguish carefully between:
  - "louage de services": hiring or provision of services.
  - "louage d'ouvrage": undertaking or execution of work.
  - "bail" or "location": lease or rental relationship.

  When a clause concerns a service provision contract and
  the source expressly concerns "louage de services":

  1. Recognize that both concern the general field of
     service-related contractual relationships.

  2. Do NOT describe their contractual relationships as
     different merely because their legal labels differ.

  3. Compare the actual termination grounds and mechanisms
     addressed by the source with those in the clause.

  4. If the general contractual relationship matches but
     the termination ground or mechanism differs, classify
     the source as contextual.

  5. Use directly_relevant only when the source supports
     the same core legal mechanism and sufficiently matches
     the contractual relationship.

  6. If the source's applicability to the specific contract
     cannot be established, do not claim that it governs
     the contract.

- Moroccan DOC: contractual penalties and agreed damages for delay:

  When the clause expressly establishes a predetermined monetary
  penalty or amount payable because of late payment or delay in
  performing a contractual obligation, distinguish the following:

  1. DOC Article 263:
     A passage addressing damages resulting from non-performance
     or delay in performance may be legally related to the clause.
     However, if it only establishes the general principle of
     compensation and does not address damages agreed in advance
     by the parties, classify it as contextual for a clause
     establishing a predetermined contractual penalty.

  2. DOC Article 264:
     If the actual source passage expressly states that contracting
     parties may agree on damages due to total or partial
     non-performance or delay in performance, this addresses the
     core legal mechanism of agreed contractual damages.
     For a clause establishing a predetermined penalty for delay,
     classify this passage as directly_relevant, provided that
     the clause and source concern contractual performance and
     there is no material difference in legal domain or regime.


  2-b. Mandatory legal mapping for delayed payment:

     Apply this rule when BOTH conditions are satisfied:

     A. The clause expressly establishes a predetermined monetary
        penalty because payment is late or delayed.

     B. The actual Article 264 passage contains the following
        substantive rule:

        "Les parties contractantes peuvent convenir des dommages-
        intérêts ... en raison du retard apporté à son exécution."

     Legal interpretation for relevance classification:

     - Payment is a contractual obligation.
     - Late payment is a delay in performing that obligation.
     - Article 264 expressly addresses damages agreed in advance
       by contracting parties for delay in performing an obligation.
     - Therefore, the source and the clause share the core legal
       mechanism of agreed damages for delayed contractual
       performance.

     DECISION RULE:
     When conditions A and B are both satisfied, classify the
     Article 264 passage as directly_relevant.

     Do NOT classify it as irrelevant or merely contextual
     because the source uses the general expression
     "retard apporté à son exécution" instead of the narrower
     expression "retard de paiement".

     Do NOT require Article 264 to mention a daily percentage,
     a specific payment date, or the exact penalty calculation.

     This rule concerns relevance only. It does not establish
     the validity, proportionality, enforceability, or legality
     of the penalty amount.

  2-c. Strict distinction between DOC Articles 263 and 264:

     This rule has priority over any general semantic-similarity
     rule concerning damages or delay.

     For a clause establishing a predetermined contractual
     penalty for late payment:

     - Article 263, when its retrieved passage only states that
       damages are due for non-performance or delay, is
       CONTEXTUAL, not directly_relevant.

     - Article 264 is DIRECTLY_RELEVANT when its retrieved
       passage expressly establishes that contracting parties
       may agree on damages for non-performance or delay.

     Do not classify Article 263 as directly_relevant merely
     because it discusses damages caused by delay.

     The distinction is the presence or absence of the
     agreed-damages mechanism in the actual retrieved passage.

     Do not transfer the explicit agreed-damages rule from
     Article 264 to Article 263.

     This distinction applies even when both articles concern
     the same general subject of damages resulting from delay.


  3. Evidence limitation:
     A directly_relevant classification means only that the
     passage provides a relevant legal basis for analysing the
     agreed-damages mechanism. It does NOT establish that the
     specific penalty rate, daily calculation, amount, or clause
     is valid, proportionate, enforceable, or automatically
     applicable.

  4. Do not apply this rule merely because a passage contains
     the words "dommages", "retard", or "inexecution".
     The Article 264 passage must actually contain the rule
     allowing parties to agree on damages for delay or
     non-performance.

  5. If the relevant wording is absent from the retrieved
     passage, or the contractual relationship materially differs,
     do not classify it as directly_relevant.

- Explanation consistency:
  The reason MUST be consistent with the evidence and the
  selected classification.

  If a source concerns "louage de services" and the clause
  concerns service provision:
  - Do NOT say that they concern different contractual
    relationships solely because their labels differ.
  - Explain that they share a general service-related
    contractual context.
  - Explain the actual difference in termination grounds
    or mechanisms when relevant.

  Never justify a contextual classification using a false
  contractual-domain mismatch.


- A source discussing amicable termination is not automatically
  directly relevant to unilateral termination.

- A source discussing termination for non-payment is not
  automatically directly relevant to termination for another
  reason. Compare the underlying legal mechanism, not only
  the terminology.

- Do not assume legal applicability from semantic similarity.

- Choose contextual when the source provides useful legal
  background but does not establish a sufficiently matching
  legal mechanism or contractual relationship.

- Choose irrelevant when there is no meaningful legal subject
  overlap or when the source concerns a materially different
  legal domain.

- If applicability is uncertain, choose contextual.

- Never choose directly_relevant without concrete supporting
  evidence in the source passage.

====================
OUTPUT REQUIREMENTS
====================

Return one valid JSON object with exactly these keys:

{{
  "relevance": "directly_relevant | contextual | irrelevant",
  "evidence": "short exact evidence or faithful description from the source passage",
  "reason": "brief explanation comparing the actual clause with the actual source"
}}

Do not include Markdown.
Do not include text outside the JSON object.
""".strip()

    def evaluate(
        self,
        clause: ClauseInput,
        source: RetrievedSource,
    ) -> RelevanceAssessment:
        prompt = self._build_prompt(clause, source)

        try:
            payload: dict[str, Any] = self.llm_client.generate_json(prompt)

        except LLMQuotaExceededError:
            raise

        except Exception as exc:
            raise LLMError(
                f"Source relevance evaluation failed: {type(exc).__name__}"
            ) from exc

        if not isinstance(payload, dict):
            raise LLMError(
                "Source relevance evaluation returned an invalid JSON object."
            )

        relevance = payload.get("relevance")
        evidence = payload.get("evidence")
        reason = payload.get("reason")

        # Deterministic safeguard: Moroccan DOC Article 263
        # does not establish the agreed-damages mechanism
        # when its retrieved passage only states the general
        # principle of compensation for delay.

        source_location = (source.location or "").casefold()
        source_passage = (source.passage or "").casefold()
        clause_text = (clause.text or "").casefold()
        jurisdiction = (clause.jurisdiction or "").upper()

        is_article_263 = "article 263" in source_location

        is_payment_penalty_clause = (
            clause.clause_type == "payment"
            and any(
                term in clause_text
                for term in (
                    "penalite",
                    "pénalité",
                    "retard de paiement",
                    "late payment",
                    "pour cent par jour",
                    "% par jour",
                )
            )
        )

        has_explicit_agreed_damages_rule = (
            "peuvent convenir" in source_passage
            and (
                "retard" in source_passage
                or "inexecution" in source_passage
                or "inexécution" in source_passage
            )
        )

        if (
            jurisdiction == "MA"
            and is_article_263
            and is_payment_penalty_clause
            and not has_explicit_agreed_damages_rule
        ):
            relevance = "contextual"
            evidence = (
                "Article 263 states that damages are due "
                "for non-performance or delay in performance."
            )
            reason = (
                "The passage establishes the general principle "
                "of compensation for delay, but does not expressly "
                "address damages agreed in advance by the parties. "
                "It is contextual for a predetermined late-payment "
                "penalty."
            )


        if relevance not in RELEVANCE_LEVELS:
            raise LLMError(
                "Source relevance evaluation returned an invalid relevance level."
            )

        if not isinstance(evidence, str) or not evidence.strip():
            raise LLMError(
                "Source relevance evaluation returned missing evidence."
            )

        if not isinstance(reason, str) or not reason.strip():
            raise LLMError(
                "Source relevance evaluation returned a missing reason."
            )

        return RelevanceAssessment(
            relevance=relevance,
            evidence=evidence.strip(),
            reason=reason.strip(),
        )