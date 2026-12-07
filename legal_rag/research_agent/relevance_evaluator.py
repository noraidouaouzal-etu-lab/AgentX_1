
"""Evaluate whether retrieved legal sources are relevant to a contract clause."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from legal_rag.llm import GeminiClient, LLMClient, LLMError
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
    def evaluate(
        self,
        clause: ClauseInput,
        source: RetrievedSource,
    ) -> RelevanceAssessment:
        ...


class LLMSourceRelevanceEvaluator:
    """Use an LLM to assess topical and legal applicability."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client or GeminiClient()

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

- A source discussing general legal principles or general
  consequences is normally contextual.

- A source about a different factual situation is not directly
  relevant merely because it uses similar legal terminology.

- A source discussing amicable termination is not automatically
  directly relevant to unilateral termination.

- A source discussing termination for non-payment is not
  automatically directly relevant to termination at discretion.

- Do not assume legal applicability from semantic similarity.

- If the source provides useful general background but does
  not specifically address the clause, choose contextual.

- If the source has no meaningful legal subject overlap,
  choose irrelevant.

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
        except Exception as exc:
            raise LLMError(
                f"Source relevance evaluation failed: {type(exc).__name__}"
            ) from exc

        if not isinstance(payload, dict):
            raise LLMError(
                "Invalid relevance assessment: expected a JSON object."
            )

        relevance = payload.get("relevance")
        evidence = payload.get("evidence")
        reason = payload.get("reason")

        if relevance not in RELEVANCE_LEVELS:
            raise LLMError(
                "Invalid relevance classification returned by LLM."
            )

        if not isinstance(evidence, str) or not evidence.strip():
            raise LLMError(
                "Relevance assessment has no valid evidence."
            )

        if not isinstance(reason, str) or not reason.strip():
            raise LLMError(
                "Relevance assessment has no valid reason."
            )

        return RelevanceAssessment(
            relevance=relevance,
            evidence=evidence.strip(),
            reason=reason.strip(),
        )
