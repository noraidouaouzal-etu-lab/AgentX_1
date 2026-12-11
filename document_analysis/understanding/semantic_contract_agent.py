"""Semantic understanding agent for contractual clauses."""
from __future__ import annotations

import json
import logging
from typing import Any

from legal_rag.llm import (
    get_llm_client,
    LLMClient,
    LLMError,
    LLMQuotaExceededError,
)

logger = logging.getLogger(__name__)


SEMANTIC_SCHEMA = {
    "clause_id": "string",
    "meaning": "string",
    "rights": [
        {
            "holder": "string",
            "description": "string",
            "evidence": "exact quote from the clause",
        }
    ],
    "obligations": [
        {
            "responsible_party": "string",
            "description": "string",
            "evidence": "exact quote from the clause",
        }
    ],
    "conditions": [
        {
            "description": "string",
            "evidence": "exact quote from the clause",
        }
    ],
    "exceptions": [
        {
            "description": "string",
            "evidence": "exact quote from the clause",
        }
    ],
    "deadlines": [
        {
            "description": "string",
            "evidence": "exact quote from the clause",
        }
    ],
    "amounts": [
        {
            "description": "string",
            "evidence": "exact quote from the clause",
        }
    ],
    "procedures": [
        {
            "description": "string",
            "evidence": "exact quote from the clause",
        }
    ],
    "confidence": "number between 0 and 1",
    "human_review_required": "boolean",
    "limitations": ["string"],
}


class SemanticContractAgent:
    """Understand contractual clauses using a grounded LLM analysis."""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        batch_size: int = 5,
    ) -> None:
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer.")

        self.llm_client = (
    llm_client if llm_client is not None else get_llm_client()
)
        self.batch_size = batch_size

    @staticmethod
    def _normalize_text(text: str) -> str:
        """Normalize whitespace for evidence validation."""
        return " ".join(text.split())

    @classmethod
    def _evidence_is_grounded(
        cls,
        evidence: str,
        clause_text: str,
    ) -> bool:
        if not isinstance(evidence, str) or not evidence.strip():
            return False

        normalized_evidence = cls._normalize_text(evidence)
        normalized_clause = cls._normalize_text(clause_text)

        return normalized_evidence in normalized_clause

    @staticmethod
    def _build_prompt(
        clauses: list[dict[str, Any]],
        language: str,
        jurisdiction: str,
    ) -> str:
        payload = [
            {
                "clause_id": clause["clause_id"],
                "title": clause.get("title", ""),
                "clause_type": clause.get("clause_type", ""),
                "text": clause.get("text", ""),
            }
            for clause in clauses
        ]

        return f"""
You are a Semantic Contract Understanding Agent.

Your task is to understand the meaning of contract clauses.
You are NOT a legal decision-maker and must not invent facts.

Context:
- Contract language: {language}
- Jurisdiction: {jurisdiction}

Analyze each supplied clause independently.

Strict grounding rules:
1. Use only information explicitly present in the clause.
2. Never invent parties, rights, obligations, deadlines, amounts,
   conditions, exceptions, or procedures.
3. Every extracted item must contain an exact evidence quote copied
   from the corresponding original clause.
4. Evidence must be a verbatim substring of the original clause.
5. If information is ambiguous, describe the ambiguity and lower confidence.
6. Do not infer an obligation merely because it is common in contracts.
7. Do not infer legal validity or enforceability.
8. Preserve the exact clause_id.
9. Do not merge information between clauses.
10. If no item exists for a category, return an empty array.
11. confidence must be a number from 0 to 1.
12. If the clause is ambiguous, incomplete, or difficult to interpret,
    human_review_required must be true.

Return ONLY one valid JSON object with this structure:

{json.dumps({
    "analyses": [SEMANTIC_SCHEMA],
}, ensure_ascii=False, indent=2)}

Input clauses:
{json.dumps(payload, ensure_ascii=False, indent=2)}
""".strip()

    @staticmethod
    def _validate_item_list(
        items: Any,
        category: str,
        clause_id: str,
    ) -> list[dict[str, Any]]:
        if not isinstance(items, list):
            raise LLMError(
                f"Invalid semantic field '{category}' for {clause_id}."
            )

        validated = []

        for item in items:
            if not isinstance(item, dict):
                raise LLMError(
                    f"Invalid item in '{category}' for {clause_id}."
                )

            description = item.get("description")
            evidence = item.get("evidence")

            if not isinstance(description, str) or not description.strip():
                raise LLMError(
                    f"Missing description in '{category}' for {clause_id}."
                )

            if not isinstance(evidence, str) or not evidence.strip():
                raise LLMError(
                    f"Missing evidence in '{category}' for {clause_id}."
                )

            validated.append({
                **item,
                "description": description.strip(),
                "evidence": evidence.strip(),
            })

        return validated

    def _validate_analysis(
        self,
        analysis: Any,
        clause: dict[str, Any],
    ) -> dict[str, Any]:
        clause_id = clause["clause_id"]
        clause_text = clause.get("text", "")

        if not isinstance(analysis, dict):
            raise LLMError(
                f"Invalid semantic analysis for {clause_id}."
            )

        if analysis.get("clause_id") != clause_id:
            raise LLMError(
                f"Clause ID mismatch in semantic analysis: {clause_id}."
            )

        meaning = analysis.get("meaning")

        if not isinstance(meaning, str) or not meaning.strip():
            raise LLMError(
                f"Missing meaning for clause {clause_id}."
            )

        confidence = analysis.get("confidence")

        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not 0 <= confidence <= 1
        ):
            raise LLMError(
                f"Invalid confidence for clause {clause_id}."
            )

        human_review_required = analysis.get(
            "human_review_required"
        )

        if not isinstance(human_review_required, bool):
            raise LLMError(
                f"Invalid human_review_required for {clause_id}."
            )

        limitations = analysis.get("limitations", [])

        if not isinstance(limitations, list) or not all(
            isinstance(item, str) for item in limitations
        ):
            raise LLMError(
                f"Invalid limitations for clause {clause_id}."
            )

        categories = (
            "rights",
            "obligations",
            "conditions",
            "exceptions",
            "deadlines",
            "amounts",
            "procedures",
        )

        validated = {
            "clause_id": clause_id,
            "meaning": meaning.strip(),
            "confidence": float(confidence),
            "human_review_required": human_review_required,
            "limitations": limitations,
        }

        grounding_errors = []

        for category in categories:
            items = self._validate_item_list(
                analysis.get(category, []),
                category,
                clause_id,
            )

            grounded_items = []

            for item in items:
                evidence = item["evidence"]

                if not self._evidence_is_grounded(
                    evidence,
                    clause_text,
                ):
                    grounding_errors.append(
                        f"Ungrounded evidence in {category}."
                    )
                    continue

                grounded_items.append(item)

            validated[category] = grounded_items

        if grounding_errors:
            validated["human_review_required"] = True
            validated["limitations"] = (
                validated["limitations"] + grounding_errors
            )

        return validated

    def analyze_batch(
        self,
        clauses: list[dict[str, Any]],
        language: str = "unknown",
        jurisdiction: str = "unknown",
    ) -> list[dict[str, Any]]:
        """Analyze a batch of clauses and validate its output."""

        if not isinstance(clauses, list):
            raise ValueError("clauses must be a list.")

        if not clauses:
            return []

        expected_ids = []

        for clause in clauses:
            if not isinstance(clause, dict):
                raise ValueError("Each clause must be a dictionary.")

            clause_id = clause.get("clause_id")
            text = clause.get("text")

            if not isinstance(clause_id, str) or not clause_id.strip():
                raise ValueError("Every clause needs a valid clause_id.")

            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Clause {clause_id} has no valid text."
                )

            expected_ids.append(clause_id)

        if len(expected_ids) != len(set(expected_ids)):
            raise ValueError("Duplicate clause IDs in semantic batch.")

        prompt = self._build_prompt(
            clauses,
            language,
            jurisdiction,
        )

        result = self.llm_client.generate_json(prompt)

        if not isinstance(result, dict):
            raise LLMError("Semantic agent returned invalid JSON.")

        analyses = result.get("analyses")

        if not isinstance(analyses, list):
            raise LLMError(
                "Semantic response must contain an analyses array."
            )

        actual_ids = [
            item.get("clause_id")
            for item in analyses
            if isinstance(item, dict)
        ]

        if (
            len(actual_ids) != len(expected_ids)
            or set(actual_ids) != set(expected_ids)
        ):
            raise LLMError(
                "Semantic response has missing, duplicate, "
                "or unexpected clause IDs."
            )

        clauses_by_id = {
            clause["clause_id"]: clause
            for clause in clauses
        }

        analyses_by_id = {
            item["clause_id"]: item
            for item in analyses
        }

        validated_results = []

        for clause_id in expected_ids:
            validated_results.append(
                self._validate_analysis(
                    analyses_by_id[clause_id],
                    clauses_by_id[clause_id],
                )
            )

        return validated_results

    def analyze_contract(
        self,
        clauses: list[dict[str, Any]],
        language: str = "unknown",
        jurisdiction: str = "unknown",
    ) -> list[dict[str, Any]]:
        """Analyze a full contract in bounded batches."""

        results = []

        for start in range(0, len(clauses), self.batch_size):
            batch = clauses[start:start + self.batch_size]

            results.extend(
                self.analyze_batch(
                    batch,
                    language=language,
                    jurisdiction=jurisdiction,
                )
            )

        return results