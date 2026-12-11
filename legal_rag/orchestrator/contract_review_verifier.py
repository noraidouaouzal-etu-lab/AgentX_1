
"""Deterministic verifier for full contract-review artifacts."""
from __future__ import annotations

import unicodedata
from typing import Any


VALID_STATUSES = {
    "completed",
    "completed_with_warnings",
    "incomplete",
    "error",
}

VALID_LEGAL_STATUSES = {
    "ok",
    "insufficient_sources",
    "error",
    "skipped",
}

VALID_RISK_LEVELS = {"LOW", "MEDIUM", "HIGH"}


def _extract_clause_ids(
    records: Any,
    label: str,
    findings: list[str],
) -> list[str]:
    """Extract valid, non-empty clause IDs and report duplicates."""
    if not isinstance(records, list):
        findings.append(f"{label} must be a list.")
        return []

    clause_ids: list[str] = []
    seen: set[str] = set()

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            findings.append(
                f"{label} item at index {index} is invalid."
            )
            continue

        clause_id = record.get("clause_id")

        if not isinstance(clause_id, str) or not clause_id.strip():
            findings.append(
                f"{label} item at index {index} has an invalid clause_id."
            )
            continue

        clause_id = clause_id.strip()

        if clause_id in seen:
            findings.append(
                f"{label} contains duplicate clause_id: {clause_id}."
            )
            continue

        seen.add(clause_id)
        clause_ids.append(clause_id)

    return clause_ids


def _contains_grounding_warning(limitations: Any) -> bool:
    """Detect limitations indicating potentially ungrounded generated content."""
    if not isinstance(limitations, list):
        return False

    warning_markers = (
        "avertissement de fiabilite",
        "avertissement de tracabilite",
        "non justifie directement par le contrat ou les sources",
        "non presente dans les sources",
        "ungrounded",
    )

    for limitation in limitations:
        if not isinstance(limitation, str):
            continue

        normalized = unicodedata.normalize("NFKD", limitation)
        normalized = "".join(
            char
            for char in normalized
            if not unicodedata.combining(char)
        ).lower()

        if any(marker in normalized for marker in warning_markers):
            return True

    return False


def verify_contract_review(result: Any) -> dict[str, Any]:
    """
    Validate the structure and consistency of a full contract-review result.

    This verifier checks declared coverage and consistency signals.
    It does not independently validate legal reasoning or source accuracy.
    """
    findings: list[str] = []

    if not isinstance(result, dict):
        return {
            "is_contract_review": False,
            "valid": False,
            "findings": ["Contract review result is not a dictionary."],
            "human_review_required": True,
        }

    coverage = result.get("coverage")
    risk_assessment = result.get("risk_assessment")
    legal_assessment = result.get("legal_assessment")

    is_contract_review = (
        isinstance(coverage, dict)
        and isinstance(risk_assessment, list)
        and isinstance(legal_assessment, list)
    )

    if not is_contract_review:
        return {
            "is_contract_review": False,
            "valid": True,
            "findings": [],
            "human_review_required": False,
        }

    status = result.get("status")

    # Independently cross-check clause IDs across the final artifact.
    contract_analysis = result.get("contract_analysis")

    if not isinstance(contract_analysis, dict):
        findings.append(
            "contract_analysis is missing or invalid."
        )
    else:
        source_clauses = contract_analysis.get("clauses")

        source_ids = _extract_clause_ids(
            source_clauses,
            "contract_analysis.clauses",
            findings,
        )

        risk_ids = _extract_clause_ids(
            risk_assessment,
            "risk_assessment",
            findings,
        )

        legal_ids = _extract_clause_ids(
            legal_assessment,
            "legal_assessment",
            findings,
        )

        expected_ids = set(source_ids)

        for label, actual_ids in (
            ("risk_assessment", risk_ids),
            ("legal_assessment", legal_ids),
        ):
            actual_set = set(actual_ids)

            missing_ids = sorted(expected_ids - actual_set)
            unexpected_ids = sorted(actual_set - expected_ids)

            if missing_ids:
                findings.append(
                    f"{label} is missing clause IDs: {missing_ids}."
                )

            if unexpected_ids:
                findings.append(
                    f"{label} contains unexpected clause IDs: "
                    f"{unexpected_ids}."
                )

    if status not in VALID_STATUSES:
        findings.append(
            f"Invalid contract-review status: {status!r}."
        )

    # Validate overall clause coverage.
    complete = coverage.get("complete")

    if not isinstance(complete, bool):
        findings.append("coverage.complete must be a boolean.")
    elif complete is False:
        findings.append("Contract review coverage is incomplete.")

    total = coverage.get("total_clauses")
    reviewed = coverage.get("reviewed_clauses")

    if (
        isinstance(total, int)
        and not isinstance(total, bool)
        and isinstance(reviewed, int)
        and not isinstance(reviewed, bool)
    ):
        if total < 0 or reviewed < 0:
            findings.append(
                "Clause coverage counts cannot be negative."
            )
        elif reviewed > total:
            findings.append(
                "Reviewed clause count exceeds total clauses."
            )
        elif reviewed < total:
            findings.append(
                f"Only {reviewed}/{total} clauses have legal assessments."
            )

        if total == 0:
            findings.append(
                "Contract review contains no clauses."
            )
    else:
        findings.append(
            "coverage.total_clauses and reviewed_clauses "
            "must be integers."
        )

    # Validate risk and legal coverage sections.
    for section_name in ("risk", "legal"):
        section = coverage.get(section_name)

        if not isinstance(section, dict):
            findings.append(
                f"coverage.{section_name} coverage details are missing."
            )
            continue

        section_complete = section.get("complete")

        if not isinstance(section_complete, bool):
            findings.append(
                f"coverage.{section_name}.complete must be a boolean."
            )
        elif section_complete is False:
            findings.append(
                f"{section_name.capitalize()} assessment coverage "
                "is incomplete."
            )

        section_errors = section.get("errors", [])

        if isinstance(section_errors, list) and section_errors:
            findings.append(
                f"{section_name.capitalize()} coverage reports errors."
            )

    # Validate legal assessments and grounding warnings.
    grounding_warning_found = False

    for index, assessment in enumerate(legal_assessment):
        if not isinstance(assessment, dict):
            findings.append(
                f"Legal assessment at index {index} is invalid."
            )
            continue

        legal_status = assessment.get("status")

        if legal_status not in VALID_LEGAL_STATUSES:
            findings.append(
                f"Invalid legal status at assessment index {index}."
            )
        elif legal_status in {
              "insufficient_sources",
              "error",
              "skipped",
        }:
            findings.append(
                f"Legal assessment at index {index} requires human review "
                f"(status={legal_status})."
            )

        limitations = assessment.get("limitations", [])

        if _contains_grounding_warning(limitations):
            grounding_warning_found = True
            findings.append(
                f"Legal assessment at index {index} contains grounding "
                "warnings requiring human review."
            )

    # Validate risk assessments.
    high_risk_found = False

    for index, assessment in enumerate(risk_assessment):
        if not isinstance(assessment, dict):
            findings.append(
                f"Risk assessment at index {index} is invalid."
            )
            continue

        risk_level = str(
            assessment.get("risk_level", "")
        ).upper()

        if risk_level not in VALID_RISK_LEVELS:
            findings.append(
                f"Invalid risk level at assessment index {index}."
            )
        elif risk_level == "HIGH":
            high_risk_found = True
            findings.append(
                f"High risk detected at assessment index {index}."
            )

    # Validate declared human-review requirement.
    declared_human_review = result.get("human_review_required")

    if not isinstance(declared_human_review, bool):
        findings.append(
            "human_review_required must be a boolean."
        )
    elif findings and declared_human_review is False:
        findings.append(
            "Result declares human_review_required=False "
            "despite verification findings."
        )

    # Validate status consistency.
    if status == "completed" and findings:
        findings.append(
            "Status is 'completed' despite verification findings."
        )

    if status == "incomplete" and complete is True:
        findings.append(
            "Status is 'incomplete' although coverage.complete is True."
        )

    # Human review is required if any consistency issue or risk is detected.
    human_review_required = (
        declared_human_review is True
        or high_risk_found
        or grounding_warning_found
        or status != "completed"
        or bool(findings)
    )

    return {
        "is_contract_review": True,
        "valid": not findings,
        "findings": findings,
        "human_review_required": human_review_required,
    }
