"""Deterministic verifier for full contract-review artifacts."""
from __future__ import annotations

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
}

VALID_RISK_LEVELS = {"LOW", "MEDIUM", "HIGH"}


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

    if status not in VALID_STATUSES:
        findings.append(f"Invalid contract-review status: {status!r}.")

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
            findings.append("Clause coverage counts cannot be negative.")
        elif reviewed > total:
            findings.append("Reviewed clause count exceeds total clauses.")
        elif reviewed < total:
            findings.append(
                f"Only {reviewed}/{total} clauses have legal assessments."
            )

        if total == 0:
            findings.append("Contract review contains no clauses.")
    else:
        findings.append(
            "coverage.total_clauses and reviewed_clauses "
            "must be integers."
        )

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
                f"{section_name.capitalize()} assessment coverage is incomplete."
            )

        section_errors = section.get("errors", [])

        if isinstance(section_errors, list) and section_errors:
            findings.append(
                f"{section_name.capitalize()} coverage reports errors."
            )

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
        elif legal_status in {"insufficient_sources", "error"}:
            findings.append(
                f"Legal assessment at index {index} requires human review "
                f"(status={legal_status})."
            )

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

    declared_human_review = result.get("human_review_required")

    if not isinstance(declared_human_review, bool):
        findings.append("human_review_required must be a boolean.")
    elif findings and declared_human_review is False:
        findings.append(
            "Result declares human_review_required=False "
            "despite verification findings."
        )

    if status == "completed" and findings:
        findings.append(
            "Status is 'completed' despite verification findings."
        )

    if status == "incomplete" and complete is True:
        findings.append(
            "Status is 'incomplete' although coverage.complete is True."
        )

    human_review_required = (
        bool(findings)
        or declared_human_review is True
        or high_risk_found
        or status != "completed"
    )

    return {
        "is_contract_review": True,
        "valid": not findings,
        "findings": findings,
        "human_review_required": human_review_required,
    }