"""Verified full-contract review workflow for AgentX Legal."""
from __future__ import annotations

import logging
import time
from typing import Any

from document_analysis.extraction.pdf_extractor import extract_text_from_pdf
from document_analysis.understanding.contract_analyzer import analyze_contract
from document_analysis.understanding.semantic_contract_agent import (
    SemanticContractAgent,
)

from risk_detection.detectors.risk_detector import detect_contract_risks
from risk_detection.evaluation.risk_evaluator import evaluate_contract_risks

from legal_rag.orchestrator.agent import LegalOrchestrator
from legal_rag.orchestrator.contract_review_verifier import (
    _contains_grounding_warning,
)
from legal_rag.llm import LLMQuotaExceededError

logger = logging.getLogger(__name__)

VALID_LEGAL_STATUSES = {"ok", "insufficient_sources", "error"}
VALID_RISK_LEVELS = {"LOW", "MEDIUM", "HIGH"}


class ContractReviewError(RuntimeError):
    """Raised when a contract cannot be reviewed."""


def _build_coverage(
    expected_ids: list[str],
    actual_ids: list[str],
) -> dict[str, Any]:
    """Verify missing, duplicate and unexpected clause IDs."""

    expected = set(expected_ids)
    actual = set(actual_ids)

    duplicates = sorted({
        clause_id
        for clause_id in actual_ids
        if actual_ids.count(clause_id) > 1
    })

    missing = [
        clause_id for clause_id in expected_ids
        if clause_id not in actual
    ]

    unexpected = [
        clause_id for clause_id in actual_ids
        if clause_id not in expected
    ]

    return {
        "total_clauses": len(expected_ids),
        "covered_clauses": len(actual_ids) - len(duplicates),
        "missing_clause_ids": missing,
        "duplicate_clause_ids": duplicates,
        "unexpected_clause_ids": unexpected,
        "complete": (
            bool(expected_ids)
            and not missing
            and not duplicates
            and not unexpected
            and len(actual_ids) == len(expected_ids)
        ),
    }


def review_contract(
    pdf_path: str,
    jurisdiction: str = "unknown",
) -> dict[str, Any]:
    """Review a PDF contract and deterministically verify every phase."""

    total_start = time.perf_counter()

    if not isinstance(pdf_path, str) or not pdf_path.strip():
        raise ValueError("pdf_path must be a non-empty string.")

    if not isinstance(jurisdiction, str) or not jurisdiction.strip():
        jurisdiction = "unknown"

    jurisdiction = jurisdiction.strip().upper()

    logger.warning(
        "[CONTRACT REVIEW] Starting | file=%s | jurisdiction=%s",
        pdf_path,
        jurisdiction,
    )

    # ---------------------------------------------------------
    # 1. PDF extraction
    # ---------------------------------------------------------
    phase_start = time.perf_counter()
    extraction = extract_text_from_pdf(pdf_path)
    extraction_time = time.perf_counter() - phase_start

    if not isinstance(extraction, dict):
        raise ContractReviewError(
            "PDF extractor returned an invalid result."
        )

    full_text = extraction.get("full_text")

    if not isinstance(full_text, str) or not full_text.strip():
        raise ContractReviewError(
            "The PDF contains no extractable text. OCR is required."
        )

    logger.warning(
        "[1/7] Extraction completed | elapsed=%.2fs",
        extraction_time,
    )

    # ---------------------------------------------------------
    # 2. Contract understanding
    # ---------------------------------------------------------
    phase_start = time.perf_counter()
    contract = analyze_contract(extraction)
    understanding_time = time.perf_counter() - phase_start

    if not isinstance(contract, dict):
        raise ContractReviewError(
            "Contract analyzer returned an invalid result."
        )

    metadata = contract.setdefault("metadata", {})

    if not isinstance(metadata, dict):
        raise ContractReviewError(
            "Contract analyzer returned invalid metadata."
        )

    detected_jurisdiction = metadata.get("jurisdiction", "unknown")

    if jurisdiction == "UNKNOWN":
        jurisdiction = str(
            detected_jurisdiction or "unknown"
        ).strip().upper()

    metadata["jurisdiction"] = jurisdiction

    contract_id = metadata.get("contract_id", "unknown")
    language = metadata.get("language", "unknown")
    clauses = contract.get("clauses", [])

    if not isinstance(clauses, list):
        raise ContractReviewError(
            "Contract analyzer returned an invalid clauses structure."
        )

    logger.warning(
        "[2/7] Understanding completed | clauses=%d | elapsed=%.2fs",
        len(clauses),
        understanding_time,
    )

    # ---------------------------------------------------------
    # 3. Clause preparation and identity validation
    # ---------------------------------------------------------
    prepared_clauses = []
    clause_ids = []

    for index, clause in enumerate(clauses, start=1):
        if not isinstance(clause, dict):
            raise ContractReviewError(
                f"Invalid clause at position {index}."
            )

        clause_id = clause.get("clause_id")

        if not isinstance(clause_id, str) or not clause_id.strip():
            raise ContractReviewError(
                f"Clause at position {index} has no valid clause_id."
            )

        clause_id = clause_id.strip()

        prepared = {
            **clause,
            "clause_id": clause_id,
            "contract_id": contract_id,
        }

        prepared_clauses.append(prepared)
        clause_ids.append(clause_id)

    if len(clause_ids) != len(set(clause_ids)):
        raise ContractReviewError(
            "Duplicate clause IDs detected. Coverage cannot be verified."
        )

    total_clauses = len(prepared_clauses)

    logger.warning(
        "[3/7] Clause preparation completed | total=%d",
        total_clauses,
    )

    # ---------------------------------------------------------
    # 3.5 Semantic contract understanding
    # ---------------------------------------------------------
    semantic_errors = []
    semantic_by_id = {}
    semantic_result_ids = []

    # Shared quota state: semantic and legal analysis.
    quota_exceeded = False

    try:
        semantic_agent = SemanticContractAgent()

        semantic_results = semantic_agent.analyze_contract(
            prepared_clauses,
            language=language,
            jurisdiction=jurisdiction,
        )

        if not isinstance(semantic_results, list):
            raise TypeError(
                "Semantic agent did not return a list."
            )

        for semantic_result in semantic_results:
            if not isinstance(semantic_result, dict):
                semantic_errors.append(
                    "Invalid semantic analysis entry."
                )
                continue

            semantic_clause_id = semantic_result.get("clause_id")

            if not isinstance(semantic_clause_id, str):
                semantic_errors.append(
                    "Semantic analysis has no valid clause_id."
                )
                continue

            semantic_result_ids.append(semantic_clause_id)

            if semantic_clause_id not in clause_ids:
                semantic_errors.append(
                    "Unexpected semantic clause_id: "
                    f"{semantic_clause_id}"
                )
                continue

            if semantic_clause_id in semantic_by_id:
                semantic_errors.append(
                    "Duplicate semantic analysis for clause: "
                    f"{semantic_clause_id}"
                )
                continue

            semantic_by_id[semantic_clause_id] = semantic_result

    except LLMQuotaExceededError as exc:
        quota_exceeded = True

        logger.error(
            "Gemini quota exceeded during semantic analysis. "
            "Stopping further LLM calls."
        )

        semantic_errors.append(
            f"Semantic analysis quota exceeded: {str(exc)[:300]}"
        )

    except Exception as exc:
        logger.exception(
            "Semantic contract understanding failed."
        )

        semantic_errors.append(
            f"Semantic analysis failed: "
            f"{type(exc).__name__}: {str(exc)[:300]}"
        )

    semantic_coverage = _build_coverage(
        clause_ids,
        semantic_result_ids,
    )

    semantic_coverage["errors"] = semantic_errors

    semantic_coverage["complete"] = (
        semantic_coverage["complete"]
        and not semantic_errors
    )

    # Preserve all clauses if semantic analysis is unavailable.
    for clause in prepared_clauses:
        clause_id = clause["clause_id"]

        semantic_result = semantic_by_id.get(clause_id)

        if semantic_result is None:
            semantic_result = {
                "clause_id": clause_id,
                "meaning": "",
                "rights": [],
                "obligations": [],
                "conditions": [],
                "exceptions": [],
                "deadlines": [],
                "amounts": [],
                "procedures": [],
                "confidence": 0.0,
                "human_review_required": True,
                "limitations": [
                    "Semantic analysis unavailable. "
                    "Human review is required."
                ],
            }

        clause["semantic_analysis"] = semantic_result

    logger.warning(
        "[3.5/7] Semantic understanding | covered=%d/%d | complete=%s",
        len(semantic_by_id),
        total_clauses,
        semantic_coverage["complete"],
    )

    # ---------------------------------------------------------
    # 4. Risk detection and evaluation
    # ---------------------------------------------------------
    risk_errors = []
    detected_risks = []
    evaluated_risks = []

    try:
        detected_risks = detect_contract_risks(prepared_clauses)

        if not isinstance(detected_risks, list):
            raise TypeError(
                "Risk detector did not return a list."
            )

        if len(detected_risks) != total_clauses:
            risk_errors.append(
                "Risk detector returned an unexpected number of results."
            )

        evaluated_risks = evaluate_contract_risks(detected_risks)

        if not isinstance(evaluated_risks, list):
            raise TypeError(
                "Risk evaluator did not return a list."
            )

    except Exception as exc:
        logger.exception("Risk detection/evaluation failed.")

        risk_errors.append(
            f"{type(exc).__name__}: {str(exc)[:300]}"
        )

        evaluated_risks = []

    risk_by_id = {}
    risk_result_ids = []

    for risk in evaluated_risks:
        if not isinstance(risk, dict):
            risk_errors.append(
                "Invalid risk assessment entry."
            )
            continue

        clause_id = risk.get("clause_id")

        if not isinstance(clause_id, str):
            risk_errors.append(
                "Risk assessment has no valid clause_id."
            )
            continue

        risk_result_ids.append(clause_id)

        if clause_id not in clause_ids:
            risk_errors.append(
                f"Unexpected risk assessment clause_id: {clause_id}"
            )
            continue

        if clause_id in risk_by_id:
            risk_errors.append(
                f"Duplicate risk assessment for clause: {clause_id}"
            )
            continue

        level = str(risk.get("risk_level", "")).upper()
        score = risk.get("risk_score")
        indicators = risk.get("risk_indicators")

        if level not in VALID_RISK_LEVELS:
            risk_errors.append(
                f"Invalid risk level for clause: {clause_id}"
            )
            continue

        if not isinstance(score, (int, float)) or isinstance(score, bool):
            risk_errors.append(
                f"Invalid risk score for clause: {clause_id}"
            )
            continue

        if not isinstance(indicators, list):
            risk_errors.append(
                f"Invalid risk indicators for clause: {clause_id}"
            )
            continue

        risk_by_id[clause_id] = risk

    risk_coverage = _build_coverage(
        clause_ids,
        risk_result_ids,
    )

    risk_coverage["errors"] = risk_errors

    risk_coverage["complete"] = (
        risk_coverage["complete"]
        and not risk_errors
        and len(risk_by_id) == total_clauses
    )

    logger.warning(
        "[4/7] Risk verification | covered=%d/%d | complete=%s",
        len(risk_by_id),
        total_clauses,
        risk_coverage["complete"],
    )

    # ---------------------------------------------------------
    # 5. Legal RAG analysis
    # ---------------------------------------------------------
    reviewed_clauses = []
    legal_assessments = []
    legal_errors = []

    try:
        legal_agent = LegalOrchestrator()

    except Exception as exc:
        logger.exception(
            "Could not initialize LegalOrchestrator."
        )

        legal_agent = None

        legal_errors.append(
            f"Legal agent initialization failed: "
            f"{type(exc).__name__}: {str(exc)[:300]}"
        )

    for index, clause in enumerate(prepared_clauses, start=1):
        clause_id = clause["clause_id"]
        risk = risk_by_id.get(clause_id)

        reviewed_clause = {
            **clause,
            "risk_indicators": (
                risk.get("risk_indicators", []) if risk else []
            ),
            "risk_level": (
                risk.get("risk_level", "UNKNOWN") if risk else "UNKNOWN"
            ),
            "risk_score": (
                risk.get("risk_score", 0) if risk else 0
            ),
            "reason": (
                risk.get("reason", "No risk evaluation available.")
                if risk else "Risk assessment missing or invalid."
            ),
        }

        rag_input = {
            **reviewed_clause,
            "language": language,
            "jurisdiction": jurisdiction,
        }

        if quota_exceeded:
           legal_result = {
               "status": "skipped",
               "limitations": [
                    "Legal analysis was skipped because Gemini quota "
                    "was exceeded during a previous stage."
                ],
            }

        else:
            try:
                if legal_agent is None:
                    raise RuntimeError(
                        "LegalOrchestrator is unavailable."
                    )

                legal_result = legal_agent.analyze(rag_input)

                if not isinstance(legal_result, dict):
                    raise TypeError(
                        "Legal agent returned an invalid result."
                    )

                status = legal_result.get("status")

                if status not in VALID_LEGAL_STATUSES:
                    raise ValueError(
                        f"Invalid legal analysis status: {status!r}"
                    )

            except LLMQuotaExceededError as exc:
                quota_exceeded = True

                logger.error(
                    "Gemini quota exceeded. Stopping further legal "
                    "API calls | clause_id=%s",
                    clause_id,
                )

                legal_result = {
                    "status": "error",
                    "limitations": [
                        f"Gemini quota exceeded: {str(exc)[:300]}"
                    ],
                }

            except Exception as exc:
                logger.exception(
                    "Legal analysis failed | clause_id=%s",
                    clause_id,
                )

                legal_result = {
                    "status": "error",
                    "limitations": [
                        f"{type(exc).__name__}: {str(exc)[:300]}"
                    ],
                }

        reviewed_clause["legal_analysis"] = legal_result
        reviewed_clauses.append(reviewed_clause)

        legal_assessments.append({
            **legal_result,
            "clause_id": clause_id,
        })

        if legal_result["status"] == "error":
            legal_errors.append(
                f"Legal analysis failed for clause: {clause_id}"
            )
        elif legal_result["status"] == "skipped":
            legal_errors.append(
                  f"Legal analysis skipped for clause: {clause_id}"
            )

        logger.warning(
            "[5/7] Legal analysis | clause=%d/%d | id=%s | status=%s",
            index,
            total_clauses,
            clause_id,
            legal_result["status"],
        )

    # ---------------------------------------------------------
    # 6. Independent coverage verification
    # ---------------------------------------------------------
    legal_result_ids = [
        item["clause_id"]
        for item in legal_assessments
        if isinstance(item, dict)
        and item.get("status") in VALID_LEGAL_STATUSES
    ]

    legal_coverage = _build_coverage(
        clause_ids,
        legal_result_ids,
    )

    legal_coverage["errors"] = legal_errors

    all_legal_analyses_successful = (
        len(legal_assessments) == len(clause_ids)
        and all(
            item.get("status") == "ok"
            for item in legal_assessments
        )
    )

    legal_coverage["complete"] = (
        legal_coverage["complete"]
        and not legal_errors
        and all_legal_analyses_successful
    )

    coverage_complete = (
        semantic_coverage["complete"]
        and risk_coverage["complete"]
        and legal_coverage["complete"]
        and bool(clause_ids)
    )

    unreviewed_ids = sorted(set(
        semantic_coverage["missing_clause_ids"]
        + risk_coverage["missing_clause_ids"]
        + legal_coverage["missing_clause_ids"]
    ))

    coverage = {
        "total_clauses": total_clauses,
        "reviewed_clauses": len(legal_result_ids),
        "unreviewed_clause_ids": unreviewed_ids,
        "complete": coverage_complete,
        "semantic": semantic_coverage,
        "risk": risk_coverage,
        "legal": legal_coverage,
    }

    logger.warning(
        "[6/7] Self-verification | semantic=%s | risk=%s | "
        "legal=%s | overall=%s",
        semantic_coverage["complete"],
        risk_coverage["complete"],
        legal_coverage["complete"],
        coverage_complete,
    )

    # ---------------------------------------------------------
    # 7. Final status and human review
    # ---------------------------------------------------------
    legal_review_required = any(
        item.get("status") in (
    "error",
    "insufficient_sources",
    "skipped",
)
        for item in legal_assessments
    )

    semantic_review_required = any(
        clause.get("semantic_analysis", {}).get(
            "human_review_required",
            True,
        )
        for clause in prepared_clauses
    )

    high_risk_found = any(
        clause.get("risk_level") == "HIGH"
        for clause in reviewed_clauses
    )

    grounding_warning_found = any(
        _contains_grounding_warning(
            item.get("limitations", [])
        )
        for item in legal_assessments
        if isinstance(item, dict)
    )

    risk_review_required = (
        not risk_coverage["complete"]
        or high_risk_found
    )

    human_review_required = (
        not coverage_complete
        or semantic_review_required
        or legal_review_required
        or risk_review_required
        or grounding_warning_found
        or jurisdiction == "UNKNOWN"
    )

    if not coverage_complete:
        final_status = "incomplete"

    elif human_review_required:
        final_status = "completed_with_warnings"

    else:
        final_status = "completed"

    contract["clauses"] = reviewed_clauses

    total_elapsed = time.perf_counter() - total_start

    logger.warning(
        "[7/7] Contract review finished | status=%s | "
        "semantic_coverage=%s | risk_coverage=%s | "
        "legal_coverage=%s | human_review=%s | elapsed=%.2fs",
        final_status,
        semantic_coverage["complete"],
        risk_coverage["complete"],
        legal_coverage["complete"],
        human_review_required,
        total_elapsed,
    )

    return {
        "status": final_status,
        "extraction": extraction,
        "contract_analysis": contract,
        "risk_assessment": evaluated_risks,
        "legal_assessment": legal_assessments,
        "coverage": coverage,
        "human_review_required": human_review_required,
        "verification": {
            "semantic_errors": semantic_errors,
            "risk_errors": risk_errors,
            "legal_errors": legal_errors,
            "semantic_coverage_complete": (
                semantic_coverage["complete"]
            ),
            "risk_coverage_complete": risk_coverage["complete"],
            "legal_coverage_complete": legal_coverage["complete"],
            "overall_complete": coverage_complete,
            "grounding_warning_found": grounding_warning_found,
        },
    }