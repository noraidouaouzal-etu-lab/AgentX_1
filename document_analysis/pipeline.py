"""PDF contract analysis coordinated by the autonomous AgentLoop."""
from __future__ import annotations

from typing import Any

from legal_rag.orchestrator.agent_loop import AgentLoop
from legal_rag.orchestrator.contract_review import review_contract
from document_analysis.extraction.pdf_extractor import extract_text_from_pdf
from document_analysis.understanding.contract_analyzer import detect_jurisdiction


def analyze_pdf_contract(
    pdf_path: str,
    jurisdiction: str = "unknown",
) -> dict[str, Any]:
    """
    Run a complete PDF contract review through the LLM-driven AgentLoop.

    If the planner fails to produce a structured contract_review artifact,
    execute a controlled direct fallback.

    Fallback execution is explicitly marked as non-autonomous and requires
    human legal review.
    """

    if not isinstance(pdf_path, str) or not pdf_path.strip():
        raise ValueError("pdf_path must be a non-empty string.")

    if not isinstance(jurisdiction, str) or not jurisdiction.strip():
        jurisdiction = "unknown"

    pdf_path = pdf_path.strip()
    jurisdiction = jurisdiction.strip().upper()

    # Infer governing law from explicit PDF text when not supplied.
    if jurisdiction == "UNKNOWN":
        try:
            preflight = extract_text_from_pdf(pdf_path)
            detected = detect_jurisdiction(
                preflight.get("full_text", "")
            )
            jurisdiction = detected.upper()
        except FileNotFoundError:
            jurisdiction = "UNKNOWN"
    task = (
        "Perform a complete legal and risk review of this contract PDF. "
        "Use the contract_review tool as the primary tool. "
        f"PDF path: {pdf_path}. "
        f"Jurisdiction: {jurisdiction}. "
        "Review every extracted clause, evaluate risks, perform grounded "
        "legal research and drafting, and verify clause coverage. "
        "Do not invent missing information. "
        "Report whether human legal review is required."
    )

    # ---------------------------------------------------------
    # 1. Autonomous execution attempt
    # ---------------------------------------------------------
    agent = AgentLoop()

    agent_result = agent.run(
        task,
        max_iterations=3,
    )

    if not isinstance(agent_result, dict):
        agent_result = {
            "status": "agent_error",
            "answer": "The AgentLoop returned an invalid result.",
            "clarification": "",
            "iterations": 0,
            "tool_calls": [],
            "observations": [],
            "artifacts": {},
            "decision_trace": [],
            "human_review_required": True,
        }

    # ---------------------------------------------------------
    # 2. Retrieve contract_review artifact
    # ---------------------------------------------------------
    review_result = None

    observations = agent_result.get("observations", [])
    artifacts = agent_result.get("artifacts", {})

    if isinstance(observations, list) and isinstance(artifacts, dict):
        for observation in observations:
            if not isinstance(observation, dict):
                continue

            if observation.get("tool_name") != "contract_review":
                continue

            artifact_ref = observation.get("artifact_ref")

            if artifact_ref:
                candidate = artifacts.get(artifact_ref)

                if isinstance(candidate, dict):
                    review_result = candidate
                    break

    # ---------------------------------------------------------
    # 3. Controlled fallback if planner did not produce artifact
    # ---------------------------------------------------------
    fallback_used = False

    if not isinstance(review_result, dict):
        planner_status = agent_result.get("status")
        planner_answer = agent_result.get("answer", "")
        planner_clarification = agent_result.get(
            "clarification", ""
        )

        planner_details = (
            planner_clarification
            or planner_answer
            or "The planner did not execute the contract_review tool."
        )

        try:
            review_result = review_contract(
                pdf_path=pdf_path,
                jurisdiction=jurisdiction,
            )

            if not isinstance(review_result, dict):
                raise TypeError(
                    "review_contract returned a non-dictionary result."
                )

            fallback_used = True

            # Explicitly mark that the planner did not orchestrate
            # this successful fallback execution.
            agent_result["status"] = "completed_with_warnings"
            agent_result["answer"] = (
                "The autonomous planner did not produce a structured "
                "review result. The contract_review workflow was "
                "executed through a controlled fallback. "
                "Human legal review is required."
            )
            agent_result["human_review_required"] = True

            decision_trace = agent_result.get(
                "decision_trace", []
            )

            if not isinstance(decision_trace, list):
                decision_trace = []

            decision_trace.append(
                {
                    "decision": "controlled_fallback",
                    "reason": (
                        f"Planner status: {planner_status}. "
                        f"Planner details: {str(planner_details)[:1000]}"
                    ),
                    "tool_name": "contract_review",
                    "execution_mode": "direct_fallback",
                    "human_review_required": True,
                }
            )

            agent_result["decision_trace"] = decision_trace

        except Exception as fallback_error:
            raise RuntimeError(
                "The autonomous contract review did not produce "
                "a structured result, and the controlled fallback "
                "also failed. "
                f"Agent status: {planner_status}. "
                f"Planner details: {planner_details}. "
                f"Fallback error: "
                f"{type(fallback_error).__name__}: "
                f"{fallback_error}"
            ) from fallback_error

    # ---------------------------------------------------------
    # 4. Validate coverage
    # ---------------------------------------------------------
    coverage = review_result.get("coverage", {})

    if not isinstance(coverage, dict):
        coverage = {}

    coverage_complete = coverage.get("complete") is True

    legal_assessments = review_result.get(
        "legal_assessment", []
    )

    if not isinstance(legal_assessments, list):
        legal_assessments = []

    legal_review_required = any(
        isinstance(item, dict)
        and item.get("status") in (
            "error",
            "insufficient_sources",
        )
        for item in legal_assessments
    )

    # ---------------------------------------------------------
    # 5. Determine execution status
    # ---------------------------------------------------------
    agent_execution_complete = agent_result.get("status") in (
        "completed",
        "completed_with_warnings",
    )

    review_execution_complete = review_result.get("status") in (
        "completed",
        "completed_with_warnings",
    )

    execution_complete = (
        agent_execution_complete
        and review_execution_complete
    )

    if not execution_complete or not coverage_complete:
        final_status = "incomplete"

    elif (
        fallback_used
        or legal_review_required
        or review_result.get("status") == "completed_with_warnings"
        or agent_result.get("status") == "completed_with_warnings"
    ):
        final_status = "completed_with_warnings"

    else:
        final_status = "completed"

    # ---------------------------------------------------------
    # 6. Human review decision
    # ---------------------------------------------------------
    human_review_required = (
        fallback_used
        or agent_result.get("human_review_required", False)
        or review_result.get("human_review_required", False)
        or legal_review_required
        or not coverage_complete
        or final_status != "completed"
    )

    # ---------------------------------------------------------
    # 7. Preserve result structure for existing callers
    # ---------------------------------------------------------
    return {
        "status": final_status,
        "extraction": review_result.get("extraction", {}),
        "contract_analysis": review_result.get(
            "contract_analysis", {}
        ),
        "risk_assessment": review_result.get(
            "risk_assessment", []
        ),
        "legal_assessment": legal_assessments,
        "coverage": coverage,
        "human_review_required": human_review_required,
        "agent": {
            "status": agent_result.get("status"),
            "answer": agent_result.get("answer"),
            "iterations": agent_result.get("iterations"),
            "tool_calls": agent_result.get("tool_calls"),
            "decision_trace": agent_result.get(
                "decision_trace", []
            ),
            "fallback_used": fallback_used,
        },
    }


if __name__ == "__main__":
    pdf_path = input("Enter contract PDF path: ").strip()
    jurisdiction = input(
        "Enter jurisdiction (MA, FR, ...): "
    ).strip()

    try:
        result = analyze_pdf_contract(
            pdf_path,
            jurisdiction=jurisdiction or "unknown",
        )

        print("\n===== CONTRACT REVIEW =====")
        print("Status:", result["status"])
        print("Agent status:", result["agent"]["status"])
        print("Fallback used:", result["agent"]["fallback_used"])
        print("Agent iterations:", result["agent"]["iterations"])
        print("Tool calls:", result["agent"]["tool_calls"])
        print(
            "Human review required:",
            result["human_review_required"],
        )

        extraction = result["extraction"]
        contract = result["contract_analysis"]

        print("\n===== CONTRACT INFORMATION =====")
        print("Filename:", extraction.get("filename"))
        print("Pages:", extraction.get("total_pages"))
        print(
            "Language:",
            contract.get("metadata", {}).get("language"),
        )

        print("\n===== CLAUSE COVERAGE =====")
        print("Total:", result["coverage"].get("total_clauses"))
        print("Reviewed:", result["coverage"].get("reviewed_clauses"))
        print("Complete:", result["coverage"].get("complete"))

        print("\n===== RISK ASSESSMENT =====")
        for risk in result["risk_assessment"]:
            print("\nClause:", risk.get("title"))
            print("Risk level:", risk.get("risk_level"))
            print("Score:", risk.get("risk_score"))
            print("Indicators:", risk.get("risk_indicators"))
            print("Reason:", risk.get("reason"))

        print("\n===== AGENT DECISION TRACE =====")
        for step in result["agent"]["decision_trace"]:
            print(step)

    except Exception as error:
        print("Error:", error)