"""Agentic orchestrator for legal clause analysis."""
from __future__ import annotations
from legal_rag.llm import LLMQuotaExceededError
from legal_rag.research_agent import LegalResearchAgent
from legal_rag.drafting_agent import LegalDraftingAgent
from legal_rag.schemas import ClauseInput, DISCLAIMER


class LegalOrchestrator:
    """Coordinates legal agents through a retry and decision workflow."""

    MAX_RESEARCH_ATTEMPTS = 2
    MAX_DRAFTING_ATTEMPTS = 2

    def __init__(
        self,
        research_agent: LegalResearchAgent | None = None,
        drafting_agent: LegalDraftingAgent | None = None,
    ) -> None:
        self.research_agent = research_agent or LegalResearchAgent()
        self.drafting_agent = drafting_agent or LegalDraftingAgent()

    @staticmethod
    def _error_result(
        clause_input: ClauseInput,
        explanation: str,
        error: Exception,
        query: str | None = None,
    ) -> dict:
        return {
            "contract_id": clause_input.contract_id,
            "clause_id": clause_input.clause_id,
            "query": query or clause_input.title or clause_input.clause_type,
            "status": "insufficient_sources",
            "retrieved_sources": [],
            "explanation": explanation,
            "suggested_revision": "",
            "changes_explanation": "",
            "limitations": [f"Agent error: {error}"],
            "disclaimer": DISCLAIMER,
        }

    def analyze(self, clause: dict) -> dict:
        """Analyze a clause using observe-decide-act-evaluate steps."""

        clause_input = ClauseInput.from_dict(clause)

        trace = [{
            "step": "input_validation",
            "decision": "accepted",
            "reason": "The clause passed input validation.",
        }]

        jurisdiction = clause_input.jurisdiction.strip().upper()
        risk_level = clause_input.risk_level.strip().upper()
        high_risk = risk_level == "HIGH"

        research_count = 0
        research_failed = False
        drafting_failed = False
        research = None

        # Step 1: Validate jurisdiction.
        if jurisdiction in ("", "UNKNOWN"):
            analysis = {
                "contract_id": clause_input.contract_id,
                "clause_id": clause_input.clause_id,
                "query": clause_input.title or clause_input.clause_type,
                "status": "insufficient_sources",
                "retrieved_sources": [],
                "explanation": (
                    "Legal analysis is suspended because the applicable "
                    "contract jurisdiction has not been specified."
                ),
                "suggested_revision": "",
                "changes_explanation": "",
                "limitations": [
                    "Please specify the applicable jurisdiction, "
                    "for example MA or FR."
                ],
                "disclaimer": DISCLAIMER,
            }

            trace.append({
                "step": "jurisdiction_check",
                "decision": "request_jurisdiction",
                "reason": "The applicable jurisdiction is unknown.",
            })

        else:
            trace.append({
                "step": "jurisdiction_check",
                "decision": "jurisdiction_accepted",
                "reason": f"Jurisdiction accepted: {jurisdiction}.",
            })

            # Step 2: Research with bounded retries.
            for attempt in range(1, self.MAX_RESEARCH_ATTEMPTS + 1):
                trace.append({
                    "step": "research_execution",
                    "decision": "attempt_started",
                    "attempt": attempt,
                    "reason": "The orchestrator requested legal research.",
                })

                try:
                    research = self.research_agent.research(clause_input)
                    research_count = len(research.sources)

                    trace.append({
                        "step": "legal_research",
                        "decision": (
                            "sources_found"
                            if research.sources
                            else "no_compatible_sources"
                        ),
                        "attempt": attempt,
                        "reason": (
                            f"Research returned {research_count} source(s)."
                        ),
                        "query": research.query,
                    })
                    break

                except LLMQuotaExceededError:
                    # Quota exhaustion is not a recoverable research failure.
                    # Propagate it to the contract-level orchestrator.
                    raise

                except Exception as exc:
                    trace.append({
                        "step": "legal_research",
                        "decision": "research_failed",
                        "attempt": attempt,
                        "reason": str(exc),
                    })

                    if attempt < self.MAX_RESEARCH_ATTEMPTS:
                        trace.append({
                            "step": "research_retry",
                            "decision": "retry_research",
                            "attempt": attempt + 1,
                            "reason": (
                                "Research failed; another attempt "
                                "will be made."
                            ),
                        })
                    else:
                        research_failed = True

            if research_failed:
                analysis = self._error_result(
                    clause_input,
                    "The legal research operation failed after retries.",
                    RuntimeError("Research attempts exhausted."),
                )

            else:
                # Step 3: Draft only after research has returned a result.
                for attempt in range(1, self.MAX_DRAFTING_ATTEMPTS + 1):
                    trace.append({
                        "step": "drafting_execution",
                        "decision": "attempt_started",
                        "attempt": attempt,
                        "reason": (
                            "The orchestrator requested a grounded draft."
                        ),
                    })

                    try:
                        draft_result = self.drafting_agent.draft(
                            clause_input,
                            research,
                        )
                        analysis = draft_result.to_dict()

                        trace.append({
                            "step": "legal_drafting",
                            "decision": (
                                "draft_generated"
                                if analysis.get("status") == "ok"
                                else "draft_abstained"
                            ),
                            "attempt": attempt,
                            "reason": (
                                "Drafting output was evaluated against "
                                "the research result."
                            ),
                        })
                        break

                    except LLMQuotaExceededError:
                        # Do not retry drafting when the provider quota is exhausted.
                        raise

                    except Exception as exc:
                        trace.append({
                            "step": "legal_drafting",
                            "decision": "drafting_failed",
                            "attempt": attempt,
                            "reason": str(exc),
                        })

                        if attempt < self.MAX_DRAFTING_ATTEMPTS:
                            trace.append({
                                "step": "drafting_retry",
                                "decision": "retry_drafting",
                                "attempt": attempt + 1,
                                "reason": (
                                    "Drafting failed; another attempt "
                                    "will be made."
                                ),
                            })
                        else:
                            drafting_failed = True
                            analysis = self._error_result(
                                clause_input,
                                "The legal drafting operation failed "
                                "after retries.",
                                RuntimeError("Drafting attempts exhausted."),
                                query=research.query,
                            )

        # Step 4: Evaluate the observed result.
        limitations = analysis.get("limitations", [])

        grounding_warning = any(
            any(
                term in str(item).lower()
                for term in (
                    "avertissement",
                    "tracabilite",
                    "fiabilite",
                    "warning",
                    "grounding",
                )
            )
            for item in limitations
        )

        insufficient = (
            analysis.get("status") == "insufficient_sources"
        )

        benchmark_source = any(
            source.get("source_type") == "benchmark_dataset"
            for source in analysis.get("retrieved_sources", [])
            if isinstance(source, dict)
        )

        # Step 5: Decide whether human review is required.
        human_review_required = (
            high_risk
            or insufficient
            or grounding_warning
            or benchmark_source
            or research_failed
            or drafting_failed
        )

        trace.append({
            "step": "risk_check",
            "decision": (
                "human_review_required"
                if high_risk
                else "risk_evaluated"
            ),
            "reason": (
                "The clause has a HIGH risk level."
                if high_risk
                else f"Risk level: {risk_level or 'UNKNOWN'}."
            ),
        })

        if benchmark_source:
            trace.append({
                "step": "source_validation",
                "decision": "benchmark_source_detected",
                "reason": (
                    "At least one source comes from a benchmark dataset."
                ),
            })

        if grounding_warning:
            trace.append({
                "step": "grounding_validation",
                "decision": "warning_detected",
                "reason": (
                    "The generated analysis contains grounding warnings."
                ),
            })

        # Step 6: Select the next action from observed outcomes.
        if jurisdiction in ("", "UNKNOWN"):
            next_action = "request_jurisdiction"
        elif research_failed:
            next_action = "retry_research_or_expert_review"
        elif drafting_failed:
            next_action = "retry_drafting_or_expert_review"
        elif insufficient:
            next_action = "request_legal_sources_or_expert_review"
        elif human_review_required:
            next_action = "human_legal_review"
        else:
            next_action = "analysis_completed"

        trace.append({
            "step": "next_action",
            "decision": next_action,
            "reason": "Selected from observed analysis results.",
        })


        # Step 7: Return analysis and the complete decision trace.
        return {
            **analysis,
            "orchestration": {
                "agent": "LegalOrchestrator",
                "human_review_required": human_review_required,
                "next_action": next_action,
                "research_sources_count": research_count,
                "research_attempts": sum(
                    1
                    for item in trace
                    if item["step"] == "research_execution"
                ),
                "drafting_attempts": sum(
                    1
                    for item in trace
                    if item["step"] == "drafting_execution"
                ),
                "decision_trace": trace,
            },
        }
