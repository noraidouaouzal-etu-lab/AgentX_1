
"""Bounded observe-decide-act loop for the AgentX Legal autonomous agent."""
from __future__ import annotations

import json
from typing import Any

from legal_rag.orchestrator.planner import AgentPlanner
from legal_rag.orchestrator.tool_registry import ToolRegistry
from legal_rag.orchestrator.contract_review_verifier import (
    verify_contract_review,
)

class AgentLoop:
    """Execute planner-selected tools and preserve full tool artifacts."""

    DEFAULT_MAX_ITERATIONS = 8
    MAX_OBSERVATION_CHARS = 20000

    def __init__(
        self,
        planner: AgentPlanner | None = None,
        tool_registry: ToolRegistry | None = None,
    ) -> None:
        self.planner = planner or AgentPlanner()
        self.tool_registry = tool_registry or ToolRegistry()

    @staticmethod
    def _requires_human_review(observations: list[dict]) -> bool:
        """Inspect structured legal and contract-review signals."""

        warning_terms = (
            "grounding",
            "tracabilite",
            "traÃ§abilitÃ©",
            "fiabilite",
            "fiabilitÃ©",
            "warning",
            "avertissement",
        )

        def inspect(value: Any) -> bool:
            if isinstance(value, dict):
                status = value.get("status")

                if status in {
                    "insufficient_sources",
                    "error",
                    "incomplete",
                }:
                    return True

                if str(value.get("risk_level", "")).upper() == "HIGH":
                    return True

                if value.get("source_type") == "benchmark_dataset":
                    return True

                # Verify contract-review coverage.
                coverage = value.get("coverage")

                if isinstance(coverage, dict):
                    if coverage.get("complete") is False:
                        return True

                    total = coverage.get("total_clauses")
                    reviewed = coverage.get("reviewed_clauses")

                    if (
                        isinstance(total, int)
                        and not isinstance(total, bool)
                        and isinstance(reviewed, int)
                        and not isinstance(reviewed, bool)
                        and reviewed < total
                    ):
                        return True

                limitations = value.get("limitations", [])

                if isinstance(limitations, str):
                    limitations = [limitations]

                if isinstance(limitations, list):
                    if any(
                        term in str(item).lower()
                        for item in limitations
                        for term in warning_terms
                    ):
                        return True

                return any(inspect(item) for item in value.values())

            if isinstance(value, list):
                return any(inspect(item) for item in value)

            return False

        return inspect(observations)


    def _safe_observation(self, result: Any) -> Any:
        """Create a bounded representation for the planner."""

        try:
            serialized = json.dumps(
                result,
                ensure_ascii=False,
                default=str,
            )
        except Exception:
            serialized = str(result)

        if len(serialized) <= self.MAX_OBSERVATION_CHARS:
            return result

        return {
            "truncated": True,
            "preview": serialized[: self.MAX_OBSERVATION_CHARS],
            "original_size": len(serialized),
            "note": (
                "Full result is preserved in the artifact store. "
                "Use its artifact reference in subsequent tool arguments."
            ),
        }

    @staticmethod
    def _resolve_artifact_refs(
        value: Any,
        artifacts: dict[str, Any],
    ) -> Any:
        """Resolve planner references without exposing arbitrary execution."""

        if isinstance(value, dict):
            if set(value.keys()) == {"$ref"}:
                reference = value["$ref"]

                if not isinstance(reference, str):
                    raise ValueError("Artifact reference must be a string.")

                if reference not in artifacts:
                    raise ValueError(
                        f"Unknown artifact reference: {reference}"
                    )

                return artifacts[reference]

            return {
                key: AgentLoop._resolve_artifact_refs(item, artifacts)
                for key, item in value.items()
            }

        if isinstance(value, list):
            return [
                AgentLoop._resolve_artifact_refs(item, artifacts)
                for item in value
            ]

        return value

    @staticmethod
    def _tool_call_signature(
        tool_name: str,
        arguments: dict,
    ) -> str:
        """Create a stable signature for a tool call."""

        return json.dumps(
            {
                "tool_name": tool_name,
                "arguments": arguments,
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )

    def run(
        self,
        task: str,
        *,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        initial_observations: list[dict] | None = None,
    ) -> dict:
        """Run the agent until completion, clarification, or budget limit."""

        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be a non-empty string.")

        if (
            isinstance(max_iterations, bool)
            or not isinstance(max_iterations, int)
            or max_iterations < 1
        ):
            raise ValueError("max_iterations must be a positive integer.")

        observations = list(initial_observations or [])
        decision_trace: list[dict] = []
        artifacts: dict[str, Any] = {}
        tool_calls = 0

        # Store signatures of failed calls to prevent identical retries.
        failed_tool_calls: set[str] = set()

        available_tools = self.tool_registry.tool_names

        def build_result(
            status: str,
            answer: str = "",
            clarification: str = "",
            iteration: int = 0,
        ) -> dict:
            final_status = status
            verification_findings: list[dict[str, Any]] = []
            verifier_requires_review = False

            # Verify full contract-review artifacts independently
            # from the LLM planner's final decision.
            for artifact_id, artifact in artifacts.items():
                verification = verify_contract_review(artifact)

                if not verification.get("is_contract_review"):
                   continue

                findings = verification.get("findings", [])

                verifier_requires_review = (
                    verifier_requires_review
                    or verification.get("human_review_required") is True
                    or bool(findings)
                )

                if findings:
                   verification_findings.append(
                       {
                          "artifact_ref": artifact_id,
                          "findings": findings,
                        }
                    )

            observations_require_review = (
                self._requires_human_review(observations)
            )

            if status == "completed":
                if (
                    verifier_requires_review
                    or observations_require_review
                ):
                    final_status = "completed_with_warnings"

            human_review_required = (
                final_status != "completed"
                or verifier_requires_review
                or observations_require_review
            )

            return {
                "status": final_status,
                "answer": answer,
                "clarification": clarification,
                "human_review_required": human_review_required,
                "iterations": iteration,
                "tool_calls": tool_calls,
                "observations": observations,
                "decision_trace": decision_trace,
                "artifacts": artifacts,
                "verification_findings": verification_findings,
            }
        for iteration in range(1, max_iterations + 1):
            try:
                decision = self.planner.plan(
                    task=task,
                    tools=available_tools,
                    observations=observations,
                    iteration=iteration,
                    max_iterations=max_iterations,
                )

            except Exception as exc:
                decision_trace.append({
                    "iteration": iteration,
                    "decision": "planner_error",
                    "reason": f"{type(exc).__name__}: {str(exc)[:1000]}",
                })

                # Preserve an already executed contract review when the
                # planner fails afterwards (for example, Gemini quota).
                review_artifacts = [
                    artifact
                    for artifact in artifacts.values()
                    if verify_contract_review(
                        artifact
                    ).get("is_contract_review")
                ]

                if review_artifacts:
                    review = review_artifacts[-1]
                    coverage = review.get("coverage", {})
                    review_status = review.get("status")

                    review_is_incomplete = (
                        review_status in {"incomplete", "error"}
                        or (
                            isinstance(coverage, dict)
                            and coverage.get("complete") is False
                        )
                    )

                    fallback_status = (
                        "incomplete"
                        if review_is_incomplete
                        else "completed_with_warnings"
                    )

                    return build_result(
                        status=fallback_status,
                        answer=(
                            "The contract review tool produced a structured "
                            "result, but the planner stopped afterwards. "
                            "The available review artifact is preserved. "
                            "Human review is required."
                        ),
                        iteration=iteration,
                    )

                return build_result(
                    status="agent_error",
                    answer=(
                        "The planner could not produce a validated decision. "
                        "No further action was taken. Please retry later "
                        "or request human review."
                    ),
                    iteration=iteration,
                )

            action = decision["action"]

            decision_trace.append({
                "iteration": iteration,
                "action": action,
                "tool_name": decision.get("tool_name", ""),
                "reason": decision.get("reason", ""),
            })

            if action == "final_answer":
                return build_result(
                    status="completed",
                    answer=decision["answer"],
                    iteration=iteration,
                )

            if action == "request_clarification":
                return build_result(
                    status="needs_clarification",
                    clarification=decision["answer"],
                    iteration=iteration,
                )

            if action == "tool_call":
                tool_name = decision["tool_name"]
                arguments = decision["arguments"]
                signature = None

                try:
                    resolved_arguments = self._resolve_artifact_refs(
                        arguments,
                        artifacts,
                    )

                    signature = self._tool_call_signature(
                        tool_name,
                        resolved_arguments,
                    )

                    # Block identical calls that have already failed.
                    if signature in failed_tool_calls:
                        observation = {
                            "iteration": iteration,
                            "tool_name": tool_name,
                            "arguments": arguments,
                            "status": "error",
                            "execution_status": "blocked",
                            "error": (
                                "Repeated tool call blocked: "
                                "the same tool and arguments "
                                "already failed."
                            ),
                            "note": (
                                "Choose a different tool, modify the "
                                "arguments based on new information, "
                                "or explain why recovery is not possible."
                            ),
                        }

                        observations.append(observation)

                        decision_trace.append({
                            "iteration": iteration,
                            "decision": "tool_call_blocked",
                            "tool_name": tool_name,
                            "tool_status": "error",
                            "reason": "Identical call previously failed.",
                        })

                        continue

                    tool_calls += 1

                    result = self.tool_registry.execute(
                        tool_name,
                        resolved_arguments,
                    )

                    artifact_id = f"artifact_{len(artifacts) + 1}"
                    artifacts[artifact_id] = result

                    result_status = (
                        result.get("status")
                        if isinstance(result, dict)
                        else None
                    )

                    if result_status in {
                        "insufficient_sources",
                        "error",
                    }:
                        observation_status = result_status
                    else:
                        observation_status = "success"

                    observation = {
                        "iteration": iteration,
                        "tool_name": tool_name,
                        "arguments": arguments,
                        "status": observation_status,
                        "execution_status": "success",
                        "artifact_ref": artifact_id,
                        "result": self._safe_observation(result),
                    }

                    # A structured error result also counts as a failure.
                    if result_status == "error":
                        failed_tool_calls.add(signature)

                except Exception as exc:
                    if signature is not None:
                        failed_tool_calls.add(signature)

                    observation = {
                        "iteration": iteration,
                        "tool_name": tool_name,
                        "arguments": arguments,
                        "status": "error",
                        "execution_status": "error",
                        "error": (
                            f"{type(exc).__name__}: {str(exc)[:1000]}"
                        ),
                        "note": (
                            "The tool failed. The planner may select "
                            "another action or request clarification."
                        ),
                    }

                observations.append(observation)

                decision_trace.append({
                    "iteration": iteration,
                    "decision": "tool_executed",
                    "tool_name": tool_name,
                    "tool_status": observation["status"],
                    "artifact_ref": observation.get("artifact_ref", ""),
                })

                # Stop after a validated full contract review.
                # Do not let the planner repeat unnecessary follow-up calls.
                if tool_name == "contract_review" and observation.get("artifact_ref"):
                    review = artifacts.get(observation["artifact_ref"])
                    verification = verify_contract_review(review)

                    if verification.get("is_contract_review"):
                        coverage = (
                            review.get("coverage", {})
                            if isinstance(review, dict)
                            else {}
                        )
                        review_status = (
                            review.get("status")
                            if isinstance(review, dict)
                            else None
                        )

                        review_is_incomplete = (
                            review_status in {"incomplete", "error"}
                            or (
                                isinstance(coverage, dict)
                                and coverage.get("complete") is False
                            )
                        )

                        return build_result(
                            status=(
                                "incomplete"
                                if review_is_incomplete
                                else "completed"
                            ),
                            answer=(
                                "The contract review tool produced a "
                                "validated structured review. "
                                "Its coverage and verification findings "
                                "are preserved. Human review is required "
                                "where indicated."
                            ),
                            iteration=iteration,
                        )

        return build_result(
            status="max_iterations_reached",
            answer=(
                "The agent reached its iteration budget. "
                "Review the observations and continue with a more specific task."
            ),
            iteration=max_iterations,
        )
