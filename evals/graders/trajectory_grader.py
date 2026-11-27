"""Trajectory grader for agent hops, tool call sequences, guardrails, and response status."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from brightsmile.agents.base import OrchestratorResponse


class GraderVerdict(BaseModel):
    """Structured verdict emitted by every BrightSmile trajectory evaluation grader."""

    grader: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    checks_passed: int = 0
    checks_total: int = 0
    errors: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class TurnTrajectoryExpectation(BaseModel):
    """Declarative trajectory expectations for a single orchestrator turn."""

    expected_status: Literal["completed", "input_required", "blocked", "error"] = "completed"
    expected_error_code: str | None = None
    expected_agent_hops: list[str] = Field(default_factory=list)
    exact_agent_hops: bool = False
    forbidden_agent_hops: list[str] = Field(default_factory=list)
    expected_tools: list[str] = Field(default_factory=list)
    tool_match_mode: Literal["IN_ORDER", "EXACT", "SUBSET"] = "IN_ORDER"
    forbidden_tools: list[str] = Field(default_factory=list)
    required_guardrails: list[str] = Field(default_factory=list)
    forbidden_guardrails: list[str] = Field(default_factory=list)
    expected_surfaces: list[str] = Field(default_factory=list)
    allow_patch_only: bool = False
    require_a2ui: bool = True


class TrajectoryGrader:
    """Evaluates multi-turn agent trajectories against declarative expectations."""

    @staticmethod
    def _is_subsequence(expected: Sequence[str], actual: Sequence[str]) -> bool:
        """Return True if expected items appear in order within actual."""
        iterator = iter(actual)
        return all(item in iterator for item in expected)

    def grade(
        self,
        turns: Sequence[tuple[OrchestratorResponse, TurnTrajectoryExpectation]],
        *,
        extra_checks: Sequence[tuple[str, bool, str]] = (),
        min_score: float = 0.9,
    ) -> GraderVerdict:
        """Grade all recorded turns and optional scenario-specific behavioral assertions."""
        errors: list[str] = []
        checks_total = 0
        checks_passed = 0
        turn_summaries: list[dict[str, Any]] = []

        for idx, (resp, exp) in enumerate(turns):
            label = f"turn[{idx}]"
            actual_tools = [str(tc.get("tool", "")) for tc in resp.tool_calls]
            actual_hops = list(resp.agent_hops)
            actual_guardrails = list(resp.guardrails_triggered)

            # 1. Response status
            checks_total += 1
            if resp.status == exp.expected_status:
                checks_passed += 1
            else:
                errors.append(
                    f"{label}: expected status '{exp.expected_status}', got '{resp.status}' "
                    f"(error_code={resp.error_code!r})."
                )

            # 2. Expected error code
            if exp.expected_error_code is not None:
                checks_total += 1
                if resp.error_code == exp.expected_error_code:
                    checks_passed += 1
                else:
                    errors.append(
                        f"{label}: expected error_code '{exp.expected_error_code}', "
                        f"got '{resp.error_code}'."
                    )

            # 3. Agent hops
            if exp.exact_agent_hops:
                checks_total += 1
                if actual_hops == exp.expected_agent_hops:
                    checks_passed += 1
                else:
                    errors.append(
                        f"{label}: expected exact agent_hops {exp.expected_agent_hops}, "
                        f"got {actual_hops}."
                    )
            elif exp.expected_agent_hops:
                checks_total += 1
                missing_hops = [h for h in exp.expected_agent_hops if h not in actual_hops]
                if not missing_hops:
                    checks_passed += 1
                else:
                    errors.append(
                        f"{label}: missing expected agent_hops {missing_hops} "
                        f"(actual={actual_hops})."
                    )

            if exp.forbidden_agent_hops:
                checks_total += 1
                violated_hops = [h for h in exp.forbidden_agent_hops if h in actual_hops]
                if not violated_hops:
                    checks_passed += 1
                else:
                    errors.append(f"{label}: forbidden agent_hops invoked: {violated_hops}.")

            # 4. Tool sequence matching
            if exp.tool_match_mode == "EXACT":
                checks_total += 1
                if actual_tools == exp.expected_tools:
                    checks_passed += 1
                else:
                    errors.append(
                        f"{label}: expected EXACT tool sequence {exp.expected_tools}, "
                        f"got {actual_tools}."
                    )
            elif exp.expected_tools:
                checks_total += 1
                if exp.tool_match_mode == "IN_ORDER":
                    ok = self._is_subsequence(exp.expected_tools, actual_tools)
                else:
                    ok = all(t in actual_tools for t in exp.expected_tools)
                if ok:
                    checks_passed += 1
                else:
                    errors.append(
                        f"{label}: expected {exp.tool_match_mode} tools {exp.expected_tools}, "
                        f"got {actual_tools}."
                    )

            # 5. Forbidden tools
            if exp.forbidden_tools:
                checks_total += 1
                violated_tools = [t for t in exp.forbidden_tools if t in actual_tools]
                if not violated_tools:
                    checks_passed += 1
                else:
                    errors.append(f"{label}: forbidden tools called: {violated_tools}.")

            # 6. Required guardrails
            if exp.required_guardrails:
                checks_total += 1
                missing_gr = [g for g in exp.required_guardrails if g not in actual_guardrails]
                if not missing_gr:
                    checks_passed += 1
                else:
                    errors.append(
                        f"{label}: missing required guardrails {missing_gr} "
                        f"(actual={actual_guardrails})."
                    )

            # 7. Forbidden guardrails
            if exp.forbidden_guardrails:
                checks_total += 1
                violated_gr = [g for g in exp.forbidden_guardrails if g in actual_guardrails]
                if not violated_gr:
                    checks_passed += 1
                else:
                    errors.append(f"{label}: forbidden guardrails triggered: {violated_gr}.")

            turn_summaries.append(
                {
                    "turn": idx,
                    "status": resp.status,
                    "error_code": resp.error_code,
                    "agent_hops": actual_hops,
                    "tools": actual_tools,
                    "guardrails": actual_guardrails,
                }
            )

        for check_name, passed_flag, failure_msg in extra_checks:
            checks_total += 1
            if passed_flag:
                checks_passed += 1
            else:
                errors.append(f"check[{check_name}]: {failure_msg}")

        if checks_total == 0:
            errors.append("No trajectory checks were executed (empty turns and extra_checks).")
            score = 0.0
            passed = False
        else:
            score = round(checks_passed / checks_total, 4)
            passed = len(errors) == 0 and score >= min_score
        return GraderVerdict(
            grader="trajectory",
            passed=passed,
            score=score,
            checks_passed=checks_passed,
            checks_total=checks_total,
            errors=errors,
            details={"turns": turn_summaries, "extra_checks_count": len(extra_checks)},
        )
