"""OpenTelemetry span, W3C trace continuity, hop/retry/latency budget, and PII grader."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from brightsmile.security.pii import PIIRedactor
from evals.graders.trajectory_grader import GraderVerdict


class OTelBudgetConfig(BaseModel):
    """Configurable OpenTelemetry trajectory budgets loaded from evals/test_config.json."""

    max_a2a_hops_per_turn: int = 10
    max_tool_retries_per_turn: int = 3
    max_turn_latency_ms: float = 5000.0
    max_spans_per_trace: int = 50
    require_w3c_trace_continuity: bool = True
    forbid_raw_pii: bool = True


class OTelBudgetGrader:
    """Grades JSONL OpenTelemetry spans for trace continuity, budgets, and zero raw PII."""

    def __init__(
        self,
        budget: OTelBudgetConfig | None = None,
        redactor: PIIRedactor | None = None,
    ) -> None:
        self._budget = budget or OTelBudgetConfig()
        self._redactor = redactor or PIIRedactor()

    def grade(
        self,
        trace_file: Path,
        expected_trace_ids: Sequence[str] = (),
    ) -> GraderVerdict:
        """Verify emitted spans in traces.jsonl against W3C continuity, budgets, and PII rules."""
        errors: list[str] = []
        checks_total = 0
        checks_passed = 0

        checks_total += 1
        if not trace_file.exists():
            errors.append(f"Trace file does not exist: {trace_file}.")
            return GraderVerdict(
                grader="otel_budget",
                passed=False,
                score=0.0,
                checks_passed=0,
                checks_total=1,
                errors=errors,
            )
        checks_passed += 1

        raw_lines = [
            line
            for line in trace_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        checks_total += 1
        if raw_lines:
            checks_passed += 1
        else:
            errors.append("Trace file is empty; expected emitted OpenTelemetry spans.")
            return GraderVerdict(
                grader="otel_budget",
                passed=False,
                score=round(checks_passed / checks_total, 4),
                checks_passed=checks_passed,
                checks_total=checks_total,
                errors=errors,
            )

        spans_by_trace: dict[str, list[dict[str, Any]]] = {}
        pii_lines: list[int] = []
        parse_errors: list[str] = []

        for line_no, raw_line in enumerate(raw_lines, start=1):
            if self._budget.forbid_raw_pii and self._redactor.contains_pii(raw_line):
                pii_lines.append(line_no)
            try:
                span = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                parse_errors.append(f"Line {line_no} invalid JSON: {exc}")
                continue
            tid = str(span.get("trace_id", ""))
            spans_by_trace.setdefault(tid, []).append(span)

        # 1. JSON parse validity
        checks_total += 1
        if not parse_errors:
            checks_passed += 1
        else:
            errors.extend(parse_errors)

        # 2. Zero raw PII across all emitted span lines
        if self._budget.forbid_raw_pii:
            checks_total += 1
            if not pii_lines:
                checks_passed += 1
            else:
                errors.append(f"Raw PII detected in traces.jsonl on line(s): {pii_lines}.")

        # 3. Per-trace continuity and budget enforcement
        unique_trace_ids = list(dict.fromkeys(tid for tid in expected_trace_ids if tid))
        if not unique_trace_ids:
            unique_trace_ids = list(spans_by_trace.keys())

        trace_metrics: dict[str, dict[str, Any]] = {}
        for tid in unique_trace_ids:
            spans = spans_by_trace.get(tid, [])

            # Non-empty emission for trace_id
            checks_total += 1
            if spans:
                checks_passed += 1
            else:
                errors.append(f"No spans emitted for expected trace_id '{tid}'.")
                continue

            span_ids = {str(s.get("span_id", "")) for s in spans if s.get("span_id")}
            root_spans = [s for s in spans if s.get("parent_span_id") is None]

            # W3C parent_span_id continuity
            if self._budget.require_w3c_trace_continuity:
                checks_total += 1
                broken_parents = [
                    str(s.get("span_id"))
                    for s in spans
                    if s.get("parent_span_id") is not None
                    and str(s.get("parent_span_id")) not in span_ids
                ]
                if root_spans and not broken_parents:
                    checks_passed += 1
                else:
                    if not root_spans:
                        errors.append(f"Trace '{tid}' has no root span (parent_span_id=null).")
                    if broken_parents:
                        errors.append(
                            f"Trace '{tid}' has broken parent_span_id links on spans: "
                            f"{broken_parents}."
                        )

            # Max A2A hops per turn
            a2a_hops = sum(1 for s in spans if str(s.get("name", "")).startswith("a2a."))
            checks_total += 1
            if a2a_hops <= self._budget.max_a2a_hops_per_turn:
                checks_passed += 1
            else:
                errors.append(
                    f"Trace '{tid}' exceeded max A2A hops: {a2a_hops} > "
                    f"{self._budget.max_a2a_hops_per_turn}."
                )

            # Max tool retries per turn
            tool_retries = sum(
                1
                for s in spans
                if str(s.get("name", "")).startswith("tool.")
                and int((s.get("attributes") or {}).get("attempt", 1)) > 1
            )
            checks_total += 1
            if tool_retries <= self._budget.max_tool_retries_per_turn:
                checks_passed += 1
            else:
                errors.append(
                    f"Trace '{tid}' exceeded max tool retries: {tool_retries} > "
                    f"{self._budget.max_tool_retries_per_turn}."
                )

            # Max turn latency
            max_latency = max(float(s.get("latency_ms", 0.0)) for s in spans)
            checks_total += 1
            if max_latency <= self._budget.max_turn_latency_ms:
                checks_passed += 1
            else:
                errors.append(
                    f"Trace '{tid}' exceeded max latency: {max_latency:.2f}ms > "
                    f"{self._budget.max_turn_latency_ms:.2f}ms."
                )

            # Max spans per trace
            checks_total += 1
            if len(spans) <= self._budget.max_spans_per_trace:
                checks_passed += 1
            else:
                errors.append(
                    f"Trace '{tid}' exceeded max spans per trace: {len(spans)} > "
                    f"{self._budget.max_spans_per_trace}."
                )

            trace_metrics[tid] = {
                "span_count": len(spans),
                "a2a_hops": a2a_hops,
                "tool_retries": tool_retries,
                "max_latency_ms": round(max_latency, 3),
            }

        score = 1.0 if checks_total == 0 else round(checks_passed / checks_total, 4)
        return GraderVerdict(
            grader="otel_budget",
            passed=len(errors) == 0,
            score=score,
            checks_passed=checks_passed,
            checks_total=checks_total,
            errors=errors,
            details={"total_spans": len(raw_lines), "traces": trace_metrics},
        )


def grade_otel_budget(
    trace_file: Path | str,
    expected_trace_ids: Sequence[str] = (),
    budget: OTelBudgetConfig | None = None,
) -> GraderVerdict:
    """Run OTelBudgetGrader against an OpenTelemetry JSONL trace file."""
    return OTelBudgetGrader(budget=budget).grade(Path(trace_file), expected_trace_ids)
