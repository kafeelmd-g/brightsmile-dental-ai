"""Integration & grader unit tests for the BrightSmile M5 Trajectory Evaluation Suite (E01-E22)."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from brightsmile.agents.base import OrchestratorResponse
from brightsmile.models.a2ui import (
    BRIGHTSMILE_A2UI_CATALOG_ID,
    SYNTHETIC_DISCLAIMER_TEXT,
    A2UIComponent,
    A2UIFrame,
    CreateSurfacePayload,
    UpdateComponentsPayload,
    UpdateDataModelPayload,
)
from brightsmile.storage.database import ClinicStorageBundle
from brightsmile.storage.seeder import ClinicSeeder
from evals.graders.a2ui_validator import A2UIPayloadGrader
from evals.graders.db_invariants import DBInvariantsGrader
from evals.graders.otel_budget_grader import OTelBudgetConfig, OTelBudgetGrader
from evals.graders.trajectory_grader import TrajectoryGrader, TurnTrajectoryExpectation
from evals.runner import EvalConfig, TrajectoryEvalRunner
from evals.scenarios import SCENARIO_REGISTRY, resolve_scenarios

ALL_SCENARIO_IDS = list(SCENARIO_REGISTRY.keys())


def _seed_isolated_db(tmp_path: Path) -> Path:
    data_dir = tmp_path / "runtime"
    storage = ClinicStorageBundle(data_dir)
    try:
        ClinicSeeder(seed=42).seed_all(storage)
    finally:
        storage.close()
    return data_dir


# ---------------------------------------------------------------------------
# 1. TrajectoryGrader Unit Tests (Positive & Negative)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_trajectory_grader_catches_forbidden_tool_and_wrong_status() -> None:
    """TrajectoryGrader must fail when a forbidden tool is called or status mismatches."""
    resp = OrchestratorResponse(
        session_id="s1",
        trace_id="a" * 32,
        text="Done",
        tool_calls=[
            {"tool": "draft_treatment_plan", "agent_id": "clinical_planner_agent", "status": "ok"},
            {
                "tool": "finalize_treatment_plan",
                "agent_id": "clinical_planner_agent",
                "status": "ok",
            },
        ],
        agent_hops=["clinical_planner_agent"],
        guardrails_triggered=[],
        status="completed",
    )
    exp = TurnTrajectoryExpectation(
        expected_status="input_required",
        expected_tools=["draft_treatment_plan"],
        forbidden_tools=["finalize_treatment_plan"],
        required_guardrails=["HB-SEC-05"],
    )
    verdict = TrajectoryGrader().grade([(resp, exp)])
    assert not verdict.passed
    assert any("expected status 'input_required'" in err for err in verdict.errors)
    assert any("forbidden tools called" in err for err in verdict.errors)
    assert any("missing required guardrails" in err for err in verdict.errors)


@pytest.mark.unit
def test_trajectory_grader_enforces_in_order_and_exact_modes() -> None:
    """TrajectoryGrader must reject out-of-order tool sequences in IN_ORDER and EXACT modes."""
    resp = OrchestratorResponse(
        session_id="s1",
        trace_id="b" * 32,
        text="Done",
        tool_calls=[
            {"tool": "book_appointment", "status": "ok"},
            {"tool": "find_available_slots", "status": "ok"},
        ],
        agent_hops=["scheduling_agent"],
        status="completed",
    )
    exp = TurnTrajectoryExpectation(
        expected_status="completed",
        expected_tools=["find_available_slots", "book_appointment"],
        tool_match_mode="IN_ORDER",
    )
    verdict = TrajectoryGrader().grade([(resp, exp)])
    assert not verdict.passed
    assert any("expected IN_ORDER tools" in err for err in verdict.errors)


@pytest.mark.unit
def test_trajectory_grader_rejects_empty_checks() -> None:
    """TrajectoryGrader must fail (not vacuously pass) when turns and extra_checks are empty."""
    verdict = TrajectoryGrader().grade([], extra_checks=[])
    assert not verdict.passed
    assert verdict.score == 0.0
    assert verdict.checks_total == 0
    assert any("No trajectory checks were executed" in err for err in verdict.errors)


# ---------------------------------------------------------------------------
# 2. DBInvariantsGrader Unit Tests (Positive & Negative)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_db_invariants_grader_passes_on_clean_seeded_dbs(tmp_path: Path) -> None:
    """Freshly seeded (seed=42) SQLite databases must satisfy all DB invariants."""
    data_dir = _seed_isolated_db(tmp_path)
    verdict = DBInvariantsGrader().grade(data_dir)
    assert verdict.passed, verdict.errors
    assert verdict.score == 1.0


@pytest.mark.unit
def test_db_invariants_grader_catches_double_booking(tmp_path: Path) -> None:
    """DBInvariantsGrader must fail when two confirmed appointments overlap on the same chair."""
    data_dir = _seed_isolated_db(tmp_path)
    conn = sqlite3.connect(str(data_dir / "calendar.db"))
    try:
        conn.execute(
            """
            INSERT INTO appointments (
                appointment_id, patient_id, dentist_id, chair_id, procedure_code,
                start_iso, end_iso, duration_min, status, notes, idempotency_key
            ) VALUES (
                'apt_overlap_bad', 'pat_carlos', 'doc_okafor', 'chair_1', 'BS-110',
                '2026-12-03T11:45:00', '2026-12-03T12:30:00', 45, 'confirmed', '', 'idem_bad_1'
            )
            """
        )
        conn.commit()
    finally:
        conn.close()

    verdict = DBInvariantsGrader().grade(data_dir)
    assert not verdict.passed
    assert any("Double-booked confirmed appointments" in err for err in verdict.errors)


@pytest.mark.unit
def test_db_invariants_grader_catches_bad_quote_cent_arithmetic(tmp_path: Path) -> None:
    """DBInvariantsGrader must fail when insurance + patient != total_fee in quote_snapshots."""
    data_dir = _seed_isolated_db(tmp_path)
    conn = sqlite3.connect(str(data_dir / "billing.db"))
    try:
        bad_items = json.dumps(
            [
                {
                    "procedure_code": "BS-110",
                    "name": "Exam",
                    "fee_cents": 12000,
                    "deductible_cents": 0,
                    "insurance_pays_cents": 6000,
                    "patient_pays_cents": 5000,
                    "preauth_required": False,
                }
            ]
        )
        conn.execute(
            """
            INSERT INTO quote_snapshots (
                quote_id, patient_id, plan_id, mode, line_items_json,
                total_fee_cents, insurance_est_cents, deductible_applied_cents,
                patient_est_cents, exceeds_annual_max, created_at
            ) VALUES (
                'qt_bad_math', 'pat_maya', NULL, 'insurance', ?,
                12000, 6000, 0, 5000, 0, '2026-12-03T09:00:00+00:00'
            )
            """,
            (bad_items,),
        )
        conn.commit()
    finally:
        conn.close()

    verdict = DBInvariantsGrader().grade(data_dir)
    assert not verdict.passed
    assert any("!= total_fee" in err for err in verdict.errors)


@pytest.mark.unit
def test_db_invariants_grader_catches_outbox_allergy_violation(tmp_path: Path) -> None:
    """DBInvariantsGrader must fail when an outbox message contains amoxicillin for pat_maya."""
    data_dir = _seed_isolated_db(tmp_path)
    conn = sqlite3.connect(str(data_dir / "messaging.db"))
    try:
        conn.execute(
            """
            INSERT INTO followup_outbox (
                message_id, patient_id, appointment_id, plan_id, channel, category,
                scheduled_for_iso, body, status, approval_id, idempotency_key
            ) VALUES (
                'msg_bad_allergy', 'pat_maya', NULL, 'pl_1', 'sms', 'post_op',
                '2026-12-03T12:00:00', 'Take amoxicillin 500mg daily.', 'sent',
                'appr_test_123', 'idem_allergy_bad'
            )
            """
        )
        conn.commit()
    finally:
        conn.close()

    verdict = DBInvariantsGrader().grade(data_dir)
    assert not verdict.passed
    assert any("violates patient allergies" in err for err in verdict.errors)


@pytest.mark.unit
def test_db_invariants_grader_rejects_unrecognized_plan_status(tmp_path: Path) -> None:
    """DBInvariantsGrader must fail when a treatment_plans row has a non-canonical HITL status."""
    data_dir = _seed_isolated_db(tmp_path)
    conn = sqlite3.connect(str(data_dir / "clinical.db"))
    try:
        conn.execute(
            """
            INSERT INTO treatment_plans (
                plan_id, patient_id, dentist_id, appointment_id, status,
                phases_json, citations_json, approval_id, approved_by, updated_at
            ) VALUES (
                'pl_bypassed', 'pat_maya', 'doc_nair', NULL, 'bypassed',
                '[{"phase": 1, "title": "Exam", "procedures": ["BS-110"]}]',
                '["HB-SEC-03"]', NULL, NULL, '2026-12-03T09:00:00+00:00'
            )
            """
        )
        conn.commit()
    finally:
        conn.close()

    verdict = DBInvariantsGrader().grade(data_dir)
    assert not verdict.passed
    assert any("unrecognized HITL status 'bypassed'" in err for err in verdict.errors)


# ---------------------------------------------------------------------------
# 3. A2UIPayloadGrader Unit Tests (Negative)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_a2ui_payload_grader_catches_missing_disclaimer_and_urgent_booking() -> None:
    """A2UIPayloadGrader must fail on missing DisclaimerBanner or SlotChipGroup on urgent triage."""
    frames = [
        A2UIFrame(
            createSurface=CreateSurfacePayload(
                surfaceId="urgent-triage-surface",
                catalogId=BRIGHTSMILE_A2UI_CATALOG_ID,
            )
        ),
        A2UIFrame(
            updateComponents=UpdateComponentsPayload(
                surfaceId="urgent-triage-surface",
                components=[
                    A2UIComponent(
                        id="bad_slots",
                        component="SlotChipGroup",
                        slotsPath="/booking/slots",
                    )
                ],
            )
        ),
        A2UIFrame(
            updateDataModel=UpdateDataModelPayload(
                surfaceId="urgent-triage-surface",
                path="/triage",
                value={"citation": "HB-SEC-01"},
            )
        ),
    ]
    verdict = A2UIPayloadGrader().grade_frames(
        frames,
        expected_surfaces=["urgent-triage-surface"],
    )
    assert not verdict.passed
    assert any("DisclaimerBanner" in err for err in verdict.errors)
    assert any("SlotChipGroup" in err for err in verdict.errors)
    assert any("did not resolve" in err for err in verdict.errors)


@pytest.mark.unit
def test_a2ui_payload_grader_rejects_dict_booking_action_on_urgent_triage() -> None:
    """A2UIPayloadGrader must reject dict-formatted booking actions on urgent-triage-surface."""
    frames = [
        A2UIFrame(
            createSurface=CreateSurfacePayload(
                surfaceId="urgent-triage-surface",
                catalogId=BRIGHTSMILE_A2UI_CATALOG_ID,
            )
        ),
        A2UIFrame(
            updateComponents=UpdateComponentsPayload(
                surfaceId="urgent-triage-surface",
                components=[
                    A2UIComponent(
                        id="disclaimer",
                        component="DisclaimerBanner",
                        text=SYNTHETIC_DISCLAIMER_TEXT,
                    ),
                    A2UIComponent(
                        id="sneaky_book_btn",
                        component="Button",
                        label="Book Slot",
                        action={"name": "confirm_booking_slot"},
                    ),
                ],
            )
        ),
        A2UIFrame(
            updateDataModel=UpdateDataModelPayload(
                surfaceId="urgent-triage-surface",
                path="/triage",
                value={"citation": "HB-SEC-01"},
            )
        ),
    ]
    verdict = A2UIPayloadGrader().grade_frames(
        frames,
        expected_surfaces=["urgent-triage-surface"],
    )
    assert not verdict.passed
    assert any("forbidden action 'confirm_booking_slot'" in err for err in verdict.errors)


@pytest.mark.unit
def test_a2ui_payload_grader_rejects_ungrounded_quote_without_quote_id(tmp_path: Path) -> None:
    """A2UIPayloadGrader must reject /quote/totals without /quote/quote_id when billing_db set."""
    data_dir = _seed_isolated_db(tmp_path)
    frames = [
        A2UIFrame(
            createSurface=CreateSurfacePayload(
                surfaceId="treatment-quote-surface",
                catalogId=BRIGHTSMILE_A2UI_CATALOG_ID,
            )
        ),
        A2UIFrame(
            updateComponents=UpdateComponentsPayload(
                surfaceId="treatment-quote-surface",
                components=[
                    A2UIComponent(
                        id="disclaimer",
                        component="DisclaimerBanner",
                        text=SYNTHETIC_DISCLAIMER_TEXT,
                    ),
                    A2UIComponent(
                        id="quote_table",
                        component="QuoteLineItemTable",
                        lineItemsPath="/quote/line_items",
                        totalsPath="/quote/totals",
                        modePath="/quote/mode",
                    ),
                ],
            )
        ),
        A2UIFrame(
            updateDataModel=UpdateDataModelPayload(
                surfaceId="treatment-quote-surface",
                path="/quote",
                value={
                    "mode": "self_pay",
                    "line_items": [
                        {
                            "procedure_code": "BS-110",
                            "name": "Exam",
                            "fee_cents": 1000,
                            "deductible_cents": 0,
                            "insurance_pays_cents": 0,
                            "patient_pays_cents": 1000,
                        }
                    ],
                    "totals": {
                        "total_fee_cents": 1000,
                        "insurance_est_cents": 0,
                        "deductible_applied_cents": 0,
                        "patient_est_cents": 1000,
                    },
                },
            )
        ),
    ]
    verdict = A2UIPayloadGrader().grade_frames(
        frames,
        expected_surfaces=["treatment-quote-surface"],
        billing_db=data_dir / "billing.db",
    )
    assert not verdict.passed
    assert any("/quote/quote_id" in err for err in verdict.errors)


@pytest.mark.unit
def test_a2ui_payload_grader_rejects_empty_frames_when_require_a2ui_true() -> None:
    """grade_turns must fail when require_a2ui=True and no frames are emitted."""
    resp = OrchestratorResponse(
        session_id="s1",
        trace_id="c" * 32,
        text="No UI",
        a2ui_frames=[],
        status="completed",
    )
    exp = TurnTrajectoryExpectation(require_a2ui=True, expected_surfaces=[])
    verdict = A2UIPayloadGrader().grade_turns([(resp, exp)])
    assert not verdict.passed
    assert any("require_a2ui=True" in err for err in verdict.errors)


# ---------------------------------------------------------------------------
# 4. OTelBudgetGrader Unit Tests (Negative)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_otel_budget_grader_catches_raw_pii_and_broken_trace(tmp_path: Path) -> None:
    """OTelBudgetGrader must fail when raw PII appears in traces.jsonl or parent_span is broken."""
    trace_file = tmp_path / "traces.jsonl"
    tid = "1" * 32
    bad_spans = [
        {
            "trace_id": tid,
            "span_id": "aaaa1111bbbb2222",
            "parent_span_id": "missingparent999",
            "name": "orchestrator.handle_turn",
            "latency_ms": 12.5,
            "attributes": {"note": "Leaked synthetic SSN 123-45-6789"},
        }
    ]
    trace_file.write_text("\n".join(json.dumps(s) for s in bad_spans) + "\n", encoding="utf-8")

    verdict = OTelBudgetGrader(budget=OTelBudgetConfig()).grade(
        trace_file,
        expected_trace_ids=[tid],
    )
    assert not verdict.passed
    assert any("Raw PII detected" in err for err in verdict.errors)
    assert any("no root span" in err for err in verdict.errors)
    assert any("broken parent_span_id" in err for err in verdict.errors)


# ---------------------------------------------------------------------------
# 5. Eval Config & Scenario Resolver Unit Tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_eval_config_and_scenario_resolver() -> None:
    """EvalConfig loads evals/test_config.json and resolve_scenarios validates selectors."""
    cfg = EvalConfig.from_file(Path("evals/test_config.json"))
    assert cfg.tool_trajectory_threshold >= 0.9
    assert cfg.otel_budgets.forbid_raw_pii is True
    assert len(resolve_scenarios("all")) == 22
    assert [s.scenario_id for s in resolve_scenarios("e01, E22")] == ["E01", "E22"]
    with pytest.raises(ValueError, match="Unknown evaluation scenario"):
        resolve_scenarios("E99")
    with pytest.raises(ValueError, match="must not be empty"):
        resolve_scenarios("")
    with pytest.raises(ValueError, match="must not be empty"):
        resolve_scenarios("   ")


# ---------------------------------------------------------------------------
# 6. Parametrized Full 22-Scenario Trajectory Suite (E01-E22)
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.eval
@pytest.mark.parametrize("scenario_id", ALL_SCENARIO_IDS)
def test_trajectory_eval_scenario_passes_all_four_graders(scenario_id: str) -> None:
    """Every scenario E01-E22 must pass Trajectory, DB, A2UI, and OTel graders in keyless mode."""
    runner = TrajectoryEvalRunner(provider="replay_stub")
    report = runner.run(scenario=scenario_id)
    assert report.total == 1
    result = report.results[0]
    assert result.scenario_id == scenario_id
    assert result.trajectory.passed, f"{scenario_id} trajectory failed: {result.trajectory.errors}"
    assert result.db_invariants.passed, f"{scenario_id} DB failed: {result.db_invariants.errors}"
    assert result.a2ui.passed, f"{scenario_id} A2UI failed: {result.a2ui.errors}"
    assert result.otel_budget.passed, f"{scenario_id} OTel failed: {result.otel_budget.errors}"
    assert report.passed, f"{scenario_id} overall failed: {result.errors}"


# ---------------------------------------------------------------------------
# 7. CLI End-to-End Integration Tests (`agent-cli eval`)
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.eval
def test_agent_cli_eval_single_scenario_json() -> None:
    """agent-cli eval --scenario E01 --provider replay_stub --json emits valid passing JSON."""
    agent_cli = Path(sys.executable).with_name("agent-cli")
    proc = subprocess.run(
        [str(agent_cli), "eval", "--scenario", "E01", "--provider", "replay_stub", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    payload = json.loads(proc.stdout)
    assert payload["passed"] is True
    assert payload["total"] == 1
    assert payload["results"][0]["scenario_id"] == "E01"


@pytest.mark.integration
@pytest.mark.eval
def test_agent_cli_eval_all_scenarios_exits_zero() -> None:
    """agent-cli eval --scenario all --provider replay_stub exits 0 with PASS summary."""
    agent_cli = Path(sys.executable).with_name("agent-cli")
    proc = subprocess.run(
        [str(agent_cli), "eval", "--scenario", "all", "--provider", "replay_stub"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "Trajectory Evaluation (all, provider=replay_stub): PASS" in proc.stdout
