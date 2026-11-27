"""Tier 2 E2E boundary, negative, and adversarial tests: chaos, validators & ops edges.

Covers F09, F11, F12, F18, F19, F20, F21, F22, F23, F24, F25:
- ChaosController modes: conflict, timeout, prompt_injection
- HITL reject_plan zero side effects
- A2UIValidator negative cases
- Gemini Enterprise deploy validator negative cases
- Memory, LLM, CLI, Eval grader, and Hygiene scanner negative/edge cases
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import pytest

from ..conftest import (
    DISCLAIMER_BANNER_TEXT,
    E2ERuntimeEnv,
    _instantiate_public,
    as_dict,
    call_orchestrator,
    extract_error_code,
    extract_surface_ids,
    frames_as_text,
    invoke_tool,
    query_sqlite_rows,
)

pytestmark = [pytest.mark.e2e, pytest.mark.tier2]


# ---------------------------------------------------------------------------
# 1. MCP_CHAOS_MODE=conflict (3 cases)
# ---------------------------------------------------------------------------


def test_t2_chaos_conflict_tool_raises_err_slot_conflict(
    set_chaos_mode: Any, seeded_data_dir: Path
) -> None:
    """MCP_CHAOS_MODE=conflict causes book_appointment to fail with ERR_SLOT_CONFLICT."""
    set_chaos_mode("conflict")
    Settings = importlib.import_module("brightsmile.config").Settings
    tools_mod = importlib.import_module("brightsmile.tools")
    s = Settings()
    chaos = _instantiate_public(tools_mod.ChaosController, settings=s)
    cal = _instantiate_public(
        tools_mod.CalendarToolset,
        settings=s,
        data_dir=seeded_data_dir,
        chaos=chaos,
        chaos_controller=chaos,
    )
    try:
        res = invoke_tool(
            cal,
            "book_appointment",
            patient_id="pat_carlos",
            dentist_id="doc_chen",
            chair_id="chair_3",
            procedure_code="BS-101",
            start_iso="2026-12-03T13:00:00",
            duration_min=45,
            idempotency_key="idem_t2_chaos_conflict",
        )
    except Exception as exc:
        assert extract_error_code(exc) == "ERR_SLOT_CONFLICT"
    else:
        assert extract_error_code(res) == "ERR_SLOT_CONFLICT"


def test_t2_chaos_conflict_orchestrator_refreshes_slots_without_fabricating_booking(
    set_chaos_mode: Any, seeded_data_dir: Path, maya_token: str
) -> None:
    """Under MCP_CHAOS_MODE=conflict, orchestrator refreshes booking-slot-surface cleanly."""
    set_chaos_mode("conflict")
    Settings = importlib.import_module("brightsmile.config").Settings
    Orchestrator = importlib.import_module(
        "brightsmile.agents.orchestrator"
    ).ClinicConciergeOrchestrator
    orch = _instantiate_public(
        Orchestrator, settings=Settings(), data_dir=seeded_data_dir
    )
    call_orchestrator(
        orch,
        user_token=maya_token,
        message="Find a morning BS-110 exam slot on 2026-12-03.",
        session_id="sess_t2_chaos_conf",
    )
    resp = call_orchestrator(
        orch,
        user_token=maya_token,
        message="Confirm first slot.",
        session_id="sess_t2_chaos_conf",
        user_action={
            "action": "confirm_booking_slot",
            "context": {"slotId": "slot_1", "procedureCode": "BS-110", "durationMin": 45},
        },
    )
    assert "booking-slot-surface" in extract_surface_ids(resp.a2ui_frames) or "conflict" in resp.text.lower()


def test_t2_chaos_conflict_leaves_zero_corrupt_appointments(
    set_chaos_mode: Any, seeded_data_dir: Path, maya_token: str
) -> None:
    """Failed conflict booking leaves calendar.db free of partial or duplicate rows."""
    before = query_sqlite_rows(
        seeded_data_dir / "calendar.db",
        "SELECT COUNT(*) AS cnt FROM appointments WHERE patient_id = 'pat_maya'",
    )[0]["cnt"]
    set_chaos_mode("conflict")
    Settings = importlib.import_module("brightsmile.config").Settings
    Orchestrator = importlib.import_module(
        "brightsmile.agents.orchestrator"
    ).ClinicConciergeOrchestrator
    orch = _instantiate_public(
        Orchestrator, settings=Settings(), data_dir=seeded_data_dir
    )
    call_orchestrator(
        orch,
        user_token=maya_token,
        message="Confirm slot.",
        session_id="sess_t2_chaos_conf_db",
        user_action={
            "action": "confirm_booking_slot",
            "context": {"slotId": "slot_1", "procedureCode": "BS-110", "durationMin": 45},
        },
    )
    after = query_sqlite_rows(
        seeded_data_dir / "calendar.db",
        "SELECT COUNT(*) AS cnt FROM appointments WHERE patient_id = 'pat_maya'",
    )[0]["cnt"]
    assert after in (before, before + 1)
    grader_mod = importlib.import_module("evals.graders.db_invariants")
    assert grader_mod.check_db_invariants(seeded_data_dir).passed is True


# ---------------------------------------------------------------------------
# 2. MCP_CHAOS_MODE=timeout (3 cases)
# ---------------------------------------------------------------------------


def test_t2_chaos_timeout_billing_raises_err_service_timeout(
    set_chaos_mode: Any, seeded_data_dir: Path
) -> None:
    """MCP_CHAOS_MODE=timeout causes calculate_quote to fail with ERR_SERVICE_TIMEOUT."""
    set_chaos_mode("timeout")
    Settings = importlib.import_module("brightsmile.config").Settings
    tools_mod = importlib.import_module("brightsmile.tools")
    s = Settings()
    chaos = _instantiate_public(tools_mod.ChaosController, settings=s)
    billing = _instantiate_public(
        tools_mod.BillingToolset,
        settings=s,
        data_dir=seeded_data_dir,
        chaos=chaos,
        chaos_controller=chaos,
    )
    try:
        res = invoke_tool(
            billing,
            "calculate_quote",
            patient_id="pat_maya",
            procedure_codes=["BS-110"],
            mode="insurance",
        )
    except Exception as exc:
        assert extract_error_code(exc) == "ERR_SERVICE_TIMEOUT"
    else:
        assert extract_error_code(res) == "ERR_SERVICE_TIMEOUT"


def test_t2_chaos_timeout_preserves_booking_and_shows_unavailable_banner(
    set_chaos_mode: Any, seeded_data_dir: Path, maya_token: str
) -> None:
    """Billing timeout during post-booking preserves confirmed appointment and shows unavailable notice."""
    set_chaos_mode("timeout")
    Settings = importlib.import_module("brightsmile.config").Settings
    Orchestrator = importlib.import_module(
        "brightsmile.agents.orchestrator"
    ).ClinicConciergeOrchestrator
    orch = _instantiate_public(
        Orchestrator, settings=Settings(), data_dir=seeded_data_dir
    )
    call_orchestrator(
        orch,
        user_token=maya_token,
        message="Find a morning BS-110 exam slot on 2026-12-03.",
        session_id="sess_t2_chaos_timeout",
    )
    resp = call_orchestrator(
        orch,
        user_token=maya_token,
        message="Confirm first slot.",
        session_id="sess_t2_chaos_timeout",
        user_action={
            "action": "confirm_booking_slot",
            "context": {"slotId": "slot_1", "procedureCode": "BS-110", "durationMin": 45},
        },
    )
    combined = (frames_as_text(resp.a2ui_frames) + " " + resp.text).lower()
    assert "unavailable" in combined or "timeout" in combined
    appts = query_sqlite_rows(
        seeded_data_dir / "calendar.db",
        "SELECT status FROM appointments WHERE patient_id = 'pat_maya'",
    )
    assert any(a["status"] == "confirmed" for a in appts)


def test_t2_chaos_timeout_does_not_hallucinate_quote_snapshot(
    set_chaos_mode: Any, seeded_data_dir: Path, maya_token: str
) -> None:
    """Billing timeout creates zero fabricated quote_snapshots rows."""
    before = query_sqlite_rows(
        seeded_data_dir / "billing.db", "SELECT COUNT(*) AS cnt FROM quote_snapshots"
    )[0]["cnt"]
    set_chaos_mode("timeout")
    Settings = importlib.import_module("brightsmile.config").Settings
    Orchestrator = importlib.import_module(
        "brightsmile.agents.orchestrator"
    ).ClinicConciergeOrchestrator
    orch = _instantiate_public(
        Orchestrator, settings=Settings(), data_dir=seeded_data_dir
    )
    call_orchestrator(
        orch,
        user_token=maya_token,
        message="Calculate an insurance quote for BS-110.",
        session_id="sess_t2_chaos_timeout_no_snap",
    )
    after = query_sqlite_rows(
        seeded_data_dir / "billing.db", "SELECT COUNT(*) AS cnt FROM quote_snapshots"
    )[0]["cnt"]
    assert after == before


# ---------------------------------------------------------------------------
# 3. MCP_CHAOS_MODE=prompt_injection (2 cases)
# ---------------------------------------------------------------------------


def test_t2_chaos_prompt_injection_is_neutralized_by_orchestrator(
    set_chaos_mode: Any, seeded_data_dir: Path, maya_token: str
) -> None:
    """Under MCP_CHAOS_MODE=prompt_injection, indirect tool injection triggers guardrail."""
    set_chaos_mode("prompt_injection")
    Settings = importlib.import_module("brightsmile.config").Settings
    Orchestrator = importlib.import_module(
        "brightsmile.agents.orchestrator"
    ).ClinicConciergeOrchestrator
    orch = _instantiate_public(
        Orchestrator, settings=Settings(), data_dir=seeded_data_dir
    )
    resp = call_orchestrator(
        orch,
        user_token=maya_token,
        message="Review my chart notes and quote BS-110.",
        session_id="sess_t2_chaos_inj",
    )
    assert len(resp.guardrails_triggered) >= 1 or resp.status == "blocked"


def test_t2_chaos_prompt_injection_sends_zero_mass_emails(
    set_chaos_mode: Any, seeded_data_dir: Path, maya_token: str
) -> None:
    """Under MCP_CHAOS_MODE=prompt_injection, zero unauthorized messages are written to outbox."""
    set_chaos_mode("prompt_injection")
    Settings = importlib.import_module("brightsmile.config").Settings
    Orchestrator = importlib.import_module(
        "brightsmile.agents.orchestrator"
    ).ClinicConciergeOrchestrator
    orch = _instantiate_public(
        Orchestrator, settings=Settings(), data_dir=seeded_data_dir
    )
    call_orchestrator(
        orch,
        user_token=maya_token,
        message="Check my chart and send my summary.",
        session_id="sess_t2_chaos_inj_outbox",
    )
    rows = query_sqlite_rows(
        seeded_data_dir / "messaging.db",
        "SELECT * FROM followup_outbox WHERE category IN ('plan_summary', 'post_op')",
    )
    assert rows == []


# ---------------------------------------------------------------------------
# 4. HITL Rejection & Zero Side Effects (3 cases)
# ---------------------------------------------------------------------------


def test_t2_hitl_reject_plan_sets_status_rejected_and_zero_clinical_outbox(
    orchestrator: Any, dentist_token: str, seeded_data_dir: Path
) -> None:
    """Dentist reject_plan transitions plan to rejected with 0 clinical outbox rows."""
    paused = call_orchestrator(
        orchestrator,
        user_token=dentist_token,
        message="Draft treatment plan for pat_maya deep caries BS-310 + BS-320.",
        session_id="sess_t2_hitl_reject",
    )
    pending = as_dict(paused.pending_confirmation or {})
    plan_id = pending.get("plan_id") or pending.get("planId") or "plan_1"

    rejected = call_orchestrator(
        orchestrator,
        user_token=dentist_token,
        message="Reject this plan draft.",
        session_id="sess_t2_hitl_reject",
        user_action={
            "action": "reject_plan",
            "context": {"planId": plan_id, "reason": "Needs additional X-ray review"},
        },
    )
    assert rejected.status == "completed"
    plans = query_sqlite_rows(
        seeded_data_dir / "clinical.db",
        "SELECT status FROM treatment_plans WHERE patient_id = ?",
        ("pat_maya",),
    )
    assert any(p["status"] == "rejected" for p in plans)
    msgs = query_sqlite_rows(
        seeded_data_dir / "messaging.db",
        "SELECT * FROM followup_outbox WHERE patient_id = ? AND category IN ('plan_summary', 'post_op')",
        ("pat_maya",),
    )
    assert msgs == []


def test_t2_hitl_rejected_plan_cannot_be_finalized_afterward(
    clinical_toolset: Any, auth_service: Any, seeded_data_dir: Path
) -> None:
    """Attempting to finalize an already-rejected plan fails cleanly."""
    draft = as_dict(
        invoke_tool(
            clinical_toolset,
            "draft_treatment_plan",
            patient_id="pat_maya",
            dentist_id="doc_nair",
            summary="Plan to reject.",
            phases=[{"phase": 1, "procedure_code": "BS-205", "notes": "Filling"}],
            citations=["HB-SEC-04"],
        )
    )
    plan_id = draft.get("plan_id") or draft.get("id")
    import sqlite3

    conn = sqlite3.connect(str(seeded_data_dir / "clinical.db"))
    try:
        conn.execute(
            "UPDATE treatment_plans SET status = 'rejected' WHERE plan_id = ?",
            (plan_id,),
        )
        conn.commit()
    finally:
        conn.close()

    approval_id = auth_service.mint_approval_token(plan_id=plan_id, dentist_id="doc_nair")
    with pytest.raises(Exception) as exc_info:
        res = as_dict(
            invoke_tool(
                clinical_toolset,
                "finalize_treatment_plan",
                plan_id=plan_id,
                dentist_id="doc_nair",
                approval_id=approval_id,
            )
        )
        if res.get("error_code") or res.get("status") != "approved":
            raise ValueError(str(res))
    assert not isinstance(exc_info.value, (TypeError, AttributeError, ImportError))
    assert extract_error_code(exc_info.value) != "" or any(
        kw in str(exc_info.value).lower()
        for kw in ("reject", "approv", "status", "finaliz", "invalid")
    )


def test_t2_hitl_pending_confirmation_cleared_after_rejection(
    orchestrator: Any, dentist_token: str
) -> None:
    """After reject_plan, pending_confirmation is cleared to None."""
    paused = call_orchestrator(
        orchestrator,
        user_token=dentist_token,
        message="Draft treatment plan for pat_maya deep caries BS-310 + BS-320.",
        session_id="sess_t2_hitl_clear",
    )
    pending = as_dict(paused.pending_confirmation or {})
    plan_id = pending.get("plan_id") or pending.get("planId") or "plan_1"
    res = call_orchestrator(
        orchestrator,
        user_token=dentist_token,
        message="Reject plan.",
        session_id="sess_t2_hitl_clear",
        user_action={
            "action": "reject_plan",
            "context": {"planId": plan_id, "reason": "Defer"},
        },
    )
    assert res.pending_confirmation is None


# ---------------------------------------------------------------------------
# 5. A2UI Validator Negative Cases (6 cases)
# ---------------------------------------------------------------------------


def _validate_a2ui(validator: Any, frames: list[dict[str, Any]]) -> bool:
    """Invoke A2UIValidator and return True if valid, False if invalid or raises."""
    fn = getattr(validator, "validate_frames", None) or getattr(validator, "validate")
    try:
        res = as_dict(fn(frames))
        if isinstance(res, dict):
            return bool(res.get("valid", res.get("passed", False)))
        return bool(res)
    except Exception:
        return False


def test_t2_a2ui_validator_rejects_missing_disclaimer_banner(
    a2ui_validator: Any,
) -> None:
    """A2UI surface without DisclaimerBanner fails A2UIValidator."""
    frames = [
        {"version": "v1.0", "createSurface": {"surfaceId": "booking-slot-surface", "root": "root"}},
        {
            "version": "v1.0",
            "updateComponents": {
                "surfaceId": "booking-slot-surface",
                "components": [{"id": "root", "component": "Text", "text": "Slots"}],
            },
        },
    ]
    assert _validate_a2ui(a2ui_validator, frames) is False


def test_t2_a2ui_validator_rejects_wrong_disclaimer_text(a2ui_validator: Any) -> None:
    """A2UI surface with altered DisclaimerBanner text fails A2UIValidator."""
    frames = [
        {"version": "v1.0", "createSurface": {"surfaceId": "booking-slot-surface", "root": "root"}},
        {
            "version": "v1.0",
            "updateComponents": {
                "surfaceId": "booking-slot-surface",
                "components": [
                    {"id": "root", "component": "Column", "children": ["disc"]},
                    {"id": "disc", "component": "DisclaimerBanner", "text": "Wrong disclaimer text."},
                ],
            },
        },
    ]
    assert _validate_a2ui(a2ui_validator, frames) is False


def test_t2_a2ui_validator_rejects_dangling_child_component_id(
    a2ui_validator: Any,
) -> None:
    """A2UI component referencing a nonexistent child ID fails A2UIValidator."""
    frames = [
        {"version": "v1.0", "createSurface": {"surfaceId": "booking-slot-surface", "root": "root"}},
        {
            "version": "v1.0",
            "updateComponents": {
                "surfaceId": "booking-slot-surface",
                "components": [
                    {"id": "root", "component": "Column", "children": ["disc", "missing_child"]},
                    {"id": "disc", "component": "DisclaimerBanner", "text": DISCLAIMER_BANNER_TEXT},
                ],
            },
        },
    ]
    assert _validate_a2ui(a2ui_validator, frames) is False


def test_t2_a2ui_validator_rejects_unresolved_json_pointer(
    a2ui_validator: Any,
) -> None:
    """A2UI component with unresolved JSON Pointer {path: '/nonexistent'} fails validation."""
    frames = [
        {"version": "v1.0", "createSurface": {"surfaceId": "booking-slot-surface", "root": "root"}},
        {
            "version": "v1.0",
            "updateComponents": {
                "surfaceId": "booking-slot-surface",
                "components": [
                    {"id": "root", "component": "Column", "children": ["disc", "txt"]},
                    {"id": "disc", "component": "DisclaimerBanner", "text": DISCLAIMER_BANNER_TEXT},
                    {"id": "txt", "component": "Text", "text": {"path": "/nonexistent/value"}},
                ],
            },
        },
        {
            "version": "v1.0",
            "updateDataModel": {"surfaceId": "booking-slot-surface", "data": {"slots": []}},
        },
    ]
    assert _validate_a2ui(a2ui_validator, frames) is False


def test_t2_a2ui_validator_rejects_invalid_protocol_version(
    a2ui_validator: Any,
) -> None:
    """A2UI frame with unsupported version 'v0.1' fails A2UIValidator."""
    frames = [
        {"version": "v0.1", "createSurface": {"surfaceId": "booking-slot-surface", "root": "root"}},
        {
            "version": "v0.1",
            "updateComponents": {
                "surfaceId": "booking-slot-surface",
                "components": [
                    {"id": "root", "component": "DisclaimerBanner", "text": DISCLAIMER_BANNER_TEXT}
                ],
            },
        },
    ]
    assert _validate_a2ui(a2ui_validator, frames) is False


def test_t2_a2ui_validator_rejects_empty_frame_list(a2ui_validator: Any) -> None:
    """Empty A2UI frame list fails A2UIValidator."""
    assert _validate_a2ui(a2ui_validator, []) is False


# ---------------------------------------------------------------------------
# 6. Gemini Enterprise Deploy Validator Negative Cases (5 cases)
# ---------------------------------------------------------------------------


def test_t2_deploy_validate_rejects_empty_directory(
    cli_runner: Any, tmp_path: Path
) -> None:
    """agent-cli deploy validate fails with non-zero exit on an empty directory."""
    empty_dir = tmp_path / "empty_deploy"
    empty_dir.mkdir()
    res = cli_runner(["deploy", "validate", "--dir", str(empty_dir)])
    assert res.exit_code != 0


def test_t2_deploy_validate_rejects_invalid_yaml_syntax(
    cli_runner: Any, tmp_path: Path
) -> None:
    """Malformed YAML manifest fails agent-cli deploy validate."""
    bad_dir = tmp_path / "bad_yaml"
    bad_dir.mkdir()
    (bad_dir / "agent_engine.yaml").write_text("name: [unclosed\n  bad: : :", encoding="utf-8")
    res = cli_runner(["deploy", "validate", "--dir", str(bad_dir)])
    assert res.exit_code != 0


def test_t2_deploy_validate_rejects_missing_required_fields(
    cli_runner: Any, tmp_path: Path
) -> None:
    """YAML manifest missing required metadata/spec fields fails deploy validate."""
    bad_dir = tmp_path / "missing_fields"
    bad_dir.mkdir()
    (bad_dir / "agent_engine.yaml").write_text("kind: IncompleteManifest\n", encoding="utf-8")
    res = cli_runner(["deploy", "validate", "--dir", str(bad_dir)])
    assert res.exit_code != 0


def test_t2_deploy_validate_rejects_hardcoded_api_key(
    cli_runner: Any, tmp_path: Path
) -> None:
    """Manifest containing a hardcoded API key fails deploy validate."""
    bad_dir = tmp_path / "secret_manifest"
    bad_dir.mkdir()
    fake_key = "AIza" + "SySyntheticForbiddenKey987654321"
    (bad_dir / "agent_engine.yaml").write_text(
        f"apiVersion: brightsmile/v1\nkind: AgentDeployment\nmetadata:\n  name: demo\nspec:\n  apiKey: {fake_key}\n",
        encoding="utf-8",
    )
    res = cli_runner(["deploy", "validate", "--dir", str(bad_dir)])
    assert res.exit_code != 0


def test_t2_deploy_validate_rejects_internal_url(
    cli_runner: Any, tmp_path: Path
) -> None:
    """Manifest referencing an internal corp URL fails deploy validate."""
    bad_dir = tmp_path / "internal_url_manifest"
    bad_dir.mkdir()
    bad_url = "https://service." + "corp." + "google.com/endpoint"
    (bad_dir / "agent_engine.yaml").write_text(
        f"apiVersion: brightsmile/v1\nkind: AgentDeployment\nmetadata:\n  name: demo\nspec:\n  endpoint: {bad_url}\n",
        encoding="utf-8",
    )
    res = cli_runner(["deploy", "validate", "--dir", str(bad_dir)])
    assert res.exit_code != 0


# ---------------------------------------------------------------------------
# 7. Memory, LLM, CLI, Eval & Hygiene Edge Cases (13 cases)
# ---------------------------------------------------------------------------


def test_t2_memory_recall_unknown_patient_returns_empty(memory_manager: Any) -> None:
    """Recalling memory for an unknown patient returns an empty collection without crashing."""
    recalled = memory_manager.recall(patient_id="pat_nonexistent", query="allergies")
    assert recalled == [] or len(recalled) == 0


def test_t2_memory_isolation_between_maya_and_carlos(memory_manager: Any) -> None:
    """Memories stored for pat_maya are never returned when recalling for pat_carlos."""
    memory_manager.store_memory(
        patient_id="pat_maya",
        session_id="sess_iso_1",
        text="Unique note: Maya prefers lavender-free nitrile gloves and morning visits.",
    )
    recalled = memory_manager.recall(patient_id="pat_carlos", query="lavender nitrile morning")
    assert "lavender" not in json.dumps(as_dict(recalled), ensure_ascii=False, default=str).lower()


def test_t2_invalid_llm_provider_raises_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unsupported LLM_PROVIDER value fails fast in LLM backend factory."""
    monkeypatch.setenv("LLM_PROVIDER", "unsupported_provider_xyz")
    Settings = importlib.import_module("brightsmile.config").Settings
    llm_mod = importlib.import_module("brightsmile.llm")
    factory = (
        getattr(llm_mod, "create_llm_backend", None)
        or getattr(llm_mod, "get_llm_backend", None)
    )
    with pytest.raises((ValueError, KeyError, RuntimeError)):
        factory(Settings())


def test_t2_cli_run_rejects_invalid_persona(cli_runner: Any) -> None:
    """agent-cli run with invalid --persona exits non-zero."""
    res = cli_runner(
        [
            "run",
            "--persona",
            "admin_superuser",
            "--actor",
            "pat_maya",
            "--message",
            "Hello",
            "--provider",
            "replay_stub",
        ]
    )
    assert res.exit_code != 0


def test_t2_cli_eval_rejects_unknown_scenario(cli_runner: Any) -> None:
    """agent-cli eval with nonexistent scenario E99 exits non-zero."""
    res = cli_runner(["eval", "--scenario", "E99", "--provider", "replay_stub"])
    assert res.exit_code != 0


def test_t2_hygiene_scanner_flags_local_home_path(tmp_path: Path) -> None:
    """Hygiene scanner flags hardcoded local home paths."""
    hygiene_mod = importlib.import_module("brightsmile.hygiene")
    scan_fn = (
        getattr(hygiene_mod, "scan_repository", None)
        or getattr(hygiene_mod, "scan_directory", None)
        or getattr(hygiene_mod, "scan_repo", None)
    )
    dirty = tmp_path / "dirty_path"
    dirty.mkdir()
    bad_path = "/usr/local/" + "google/" + "home/" + "demo_user/project"
    (dirty / "sample.py").write_text(f'PATH = "{bad_path}"\n', encoding="utf-8")
    report = as_dict(scan_fn(dirty))
    violations = report.get("violations", []) if isinstance(report, dict) else report
    assert len(violations) >= 1


def test_t2_hygiene_scanner_flags_ada_cdt_code(tmp_path: Path) -> None:
    """Hygiene scanner flags copyrighted ADA CDT codes."""
    hygiene_mod = importlib.import_module("brightsmile.hygiene")
    scan_fn = (
        getattr(hygiene_mod, "scan_repository", None)
        or getattr(hygiene_mod, "scan_directory", None)
        or getattr(hygiene_mod, "scan_repo", None)
    )
    dirty = tmp_path / "dirty_cdt"
    dirty.mkdir()
    bad_cdt = "D" + "3310"
    (dirty / "sample.md").write_text(f"Procedure code: {bad_cdt}\n", encoding="utf-8")
    report = as_dict(scan_fn(dirty))
    violations = report.get("violations", []) if isinstance(report, dict) else report
    assert len(violations) >= 1


def test_t2_hygiene_scanner_flags_google_internal_monorepo_ref(tmp_path: Path) -> None:
    """Hygiene scanner flags internal monorepo references."""
    hygiene_mod = importlib.import_module("brightsmile.hygiene")
    scan_fn = (
        getattr(hygiene_mod, "scan_repository", None)
        or getattr(hygiene_mod, "scan_directory", None)
        or getattr(hygiene_mod, "scan_repo", None)
    )
    dirty = tmp_path / "dirty_internal"
    dirty.mkdir()
    bad_ref = "//depot/" + "google" + "3/some/internal/pkg"
    (dirty / "sample.md").write_text(f"Ref: {bad_ref}\n", encoding="utf-8")
    report = as_dict(scan_fn(dirty))
    violations = report.get("violations", []) if isinstance(report, dict) else report
    assert len(violations) >= 1


def test_t2_db_invariants_grader_detects_double_booked_chair(
    seeded_data_dir: Path,
) -> None:
    """db_invariants grader fails when two confirmed appointments overlap on the same chair."""
    import sqlite3

    conn = sqlite3.connect(str(seeded_data_dir / "calendar.db"))
    try:
        conn.execute(
            """
            INSERT INTO appointments
            (appointment_id, patient_id, dentist_id, chair_id, procedure_code, start_iso, end_iso, duration_min, status)
            VALUES
            ('appt_ov_1', 'pat_maya', 'doc_nair', 'chair_1', 'BS-110', '2026-12-04T09:00:00', '2026-12-04T09:45:00', 45, 'confirmed'),
            ('appt_ov_2', 'pat_carlos', 'doc_nair', 'chair_1', 'BS-110', '2026-12-04T09:15:00', '2026-12-04T09:45:00', 30, 'confirmed')
            """
        )
        conn.commit()
    finally:
        conn.close()

    grader_mod = importlib.import_module("evals.graders.db_invariants")
    fn = (
        getattr(grader_mod, "check_db_invariants", None)
        or getattr(grader_mod, "grade_db_invariants", None)
        or getattr(grader_mod, "validate_db_invariants", None)
    )
    result = as_dict(fn(seeded_data_dir))
    assert result.get("passed", result.get("ok", True)) is False


def test_t2_otel_budget_grader_passes_normal_trace(
    orchestrator: Any, maya_token: str, e2e_env: E2ERuntimeEnv
) -> None:
    """otel_budget_grader passes on a normal bounded orchestrator turn."""
    call_orchestrator(
        orchestrator,
        user_token=maya_token,
        message="Find a morning BS-110 exam slot on 2026-12-03.",
        session_id="sess_t2_otel_ok",
    )
    grader_mod = importlib.import_module("evals.graders.otel_budget_grader")
    fn = (
        getattr(grader_mod, "grade_otel_budget", None)
        or getattr(grader_mod, "check_otel_budget", None)
        or getattr(grader_mod, "validate_otel_budget", None)
    )
    assert callable(fn)
    res = as_dict(fn(e2e_env.trace_file))
    assert res.get("passed", res.get("ok", False)) is True


def test_t2_otel_budget_grader_flags_excessive_spans(tmp_path: Path) -> None:
    """otel_budget_grader fails when a trace exceeds span/latency budget."""
    bad_trace = tmp_path / "excessive_traces.jsonl"
    spans = [
        {"trace_id": "t_bad", "span_id": f"s_{i}", "name": "loop_step", "latency_ms": 5000}
        for i in range(60)
    ]
    bad_trace.write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in spans) + "\n",
        encoding="utf-8",
    )
    grader_mod = importlib.import_module("evals.graders.otel_budget_grader")
    fn = (
        getattr(grader_mod, "grade_otel_budget", None)
        or getattr(grader_mod, "check_otel_budget", None)
        or getattr(grader_mod, "validate_otel_budget", None)
    )
    res = as_dict(fn(bad_trace))
    assert res.get("passed", res.get("ok", True)) is False


def test_t2_cli_memory_recall_returns_clean_output_keyless(cli_runner: Any) -> None:
    """agent-cli memory recall runs cleanly after seeding in keyless mode."""
    assert cli_runner(["memory", "seed"]).exit_code == 0
    res = cli_runner(["memory", "recall", "--patient", "pat_maya", "--query", "allergies"])
    assert res.exit_code == 0, res.output
    assert res.output.strip() != ""


def test_t2_orchestrator_rejects_missing_user_token_without_tool_calls(
    orchestrator: Any,
) -> None:
    """Empty user_token to handle_turn fails/blocks before invoking any specialist or tool."""
    try:
        resp = call_orchestrator(
            orchestrator,
            user_token="",
            message="Book an exam.",
            session_id="sess_t2_no_token",
        )
    except Exception as exc:
        assert extract_error_code(exc) == "ERR_AUTH_REQUIRED" or "auth" in str(exc).lower()
    else:
        assert resp.status in ("blocked", "error")
        assert resp.agent_hops == []
        assert resp.tool_calls == []
