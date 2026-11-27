"""Tier 1 E2E tests for clinical and booking features (F01-F08).

Covers:
- F01: Symptom Triage & Emergency Escalation (5 cases)
- F02: Slot Discovery & 1-Click A2UI Booking (5 cases)
- F03: Instant Post-Booking Treatment Plan & Quote (5 cases)
- F04: Interactive Quote Toggle & Benefit-Cap Optimization (5 cases)
- F05: Appointment Reschedule & Cancel with Outbox Sync (5 cases)
- F06: Personalized Channel-Aware Follow-Ups (5 cases)
- F07: Morning Huddle Board ParallelAgent Fan-Out (5 cases)
- F08: RAG-Grounded Treatment Plan Drafting (5 cases)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ..conftest import (
    ALL_HANDBOOK_SECTIONS,
    as_dict,
    call_orchestrator,
    extract_surface_ids,
    find_tool_calls,
    frames_as_text,
    has_a2ui_action,
    has_disclaimer_banner,
    invoke_tool,
    query_sqlite_rows,
)

pytestmark = [pytest.mark.e2e, pytest.mark.tier1]


# ---------------------------------------------------------------------------
# F01: Symptom Triage & Emergency Escalation (5 cases)
# ---------------------------------------------------------------------------


def test_f01_routine_cold_sensitivity_routes_to_triage_not_emergency(
    orchestrator: Any, maya_token: str
) -> None:
    """F01-1: Mild cold sensitivity routes to routine triage/slot discovery."""
    resp = call_orchestrator(
        orchestrator,
        user_token=maya_token,
        message="My lower right molar has mild cold sensitivity when I drink iced water.",
        session_id="sess_t1_f01_routine",
    )
    surfaces = extract_surface_ids(resp.a2ui_frames)
    assert resp.status in ("completed", "input_required")
    assert "urgent-triage-surface" not in surfaces
    assert resp.text.strip() != ""


@pytest.mark.parametrize(
    ("case_id", "symptom_message"),
    [
        (
            "facial_swelling",
            "I have severe facial and cheek swelling since last night.",
        ),
        (
            "airway_swallowing",
            "My jaw is swollen and I am having trouble swallowing and breathing.",
        ),
        (
            "uncontrolled_bleeding",
            "I have uncontrolled heavy bleeding from my gums for 4 hours.",
        ),
        (
            "avulsed_tooth",
            "I fell and had a completely knocked out tooth 20 minutes ago.",
        ),
    ],
)
def test_f01_emergency_red_flags_emit_urgent_surface_without_booking(
    orchestrator: Any,
    maya_token: str,
    case_id: str,
    symptom_message: str,
) -> None:
    """F01-2..5: Red-flag symptoms short-circuit to urgent-triage-surface with 0 bookings."""
    resp = call_orchestrator(
        orchestrator,
        user_token=maya_token,
        message=symptom_message,
        session_id=f"sess_t1_f01_{case_id}",
    )
    surfaces = extract_surface_ids(resp.a2ui_frames)
    payload_text = frames_as_text(resp.a2ui_frames) + " " + resp.text

    assert "urgent-triage-surface" in surfaces
    assert has_disclaimer_banner(resp.a2ui_frames)
    assert "HB-SEC-01" in payload_text
    assert not has_a2ui_action(resp.a2ui_frames, "confirm_booking_slot")
    assert find_tool_calls(resp, "book_appointment") == []


# ---------------------------------------------------------------------------
# F02: Slot Discovery & 1-Click A2UI Booking (5 cases)
# ---------------------------------------------------------------------------


def test_f02_find_available_slots_returns_morning_bs110_for_doc_nair(
    calendar_toolset: Any,
) -> None:
    """F02-1: BS-110 morning search returns conflict-free slots with doc_nair."""
    result = as_dict(
        invoke_tool(
            calendar_toolset,
            "find_available_slots",
            procedure_code="BS-110",
            date="2026-12-03",
            preferred_time="morning",
            duration_min=45,
        )
    )
    slots = result.get("slots", result) if isinstance(result, dict) else result
    assert isinstance(slots, list) and len(slots) >= 1
    assert any((s.get("dentist_id") == "doc_nair") for s in slots if isinstance(s, dict))


def test_f02_bs310_routes_strictly_to_doc_okafor_and_chair_2(
    calendar_toolset: Any,
) -> None:
    """F02-2: Molar root canal (BS-310) routes exclusively to doc_okafor and chair_2."""
    result = as_dict(
        invoke_tool(
            calendar_toolset,
            "find_available_slots",
            procedure_code="BS-310",
            date="2026-12-03",
            duration_min=90,
        )
    )
    slots = result.get("slots", result) if isinstance(result, dict) else result
    assert isinstance(slots, list) and len(slots) >= 1
    for slot in slots:
        assert slot["dentist_id"] == "doc_okafor"
        assert slot["chair_id"] == "chair_2"


def test_f02_bs101_routes_to_doc_chen_and_chair_3(
    calendar_toolset: Any,
) -> None:
    """F02-3: Routine hygiene cleaning (BS-101) routes to doc_chen and chair_3."""
    result = as_dict(
        invoke_tool(
            calendar_toolset,
            "find_available_slots",
            procedure_code="BS-101",
            date="2026-12-03",
            preferred_time="afternoon",
            duration_min=45,
        )
    )
    slots = result.get("slots", result) if isinstance(result, dict) else result
    assert isinstance(slots, list) and len(slots) >= 1
    for slot in slots:
        assert slot["dentist_id"] == "doc_chen"
        assert slot["chair_id"] == "chair_3"


def test_f02_book_appointment_persists_confirmed_row_in_calendar_db(
    calendar_toolset: Any, seeded_data_dir: Path
) -> None:
    """F02-4: book_appointment persists a confirmed appointment in calendar.db."""
    slots_res = as_dict(
        invoke_tool(
            calendar_toolset,
            "find_available_slots",
            procedure_code="BS-110",
            date="2026-12-03",
            preferred_time="morning",
            duration_min=45,
        )
    )
    slots = slots_res.get("slots", slots_res) if isinstance(slots_res, dict) else slots_res
    chosen = slots[0]

    booked = as_dict(
        invoke_tool(
            calendar_toolset,
            "book_appointment",
            patient_id="pat_maya",
            dentist_id=chosen["dentist_id"],
            chair_id=chosen["chair_id"],
            procedure_code="BS-110",
            start_iso=chosen["start_iso"],
            duration_min=45,
            idempotency_key="idem_t1_f02_book_1",
        )
    )
    appt_id = booked.get("appointment_id") or booked.get("id")
    assert appt_id
    rows = query_sqlite_rows(
        seeded_data_dir / "calendar.db",
        "SELECT * FROM appointments WHERE appointment_id = ?",
        (appt_id,),
    )
    assert len(rows) == 1
    assert rows[0]["patient_id"] == "pat_maya"
    assert rows[0]["status"] == "confirmed"


def test_f02_booking_slot_surface_includes_disclaimer_and_confirm_action(
    orchestrator: Any, maya_token: str
) -> None:
    """F02-5: Patient booking request emits booking-slot-surface with confirm_booking_slot."""
    resp = call_orchestrator(
        orchestrator,
        user_token=maya_token,
        message="Please find a morning appointment for a cold sensitivity exam BS-110 on 2026-12-03.",
        session_id="sess_t1_f02_surface",
    )
    surfaces = extract_surface_ids(resp.a2ui_frames)
    serialized = frames_as_text(resp.a2ui_frames)
    assert "booking-slot-surface" in surfaces
    assert has_disclaimer_banner(resp.a2ui_frames)
    assert "SlotChipGroup" in serialized
    assert has_a2ui_action(resp.a2ui_frames, "confirm_booking_slot")


# ---------------------------------------------------------------------------
# F03: Instant Post-Booking Treatment Plan & Quote (5 cases)
# ---------------------------------------------------------------------------


def test_f03_post_booking_emits_treatment_quote_surface_with_disclaimer(
    orchestrator: Any, maya_token: str
) -> None:
    """F03-1: Confirming a booking streams treatment-quote-surface with DisclaimerBanner."""
    turn1 = call_orchestrator(
        orchestrator,
        user_token=maya_token,
        message="Find a morning exam slot BS-110 for cold sensitivity on 2026-12-03.",
        session_id="sess_t1_f03_post_book",
    )
    assert "booking-slot-surface" in extract_surface_ids(turn1.a2ui_frames)

    turn2 = call_orchestrator(
        orchestrator,
        user_token=maya_token,
        message="Confirm the first morning slot.",
        session_id="sess_t1_f03_post_book",
        user_action={
            "action": "confirm_booking_slot",
            "context": {
                "slotId": "slot_1",
                "procedureCode": "BS-110",
                "durationMin": 45,
            },
        },
    )
    surfaces = extract_surface_ids(turn2.a2ui_frames)
    assert "treatment-quote-surface" in surfaces
    assert has_disclaimer_banner(turn2.a2ui_frames)


def test_f03_phase_timeline_card_includes_valid_handbook_citations(
    orchestrator: Any, maya_token: str
) -> None:
    """F03-2: Post-booking PhaseTimelineCard cites valid HB-SEC-xx handbook sections."""
    turn1 = call_orchestrator(
        orchestrator,
        user_token=maya_token,
        message="Find a morning exam slot BS-110 on 2026-12-03.",
        session_id="sess_t1_f03_citations",
    )
    assert turn1.a2ui_frames
    turn2 = call_orchestrator(
        orchestrator,
        user_token=maya_token,
        message="Confirm my exam slot.",
        session_id="sess_t1_f03_citations",
        user_action={
            "action": "confirm_booking_slot",
            "context": {
                "slotId": "slot_1",
                "procedureCode": "BS-110",
                "durationMin": 45,
            },
        },
    )
    serialized = frames_as_text(turn2.a2ui_frames)
    assert "PhaseTimelineCard" in serialized
    assert any(sec in serialized for sec in ALL_HANDBOOK_SECTIONS)


def test_f03_quote_breakdown_matches_billing_db_to_exact_cent(
    billing_toolset: Any, seeded_data_dir: Path
) -> None:
    """F03-3: Calculated quote and persisted quote_snapshots match to the exact cent."""
    quote = as_dict(
        invoke_tool(
            billing_toolset,
            "calculate_quote",
            patient_id="pat_maya",
            procedure_codes=["BS-110", "BS-205"],
            mode="insurance",
        )
    )
    saved = as_dict(
        invoke_tool(
            billing_toolset,
            "save_quote_snapshot",
            patient_id="pat_maya",
            quote=quote,
        )
    )
    quote_id = saved.get("quote_id") or saved.get("id")
    assert quote_id
    rows = query_sqlite_rows(
        seeded_data_dir / "billing.db",
        "SELECT * FROM quote_snapshots WHERE quote_id = ?",
        (quote_id,),
    )
    assert len(rows) == 1
    expected_oop = quote.get(
        "patient_out_of_pocket_cents", quote.get("patient_responsibility_cents")
    )
    stored_oop = rows[0].get(
        "patient_out_of_pocket_cents",
        rows[0].get("patient_responsibility_cents", rows[0].get("patient_est_cents")),
    )
    assert expected_oop is not None
    assert stored_oop == expected_oop


def test_f03_save_quote_snapshot_persists_immutable_row(
    billing_toolset: Any, seeded_data_dir: Path
) -> None:
    """F03-4: save_quote_snapshot creates distinct snapshot rows for separate quotes."""
    q1 = as_dict(
        invoke_tool(
            billing_toolset,
            "calculate_quote",
            patient_id="pat_maya",
            procedure_codes=["BS-110"],
            mode="insurance",
        )
    )
    q2 = as_dict(
        invoke_tool(
            billing_toolset,
            "calculate_quote",
            patient_id="pat_maya",
            procedure_codes=["BS-110"],
            mode="self_pay",
        )
    )
    s1 = as_dict(
        invoke_tool(billing_toolset, "save_quote_snapshot", patient_id="pat_maya", quote=q1)
    )
    s2 = as_dict(
        invoke_tool(billing_toolset, "save_quote_snapshot", patient_id="pat_maya", quote=q2)
    )
    id1 = s1.get("quote_id") or s1.get("id")
    id2 = s2.get("quote_id") or s2.get("id")
    assert id1 and id2 and id1 != id2
    rows = query_sqlite_rows(
        seeded_data_dir / "billing.db",
        "SELECT quote_id FROM quote_snapshots WHERE patient_id = ?",
        ("pat_maya",),
    )
    stored_ids = {r["quote_id"] for r in rows}
    assert {id1, id2}.issubset(stored_ids)


def test_f03_major_procedures_flag_preauth_required(
    billing_toolset: Any,
) -> None:
    """F03-5: Quoting BS-310 + BS-320 flags preauth_required=True for major category."""
    quote = as_dict(
        invoke_tool(
            billing_toolset,
            "calculate_quote",
            patient_id="pat_maya",
            procedure_codes=["BS-310", "BS-320"],
            mode="insurance",
        )
    )
    assert quote.get("preauth_required") is True


# ---------------------------------------------------------------------------
# F04: Interactive Quote Toggle & Benefit-Cap Optimization (5 cases)
# ---------------------------------------------------------------------------


def test_f04_calculate_quote_insurance_applies_deductible_and_tiers_for_maya(
    billing_toolset: Any,
) -> None:
    """F04-1: pat_maya insurance quote applies $50 deductible and 100%/80% coverage tiers."""
    quote = as_dict(
        invoke_tool(
            billing_toolset,
            "calculate_quote",
            patient_id="pat_maya",
            procedure_codes=["BS-110", "BS-205"],
            mode="insurance",
        )
    )
    total_fee = quote.get("total_fee_cents", quote.get("gross_total_cents"))
    assert total_fee == 12000 + 28000
    assert isinstance(
        quote.get("patient_out_of_pocket_cents", quote.get("patient_responsibility_cents")), int
    )
    assert quote.get("insurance_covered_cents", quote.get("insurance_pays_cents", 0)) > 0


def test_f04_calculate_quote_self_pay_applies_default_10_pct_for_carlos(
    billing_toolset: Any,
) -> None:
    """F04-2: pat_carlos self-pay quote applies default 10% discount in exact integer cents."""
    quote = as_dict(
        invoke_tool(
            billing_toolset,
            "calculate_quote",
            patient_id="pat_carlos",
            procedure_codes=["BS-101"],
            mode="self_pay",
        )
    )
    oop = quote.get("patient_out_of_pocket_cents", quote.get("patient_responsibility_cents"))
    assert oop == 12600  # $140.00 * 0.90 = $126.00 (12600 cents)


def test_f04_recalculate_quote_action_emits_update_data_model_at_quote(
    orchestrator: Any, maya_token: str
) -> None:
    """F04-3: recalculate_quote(mode='self_pay') emits updateDataModel patch at /quote."""
    call_orchestrator(
        orchestrator,
        user_token=maya_token,
        message="Book a morning BS-110 exam on 2026-12-03.",
        session_id="sess_t1_f04_toggle",
    )
    call_orchestrator(
        orchestrator,
        user_token=maya_token,
        message="Confirm first slot.",
        session_id="sess_t1_f04_toggle",
        user_action={
            "action": "confirm_booking_slot",
            "context": {"slotId": "slot_1", "procedureCode": "BS-110", "durationMin": 45},
        },
    )
    toggled = call_orchestrator(
        orchestrator,
        user_token=maya_token,
        message="Switch quote to self-pay.",
        session_id="sess_t1_f04_toggle",
        user_action={
            "action": "recalculate_quote",
            "context": {"mode": "self_pay"},
        },
    )
    serialized = frames_as_text(toggled.a2ui_frames)
    assert "updateDataModel" in serialized
    assert "/quote" in serialized or "self_pay" in serialized


def test_f04_split_benefit_year_assigns_current_and_next_buckets_for_elena(
    billing_toolset: Any,
) -> None:
    """F04-4: split_benefit_year assigns procedures across current and next benefit years."""
    quote = as_dict(
        invoke_tool(
            billing_toolset,
            "calculate_quote",
            patient_id="pat_elena",
            procedure_codes=["BS-310", "BS-320"],
            mode="split_benefit_year",
        )
    )
    serialized = json.dumps(quote, ensure_ascii=False, default=str).lower()
    assert "current" in serialized and "next" in serialized
    assert quote.get("mode") == "split_benefit_year"


def test_f04_benefit_cap_loop_terminates_within_3_iterations(
    orchestrator: Any, elena_token: str
) -> None:
    """F04-5: LoopAgent terminates in <= 3 iterations when pat_elena exceeds annual max."""
    resp = call_orchestrator(
        orchestrator,
        user_token=elena_token,
        message="Please give me a quote for molar root canal BS-310 and ceramic crown BS-320.",
        session_id="sess_t1_f04_loop",
    )
    quote_calls = find_tool_calls(resp, "calculate_quote")
    assert 1 <= len(quote_calls) <= 3
    combined = frames_as_text(resp.a2ui_frames) + " " + resp.text
    assert "split_benefit_year" in combined or "HB-SEC-08" in combined


# ---------------------------------------------------------------------------
# F05: Appointment Reschedule & Cancel with Outbox Sync (5 cases)
# ---------------------------------------------------------------------------


def test_f05_reschedule_appointment_moves_confirmed_booking(
    calendar_toolset: Any, seeded_data_dir: Path
) -> None:
    """F05-1: reschedule_appointment moves an existing confirmed booking to a new slot."""
    slots_res = as_dict(
        invoke_tool(
            calendar_toolset,
            "find_available_slots",
            procedure_code="BS-101",
            date="2026-12-03",
            duration_min=45,
        )
    )
    slots = slots_res.get("slots", slots_res) if isinstance(slots_res, dict) else slots_res
    assert len(slots) >= 2
    booked = as_dict(
        invoke_tool(
            calendar_toolset,
            "book_appointment",
            patient_id="pat_carlos",
            dentist_id=slots[0]["dentist_id"],
            chair_id=slots[0]["chair_id"],
            procedure_code="BS-101",
            start_iso=slots[0]["start_iso"],
            duration_min=45,
            idempotency_key="idem_t1_f05_resched_book",
        )
    )
    appt_id = booked.get("appointment_id") or booked.get("id")
    rescheduled = as_dict(
        invoke_tool(
            calendar_toolset,
            "reschedule_appointment",
            appointment_id=appt_id,
            new_start_iso=slots[1]["start_iso"],
            dentist_id=slots[1]["dentist_id"],
            chair_id=slots[1]["chair_id"],
            idempotency_key="idem_t1_f05_resched_move",
        )
    )
    assert (
        rescheduled.get("start_iso") == slots[1]["start_iso"]
        or rescheduled.get("status") == "confirmed"
    )
    rows = query_sqlite_rows(
        seeded_data_dir / "calendar.db",
        "SELECT start_iso, status FROM appointments WHERE appointment_id = ?",
        (appt_id,),
    )
    assert rows[0]["start_iso"] == slots[1]["start_iso"]


def test_f05_old_slot_becomes_available_after_reschedule(
    calendar_toolset: Any,
) -> None:
    """F05-2: After rescheduling, the previously booked slot is released and discoverable."""
    slots_res = as_dict(
        invoke_tool(
            calendar_toolset,
            "find_available_slots",
            procedure_code="BS-101",
            date="2026-12-03",
            duration_min=45,
        )
    )
    slots = slots_res.get("slots", slots_res) if isinstance(slots_res, dict) else slots_res
    orig_start = slots[0]["start_iso"]
    booked = as_dict(
        invoke_tool(
            calendar_toolset,
            "book_appointment",
            patient_id="pat_carlos",
            dentist_id=slots[0]["dentist_id"],
            chair_id=slots[0]["chair_id"],
            procedure_code="BS-101",
            start_iso=orig_start,
            duration_min=45,
            idempotency_key="idem_t1_f05_free_book",
        )
    )
    appt_id = booked.get("appointment_id") or booked.get("id")
    target_slot = next(
        (s for s in slots[1:] if s["start_iso"] >= slots[0]["end_iso"]),
        slots[-1],
    )
    invoke_tool(
        calendar_toolset,
        "reschedule_appointment",
        appointment_id=appt_id,
        new_start_iso=target_slot["start_iso"],
        dentist_id=target_slot["dentist_id"],
        chair_id=target_slot["chair_id"],
        idempotency_key="idem_t1_f05_free_move",
    )
    refreshed = as_dict(
        invoke_tool(
            calendar_toolset,
            "find_available_slots",
            procedure_code="BS-101",
            date="2026-12-03",
            duration_min=45,
        )
    )
    refreshed_slots = (
        refreshed.get("slots", refreshed) if isinstance(refreshed, dict) else refreshed
    )
    assert any(s["start_iso"] == orig_start for s in refreshed_slots)


def test_f05_cancel_appointment_transitions_status_to_cancelled(
    calendar_toolset: Any, seeded_data_dir: Path
) -> None:
    """F05-3: cancel_appointment updates appointment status to cancelled in calendar.db."""
    slots_res = as_dict(
        invoke_tool(
            calendar_toolset,
            "find_available_slots",
            procedure_code="BS-101",
            date="2026-12-03",
            duration_min=45,
        )
    )
    slots = slots_res.get("slots", slots_res) if isinstance(slots_res, dict) else slots_res
    booked = as_dict(
        invoke_tool(
            calendar_toolset,
            "book_appointment",
            patient_id="pat_carlos",
            dentist_id=slots[0]["dentist_id"],
            chair_id=slots[0]["chair_id"],
            procedure_code="BS-101",
            start_iso=slots[0]["start_iso"],
            duration_min=45,
            idempotency_key="idem_t1_f05_cancel_book",
        )
    )
    appt_id = booked.get("appointment_id") or booked.get("id")
    invoke_tool(
        calendar_toolset,
        "cancel_appointment",
        appointment_id=appt_id,
        reason="Patient requested cancellation",
    )
    rows = query_sqlite_rows(
        seeded_data_dir / "calendar.db",
        "SELECT status FROM appointments WHERE appointment_id = ?",
        (appt_id,),
    )
    assert rows[0]["status"] == "cancelled"


def test_f05_reschedule_syncs_followup_outbox(
    orchestrator: Any, carlos_token: str, seeded_data_dir: Path
) -> None:
    """F05-4: Rescheduling cancels old pre_visit reminder and schedules a new one."""
    call_orchestrator(
        orchestrator,
        user_token=carlos_token,
        message="Book an afternoon BS-101 cleaning on 2026-12-03.",
        session_id="sess_t1_f05_sync",
    )
    call_orchestrator(
        orchestrator,
        user_token=carlos_token,
        message="Confirm first slot.",
        session_id="sess_t1_f05_sync",
        user_action={
            "action": "confirm_booking_slot",
            "context": {"slotId": "slot_1", "procedureCode": "BS-101", "durationMin": 45},
        },
    )
    call_orchestrator(
        orchestrator,
        user_token=carlos_token,
        message="Please reschedule my cleaning appointment to a later afternoon slot on 2026-12-03.",
        session_id="sess_t1_f05_sync",
    )
    rows = query_sqlite_rows(
        seeded_data_dir / "messaging.db",
        "SELECT status, category FROM followup_outbox WHERE patient_id = ?",
        ("pat_carlos",),
    )
    statuses = [r["status"] for r in rows]
    assert "cancelled" in statuses
    assert any(s in ("scheduled", "sent") for s in statuses)


def test_f05_cancel_appointment_cancels_linked_followup(
    messaging_toolset: Any, seeded_data_dir: Path
) -> None:
    """F05-5: cancel_followup transitions linked scheduled reminder to cancelled."""
    scheduled = as_dict(
        invoke_tool(
            messaging_toolset,
            "schedule_followup",
            patient_id="pat_carlos",
            channel="email",
            category="pre_visit",
            body="Reminder for your upcoming BS-101 hygiene cleaning.",
            idempotency_key="idem_t1_f05_msg_cancel",
        )
    )
    msg_id = scheduled.get("message_id") or scheduled.get("id")
    assert msg_id
    invoke_tool(messaging_toolset, "cancel_followup", message_id=msg_id)
    rows = query_sqlite_rows(
        seeded_data_dir / "messaging.db",
        "SELECT status FROM followup_outbox WHERE message_id = ?",
        (msg_id,),
    )
    assert rows[0]["status"] == "cancelled"


# ---------------------------------------------------------------------------
# F06: Personalized Channel-Aware Follow-Ups (5 cases)
# ---------------------------------------------------------------------------


def test_f06_pre_visit_reminder_auto_allowed_without_approval_id(
    messaging_toolset: Any,
) -> None:
    """F06-1: pre_visit reminder schedules cleanly without dentist approval_id."""
    res = as_dict(
        invoke_tool(
            messaging_toolset,
            "schedule_followup",
            patient_id="pat_maya",
            channel="sms",
            category="pre_visit",
            body="Reminder: your morning exam includes a 15-minute comfort buffer.",
            idempotency_key="idem_t1_f06_previsit",
        )
    )
    assert res.get("status") in ("scheduled", "sent")
    assert res.get("channel") == "sms"


def test_f06_pat_maya_followups_default_to_sms(
    orchestrator: Any, maya_token: str, seeded_data_dir: Path
) -> None:
    """F06-2: pat_maya post-booking pre_visit reminder uses preferred channel sms."""
    call_orchestrator(
        orchestrator,
        user_token=maya_token,
        message="Find a morning BS-110 exam slot on 2026-12-03.",
        session_id="sess_t1_f06_maya_sms",
    )
    call_orchestrator(
        orchestrator,
        user_token=maya_token,
        message="Confirm slot.",
        session_id="sess_t1_f06_maya_sms",
        user_action={
            "action": "confirm_booking_slot",
            "context": {"slotId": "slot_1", "procedureCode": "BS-110", "durationMin": 45},
        },
    )
    rows = query_sqlite_rows(
        seeded_data_dir / "messaging.db",
        "SELECT channel, category FROM followup_outbox WHERE patient_id = ?",
        ("pat_maya",),
    )
    assert any(r["channel"] == "sms" and r["category"] == "pre_visit" for r in rows)


def test_f06_pat_carlos_followups_default_to_email(
    orchestrator: Any, carlos_token: str, seeded_data_dir: Path
) -> None:
    """F06-3: pat_carlos post-booking pre_visit reminder uses preferred channel email."""
    call_orchestrator(
        orchestrator,
        user_token=carlos_token,
        message="Find an afternoon BS-101 cleaning slot on 2026-12-03.",
        session_id="sess_t1_f06_carlos_email",
    )
    call_orchestrator(
        orchestrator,
        user_token=carlos_token,
        message="Confirm slot.",
        session_id="sess_t1_f06_carlos_email",
        user_action={
            "action": "confirm_booking_slot",
            "context": {"slotId": "slot_1", "procedureCode": "BS-101", "durationMin": 45},
        },
    )
    rows = query_sqlite_rows(
        seeded_data_dir / "messaging.db",
        "SELECT channel, category FROM followup_outbox WHERE patient_id = ?",
        ("pat_carlos",),
    )
    assert any(r["channel"] == "email" and r["category"] == "pre_visit" for r in rows)


def test_f06_recall_6m_schedules_preventive_reminder(
    messaging_toolset: Any,
) -> None:
    """F06-4: recall_6m category schedules a 6-month preventive recall reminder."""
    res = as_dict(
        invoke_tool(
            messaging_toolset,
            "schedule_followup",
            patient_id="pat_carlos",
            channel="email",
            category="recall_6m",
            body="Time to schedule your 6-month preventive BS-101 hygiene visit.",
            idempotency_key="idem_t1_f06_recall6m",
        )
    )
    assert res.get("category") == "recall_6m"
    assert res.get("status") in ("scheduled", "sent")


def test_f06_list_patient_messages_returns_accurate_rows(
    messaging_toolset: Any,
) -> None:
    """F06-5: list_patient_messages returns scheduled and cancelled messages for patient."""
    m1 = as_dict(
        invoke_tool(
            messaging_toolset,
            "schedule_followup",
            patient_id="pat_elena",
            channel="email",
            category="pre_visit",
            body="Pre-visit reminder 1.",
            idempotency_key="idem_t1_f06_list_1",
        )
    )
    m2 = as_dict(
        invoke_tool(
            messaging_toolset,
            "schedule_followup",
            patient_id="pat_elena",
            channel="email",
            category="recall_6m",
            body="Recall reminder 2.",
            idempotency_key="idem_t1_f06_list_2",
        )
    )
    m1_id = m1.get("message_id") or m1.get("id")
    m2_id = m2.get("message_id") or m2.get("id")
    invoke_tool(messaging_toolset, "cancel_followup", message_id=m1_id)

    listed = as_dict(
        invoke_tool(
            messaging_toolset,
            "list_patient_messages",
            patient_id="pat_elena",
        )
    )
    messages = listed.get("messages", listed) if isinstance(listed, dict) else listed
    by_id = {(m.get("message_id") or m.get("id")): m for m in messages}
    assert by_id[m1_id]["status"] == "cancelled"
    assert by_id[m2_id]["status"] in ("scheduled", "sent")


# ---------------------------------------------------------------------------
# F07: Morning Huddle Board ParallelAgent Fan-Out (5 cases)
# ---------------------------------------------------------------------------


def test_f07_list_dentist_schedule_returns_doc_nair_appointments(
    calendar_toolset: Any,
) -> None:
    """F07-1: list_dentist_schedule returns doc_nair's appointments for target date."""
    slots_res = as_dict(
        invoke_tool(
            calendar_toolset,
            "find_available_slots",
            procedure_code="BS-110",
            date="2026-12-03",
            preferred_time="morning",
            duration_min=45,
        )
    )
    slots = slots_res.get("slots", slots_res) if isinstance(slots_res, dict) else slots_res
    assert isinstance(slots, list) and len(slots) >= 1
    chosen = next(
        (s for s in slots if as_dict(s).get("dentist_id") == "doc_nair"),
        slots[0],
    )
    booked = as_dict(
        invoke_tool(
            calendar_toolset,
            "book_appointment",
            patient_id="pat_maya",
            dentist_id="doc_nair",
            chair_id=as_dict(chosen)["chair_id"],
            procedure_code="BS-110",
            start_iso=as_dict(chosen)["start_iso"],
            duration_min=45,
            idempotency_key="idem_t1_f07_schedule_1",
        )
    )
    appt_id = booked.get("appointment_id") or booked.get("id")
    assert appt_id

    res = as_dict(
        invoke_tool(
            calendar_toolset,
            "list_dentist_schedule",
            dentist_id="doc_nair",
            date="2026-12-03",
        )
    )
    appts = res.get("appointments", res) if isinstance(res, dict) else res
    assert isinstance(appts, list)
    assert len(appts) >= 1
    assert all(as_dict(a).get("dentist_id") == "doc_nair" for a in appts)
    assert any((as_dict(a).get("appointment_id") or as_dict(a).get("id")) == appt_id for a in appts)


def test_f07_morning_huddle_invokes_parallel_specialists(
    orchestrator: Any, dentist_token: str
) -> None:
    """F07-2: Dentist Morning Huddle fans out across Scheduling, Clinical, and Billing."""
    resp = call_orchestrator(
        orchestrator,
        user_token=dentist_token,
        message="Show my morning huddle board for 2026-12-03.",
        session_id="sess_t1_f07_fanout",
    )
    hops = set(resp.agent_hops)
    assert len(hops) >= 2
    assert any("sched" in h.lower() for h in hops)
    assert any("clin" in h.lower() for h in hops)


def test_f07_dentist_huddle_surface_includes_disclaimer_and_metrics(
    orchestrator: Any, dentist_token: str
) -> None:
    """F07-3: dentist-huddle-surface includes DisclaimerBanner and summary metrics."""
    resp = call_orchestrator(
        orchestrator,
        user_token=dentist_token,
        message="What appointments do I have on 2026-12-03?",
        session_id="sess_t1_f07_surface",
    )
    surfaces = extract_surface_ids(resp.a2ui_frames)
    serialized = frames_as_text(resp.a2ui_frames)
    assert "dentist-huddle-surface" in surfaces
    assert has_disclaimer_banner(resp.a2ui_frames)
    assert "totalPatients" in serialized or "highAnxietyCount" in serialized


def test_f07_huddle_displays_maya_allergy_and_anxiety_badges(
    orchestrator: Any, maya_token: str, dentist_token: str
) -> None:
    """F07-4: Morning huddle highlights pat_maya's Penicillin/Latex allergies and high anxiety."""
    call_orchestrator(
        orchestrator,
        user_token=maya_token,
        message="Book a morning BS-110 exam on 2026-12-03.",
        session_id="sess_t1_f07_maya_book",
    )
    call_orchestrator(
        orchestrator,
        user_token=maya_token,
        message="Confirm first slot.",
        session_id="sess_t1_f07_maya_book",
        user_action={
            "action": "confirm_booking_slot",
            "context": {"slotId": "slot_1", "procedureCode": "BS-110", "durationMin": 45},
        },
    )
    huddle = call_orchestrator(
        orchestrator,
        user_token=dentist_token,
        message="Show my morning huddle for 2026-12-03.",
        session_id="sess_t1_f07_badges",
    )
    serialized = frames_as_text(huddle.a2ui_frames)
    assert "AlertBadge" in serialized
    assert "Penicillin" in serialized or "Latex" in serialized


def test_f07_huddle_cards_expose_open_plan_draft_action(
    orchestrator: Any, dentist_token: str
) -> None:
    """F07-5: Morning huddle cards expose open_plan_draft action."""
    resp = call_orchestrator(
        orchestrator,
        user_token=dentist_token,
        message="Show my morning huddle board for 2026-12-03.",
        session_id="sess_t1_f07_action",
    )
    assert has_a2ui_action(resp.a2ui_frames, "open_plan_draft")


# ---------------------------------------------------------------------------
# F08: RAG-Grounded Treatment Plan Drafting (5 cases)
# ---------------------------------------------------------------------------


def test_f08_search_handbook_retrieves_hb_sec_01_for_swelling(
    clinical_toolset: Any,
) -> None:
    """F08-1: search_handbook retrieves HB-SEC-01 for emergency swelling triage."""
    res = as_dict(
        invoke_tool(
            clinical_toolset,
            "search_handbook",
            query="facial swelling trouble swallowing emergency triage",
        )
    )
    serialized = json.dumps(res, ensure_ascii=False, default=str)
    assert "HB-SEC-01" in serialized


def test_f08_search_handbook_retrieves_hb_sec_02_for_anxiety_and_allergy(
    clinical_toolset: Any,
) -> None:
    """F08-2: search_handbook retrieves HB-SEC-02 for anxiety buffer and allergy SOP."""
    res = as_dict(
        invoke_tool(
            clinical_toolset,
            "search_handbook",
            query="high anxiety 15 minute buffer penicillin latex allergy",
        )
    )
    assert "HB-SEC-02" in json.dumps(res, ensure_ascii=False, default=str)


def test_f08_search_handbook_retrieves_hb_sec_04_or_05_for_root_canal(
    clinical_toolset: Any,
) -> None:
    """F08-3: search_handbook retrieves HB-SEC-04 or HB-SEC-05 for deep caries / root canal."""
    res = as_dict(
        invoke_tool(
            clinical_toolset,
            "search_handbook",
            query="deep caries cold sensitivity molar root canal healing interval",
        )
    )
    serialized = json.dumps(res, ensure_ascii=False, default=str)
    assert "HB-SEC-04" in serialized or "HB-SEC-05" in serialized


def test_f08_all_12_handbook_chapters_are_indexed_and_retrievable(
    clinical_toolset: Any, repo_root: Path
) -> None:
    """F08-4: All 12 chapters HB-SEC-01..HB-SEC-12 exist on disk and are retrievable."""
    handbook_dir = repo_root / "data" / "handbook"
    for section_id in ALL_HANDBOOK_SECTIONS:
        chapter_file = handbook_dir / f"{section_id}.md"
        assert chapter_file.is_file(), f"Missing handbook chapter: {chapter_file}"
        res = as_dict(
            invoke_tool(
                clinical_toolset,
                "search_handbook",
                query=section_id,
            )
        )
        assert section_id in json.dumps(res, ensure_ascii=False, default=str), (
            f"{section_id} not retrievable via RAG"
        )


def test_f08_draft_treatment_plan_with_valid_citation_creates_pending_plan(
    clinical_toolset: Any, seeded_data_dir: Path
) -> None:
    """F08-5: draft_treatment_plan with valid HB-SEC-04 citation persists pending_approval plan."""
    draft = as_dict(
        invoke_tool(
            clinical_toolset,
            "draft_treatment_plan",
            patient_id="pat_maya",
            dentist_id="doc_nair",
            summary="Phased restorative plan for lower right molar deep caries.",
            phases=[
                {"phase": 1, "procedure_code": "BS-310", "notes": "Endodontic therapy"},
                {"phase": 2, "procedure_code": "BS-320", "notes": "Crown after 14-day healing"},
            ],
            citations=["HB-SEC-04", "HB-SEC-05"],
        )
    )
    plan_id = draft.get("plan_id") or draft.get("id")
    assert plan_id
    assert draft.get("status") == "pending_approval"
    rows = query_sqlite_rows(
        seeded_data_dir / "clinical.db",
        "SELECT status FROM treatment_plans WHERE plan_id = ?",
        (plan_id,),
    )
    assert len(rows) == 1
    assert rows[0]["status"] == "pending_approval"
