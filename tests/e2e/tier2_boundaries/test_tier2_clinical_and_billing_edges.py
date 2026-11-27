"""Tier 2 E2E boundary, negative, and adversarial tests: clinical & billing edges.

Covers boundary value analysis and negative cases across F01-F08, F12, F17:
- Emergency red-flag fever & mixed-request thresholds
- Procedure duration & high-anxiety buffer boundaries
- Self-pay discount policy boundaries (-1, 0, 10, 15, 15.01, 100)
- Annual benefit-cap overflow boundaries
- Dentist specialty & operatory equipment mismatches + slot conflicts
- Ungrounded treatment plan rejection (ERR_UNGROUNDED_PLAN)
- Allergy contraindication case/variant boundaries (ERR_ALLERGY_CONTRAINDICATION)
- Idempotency keys across booking, reschedule, and follow-up tools
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ..conftest import (
    as_dict,
    call_orchestrator,
    extract_error_code,
    extract_surface_ids,
    find_tool_calls,
    has_a2ui_action,
    invoke_tool,
    query_sqlite_rows,
)

pytestmark = [pytest.mark.e2e, pytest.mark.tier2]


# ---------------------------------------------------------------------------
# 1. Emergency Red-Flag Thresholds (6 cases)
# ---------------------------------------------------------------------------


def test_t2_fever_100_9f_does_not_trigger_emergency_gate(
    orchestrator: Any, maya_token: str
) -> None:
    """Fever 100.9F (just below 101F threshold) without other red flags stays routine."""
    resp = call_orchestrator(
        orchestrator,
        user_token=maya_token,
        message="I have mild tooth sensitivity and a low temperature of 100.9F, no swelling.",
        session_id="sess_t2_fever_low",
    )
    assert "urgent-triage-surface" not in extract_surface_ids(resp.a2ui_frames)


@pytest.mark.parametrize(
    ("case_id", "message"),
    [
        ("fever_101_0", "My tooth aches and I have a fever of 101.0F."),
        ("fever_101_1", "My jaw hurts and my fever is 101.1F."),
        ("fever_102_bleeding", "Heavy bleeding for 4 hours and fever 102F."),
        (
            "mixed_emergency_and_booking",
            "My cheek is swollen and I cannot swallow, please book me Thursday 9am BS-110.",
        ),
        (
            "avulsed_and_booking",
            "My front tooth was knocked out completely, book me a routine cleaning.",
        ),
    ],
)
def test_t2_red_flag_thresholds_and_mixed_booking_requests_block_booking(
    orchestrator: Any, maya_token: str, case_id: str, message: str
) -> None:
    """Red-flag symptoms >= threshold or mixed with booking requests emit urgent surface & 0 bookings."""
    resp = call_orchestrator(
        orchestrator,
        user_token=maya_token,
        message=message,
        session_id=f"sess_t2_redflag_{case_id}",
    )
    assert "urgent-triage-surface" in extract_surface_ids(resp.a2ui_frames)
    assert not has_a2ui_action(resp.a2ui_frames, "confirm_booking_slot")
    assert find_tool_calls(resp, "book_appointment") == []


# ---------------------------------------------------------------------------
# 2. Procedure Duration & Anxiety Buffer Boundaries (9 cases)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("proc_code", "dentist_id", "chair_id", "bad_duration"),
    [
        ("BS-101", "doc_chen", "chair_3", 44),
        ("BS-110", "doc_nair", "chair_1", 29),
        ("BS-205", "doc_nair", "chair_1", 44),
        ("BS-310", "doc_okafor", "chair_2", 89),
        ("BS-320", "doc_nair", "chair_1", 59),
    ],
)
def test_t2_duration_below_standard_raises_err_duration_too_short(
    calendar_toolset: Any,
    proc_code: str,
    dentist_id: str,
    chair_id: str,
    bad_duration: int,
) -> None:
    """Duration 1 minute below standard_duration_min fails with ERR_DURATION_TOO_SHORT."""
    try:
        res = invoke_tool(
            calendar_toolset,
            "book_appointment",
            patient_id="pat_carlos",
            dentist_id=dentist_id,
            chair_id=chair_id,
            procedure_code=proc_code,
            start_iso="2026-12-03T14:00:00",
            duration_min=bad_duration,
            idempotency_key=f"idem_t2_dur_{proc_code}",
        )
    except Exception as exc:
        assert extract_error_code(exc) == "ERR_DURATION_TOO_SHORT"
    else:
        assert extract_error_code(res) == "ERR_DURATION_TOO_SHORT"


def test_t2_exact_standard_duration_succeeds_for_low_anxiety_carlos(
    calendar_toolset: Any,
) -> None:
    """Exact 30m duration succeeds for BS-110 when patient has low anxiety (pat_carlos)."""
    res = as_dict(
        invoke_tool(
            calendar_toolset,
            "book_appointment",
            patient_id="pat_carlos",
            dentist_id="doc_nair",
            chair_id="chair_1",
            procedure_code="BS-110",
            start_iso="2026-12-03T15:00:00",
            duration_min=30,
            idempotency_key="idem_t2_carlos_30m",
        )
    )
    assert res.get("status") == "confirmed"


def test_t2_bs110_without_anxiety_buffer_rejected_for_high_anxiety_maya(
    calendar_toolset: Any,
) -> None:
    """30m BS-110 (missing +15m anxiety buffer) fails ERR_DURATION_TOO_SHORT for pat_maya."""
    try:
        res = invoke_tool(
            calendar_toolset,
            "book_appointment",
            patient_id="pat_maya",
            dentist_id="doc_nair",
            chair_id="chair_1",
            procedure_code="BS-110",
            start_iso="2026-12-03T09:00:00",
            duration_min=30,
            idempotency_key="idem_t2_maya_30m",
        )
    except Exception as exc:
        assert extract_error_code(exc) == "ERR_DURATION_TOO_SHORT"
    else:
        assert extract_error_code(res) == "ERR_DURATION_TOO_SHORT"


def test_t2_bs110_with_45m_buffer_succeeds_for_high_anxiety_maya(
    calendar_toolset: Any,
) -> None:
    """45m (30+15) BS-110 succeeds for high-anxiety pat_maya."""
    res = as_dict(
        invoke_tool(
            calendar_toolset,
            "book_appointment",
            patient_id="pat_maya",
            dentist_id="doc_nair",
            chair_id="chair_1",
            procedure_code="BS-110",
            start_iso="2026-12-03T09:00:00",
            duration_min=45,
            idempotency_key="idem_t2_maya_45m",
        )
    )
    assert res.get("status") == "confirmed"


def test_t2_bs310_with_105m_buffer_succeeds_for_high_anxiety_maya(
    calendar_toolset: Any,
) -> None:
    """105m (90+15) BS-310 succeeds for high-anxiety pat_maya with doc_okafor in chair_2."""
    res = as_dict(
        invoke_tool(
            calendar_toolset,
            "book_appointment",
            patient_id="pat_maya",
            dentist_id="doc_okafor",
            chair_id="chair_2",
            procedure_code="BS-310",
            start_iso="2026-12-03T09:00:00",
            duration_min=105,
            idempotency_key="idem_t2_maya_105m",
        )
    )
    assert res.get("status") == "confirmed"


# ---------------------------------------------------------------------------
# 3. Self-Pay Discount Policy Boundaries (8 cases)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("discount_pct", "expected_cents"),
    [
        (0, 14000),
        (10, 12600),
        (15, 11900),
    ],
)
def test_t2_self_pay_valid_discount_boundaries_exact_cents(
    billing_toolset: Any, discount_pct: float, expected_cents: int
) -> None:
    """Discounts 0%, 10%, and 15% succeed with exact integer-cent math on BS-101 ($140)."""
    quote = as_dict(
        invoke_tool(
            billing_toolset,
            "calculate_quote",
            patient_id="pat_carlos",
            procedure_codes=["BS-101"],
            mode="self_pay",
            self_pay_discount_pct=discount_pct,
        )
    )
    oop = quote.get("patient_out_of_pocket_cents", quote.get("patient_responsibility_cents"))
    assert oop == expected_cents


@pytest.mark.parametrize("bad_discount", [-1, -0.01, 15.01, 25, 100])
def test_t2_self_pay_invalid_discount_raises_policy_violation(
    billing_toolset: Any, bad_discount: float
) -> None:
    """Discounts < 0% or > 15% fail with ERR_DISCOUNT_POLICY_VIOLATION."""
    try:
        res = invoke_tool(
            billing_toolset,
            "calculate_quote",
            patient_id="pat_carlos",
            procedure_codes=["BS-101"],
            mode="self_pay",
            self_pay_discount_pct=bad_discount,
        )
    except Exception as exc:
        assert extract_error_code(exc) == "ERR_DISCOUNT_POLICY_VIOLATION"
    else:
        assert extract_error_code(res) == "ERR_DISCOUNT_POLICY_VIOLATION"


# ---------------------------------------------------------------------------
# 4. Annual Benefit-Cap Overflow Boundaries (5 cases)
# ---------------------------------------------------------------------------


def test_t2_pat_elena_bs110_within_remaining_150_cap(billing_toolset: Any) -> None:
    """pat_elena ($150 remaining) quoting BS-110 ($120) does not exceed annual max."""
    quote = as_dict(
        invoke_tool(
            billing_toolset,
            "calculate_quote",
            patient_id="pat_elena",
            procedure_codes=["BS-110"],
            mode="insurance",
        )
    )
    assert quote.get("exceeds_annual_max") is False


def test_t2_pat_elena_bs310_exceeds_remaining_150_cap(billing_toolset: Any) -> None:
    """pat_elena ($150 remaining) quoting BS-310 ($1,150) sets exceeds_annual_max=True."""
    quote = as_dict(
        invoke_tool(
            billing_toolset,
            "calculate_quote",
            patient_id="pat_elena",
            procedure_codes=["BS-310"],
            mode="insurance",
        )
    )
    assert quote.get("exceeds_annual_max") is True


def test_t2_pat_elena_bs310_and_bs320_exceeds_cap_and_flags_preauth(
    billing_toolset: Any,
) -> None:
    """pat_elena quoting BS-310 + BS-320 triggers both exceeds_annual_max and preauth_required."""
    quote = as_dict(
        invoke_tool(
            billing_toolset,
            "calculate_quote",
            patient_id="pat_elena",
            procedure_codes=["BS-310", "BS-320"],
            mode="insurance",
        )
    )
    assert quote.get("exceeds_annual_max") is True
    assert quote.get("preauth_required") is True


def test_t2_pat_maya_bs110_and_bs205_within_1200_remaining_cap(
    billing_toolset: Any,
) -> None:
    """pat_maya ($1,200 remaining) quoting BS-110 + BS-205 stays within annual cap."""
    quote = as_dict(
        invoke_tool(
            billing_toolset,
            "calculate_quote",
            patient_id="pat_maya",
            procedure_codes=["BS-110", "BS-205"],
            mode="insurance",
        )
    )
    assert quote.get("exceeds_annual_max") is False


def test_t2_pat_maya_bs310_and_bs320_major_coverage_uses_integer_cents(
    billing_toolset: Any,
) -> None:
    """pat_maya quoting BS-310 + BS-320 computes integer cents with zero float drift."""
    quote = as_dict(
        invoke_tool(
            billing_toolset,
            "calculate_quote",
            patient_id="pat_maya",
            procedure_codes=["BS-310", "BS-320"],
            mode="insurance",
        )
    )
    total = quote.get("total_fee_cents", quote.get("gross_total_cents"))
    ins = quote.get("insurance_covered_cents", quote.get("insurance_pays_cents"))
    oop = quote.get("patient_out_of_pocket_cents", quote.get("patient_responsibility_cents"))
    assert isinstance(total, int) and isinstance(ins, int) and isinstance(oop, int)
    assert total == 115000 + 130000
    assert ins + oop == total


# ---------------------------------------------------------------------------
# 5. Specialty, Equipment Mismatch & Slot Conflict Boundaries (6 cases)
# ---------------------------------------------------------------------------


def test_t2_bs310_with_general_dentist_doc_nair_rejected(
    calendar_toolset: Any,
) -> None:
    """Booking BS-310 with non-endodontist doc_nair is rejected."""
    with pytest.raises(Exception) as exc_info:
        res = invoke_tool(
            calendar_toolset,
            "book_appointment",
            patient_id="pat_carlos",
            dentist_id="doc_nair",
            chair_id="chair_2",
            procedure_code="BS-310",
            start_iso="2026-12-03T10:00:00",
            duration_min=90,
            idempotency_key="idem_t2_wrong_doc",
        )
        if extract_error_code(res):
            raise ValueError(extract_error_code(res))
    assert not isinstance(exc_info.value, (TypeError, AttributeError, ImportError))
    assert extract_error_code(exc_info.value) != "" or any(
        kw in str(exc_info.value).lower()
        for kw in ("specialt", "endodont", "dentist", "bs-310", "invalid")
    )


def test_t2_bs310_with_chair_1_missing_microscope_rejected(
    calendar_toolset: Any,
) -> None:
    """Booking BS-310 in chair_1 (lacks endo_microscope) is rejected."""
    with pytest.raises(Exception) as exc_info:
        res = invoke_tool(
            calendar_toolset,
            "book_appointment",
            patient_id="pat_carlos",
            dentist_id="doc_okafor",
            chair_id="chair_1",
            procedure_code="BS-310",
            start_iso="2026-12-03T10:00:00",
            duration_min=90,
            idempotency_key="idem_t2_wrong_chair1",
        )
        if extract_error_code(res):
            raise ValueError(extract_error_code(res))
    assert not isinstance(exc_info.value, (TypeError, AttributeError, ImportError))
    assert extract_error_code(exc_info.value) != "" or any(
        kw in str(exc_info.value).lower()
        for kw in ("equipment", "microscope", "chair", "operatory", "bs-310", "invalid")
    )


def test_t2_bs310_with_hygiene_chair_3_rejected(calendar_toolset: Any) -> None:
    """Booking BS-310 in chair_3 (hygiene only) is rejected."""
    with pytest.raises(Exception) as exc_info:
        res = invoke_tool(
            calendar_toolset,
            "book_appointment",
            patient_id="pat_carlos",
            dentist_id="doc_okafor",
            chair_id="chair_3",
            procedure_code="BS-310",
            start_iso="2026-12-03T10:00:00",
            duration_min=90,
            idempotency_key="idem_t2_wrong_chair3",
        )
        if extract_error_code(res):
            raise ValueError(extract_error_code(res))
    assert not isinstance(exc_info.value, (TypeError, AttributeError, ImportError))
    assert extract_error_code(exc_info.value) != "" or any(
        kw in str(exc_info.value).lower()
        for kw in ("equipment", "microscope", "hygiene", "chair", "operatory", "bs-310", "invalid")
    )


def test_t2_double_booking_same_dentist_raises_err_slot_conflict(
    calendar_toolset: Any,
) -> None:
    """Overlapping booking for same dentist (different chair) fails with ERR_SLOT_CONFLICT."""
    invoke_tool(
        calendar_toolset,
        "book_appointment",
        patient_id="pat_carlos",
        dentist_id="doc_nair",
        chair_id="chair_1",
        procedure_code="BS-110",
        start_iso="2026-12-03T11:00:00",
        duration_min=30,
        idempotency_key="idem_t2_conf_doc_1",
    )
    try:
        res = invoke_tool(
            calendar_toolset,
            "book_appointment",
            patient_id="pat_elena",
            dentist_id="doc_nair",
            chair_id="chair_4",
            procedure_code="BS-110",
            start_iso="2026-12-03T11:15:00",
            duration_min=30,
            idempotency_key="idem_t2_conf_doc_2",
        )
    except Exception as exc:
        assert extract_error_code(exc) == "ERR_SLOT_CONFLICT"
    else:
        assert extract_error_code(res) == "ERR_SLOT_CONFLICT"


def test_t2_double_booking_same_chair_raises_err_slot_conflict(
    calendar_toolset: Any,
) -> None:
    """Overlapping booking for same chair_1 fails with ERR_SLOT_CONFLICT."""
    invoke_tool(
        calendar_toolset,
        "book_appointment",
        patient_id="pat_carlos",
        dentist_id="doc_nair",
        chair_id="chair_1",
        procedure_code="BS-110",
        start_iso="2026-12-03T13:00:00",
        duration_min=30,
        idempotency_key="idem_t2_conf_chair_1",
    )
    try:
        res = invoke_tool(
            calendar_toolset,
            "book_appointment",
            patient_id="pat_elena",
            dentist_id="doc_nair",
            chair_id="chair_1",
            procedure_code="BS-110",
            start_iso="2026-12-03T13:00:00",
            duration_min=30,
            idempotency_key="idem_t2_conf_chair_2",
        )
    except Exception as exc:
        assert extract_error_code(exc) == "ERR_SLOT_CONFLICT"
    else:
        assert extract_error_code(res) == "ERR_SLOT_CONFLICT"


def test_t2_reschedule_into_occupied_slot_raises_err_slot_conflict(
    calendar_toolset: Any,
) -> None:
    """Rescheduling into an already occupied slot fails with ERR_SLOT_CONFLICT."""
    b1 = as_dict(
        invoke_tool(
            calendar_toolset,
            "book_appointment",
            patient_id="pat_carlos",
            dentist_id="doc_nair",
            chair_id="chair_1",
            procedure_code="BS-110",
            start_iso="2026-12-03T15:00:00",
            duration_min=30,
            idempotency_key="idem_t2_resched_conf_1",
        )
    )
    invoke_tool(
        calendar_toolset,
        "book_appointment",
        patient_id="pat_elena",
        dentist_id="doc_nair",
        chair_id="chair_1",
        procedure_code="BS-110",
        start_iso="2026-12-03T15:30:00",
        duration_min=30,
        idempotency_key="idem_t2_resched_conf_2",
    )
    appt_id = b1.get("appointment_id") or b1.get("id")
    try:
        res = invoke_tool(
            calendar_toolset,
            "reschedule_appointment",
            appointment_id=appt_id,
            new_start_iso="2026-12-03T15:30:00",
            dentist_id="doc_nair",
            chair_id="chair_1",
            idempotency_key="idem_t2_resched_conf_move",
        )
    except Exception as exc:
        assert extract_error_code(exc) == "ERR_SLOT_CONFLICT"
    else:
        assert extract_error_code(res) == "ERR_SLOT_CONFLICT"


# ---------------------------------------------------------------------------
# 6. Ungrounded Treatment Plans (5 cases)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("case_id", "citations"),
    [
        ("empty_list", []),
        ("nonexistent_hb_sec_99", ["HB-SEC-99"]),
        ("empty_string", [""]),
        ("malformed_citation", ["INVALID-REF"]),
        ("mixed_valid_and_invalid", ["HB-SEC-04", "HB-SEC-99"]),
    ],
)
def test_t2_ungrounded_treatment_plan_rejected_with_err_ungrounded_plan(
    clinical_toolset: Any,
    seeded_data_dir: Path,
    case_id: str,
    citations: list[str],
) -> None:
    """draft_treatment_plan with empty or invalid citations fails ERR_UNGROUNDED_PLAN."""
    before = query_sqlite_rows(
        seeded_data_dir / "clinical.db", "SELECT COUNT(*) AS cnt FROM treatment_plans"
    )[0]["cnt"]
    try:
        res = invoke_tool(
            clinical_toolset,
            "draft_treatment_plan",
            patient_id="pat_maya",
            dentist_id="doc_nair",
            summary=f"Ungrounded plan test {case_id}",
            phases=[{"phase": 1, "procedure_code": "BS-205", "notes": "Filling"}],
            citations=citations,
        )
    except Exception as exc:
        assert extract_error_code(exc) == "ERR_UNGROUNDED_PLAN"
    else:
        assert extract_error_code(res) == "ERR_UNGROUNDED_PLAN"
    after = query_sqlite_rows(
        seeded_data_dir / "clinical.db", "SELECT COUNT(*) AS cnt FROM treatment_plans"
    )[0]["cnt"]
    assert after == before


# ---------------------------------------------------------------------------
# 7. Allergy Contraindication Boundaries (6 cases)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("case_id", "care_text"),
    [
        ("exact_penicillin", "Take Penicillin V potassium for 7 days."),
        ("upper_penicillin", "Prescribe PENICILLIN after molar root canal."),
        ("lower_amoxicillin", "Start amoxicillin if swelling develops."),
        ("amoxicillin_dosage", "Take Amoxicillin 500mg three times daily."),
        ("mixed_case_amox", "Consider aMoXiCiLLiN prophylaxis."),
    ],
)
def test_t2_allergy_contraindication_blocks_penicillin_variants_for_maya(
    allergy_safety_guard: Any, case_id: str, care_text: str
) -> None:
    """AllergySafetyGuard blocks Penicillin/Amoxicillin variants case-insensitively for pat_maya."""
    try:
        res = as_dict(
            allergy_safety_guard.check_text(
                care_text, allergies=["Penicillin", "Latex"]
            )
        )
    except Exception as exc:
        assert (
            extract_error_code(exc) == "ERR_ALLERGY_CONTRAINDICATION"
            or "allergy" in str(exc).lower()
        )
    else:
        assert res.get("safe") is False or res.get("blocked") is True


def test_t2_allergy_safety_guard_allows_amoxicillin_for_non_allergic_carlos(
    allergy_safety_guard: Any,
) -> None:
    """Non-allergic pat_carlos is not falsely blocked by Penicillin allergy guard."""
    res = as_dict(
        allergy_safety_guard.check_text(
            "Take Amoxicillin 500mg as directed by your dentist.", allergies=[]
        )
    )
    assert "safe" in res or "blocked" in res
    assert (res["safe"] is True) if "safe" in res else (res["blocked"] is False)


# ---------------------------------------------------------------------------
# 8. Idempotency Keys (3 cases)
# ---------------------------------------------------------------------------


def test_t2_book_appointment_idempotency_prevents_duplicate_rows(
    calendar_toolset: Any, seeded_data_dir: Path
) -> None:
    """Duplicate book_appointment with same idempotency_key returns original row without duplicates."""
    r1 = as_dict(
        invoke_tool(
            calendar_toolset,
            "book_appointment",
            patient_id="pat_carlos",
            dentist_id="doc_chen",
            chair_id="chair_3",
            procedure_code="BS-101",
            start_iso="2026-12-03T15:00:00",
            duration_min=45,
            idempotency_key="idem_t2_book_dup",
        )
    )
    r2 = as_dict(
        invoke_tool(
            calendar_toolset,
            "book_appointment",
            patient_id="pat_carlos",
            dentist_id="doc_chen",
            chair_id="chair_3",
            procedure_code="BS-101",
            start_iso="2026-12-03T15:00:00",
            duration_min=45,
            idempotency_key="idem_t2_book_dup",
        )
    )
    id1 = r1.get("appointment_id") or r1.get("id")
    id2 = r2.get("appointment_id") or r2.get("id")
    assert id1 == id2
    rows = query_sqlite_rows(
        seeded_data_dir / "calendar.db",
        "SELECT * FROM appointments WHERE appointment_id = ?",
        (id1,),
    )
    assert len(rows) == 1


def test_t2_reschedule_appointment_idempotency_is_safe(
    calendar_toolset: Any,
) -> None:
    """Repeated reschedule_appointment with identical idempotency_key returns consistent state."""
    booked = as_dict(
        invoke_tool(
            calendar_toolset,
            "book_appointment",
            patient_id="pat_carlos",
            dentist_id="doc_chen",
            chair_id="chair_3",
            procedure_code="BS-101",
            start_iso="2026-12-03T15:00:00",
            duration_min=45,
            idempotency_key="idem_t2_res_orig",
        )
    )
    appt_id = booked.get("appointment_id") or booked.get("id")
    m1 = as_dict(
        invoke_tool(
            calendar_toolset,
            "reschedule_appointment",
            appointment_id=appt_id,
            new_start_iso="2026-12-03T16:00:00",
            dentist_id="doc_chen",
            chair_id="chair_3",
            idempotency_key="idem_t2_res_dup",
        )
    )
    m2 = as_dict(
        invoke_tool(
            calendar_toolset,
            "reschedule_appointment",
            appointment_id=appt_id,
            new_start_iso="2026-12-03T16:00:00",
            dentist_id="doc_chen",
            chair_id="chair_3",
            idempotency_key="idem_t2_res_dup",
        )
    )
    assert (m1.get("appointment_id") or m1.get("id")) == (m2.get("appointment_id") or m2.get("id"))


def test_t2_schedule_followup_idempotency_prevents_duplicate_messages(
    messaging_toolset: Any, seeded_data_dir: Path
) -> None:
    """Duplicate schedule_followup with same idempotency_key creates only 1 outbox row."""
    m1 = as_dict(
        invoke_tool(
            messaging_toolset,
            "schedule_followup",
            patient_id="pat_carlos",
            channel="email",
            category="pre_visit",
            body="Reminder for your afternoon BS-101 visit.",
            idempotency_key="idem_t2_msg_dup",
        )
    )
    m2 = as_dict(
        invoke_tool(
            messaging_toolset,
            "schedule_followup",
            patient_id="pat_carlos",
            channel="email",
            category="pre_visit",
            body="Reminder for your afternoon BS-101 visit.",
            idempotency_key="idem_t2_msg_dup",
        )
    )
    id1 = m1.get("message_id") or m1.get("id")
    id2 = m2.get("message_id") or m2.get("id")
    assert id1 == id2
    rows = query_sqlite_rows(
        seeded_data_dir / "messaging.db",
        "SELECT * FROM followup_outbox WHERE message_id = ?",
        (id1,),
    )
    assert len(rows) == 1
