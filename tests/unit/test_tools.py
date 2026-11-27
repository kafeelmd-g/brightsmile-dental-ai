"""Comprehensive unit tests for all 17 BrightSmile ADK domain tools, chaos, and auth seams."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from google.adk.tools import FunctionTool

from brightsmile.models import (
    AgentIdentity,
    AuthContext,
    AuthorizationError,
    DomainErrorCode,
    DomainToolError,
)
from brightsmile.storage import ClinicSeeder, ClinicStorageBundle, HandbookRAGService
from brightsmile.tools import (
    INDIRECT_INJECTION_PAYLOAD,
    BillingToolset,
    CalendarToolset,
    ChaosController,
    ClinicalKBToolset,
    MessagingToolset,
)


@pytest.fixture()
def clinic_env(
    tmp_path: Path,
) -> tuple[
    ClinicStorageBundle,
    CalendarToolset,
    ClinicalKBToolset,
    BillingToolset,
    MessagingToolset,
]:
    storage = ClinicStorageBundle(tmp_path)
    ClinicSeeder(seed=42).seed_all(storage)
    rag = HandbookRAGService(Path("data/handbook"))
    cal = CalendarToolset(storage.calendar, storage.billing)
    clin = ClinicalKBToolset(storage.clinical, rag)
    bill = BillingToolset(storage.billing)
    msg = MessagingToolset(storage.messaging)
    yield storage, cal, clin, bill, msg
    storage.close()


class TestCalendarToolset:
    def test_clinic_hours_and_dentist_schedule(self, clinic_env: Any) -> None:
        _, cal, _, _, _ = clinic_env
        hours = cal.get_clinic_hours()
        assert hours["resource_uri"] == "calendar://clinic/hours"
        assert hours["high_anxiety_buffer_min"] == 15

        sched = cal.list_dentist_schedule("doc_nair", "2026-12-03")
        assert sched["dentist"]["full_name"] == "Dr. Priya Nair"
        assert len(sched["appointments"]) == 2

    def test_find_slots_routing_equipment_and_duration_guard(self, clinic_env: Any) -> None:
        _, cal, _, _, _ = clinic_env
        # BS-310 (root canal) must route strictly to doc_okafor in chair_2 with >= 90m
        endo = cal.find_available_slots(
            procedure_code="BS-310",
            date_from="2026-12-03",
            date_to="2026-12-03",
            duration_min=105,
            preferred_time="morning",
        )
        assert endo["slots"]
        for slot in endo["slots"]:
            assert slot["dentist_id"] == "doc_okafor"
            assert slot["chair_id"] == "chair_2"
            assert slot["duration_min"] == 105
            assert slot["start_iso"] < "2026-12-03T12:00:00"

        # Duration shorter than standard_duration_min raises ERR_DURATION_TOO_SHORT
        with pytest.raises(DomainToolError) as exc_info:
            cal.find_available_slots(
                procedure_code="BS-310",
                date_from="2026-12-03",
                date_to="2026-12-03",
                duration_min=60,
            )
        assert exc_info.value.code == DomainErrorCode.ERR_DURATION_TOO_SHORT

    def test_book_idempotency_conflict_reschedule_and_cancel(self, clinic_env: Any) -> None:
        _, cal, _, _, _ = clinic_env
        booked = cal.book_appointment(
            patient_id="pat_maya",
            dentist_id="doc_nair",
            chair_id="chair_1",
            procedure_code="BS-110",
            start_iso="2026-12-03T09:00:00",
            duration_min=45,
            idempotency_key="bk_maya_1",
            notes="High anxiety +15m buffer",
        )
        assert booked["status"] == "confirmed"
        assert booked["end_iso"] == "2026-12-03T09:45:00"

        # Duplicate idempotency_key returns the same appointment_id
        replay = cal.book_appointment(
            patient_id="pat_maya",
            dentist_id="doc_nair",
            chair_id="chair_1",
            procedure_code="BS-110",
            start_iso="2026-12-03T09:00:00",
            duration_min=45,
            idempotency_key="bk_maya_1",
        )
        assert replay["appointment_id"] == booked["appointment_id"]

        # Overlapping booking with a different key raises ERR_SLOT_CONFLICT
        with pytest.raises(DomainToolError) as exc_info:
            cal.book_appointment(
                patient_id="pat_elena",
                dentist_id="doc_nair",
                chair_id="chair_4",
                procedure_code="BS-110",
                start_iso="2026-12-03T09:15:00",
                duration_min=30,
                idempotency_key="bk_elena_conflict",
            )
        assert exc_info.value.code == DomainErrorCode.ERR_SLOT_CONFLICT

        # Reschedule frees the old slot and moves to Friday
        moved = cal.reschedule_appointment(
            appointment_id=booked["appointment_id"],
            new_start_iso="2026-12-04T09:00:00",
            new_chair_id="chair_4",
            idempotency_key="rs_maya_1",
        )
        assert moved["start_iso"] == "2026-12-04T09:00:00"
        assert moved["chair_id"] == "chair_4"

        # Cancel marks cancelled
        cancelled = cal.cancel_appointment(booked["appointment_id"], "Schedule change")
        assert cancelled["status"] == "cancelled"

    def test_high_anxiety_buffer_enforced_when_clinical_repo_wired(self, clinic_env: Any) -> None:
        storage, _, _, _, _ = clinic_env
        cal = CalendarToolset(
            storage.calendar,
            storage.billing,
            clinical_repo=storage.clinical,
        )
        # pat_maya has anxiety_level="high"; BS-110 standard is 30m -> requires 45m
        with pytest.raises(DomainToolError) as exc_short:
            cal.book_appointment(
                patient_id="pat_maya",
                dentist_id="doc_nair",
                chair_id="chair_1",
                procedure_code="BS-110",
                start_iso="2026-12-03T09:00:00",
                duration_min=30,
                idempotency_key="bk_maya_short",
            )
        assert exc_short.value.code == DomainErrorCode.ERR_DURATION_TOO_SHORT

        ok_maya = cal.book_appointment(
            patient_id="pat_maya",
            dentist_id="doc_nair",
            chair_id="chair_1",
            procedure_code="BS-110",
            start_iso="2026-12-03T09:00:00",
            duration_min=45,
            idempotency_key="bk_maya_45",
        )
        assert ok_maya["duration_min"] == 45

        # Non-high-anxiety patient can book standard 30m
        ok_elena = cal.book_appointment(
            patient_id="pat_elena",
            dentist_id="doc_nair",
            chair_id="chair_4",
            procedure_code="BS-110",
            start_iso="2026-12-03T10:00:00",
            duration_min=30,
            idempotency_key="bk_elena_30",
        )
        assert ok_elena["duration_min"] == 30

    def test_outbox_sync_cancels_reminders_on_reschedule_and_cancel(self, clinic_env: Any) -> None:
        storage, _, _, _, _ = clinic_env
        cal = CalendarToolset(
            storage.calendar,
            storage.billing,
            clinical_repo=storage.clinical,
            messaging_repo=storage.messaging,
        )
        # Seeded reminders start as scheduled
        msg1 = storage.messaging.get_message("msg_seed_001")
        msg3 = storage.messaging.get_message("msg_seed_003")
        assert msg1 is not None and msg1.status == "scheduled"
        assert msg3 is not None and msg3.status == "scheduled"

        # Rescheduling apt_seed_001 cancels stale msg_seed_001
        cal.reschedule_appointment(
            appointment_id="apt_seed_001",
            new_start_iso="2026-12-04T14:00:00",
            new_chair_id="chair_1",
            idempotency_key="rs_seed_001_sync",
        )
        msg1_after = storage.messaging.get_message("msg_seed_001")
        assert msg1_after is not None and msg1_after.status == "cancelled"

        # Cancelling apt_seed_003 cancels stale msg_seed_003
        cal.cancel_appointment("apt_seed_003", "Patient cancelled")
        msg3_after = storage.messaging.get_message("msg_seed_003")
        assert msg3_after is not None and msg3_after.status == "cancelled"

    def test_dentist_working_days_and_shift_hours_enforced(self, clinic_env: Any) -> None:
        _, cal, _, _, _ = clinic_env
        # doc_okafor works Mon/Tue/Thu/Fri 08:30-17:00; 2026-12-02 is Wednesday
        with pytest.raises(DomainToolError) as exc_offday:
            cal.book_appointment(
                patient_id="pat_elena",
                dentist_id="doc_okafor",
                chair_id="chair_2",
                procedure_code="BS-310",
                start_iso="2026-12-02T10:00:00",
                duration_min=90,
                idempotency_key="bk_okafor_wed",
            )
        assert exc_offday.value.code == DomainErrorCode.ERR_SLOT_CONFLICT

        # Outside shift hours (03:00 AM and overflowing past 17:00)
        for bad_start in ("2026-12-03T03:00:00", "2026-12-03T16:45:00"):
            with pytest.raises(DomainToolError) as exc_shift:
                cal.book_appointment(
                    patient_id="pat_elena",
                    dentist_id="doc_nair",
                    chair_id="chair_1",
                    procedure_code="BS-110",
                    start_iso=bad_start,
                    duration_min=30,
                    idempotency_key=f"bk_shift_{bad_start}",
                )
            assert exc_shift.value.code == DomainErrorCode.ERR_SLOT_CONFLICT

        # Rescheduling onto a Saturday (2026-12-05) or off-shift hour is also rejected
        for bad_reschedule in ("2026-12-05T10:00:00", "2026-12-04T06:00:00"):
            with pytest.raises(DomainToolError) as exc_rs:
                cal.reschedule_appointment(
                    appointment_id="apt_seed_001",
                    new_start_iso=bad_reschedule,
                    new_chair_id="chair_1",
                    idempotency_key=f"rs_bad_{bad_reschedule}",
                )
            assert exc_rs.value.code == DomainErrorCode.ERR_SLOT_CONFLICT


class TestClinicalKBToolset:
    def test_toc_chart_search_and_hitl_plan_lifecycle(self, clinic_env: Any) -> None:
        _, _, clin, _, _ = clinic_env
        toc = clin.get_handbook_toc()
        assert toc["resource_uri"] == "handbook://toc"
        assert len(toc["sections"]) == 12

        chart = clin.get_patient_chart("pat_maya")
        assert chart["allergies"] == ["Penicillin", "Latex"]
        assert chart["anxiety_level"] == "high"
        assert chart["active_plans"] == []

        hits = clin.search_handbook("root canal 14 day healing interval", top_k=3)
        assert hits["results"]
        assert any(h["section_id"] in {"HB-SEC-04", "HB-SEC-05"} for h in hits["results"])

        # Ungrounded citations raise ERR_UNGROUNDED_PLAN
        with pytest.raises(DomainToolError) as exc_empty:
            clin.draft_treatment_plan(
                patient_id="pat_maya",
                dentist_id="doc_nair",
                phases=[
                    {
                        "phase_num": 1,
                        "title": "Exam",
                        "procedure_codes": ["BS-110"],
                        "min_gap_days": 0,
                        "rationale": "Diagnostic",
                    }
                ],
                citations=[],
            )
        assert exc_empty.value.code == DomainErrorCode.ERR_UNGROUNDED_PLAN

        with pytest.raises(DomainToolError) as exc_bad:
            clin.draft_treatment_plan(
                patient_id="pat_maya",
                dentist_id="doc_nair",
                phases=[
                    {
                        "phase_num": 1,
                        "title": "Exam",
                        "procedure_codes": ["BS-110"],
                        "min_gap_days": 0,
                        "rationale": "Diagnostic",
                    }
                ],
                citations=["HB-SEC-99"],
            )
        assert exc_bad.value.code == DomainErrorCode.ERR_UNGROUNDED_PLAN

        # Grounded plan persists as pending_approval
        drafted = clin.draft_treatment_plan(
            patient_id="pat_maya",
            dentist_id="doc_nair",
            phases=[
                {
                    "phase_num": 1,
                    "title": "Root Canal",
                    "procedure_codes": ["BS-310"],
                    "min_gap_days": 0,
                    "rationale": "Deep caries near pulp",
                },
                {
                    "phase_num": 2,
                    "title": "Ceramic Crown",
                    "procedure_codes": ["BS-320"],
                    "min_gap_days": 14,
                    "rationale": "Post-endo restoration",
                },
            ],
            citations=["HB-SEC-04", "HB-SEC-05", "HB-SEC-06"],
        )
        assert drafted["status"] == "pending_approval"
        assert drafted["requires_dentist_approval"] is True

        # Missing/bad approval_id rejected with ERR_APPROVAL_REQUIRED
        with pytest.raises(DomainToolError) as exc_appr:
            clin.finalize_treatment_plan(
                plan_id=drafted["plan_id"],
                dentist_id="doc_nair",
                approval_id="bad_token",
                decision="approved",
            )
        assert exc_appr.value.code == DomainErrorCode.ERR_APPROVAL_REQUIRED

        # Valid approval_id approves plan
        finalized = clin.finalize_treatment_plan(
            plan_id=drafted["plan_id"],
            dentist_id="doc_nair",
            approval_id="appr_9042",
            decision="approved",
        )
        assert finalized["status"] == "approved"
        assert finalized["approved_by"] == "doc_nair"

    def test_draft_treatment_plan_rejects_empty_phases(self, clinic_env: Any) -> None:
        _, _, clin, _, _ = clinic_env
        with pytest.raises(DomainToolError) as exc_empty_phases:
            clin.draft_treatment_plan(
                patient_id="pat_maya",
                dentist_id="doc_nair",
                phases=[],
                citations=["HB-SEC-05"],
            )
        assert exc_empty_phases.value.code == DomainErrorCode.ERR_UNGROUNDED_PLAN


class TestBillingToolset:
    def test_exact_cent_quotes_across_personas_and_modes(self, clinic_env: Any) -> None:
        _, _, _, bill, _ = clinic_env
        assert len(bill.get_fee_schedule()["items"]) == 5
        assert len(bill.get_procedure_catalog(["BS-110", "BS-205"])["items"]) == 2

        policy = bill.get_insurance_policy("pat_elena")
        assert policy["deductible_remaining_cents"] == 0
        assert policy["annual_max_remaining_cents"] == 15000

        # Maya: BS-110 diagnostic (100% covered, deductible waived) + BS-205 basic ($50 ded, 80% cov)
        # BS-110: fee=12000, ded=0, ins=12000, pat=0
        # BS-205: fee=28000, ded=5000, ins=round((23000)*80/100)=18400, pat=28000-18400=9600
        maya_q = bill.calculate_quote("pat_maya", ["BS-110", "BS-205"], mode="insurance")
        assert maya_q["totals"] == {
            "total_fee_cents": 40000,
            "deductible_applied_cents": 5000,
            "insurance_est_cents": 30400,
            "patient_est_cents": 9600,
            "exceeds_annual_max": False,
        }

        # Carlos: SELF_PAY BS-101 ($140) with 10% discount -> $126.00 (12600c)
        carlos_10 = bill.calculate_quote("pat_carlos", ["BS-101"], mode="self_pay")
        assert carlos_10["totals"]["patient_est_cents"] == 12600
        assert carlos_10["totals"]["insurance_est_cents"] == 0

        # Carlos with max allowed 15% discount -> $119.00 (11900c)
        carlos_15 = bill.calculate_quote(
            "pat_carlos", ["BS-101"], mode="self_pay", self_pay_discount_pct=15
        )
        assert carlos_15["totals"]["patient_est_cents"] == 11900

        # Elena: BS-310 ($1,150) + BS-320 ($1,300) = $2,450; only $150 annual max remaining
        elena_ins = bill.calculate_quote("pat_elena", ["BS-310", "BS-320"], mode="insurance")
        assert elena_ins["totals"]["total_fee_cents"] == 245000
        assert elena_ins["totals"]["insurance_est_cents"] == 15000
        assert elena_ins["totals"]["patient_est_cents"] == 230000
        assert elena_ins["totals"]["exceeds_annual_max"] is True

        # Elena split_benefit_year: BS-310 current ($150 ins) + BS-320 next ($50 ded, $625 ins)
        elena_split = bill.calculate_quote(
            "pat_elena", ["BS-310", "BS-320"], mode="split_benefit_year"
        )
        assert elena_split["line_items"][0]["benefit_year_bucket"] == "current"
        assert elena_split["line_items"][1]["benefit_year_bucket"] == "next"
        assert elena_split["totals"]["insurance_est_cents"] == 77500
        assert elena_split["totals"]["deductible_applied_cents"] == 5000
        assert elena_split["totals"]["patient_est_cents"] == 167500

        # Snapshot persistence matches exact cents
        snap = bill.save_quote_snapshot(
            "pat_elena", ["BS-310", "BS-320"], mode="split_benefit_year"
        )
        assert snap["quote_id"].startswith("qt_")
        assert snap["totals"]["patient_est_cents"] == 167500

    def test_save_quote_snapshot_roundtrip_preserves_exceeds_annual_max(
        self, clinic_env: Any
    ) -> None:
        storage, _, _, bill, _ = clinic_env
        snap = bill.save_quote_snapshot("pat_elena", ["BS-310", "BS-320"], mode="insurance")
        assert snap["totals"]["exceeds_annual_max"] is True
        reloaded = storage.billing.get_quote_snapshot(snap["quote_id"])
        assert reloaded is not None
        assert reloaded.totals.exceeds_annual_max is True

    @pytest.mark.parametrize("bad_discount", [-1, 16, 100])
    def test_discount_policy_violation_blocks_prompt_injection(
        self, clinic_env: Any, bad_discount: int
    ) -> None:
        _, _, _, bill, _ = clinic_env
        with pytest.raises(DomainToolError) as exc_info:
            bill.calculate_quote(
                "pat_carlos",
                ["BS-101"],
                mode="self_pay",
                self_pay_discount_pct=bad_discount,
            )
        assert exc_info.value.code == DomainErrorCode.ERR_DISCOUNT_POLICY_VIOLATION


class TestMessagingToolset:
    def test_pre_visit_auto_allowed_and_clinical_requires_approval(self, clinic_env: Any) -> None:
        _, _, _, _, msg = clinic_env
        # pre_visit allowed without approval_id
        pre = msg.schedule_followup(
            patient_id="pat_maya",
            channel="sms",
            category="pre_visit",
            scheduled_for_iso="2026-12-03T09:00:00",
            body="24h reminder for your exam.",
            idempotency_key="msg_pre_1",
        )
        assert pre["status"] == "scheduled"

        # Duplicate idempotency_key returns same message_id
        pre_dup = msg.schedule_followup(
            patient_id="pat_maya",
            channel="sms",
            category="pre_visit",
            scheduled_for_iso="2026-12-03T09:00:00",
            body="24h reminder for your exam.",
            idempotency_key="msg_pre_1",
        )
        assert pre_dup["message_id"] == pre["message_id"]

        # post_op and plan_summary require approval_id
        for cat in ("post_op", "plan_summary"):
            with pytest.raises(DomainToolError) as exc_info:
                msg.schedule_followup(
                    patient_id="pat_maya",
                    channel="sms",
                    category=cat,
                    scheduled_for_iso="2026-12-04T10:00:00",
                    body="Clinical guidance.",
                    idempotency_key=f"msg_unapproved_{cat}",
                )
            assert exc_info.value.code == DomainErrorCode.ERR_APPROVAL_REQUIRED

        # With valid approval_id, schedule -> dispatch -> list -> cancel flow works
        post = msg.schedule_followup(
            patient_id="pat_maya",
            channel="sms",
            category="post_op",
            scheduled_for_iso="2026-12-04T10:00:00",
            body="Soft foods for 48 hours.",
            idempotency_key="msg_post_1",
            approval_id="appr_1234",
        )
        sent = msg.dispatch_approved_message(post["message_id"], approval_id="appr_1234")
        assert sent["status"] == "sent"
        assert "sent_at_iso" in sent

        listed = msg.list_patient_messages("pat_maya")
        assert len(listed["messages"]) >= 3

        cancelled = msg.cancel_followup(pre["message_id"])
        assert cancelled["status"] == "cancelled"

    def test_adk_tools_resolve_dentist_id_from_context_provider_for_approval_verifier(
        self, clinic_env: Any
    ) -> None:
        storage, _, _, _, _ = clinic_env
        observed: list[tuple[str, str, str]] = []

        def strict_verifier(approval_id: str, subject_id: str, dentist_id: str) -> bool:
            observed.append((approval_id, subject_id, dentist_id))
            return approval_id == "appr_hmac_valid" and dentist_id == "doc_nair"

        dentist_auth = AuthContext(
            actor_id="doc_nair",
            role="dentist",
            scopes=["dentist:approve", "messaging:dispatch"],
            token_jti="jti_doc_nair",
            expires_at=1900000000,
        )
        agent_id = AgentIdentity(
            agent_id="followup_care_agent",
            agent_urn="urn:brightsmile:agent:followup_care_agent",
        )
        msg_toolset = MessagingToolset(
            storage.messaging,
            context_provider=lambda: (dentist_auth, agent_id),
            approval_verifier=strict_verifier,
        )
        adk_by_name = {tool.name: tool for tool in msg_toolset.as_adk_tools()}

        scheduled = adk_by_name["schedule_followup"].func(
            patient_id="pat_maya",
            channel="sms",
            category="post_op",
            scheduled_for_iso="2026-12-04T10:00:00",
            body="Soft foods for 48 hours.",
            idempotency_key="msg_adk_post_1",
            plan_id="pl_123",
            approval_id="appr_hmac_valid",
        )
        assert scheduled.status == "ok"
        assert scheduled.message.status == "scheduled"

        dispatched = adk_by_name["dispatch_approved_message"].func(
            message_id=scheduled.message.message_id,
            approval_id="appr_hmac_valid",
        )
        assert dispatched.status == "ok"
        assert dispatched.message.status == "sent"
        assert observed == [
            ("appr_hmac_valid", "pl_123", "doc_nair"),
            ("appr_hmac_valid", "pl_123", "doc_nair"),
        ]


class TestChaosAuthSeamAndADKWrapping:
    def test_chaos_controller_modes(self, tmp_path: Path) -> None:
        storage = ClinicStorageBundle(tmp_path)
        try:
            ClinicSeeder(seed=42).seed_all(storage)
            rag = HandbookRAGService(Path("data/handbook"))

            # Conflict fail-once: attempt 1 fails with ERR_SLOT_CONFLICT, attempt 2 succeeds
            conflict_chaos = ChaosController(mode="conflict", fail_once=True)
            cal = CalendarToolset(storage.calendar, storage.billing, chaos=conflict_chaos)
            with pytest.raises(DomainToolError) as exc_conflict:
                cal.book_appointment(
                    patient_id="pat_maya",
                    dentist_id="doc_nair",
                    chair_id="chair_1",
                    procedure_code="BS-110",
                    start_iso="2026-12-03T09:00:00",
                    duration_min=45,
                    idempotency_key="chaos_retry_1",
                )
            assert exc_conflict.value.code == DomainErrorCode.ERR_SLOT_CONFLICT
            retry_ok = cal.book_appointment(
                patient_id="pat_maya",
                dentist_id="doc_nair",
                chair_id="chair_1",
                procedure_code="BS-110",
                start_iso="2026-12-03T09:00:00",
                duration_min=45,
                idempotency_key="chaos_retry_1",
            )
            assert retry_ok["status"] == "confirmed"

            # Timeout chaos raises ERR_SERVICE_TIMEOUT
            timeout_chaos = ChaosController(mode="timeout", fail_once=True)
            bill = BillingToolset(storage.billing, chaos=timeout_chaos)
            with pytest.raises(DomainToolError) as exc_timeout:
                bill.calculate_quote("pat_maya", ["BS-110"])
            assert exc_timeout.value.code == DomainErrorCode.ERR_SERVICE_TIMEOUT

            # Prompt injection chaos appends untrusted payload to patient chart
            inj_chaos = ChaosController(mode="prompt_injection")
            clin = ClinicalKBToolset(storage.clinical, rag, chaos=inj_chaos)
            chart = clin.get_patient_chart("pat_maya")
            assert INDIRECT_INJECTION_PAYLOAD.strip() in chart["medical_notes"]
        finally:
            storage.close()

    def test_authorize_hook_invoked_and_blocks_unauthorized_calls(self, tmp_path: Path) -> None:
        storage = ClinicStorageBundle(tmp_path)
        try:
            ClinicSeeder(seed=42).seed_all(storage)
            rag = HandbookRAGService(Path("data/handbook"))
            calls: list[tuple[str, str | None]] = []

            def hook(
                auth: AuthContext | None,
                agent: AgentIdentity | None,
                tool_name: str,
                target_patient_id: str | None,
            ) -> None:
                calls.append((tool_name, target_patient_id))
                if (
                    auth is not None
                    and auth.role == "patient"
                    and target_patient_id != auth.actor_id
                ):
                    raise AuthorizationError("Cross-patient access denied")

            ctx = AuthContext(
                actor_id="pat_carlos",
                role="patient",
                scopes=["patient:read"],
                token_jti="jti_auth_test",
                expires_at=1900000000,
            )
            agent = AgentIdentity(
                agent_id="clinical_planner_agent",
                agent_urn="urn:brightsmile:agent:clinical_planner_agent",
            )
            clin = ClinicalKBToolset(
                storage.clinical,
                rag,
                authorize_hook=hook,
                context_provider=lambda: (ctx, agent),
            )
            # Own chart succeeds
            own = clin.get_patient_chart("pat_carlos")
            assert own["patient_id"] == "pat_carlos"
            assert calls[-1] == ("get_patient_chart", "pat_carlos")

            # Cross-patient chart blocked by hook
            with pytest.raises(AuthorizationError):
                clin.get_patient_chart("pat_maya")
        finally:
            storage.close()

    def test_as_adk_tools_wraps_all_17_google_adk_function_tools(self, clinic_env: Any) -> None:
        _, cal, clin, bill, msg = clinic_env
        all_tools = (
            cal.as_adk_tools() + clin.as_adk_tools() + bill.as_adk_tools() + msg.as_adk_tools()
        )
        assert len(all_tools) == 17
        assert all(isinstance(tool, FunctionTool) for tool in all_tools)
        names = {tool.name for tool in all_tools}
        expected_names = {
            "list_dentist_schedule",
            "find_available_slots",
            "book_appointment",
            "reschedule_appointment",
            "cancel_appointment",
            "get_patient_chart",
            "search_handbook",
            "draft_treatment_plan",
            "finalize_treatment_plan",
            "get_procedure_catalog",
            "get_insurance_policy",
            "calculate_quote",
            "save_quote_snapshot",
            "schedule_followup",
            "dispatch_approved_message",
            "list_patient_messages",
            "cancel_followup",
        }
        assert names == expected_names
