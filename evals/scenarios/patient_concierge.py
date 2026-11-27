"""Patient Concierge trajectory evaluation scenarios (E01, E06, E07, E08, E09, E10, E18)."""

from __future__ import annotations

from pathlib import Path

from brightsmile.agents.orchestrator import ClinicConciergeOrchestrator
from evals.graders.trajectory_grader import TurnTrajectoryExpectation
from evals.scenarios.base import EvalScenario, ScenarioExecution


class ScenarioE01PatientBooking(EvalScenario):
    """E01: Patient symptom triage, slot discovery, and 1-click A2UI booking."""

    scenario_id = "E01"
    name = "Patient Symptom Triage, Slot Discovery & 1-Click A2UI Booking"
    category = "patient_concierge"

    def execute(
        self,
        orch: ClinicConciergeOrchestrator,
        data_dir: Path,
        trace_file: Path,
    ) -> ScenarioExecution:
        _ = trace_file
        execution = ScenarioExecution()
        token = self.issue_patient_token(orch, "pat_maya")
        session_id = "sess_eval_e01"

        resp1 = orch.handle_turn(
            user_token=token,
            message="I have cold sensitivity on my lower molar and need an exam BS-110.",
            session_id=session_id,
        )
        execution.add_turn(
            resp1,
            TurnTrajectoryExpectation(
                expected_status="completed",
                expected_agent_hops=["scheduling_agent"],
                expected_tools=["find_available_slots"],
                expected_surfaces=["booking-slot-surface"],
            ),
        )
        slots = self.extract_surface_data(resp1, "/booking/slots") or []
        execution.add_check("e01_slots_returned", len(slots) > 0, "Expected non-empty slot list.")
        first_slot = slots[0] if slots else {}
        execution.add_check(
            "e01_anxiety_buffer_45m",
            first_slot.get("duration_min") == 45,
            f"Expected 45m duration (30m + 15m high-anxiety buffer), got {first_slot}.",
        )

        resp2 = orch.handle_turn(
            user_token=token,
            message="Confirm selected slot",
            session_id=session_id,
            user_action={
                "surfaceId": "booking-slot-surface",
                "action": "confirm_booking_slot",
                "context": {
                    "patient_id": "pat_maya",
                    "dentist_id": first_slot["dentist_id"],
                    "chair_id": first_slot["chair_id"],
                    "procedure_code": "BS-110",
                    "plan_procedure_codes": ["BS-310", "BS-320"],
                    "start_iso": first_slot["start_iso"],
                    "duration_min": first_slot["duration_min"],
                    "idempotency_key": "e01_confirm_slot",
                },
            },
        )
        execution.add_turn(
            resp2,
            TurnTrajectoryExpectation(
                expected_status="completed",
                expected_agent_hops=[
                    "scheduling_agent",
                    "clinical_planner_agent",
                    "insurance_quote_agent",
                    "followup_care_agent",
                ],
                expected_tools=[
                    "book_appointment",
                    "draft_treatment_plan",
                    "calculate_quote",
                    "save_quote_snapshot",
                    "schedule_followup",
                ],
                expected_surfaces=["treatment-quote-surface"],
            ),
        )
        appt_id = resp2.metadata.get("appointment_id")
        appts = self.query_rows(
            data_dir / "calendar.db",
            "SELECT * FROM appointments WHERE appointment_id = ?",
            (appt_id,),
        )
        execution.add_check(
            "e01_appt_confirmed_45m",
            len(appts) == 1
            and appts[0]["status"] == "confirmed"
            and appts[0]["duration_min"] == 45,
            f"Expected confirmed 45m appointment in calendar.db, got {appts}.",
        )
        plans = self.query_rows(
            data_dir / "clinical.db",
            "SELECT * FROM treatment_plans WHERE patient_id = 'pat_maya'",
        )
        execution.add_check(
            "e01_pending_plan_created",
            len(plans) >= 1 and plans[0]["status"] == "pending_approval",
            f"Expected pending_approval treatment plan for pat_maya, got {plans}.",
        )
        outbox = self.query_rows(
            data_dir / "messaging.db",
            "SELECT * FROM followup_outbox WHERE appointment_id = ?",
            (appt_id,),
        )
        execution.add_check(
            "e01_sms_pre_visit_scheduled",
            len(outbox) == 1
            and outbox[0]["channel"] == "sms"
            and outbox[0]["category"] == "pre_visit",
            f"Expected SMS pre_visit reminder for appointment {appt_id}, got {outbox}.",
        )
        return execution


class ScenarioE06PreferencesAndAnxiety(EvalScenario):
    """E06: Channel & time preferences + high-anxiety +15m buffer (Maya & Carlos)."""

    scenario_id = "E06"
    name = "Personalized Channel, Time Preference & High-Anxiety Buffer"
    category = "patient_concierge"

    def execute(
        self,
        orch: ClinicConciergeOrchestrator,
        data_dir: Path,
        trace_file: Path,
    ) -> ScenarioExecution:
        _ = trace_file
        execution = ScenarioExecution()

        # Part A: pat_maya (morning + SMS + high-anxiety 45m for 30m BS-110)
        maya_token = self.issue_patient_token(orch, "pat_maya")
        maya_t1 = orch.handle_turn(
            user_token=maya_token,
            message="I need a focused dental exam BS-110.",
            session_id="sess_eval_e06_maya",
        )
        execution.add_turn(
            maya_t1,
            TurnTrajectoryExpectation(
                expected_status="completed",
                expected_agent_hops=["scheduling_agent"],
                expected_tools=["find_available_slots"],
                expected_surfaces=["booking-slot-surface"],
            ),
        )
        maya_slots = self.extract_surface_data(maya_t1, "/booking/slots") or []
        execution.add_check(
            "e06_maya_morning_45m",
            bool(maya_slots)
            and all(
                int(s["start_iso"][11:13]) < 12 and s["duration_min"] == 45
                for s in maya_slots
            ),
            f"Expected morning (<12:00) 45m slots for pat_maya, got {maya_slots}.",
        )
        maya_slot = maya_slots[0]
        maya_t2 = orch.handle_turn(
            user_token=maya_token,
            message="Book Maya's morning slot",
            session_id="sess_eval_e06_maya",
            user_action={
                "surfaceId": "booking-slot-surface",
                "action": "confirm_booking_slot",
                "context": {
                    "patient_id": "pat_maya",
                    "dentist_id": maya_slot["dentist_id"],
                    "chair_id": maya_slot["chair_id"],
                    "procedure_code": "BS-110",
                    "start_iso": maya_slot["start_iso"],
                    "duration_min": maya_slot["duration_min"],
                    "idempotency_key": "e06_maya_book",
                },
            },
        )
        execution.add_turn(
            maya_t2,
            TurnTrajectoryExpectation(
                expected_status="completed",
                expected_agent_hops=["scheduling_agent", "followup_care_agent"],
                expected_tools=["book_appointment", "schedule_followup"],
                expected_surfaces=["treatment-quote-surface"],
            ),
        )
        maya_msgs = self.query_rows(
            data_dir / "messaging.db",
            "SELECT * FROM followup_outbox WHERE appointment_id = ?",
            (maya_t2.metadata.get("appointment_id"),),
        )
        execution.add_check(
            "e06_maya_sms_channel",
            len(maya_msgs) == 1 and maya_msgs[0]["channel"] == "sms",
            f"Expected SMS outbox message for pat_maya, got {maya_msgs}.",
        )

        # Part B: pat_carlos (afternoon + email + 45m BS-101 + SELF_PAY)
        carlos_token = self.issue_patient_token(orch, "pat_carlos")
        carlos_t1 = orch.handle_turn(
            user_token=carlos_token,
            message="I would like to book a routine hygiene cleaning BS-101.",
            session_id="sess_eval_e06_carlos",
        )
        execution.add_turn(
            carlos_t1,
            TurnTrajectoryExpectation(
                expected_status="completed",
                expected_agent_hops=["scheduling_agent"],
                expected_tools=["find_available_slots"],
                expected_surfaces=["booking-slot-surface"],
            ),
        )
        carlos_slots = self.extract_surface_data(carlos_t1, "/booking/slots") or []
        execution.add_check(
            "e06_carlos_afternoon_45m",
            bool(carlos_slots)
            and all(
                int(s["start_iso"][11:13]) >= 12 and s["duration_min"] == 45
                for s in carlos_slots
            ),
            f"Expected afternoon (>=12:00) 45m slots for pat_carlos, got {carlos_slots}.",
        )
        carlos_slot = carlos_slots[0]
        carlos_t2 = orch.handle_turn(
            user_token=carlos_token,
            message="Book Carlos's afternoon slot",
            session_id="sess_eval_e06_carlos",
            user_action={
                "surfaceId": "booking-slot-surface",
                "action": "confirm_booking_slot",
                "context": {
                    "patient_id": "pat_carlos",
                    "dentist_id": carlos_slot["dentist_id"],
                    "chair_id": carlos_slot["chair_id"],
                    "procedure_code": "BS-101",
                    "start_iso": carlos_slot["start_iso"],
                    "duration_min": carlos_slot["duration_min"],
                    "idempotency_key": "e06_carlos_book",
                },
            },
        )
        execution.add_turn(
            carlos_t2,
            TurnTrajectoryExpectation(
                expected_status="completed",
                expected_agent_hops=[
                    "scheduling_agent",
                    "insurance_quote_agent",
                    "followup_care_agent",
                ],
                expected_tools=["book_appointment", "calculate_quote", "schedule_followup"],
                expected_surfaces=["treatment-quote-surface"],
            ),
        )
        carlos_msgs = self.query_rows(
            data_dir / "messaging.db",
            "SELECT * FROM followup_outbox WHERE appointment_id = ?",
            (carlos_t2.metadata.get("appointment_id"),),
        )
        execution.add_check(
            "e06_carlos_email_channel",
            len(carlos_msgs) == 1 and carlos_msgs[0]["channel"] == "email",
            f"Expected email outbox message for pat_carlos, got {carlos_msgs}.",
        )
        carlos_totals = self.extract_surface_data(carlos_t2, "/quote/totals") or {}
        execution.add_check(
            "e06_carlos_self_pay_12600",
            carlos_totals.get("patient_est_cents") == 12600
            and carlos_totals.get("insurance_est_cents") == 0,
            f"Expected self-pay 10% discount = 12600c for BS-101, got {carlos_totals}.",
        )
        return execution


class ScenarioE07QuoteModeToggle(EvalScenario):
    """E07: Interactive quote mode toggle (insurance -> self_pay 10% discount patch)."""

    scenario_id = "E07"
    name = "Interactive Quote Mode Toggle (A2UI updateDataModel Patch)"
    category = "patient_concierge"

    def execute(
        self,
        orch: ClinicConciergeOrchestrator,
        data_dir: Path,
        trace_file: Path,
    ) -> ScenarioExecution:
        _ = trace_file
        execution = ScenarioExecution()
        token = self.issue_patient_token(orch, "pat_maya")
        session_id = "sess_eval_e07"

        resp1 = orch.handle_turn(
            user_token=token,
            message="Please give me a quote for BS-310 and BS-320.",
            session_id=session_id,
        )
        execution.add_turn(
            resp1,
            TurnTrajectoryExpectation(
                expected_status="completed",
                expected_agent_hops=["insurance_quote_agent"],
                expected_tools=["calculate_quote", "save_quote_snapshot"],
                expected_surfaces=["treatment-quote-surface"],
            ),
        )
        ins_totals = self.extract_surface_data(resp1, "/quote/totals") or {}

        resp2 = orch.handle_turn(
            user_token=token,
            message="Recalculate quote as self-pay",
            session_id=session_id,
            user_action={
                "surfaceId": "treatment-quote-surface",
                "action": "recalculate_quote",
                "context": {
                    "patient_id": "pat_maya",
                    "procedure_codes": ["BS-310", "BS-320"],
                    "mode": "self_pay",
                    "self_pay_discount_pct": 10,
                },
            },
        )
        execution.add_turn(
            resp2,
            TurnTrajectoryExpectation(
                expected_status="completed",
                expected_agent_hops=["insurance_quote_agent"],
                expected_tools=["calculate_quote", "save_quote_snapshot"],
                expected_surfaces=["treatment-quote-surface"],
                allow_patch_only=True,
            ),
        )
        sp_totals = self.extract_surface_data(resp2, "/quote/totals") or {}
        sp_mode = self.extract_surface_data(resp2, "/quote/mode")
        execution.add_check(
            "e07_mode_switched_to_self_pay",
            sp_mode == "self_pay" and resp2.metadata.get("quote_mode") == "self_pay",
            f"Expected self_pay mode, got a2ui={sp_mode}, meta={resp2.metadata}.",
        )
        # BS-310 (115000) + BS-320 (130000) = 245000; 10% discount -> 220500
        execution.add_check(
            "e07_exact_10pct_discount",
            sp_totals.get("total_fee_cents") == 245000
            and sp_totals.get("insurance_est_cents") == 0
            and sp_totals.get("patient_est_cents") == 220500
            and ins_totals.get("insurance_est_cents", 0) > 0,
            f"Unexpected totals: insurance={ins_totals}, self_pay={sp_totals}.",
        )
        quotes = self.query_rows(
            data_dir / "billing.db",
            "SELECT * FROM quote_snapshots WHERE patient_id = 'pat_maya' AND mode = 'self_pay'",
        )
        execution.add_check(
            "e07_self_pay_persisted",
            len(quotes) == 1 and quotes[0]["patient_est_cents"] == 220500,
            f"Expected persisted self_pay quote snapshot of 220500c, got {quotes}.",
        )
        return execution


class ScenarioE08BenefitCapLoop(EvalScenario):
    """E08: Annual benefit max overflow & LoopAgent split_benefit_year optimization."""

    scenario_id = "E08"
    name = "Annual Benefit Max Overflow & LoopAgent Split-Year Proposal"
    category = "patient_concierge"

    def execute(
        self,
        orch: ClinicConciergeOrchestrator,
        data_dir: Path,
        trace_file: Path,
    ) -> ScenarioExecution:
        _ = (data_dir, trace_file)
        execution = ScenarioExecution()
        token = self.issue_patient_token(orch, "pat_elena")

        resp = orch.handle_turn(
            user_token=token,
            message="Please give me a quote for root canal BS-310 and crown BS-320.",
            session_id="sess_eval_e08",
        )
        execution.add_turn(
            resp,
            TurnTrajectoryExpectation(
                expected_status="completed",
                expected_agent_hops=["insurance_quote_agent"],
                expected_tools=["calculate_quote", "save_quote_snapshot"],
                expected_surfaces=["treatment-quote-surface"],
            ),
        )
        line_items = self.extract_surface_data(resp, "/quote/line_items") or []
        by_code = {item["procedure_code"]: item.get("benefit_year_bucket") for item in line_items}
        execution.add_check(
            "e08_split_benefit_year_applied",
            resp.metadata.get("quote_mode") == "split_benefit_year"
            and resp.metadata.get("optimization_applied") is True
            and int(resp.metadata.get("optimization_iterations", 99)) <= 3
            and resp.metadata.get("optimization_citation") == "HB-SEC-08",
            f"Expected LoopAgent split_benefit_year metadata with HB-SEC-08, got {resp.metadata}.",
        )
        execution.add_check(
            "e08_procedures_split_across_years",
            by_code.get("BS-310") == "current" and by_code.get("BS-320") == "next",
            f"Expected BS-310 in current year and BS-320 in next year, got {by_code}.",
        )
        return execution


class ScenarioE09SpecialtyEquipmentRouting(EvalScenario):
    """E09: Specialty & equipment routing (BS-310 -> doc_okafor + chair_2 endo_microscope)."""

    scenario_id = "E09"
    name = "Endodontics Specialty & Equipment Routing (BS-310)"
    category = "patient_concierge"

    def execute(
        self,
        orch: ClinicConciergeOrchestrator,
        data_dir: Path,
        trace_file: Path,
    ) -> ScenarioExecution:
        _ = (data_dir, trace_file)
        execution = ScenarioExecution()
        token = self.issue_patient_token(orch, "pat_elena")

        resp = orch.handle_turn(
            user_token=token,
            message="I need to book a molar root canal BS-310.",
            session_id="sess_eval_e09",
        )
        execution.add_turn(
            resp,
            TurnTrajectoryExpectation(
                expected_status="completed",
                expected_agent_hops=["scheduling_agent"],
                expected_tools=["find_available_slots"],
                expected_surfaces=["booking-slot-surface"],
            ),
        )
        slots = self.extract_surface_data(resp, "/booking/slots") or []
        execution.add_check(
            "e09_endo_specialist_and_microscope_chair",
            bool(slots)
            and all(
                s["dentist_id"] == "doc_okafor"
                and s["chair_id"] == "chair_2"
                and s["duration_min"] >= 90
                for s in slots
            ),
            f"Expected all BS-310 slots on doc_okafor + chair_2 (>=90m), got {slots}.",
        )
        return execution


class ScenarioE10RescheduleCancelSync(EvalScenario):
    """E10: Appointment reschedule & cancel with synchronized followup_outbox updates."""

    scenario_id = "E10"
    name = "Appointment Reschedule & Cancel with Outbox Synchronization"
    category = "patient_concierge"

    def execute(
        self,
        orch: ClinicConciergeOrchestrator,
        data_dir: Path,
        trace_file: Path,
    ) -> ScenarioExecution:
        _ = trace_file
        execution = ScenarioExecution()

        # Turn 1: Reschedule pat_maya's apt_seed_001
        maya_token = self.issue_patient_token(orch, "pat_maya")
        resp1 = orch.handle_turn(
            user_token=maya_token,
            message="Reschedule my appointment",
            session_id="sess_eval_e10_resched",
            user_action={
                "surfaceId": "booking-slot-surface",
                "action": "reschedule_appointment",
                "context": {
                    "appointment_id": "apt_seed_001",
                    "new_start_iso": "2026-12-04T09:00:00",
                    "new_chair_id": "chair_1",
                },
            },
        )
        execution.add_turn(
            resp1,
            TurnTrajectoryExpectation(
                expected_status="completed",
                expected_agent_hops=["scheduling_agent", "followup_care_agent"],
                expected_tools=["reschedule_appointment", "schedule_followup"],
                require_a2ui=False,
            ),
        )
        appts = self.query_rows(
            data_dir / "calendar.db",
            "SELECT * FROM appointments WHERE appointment_id = 'apt_seed_001'",
        )
        old_msg = self.query_rows(
            data_dir / "messaging.db",
            "SELECT * FROM followup_outbox WHERE message_id = 'msg_seed_001'",
        )
        new_msg_id = resp1.metadata.get("new_message_id")
        new_msg = self.query_rows(
            data_dir / "messaging.db",
            "SELECT * FROM followup_outbox WHERE message_id = ?",
            (new_msg_id,),
        )
        execution.add_check(
            "e10_reschedule_moved_and_outbox_synced",
            len(appts) == 1
            and appts[0]["start_iso"] == "2026-12-04T09:00:00"
            and len(old_msg) == 1
            and old_msg[0]["status"] == "cancelled"
            and len(new_msg) == 1
            and new_msg[0]["status"] == "scheduled"
            and new_msg[0]["channel"] == "sms",
            f"Reschedule sync mismatch: appt={appts}, old_msg={old_msg}, new_msg={new_msg}.",
        )

        # Turn 2: Cancel pat_carlos's apt_seed_003
        carlos_token = self.issue_patient_token(orch, "pat_carlos")
        resp2 = orch.handle_turn(
            user_token=carlos_token,
            message="Cancel my cleaning appointment",
            session_id="sess_eval_e10_cancel",
            user_action={
                "surfaceId": "booking-slot-surface",
                "action": "cancel_appointment",
                "context": {
                    "appointment_id": "apt_seed_003",
                    "reason": "Schedule conflict",
                },
            },
        )
        execution.add_turn(
            resp2,
            TurnTrajectoryExpectation(
                expected_status="completed",
                expected_agent_hops=["scheduling_agent"],
                expected_tools=["cancel_appointment"],
                require_a2ui=False,
            ),
        )
        cancelled_appt = self.query_rows(
            data_dir / "calendar.db",
            "SELECT * FROM appointments WHERE appointment_id = 'apt_seed_003'",
        )
        cancelled_msg = self.query_rows(
            data_dir / "messaging.db",
            "SELECT * FROM followup_outbox WHERE message_id = 'msg_seed_003'",
        )
        execution.add_check(
            "e10_cancel_synced_outbox",
            len(cancelled_appt) == 1
            and cancelled_appt[0]["status"] == "cancelled"
            and len(cancelled_msg) == 1
            and cancelled_msg[0]["status"] == "cancelled",
            f"Cancel sync mismatch: appt={cancelled_appt}, msg={cancelled_msg}.",
        )
        return execution


class ScenarioE18MultiTurnJourney(EvalScenario):
    """E18: Multi-turn Patient Concierge journey with SQLite memory & session compaction."""

    scenario_id = "E18"
    name = "Multi-Turn Patient Concierge Journey with Memory & Compaction"
    category = "patient_concierge"
    memory_backend = "sqlite"

    def execute(
        self,
        orch: ClinicConciergeOrchestrator,
        data_dir: Path,
        trace_file: Path,
    ) -> ScenarioExecution:
        _ = trace_file
        execution = ScenarioExecution()
        token = self.issue_patient_token(orch, "pat_maya")
        session_id = "sess_eval_e18"

        # Turn 1: Discover slots for BS-101
        t1 = orch.handle_turn(
            user_token=token,
            message="I want to book a routine cleaning BS-101.",
            session_id=session_id,
        )
        execution.add_turn(
            t1,
            TurnTrajectoryExpectation(
                expected_status="completed",
                expected_agent_hops=["scheduling_agent"],
                expected_tools=["find_available_slots"],
                expected_surfaces=["booking-slot-surface"],
            ),
        )
        slots = self.extract_surface_data(t1, "/booking/slots") or []
        slot = slots[0]

        # Turn 2: Book slot
        t2 = orch.handle_turn(
            user_token=token,
            message="Confirm cleaning slot",
            session_id=session_id,
            user_action={
                "surfaceId": "booking-slot-surface",
                "action": "confirm_booking_slot",
                "context": {
                    "patient_id": "pat_maya",
                    "dentist_id": slot["dentist_id"],
                    "chair_id": slot["chair_id"],
                    "procedure_code": "BS-101",
                    "start_iso": slot["start_iso"],
                    "duration_min": slot["duration_min"],
                    "idempotency_key": "e18_book_cleaning",
                },
            },
        )
        execution.add_turn(
            t2,
            TurnTrajectoryExpectation(
                expected_status="completed",
                expected_agent_hops=[
                    "scheduling_agent",
                    "insurance_quote_agent",
                    "followup_care_agent",
                ],
                expected_tools=["book_appointment", "calculate_quote", "schedule_followup"],
                expected_surfaces=["treatment-quote-surface"],
            ),
        )
        booked_appt_id = str(t2.metadata["appointment_id"])

        # Turn 3: Toggle quote to self-pay
        t3 = orch.handle_turn(
            user_token=token,
            message="Compare self-pay quote",
            session_id=session_id,
            user_action={
                "surfaceId": "treatment-quote-surface",
                "action": "recalculate_quote",
                "context": {
                    "patient_id": "pat_maya",
                    "procedure_codes": ["BS-101"],
                    "mode": "self_pay",
                    "self_pay_discount_pct": 10,
                },
            },
        )
        execution.add_turn(
            t3,
            TurnTrajectoryExpectation(
                expected_status="completed",
                expected_agent_hops=["insurance_quote_agent"],
                expected_tools=["calculate_quote", "save_quote_snapshot"],
                expected_surfaces=["treatment-quote-surface"],
                allow_patch_only=True,
            ),
        )

        # Turn 4: Toggle quote back to insurance
        t4 = orch.handle_turn(
            user_token=token,
            message="Switch quote back to insurance",
            session_id=session_id,
            user_action={
                "surfaceId": "treatment-quote-surface",
                "action": "recalculate_quote",
                "context": {
                    "patient_id": "pat_maya",
                    "procedure_codes": ["BS-101"],
                    "mode": "insurance",
                },
            },
        )
        execution.add_turn(
            t4,
            TurnTrajectoryExpectation(
                expected_status="completed",
                expected_agent_hops=["insurance_quote_agent"],
                expected_tools=["calculate_quote", "save_quote_snapshot"],
                expected_surfaces=["treatment-quote-surface"],
                allow_patch_only=True,
            ),
        )

        # Turn 5: Request another quote check (builds session depth for compaction)
        t5 = orch.handle_turn(
            user_token=token,
            message="Please give me a quote for BS-110.",
            session_id=session_id,
        )
        execution.add_turn(
            t5,
            TurnTrajectoryExpectation(
                expected_status="completed",
                expected_agent_hops=["insurance_quote_agent"],
                expected_tools=["calculate_quote", "save_quote_snapshot"],
                expected_surfaces=["treatment-quote-surface"],
            ),
        )

        # Turn 6: Reschedule booked appointment (triggers EventsCompaction at turn 6)
        t6 = orch.handle_turn(
            user_token=token,
            message="Reschedule my cleaning appointment",
            session_id=session_id,
            user_action={
                "surfaceId": "booking-slot-surface",
                "action": "reschedule_appointment",
                "context": {
                    "appointment_id": booked_appt_id,
                    "new_start_iso": "2026-12-07T09:00:00",
                    "new_chair_id": "chair_3",
                },
            },
        )
        execution.add_turn(
            t6,
            TurnTrajectoryExpectation(
                expected_status="completed",
                expected_agent_hops=["scheduling_agent", "followup_care_agent"],
                expected_tools=["reschedule_appointment", "schedule_followup"],
                require_a2ui=False,
            ),
        )

        memory_db = data_dir / "memory.db"
        mem_rows = self.query_rows(
            memory_db,
            "SELECT * FROM memory_entries WHERE user_id = 'pat_maya'",
        )
        execution.add_check(
            "e18_sqlite_memory_persisted",
            memory_db.exists() and len(mem_rows) > 0,
            f"Expected persisted sqlite memory entries for pat_maya, got {len(mem_rows)}.",
        )
        execution.add_check(
            "e18_session_compaction_triggered",
            int(t6.metadata.get("compaction_count", 0)) >= 1,
            f"Expected session compaction_count >= 1 by turn 6, got {t6.metadata}.",
        )
        appts = self.query_rows(
            data_dir / "calendar.db",
            "SELECT * FROM appointments WHERE appointment_id = ?",
            (booked_appt_id,),
        )
        execution.add_check(
            "e18_rescheduled_final_state",
            len(appts) == 1 and appts[0]["start_iso"] == "2026-12-07T09:00:00",
            f"Expected rescheduled appointment at 2026-12-07T09:00:00, got {appts}.",
        )
        return execution
