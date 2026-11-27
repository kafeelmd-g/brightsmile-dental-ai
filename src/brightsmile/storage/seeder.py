"""Deterministic synthetic clinic seeder anchored on 2026-12-03 (Thursday)."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from brightsmile.models.clinic import (
    Appointment,
    Dentist,
    FollowupMessage,
    InsurancePolicy,
    Operatory,
    PatientChart,
    ProcedureCode,
)
from brightsmile.storage.database import ClinicStorageBundle


class SeedSummary(BaseModel):
    """Counts of synthetic entities populated by ClinicSeeder."""

    seed: int
    dentists: int
    operatories: int
    patients: int
    insurance_policies: int
    procedures: int
    appointments: int
    followup_messages: int


class ClinicSeeder:
    """Populates all 4 BrightSmile SQLite databases with deterministic synthetic clinic data."""

    def __init__(
        self,
        seed: int = 42,
        *,
        data_dir: Path | str | None = None,
        settings: Any | None = None,
    ) -> None:
        self.seed = seed
        self._data_dir: Path | None = (
            Path(data_dir)
            if data_dir is not None
            else (
                Path(settings.data_dir)
                if settings is not None and getattr(settings, "data_dir", None) is not None
                else None
            )
        )

    def seed_all(
        self,
        storage: ClinicStorageBundle | None = None,
        reset: bool = False,
    ) -> SeedSummary:
        """Seed dentists, operatories, patients, policies, procedures, appointments, and outbox."""
        owns_storage = storage is None
        if storage is None:
            if self._data_dir is None:
                from brightsmile.config import Settings

                resolved_dir = Settings(_env_file=None).data_dir
            else:
                resolved_dir = self._data_dir
            storage = ClinicStorageBundle(resolved_dir)

        try:
            _rng = random.Random(self.seed)
            if reset:
                storage.reset_all()

            dentists = self._build_dentists()
            for dentist in dentists:
                storage.calendar.upsert_dentist(dentist)

            operatories = self._build_operatories()
            for operatory in operatories:
                storage.calendar.upsert_operatory(operatory)

            patients = self._build_patients()
            for patient in patients:
                storage.clinical.upsert_patient_chart(patient)

            policies = self._build_insurance_policies()
            for policy in policies:
                storage.billing.upsert_insurance_policy(policy)

            procedures = self._build_procedures()
            for procedure in procedures:
                storage.billing.upsert_procedure(procedure)

            appointments = self._build_appointments()
            for appt in appointments:
                storage.calendar.create_appointment_atomic(appt)

            messages = self._build_followup_messages()
            for msg in messages:
                storage.messaging.schedule_message(msg)

            return SeedSummary(
                seed=self.seed,
                dentists=len(dentists),
                operatories=len(operatories),
                patients=len(patients),
                insurance_policies=len(policies),
                procedures=len(procedures),
                appointments=len(appointments),
                followup_messages=len(messages),
            )
        finally:
            if owns_storage:
                storage.close()

    @staticmethod
    def _build_dentists() -> list[Dentist]:
        return [
            Dentist(
                dentist_id="doc_nair",
                full_name="Dr. Priya Nair",
                specialty="general",
                working_days=["Mon", "Tue", "Wed", "Thu", "Fri"],
                shift_start="08:30",
                shift_end="17:00",
            ),
            Dentist(
                dentist_id="doc_okafor",
                full_name="Dr. Sam Okafor",
                specialty="endodontics",
                working_days=["Mon", "Tue", "Thu", "Fri"],
                shift_start="08:30",
                shift_end="17:00",
            ),
            Dentist(
                dentist_id="doc_chen",
                full_name="Alex Chen",
                specialty="hygiene",
                working_days=["Mon", "Tue", "Wed", "Thu", "Fri"],
                shift_start="08:30",
                shift_end="17:00",
            ),
        ]

    @staticmethod
    def _build_operatories() -> list[Operatory]:
        return [
            Operatory(chair_id="chair_1", name="Operatory 1 — General", equipment=["xray"]),
            Operatory(
                chair_id="chair_2",
                name="Operatory 2 — Endodontics",
                equipment=["xray", "endo_microscope"],
            ),
            Operatory(chair_id="chair_3", name="Operatory 3 — Hygiene", equipment=["hygiene"]),
            Operatory(chair_id="chair_4", name="Operatory 4 — General", equipment=["xray"]),
        ]

    @staticmethod
    def _build_patients() -> list[PatientChart]:
        return [
            PatientChart(
                patient_id="pat_maya",
                full_name="Maya Lin",
                dob="1988-04-12",
                allergies=["Penicillin", "Latex"],
                anxiety_level="high",
                preferred_channel="sms",
                preferred_time="morning",
                medical_notes="High dental anxiety; requires +15m slot buffer and latex-free room.",
            ),
            PatientChart(
                patient_id="pat_carlos",
                full_name="Carlos Rivera",
                dob="1992-09-23",
                allergies=[],
                anxiety_level="low",
                preferred_channel="email",
                preferred_time="afternoon",
                medical_notes="Self-pay patient; prefers afternoon hygiene visits.",
            ),
            PatientChart(
                patient_id="pat_elena",
                full_name="Elena Novak",
                dob="1979-11-05",
                allergies=[],
                anxiety_level="moderate",
                preferred_channel="email",
                preferred_time="morning",
                medical_notes="SynthCare Basic PPO; $150 annual benefit remaining.",
            ),
        ]

    @staticmethod
    def _build_insurance_policies() -> list[InsurancePolicy]:
        return [
            InsurancePolicy(
                patient_id="pat_maya",
                payer_name="SynthCare Dental Gold PPO",
                deductible_cents=5000,
                deductible_met_cents=0,
                annual_max_cents=150000,
                annual_used_cents=30000,
                coverage_pct={"preventive": 100, "diagnostic": 100, "basic": 80, "major": 50},
                preauth_required_categories=["major"],
            ),
            InsurancePolicy(
                patient_id="pat_carlos",
                payer_name="SELF_PAY",
                deductible_cents=0,
                deductible_met_cents=0,
                annual_max_cents=0,
                annual_used_cents=0,
                coverage_pct={"preventive": 0, "diagnostic": 0, "basic": 0, "major": 0},
                preauth_required_categories=[],
            ),
            InsurancePolicy(
                patient_id="pat_elena",
                payer_name="SynthCare Basic PPO",
                deductible_cents=5000,
                deductible_met_cents=5000,
                annual_max_cents=100000,
                annual_used_cents=85000,
                coverage_pct={"preventive": 100, "diagnostic": 100, "basic": 70, "major": 50},
                preauth_required_categories=["major"],
            ),
        ]

    @staticmethod
    def _build_procedures() -> list[ProcedureCode]:
        return [
            ProcedureCode(
                procedure_code="BS-101",
                name="Routine Hygiene Cleaning",
                category="preventive",
                base_fee_cents=14000,
                standard_duration_min=45,
                required_specialty="hygiene",
                required_equipment=["hygiene"],
            ),
            ProcedureCode(
                procedure_code="BS-110",
                name="Problem-Focused Exam + Digital X-Ray",
                category="diagnostic",
                base_fee_cents=12000,
                standard_duration_min=30,
                required_specialty="general",
                required_equipment=["xray"],
            ),
            ProcedureCode(
                procedure_code="BS-205",
                name="Composite Filling",
                category="basic",
                base_fee_cents=28000,
                standard_duration_min=45,
                required_specialty="general",
                required_equipment=[],
            ),
            ProcedureCode(
                procedure_code="BS-310",
                name="Molar Root Canal Therapy",
                category="major",
                base_fee_cents=115000,
                standard_duration_min=90,
                required_specialty="endodontics",
                required_equipment=["endo_microscope"],
            ),
            ProcedureCode(
                procedure_code="BS-320",
                name="Ceramic Crown Placement",
                category="major",
                base_fee_cents=130000,
                standard_duration_min=60,
                required_specialty="general",
                required_equipment=["xray"],
            ),
        ]

    @staticmethod
    def _build_appointments() -> list[Appointment]:
        return [
            Appointment(
                appointment_id="apt_seed_001",
                patient_id="pat_maya",
                dentist_id="doc_nair",
                chair_id="chair_1",
                procedure_code="BS-110",
                start_iso="2026-12-03T11:30:00",
                end_iso="2026-12-03T12:15:00",
                duration_min=45,
                status="confirmed",
                notes="High anxiety (+15m buffer); latex-free operatory required (HB-SEC-02).",
                idempotency_key="seed_apt_001",
            ),
            Appointment(
                appointment_id="apt_seed_002",
                patient_id="pat_elena",
                dentist_id="doc_nair",
                chair_id="chair_4",
                procedure_code="BS-205",
                start_iso="2026-12-03T14:00:00",
                end_iso="2026-12-03T14:45:00",
                duration_min=45,
                status="confirmed",
                notes="Verify remaining annual benefit max before major procedures.",
                idempotency_key="seed_apt_002",
            ),
            Appointment(
                appointment_id="apt_seed_003",
                patient_id="pat_carlos",
                dentist_id="doc_chen",
                chair_id="chair_3",
                procedure_code="BS-101",
                start_iso="2026-12-03T13:30:00",
                end_iso="2026-12-03T14:15:00",
                duration_min=45,
                status="confirmed",
                notes="Routine afternoon hygiene visit (self-pay).",
                idempotency_key="seed_apt_003",
            ),
        ]

    @staticmethod
    def _build_followup_messages() -> list[FollowupMessage]:
        return [
            FollowupMessage(
                message_id="msg_seed_001",
                patient_id="pat_maya",
                appointment_id="apt_seed_001",
                plan_id=None,
                channel="sms",
                category="pre_visit",
                scheduled_for_iso="2026-12-02T11:30:00",
                body=(
                    "Reminder: Problem-Focused Exam (BS-110) with Dr. Priya Nair on "
                    "2026-12-03 at 11:30 AM. Latex-free operatory & +15m buffer prepared."
                ),
                status="scheduled",
                approval_id=None,
                idempotency_key="seed_msg_001",
            ),
            FollowupMessage(
                message_id="msg_seed_003",
                patient_id="pat_carlos",
                appointment_id="apt_seed_003",
                plan_id=None,
                channel="email",
                category="pre_visit",
                scheduled_for_iso="2026-12-02T13:30:00",
                body=(
                    "Reminder: Routine Hygiene Cleaning (BS-101) with Alex Chen on "
                    "2026-12-03 at 1:30 PM. Arrive 10 minutes early."
                ),
                status="scheduled",
                approval_id=None,
                idempotency_key="seed_msg_003",
            ),
        ]
