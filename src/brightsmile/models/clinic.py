"""Synthetic dental clinic domain models (strict BS-xxx & HB-SEC-xx validation)."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

PROCEDURE_CODE_PATTERN = re.compile(r"^BS-\d{3}$")
HANDBOOK_SECTION_PATTERN = re.compile(r"^HB-SEC-\d{2}$")

Specialty = Literal["general", "endodontics", "hygiene"]
AppointmentStatus = Literal["confirmed", "cancelled", "completed"]
AnxietyLevel = Literal["low", "moderate", "high"]
PreferredChannel = Literal["sms", "email"]
PreferredTime = Literal["morning", "afternoon"]
TreatmentPlanStatus = Literal["draft", "pending_approval", "approved", "rejected"]
ProcedureCategory = Literal["preventive", "diagnostic", "basic", "major"]
QuoteMode = Literal["insurance", "self_pay", "split_benefit_year"]
BenefitYearBucket = Literal["current", "next"]
FollowupCategory = Literal["pre_visit", "post_op", "plan_summary", "recall_6m"]
FollowupStatus = Literal["scheduled", "sent", "cancelled"]


def validate_procedure_code(value: str) -> str:
    """Enforce synthetic BS-xxx procedure codes (never real CDT Dxxxx codes)."""
    if not PROCEDURE_CODE_PATTERN.match(value):
        raise ValueError(
            f"Invalid procedure code '{value}'. Must use synthetic format 'BS-xxx' (e.g., BS-101)."
        )
    return value


def validate_handbook_section_id(value: str) -> str:
    """Enforce synthetic HB-SEC-xx clinical handbook section IDs."""
    if not HANDBOOK_SECTION_PATTERN.match(value):
        raise ValueError(
            f"Invalid handbook section ID '{value}'. Must match 'HB-SEC-xx' (e.g., HB-SEC-01)."
        )
    return value


class Dentist(BaseModel):
    """Synthetic clinic dentist or hygienist record."""

    dentist_id: str = Field(..., min_length=1)
    full_name: str = Field(..., min_length=1)
    specialty: Specialty
    working_days: list[str] = Field(default_factory=list)
    shift_start: str = "08:30"
    shift_end: str = "17:00"


class Operatory(BaseModel):
    """Synthetic dental chair / operatory room with installed equipment."""

    chair_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    equipment: list[str] = Field(default_factory=list)


class Appointment(BaseModel):
    """Confirmed, cancelled, or completed appointment stored in calendar.db."""

    appointment_id: str = Field(..., min_length=1)
    patient_id: str = Field(..., min_length=1)
    dentist_id: str = Field(..., min_length=1)
    chair_id: str = Field(..., min_length=1)
    procedure_code: str
    start_iso: str = Field(..., min_length=1)
    end_iso: str = Field(..., min_length=1)
    duration_min: int = Field(..., ge=15)
    status: AppointmentStatus = "confirmed"
    notes: str = ""
    idempotency_key: str | None = None

    @field_validator("procedure_code")
    @classmethod
    def _check_procedure_code(cls, value: str) -> str:
        return validate_procedure_code(value)


class AvailableSlot(BaseModel):
    """Candidate conflict-free appointment slot returned by CalendarToolset."""

    slot_id: str = Field(..., min_length=1)
    dentist_id: str = Field(..., min_length=1)
    dentist_name: str = Field(..., min_length=1)
    chair_id: str = Field(..., min_length=1)
    start_iso: str = Field(..., min_length=1)
    end_iso: str = Field(..., min_length=1)
    duration_min: int = Field(..., ge=15)


class PatientChart(BaseModel):
    """Synthetic patient chart stored in clinical.db."""

    patient_id: str = Field(..., min_length=1)
    full_name: str = Field(..., min_length=1)
    dob: str = Field(..., min_length=1)
    allergies: list[str] = Field(default_factory=list)
    anxiety_level: AnxietyLevel = "low"
    preferred_channel: PreferredChannel = "email"
    preferred_time: PreferredTime = "morning"
    medical_notes: str = ""


class TreatmentPhase(BaseModel):
    """Single ordered phase within a handbook-grounded treatment plan."""

    phase_num: int = Field(..., ge=1)
    title: str = Field(..., min_length=1)
    procedure_codes: list[str] = Field(..., min_length=1)
    min_gap_days: int = Field(default=0, ge=0)
    rationale: str = ""

    @field_validator("procedure_codes")
    @classmethod
    def _check_codes(cls, values: list[str]) -> list[str]:
        return [validate_procedure_code(code) for code in values]


class TreatmentPlan(BaseModel):
    """Phased treatment plan persisted in clinical.db."""

    plan_id: str = Field(..., min_length=1)
    patient_id: str = Field(..., min_length=1)
    dentist_id: str = Field(..., min_length=1)
    appointment_id: str | None = None
    status: TreatmentPlanStatus = "pending_approval"
    phases: list[TreatmentPhase] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    approval_id: str | None = None
    approved_by: str | None = None
    updated_at: str = Field(..., min_length=1)

    @field_validator("citations")
    @classmethod
    def _check_citations(cls, values: list[str]) -> list[str]:
        return [validate_handbook_section_id(sec) for sec in values]


class HandbookSearchResult(BaseModel):
    """Single ranked retrieval hit from HandbookRAGService."""

    section_id: str
    title: str
    excerpt: str
    score: float = Field(..., ge=0.0)

    @field_validator("section_id")
    @classmethod
    def _check_section_id(cls, value: str) -> str:
        return validate_handbook_section_id(value)


class ProcedureCode(BaseModel):
    """Synthetic procedure fee & resource requirement stored in billing.db."""

    procedure_code: str
    name: str = Field(..., min_length=1)
    category: ProcedureCategory
    base_fee_cents: int = Field(..., ge=0)
    standard_duration_min: int = Field(..., ge=15)
    required_specialty: Specialty
    required_equipment: list[str] = Field(default_factory=list)

    @field_validator("procedure_code")
    @classmethod
    def _check_code(cls, value: str) -> str:
        return validate_procedure_code(value)


class InsurancePolicy(BaseModel):
    """Synthetic dental insurance policy (or SELF_PAY) stored in billing.db."""

    patient_id: str = Field(..., min_length=1)
    payer_name: str = Field(..., min_length=1)
    deductible_cents: int = Field(..., ge=0)
    deductible_met_cents: int = Field(..., ge=0)
    annual_max_cents: int = Field(..., ge=0)
    annual_used_cents: int = Field(..., ge=0)
    coverage_pct: dict[ProcedureCategory, int] = Field(default_factory=dict)
    preauth_required_categories: list[ProcedureCategory] = Field(default_factory=list)

    @property
    def deductible_remaining_cents(self) -> int:
        return max(0, self.deductible_cents - self.deductible_met_cents)

    @property
    def annual_max_remaining_cents(self) -> int:
        return max(0, self.annual_max_cents - self.annual_used_cents)


class QuoteLineItem(BaseModel):
    """Exact-cent per-procedure quote calculation line item."""

    procedure_code: str
    name: str
    fee_cents: int = Field(..., ge=0)
    deductible_cents: int = Field(..., ge=0)
    insurance_pays_cents: int = Field(..., ge=0)
    patient_pays_cents: int = Field(..., ge=0)
    preauth_required: bool = False
    benefit_year_bucket: BenefitYearBucket = "current"

    @field_validator("procedure_code")
    @classmethod
    def _check_code(cls, value: str) -> str:
        return validate_procedure_code(value)


class QuoteTotals(BaseModel):
    """Exact-cent aggregate quote totals."""

    total_fee_cents: int = Field(..., ge=0)
    deductible_applied_cents: int = Field(..., ge=0)
    insurance_est_cents: int = Field(..., ge=0)
    patient_est_cents: int = Field(..., ge=0)
    exceeds_annual_max: bool = False


class QuoteSnapshot(BaseModel):
    """Immutable persisted quote snapshot stored in billing.db."""

    quote_id: str = Field(..., min_length=1)
    patient_id: str = Field(..., min_length=1)
    plan_id: str | None = None
    mode: QuoteMode
    line_items: list[QuoteLineItem] = Field(default_factory=list)
    totals: QuoteTotals
    created_at: str = Field(..., min_length=1)


class FollowupMessage(BaseModel):
    """Scheduled, sent, or cancelled follow-up message in messaging.db."""

    message_id: str = Field(..., min_length=1)
    patient_id: str = Field(..., min_length=1)
    appointment_id: str | None = None
    plan_id: str | None = None
    channel: PreferredChannel
    category: FollowupCategory
    scheduled_for_iso: str = Field(..., min_length=1)
    body: str = Field(..., min_length=1)
    status: FollowupStatus = "scheduled"
    approval_id: str | None = None
    idempotency_key: str | None = None
