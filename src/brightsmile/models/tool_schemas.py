"""Strict Pydantic v2 tool schemas and graceful LLM error envelope for ADK FunctionTools."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from brightsmile.models.auth import BrightSmileError
from brightsmile.models.clinic import (
    Appointment,
    AvailableSlot,
    Dentist,
    FollowupMessage,
    InsurancePolicy,
    ProcedureCode,
    QuoteLineItem,
    QuoteTotals,
    TreatmentPhase,
)

TModel = TypeVar("TModel", bound=BaseModel)


class ToolErrorResponse(BaseModel):
    """Graceful structured error returned to the LLM instead of raising unhandled exceptions."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["error"] = Field(
        default="error",
        description="Discriminator indicating the tool call failed gracefully.",
    )
    tool_name: str = Field(..., description="Name of the tool that encountered the error.")
    error_code: str = Field(
        ..., description="Canonical BrightSmile DomainErrorCode or validation code."
    )
    message: str = Field(..., description="Human- and LLM-readable explanation of what failed.")
    recoverable: bool = Field(
        default=True,
        description="Whether the LLM can recover by adjusting parameters, retrying, or escalating.",
    )
    suggested_action: str = Field(
        default="",
        description="Concrete next step the agent should take to handle this error gracefully.",
    )
    details: dict[str, Any] = Field(
        default_factory=dict,
        description="Structured contextual metadata explaining the failure.",
    )


class DentistScheduleResponse(BaseModel):
    """Typed response for ``list_dentist_schedule``."""

    status: Literal["ok"] = "ok"
    dentist: Dentist = Field(..., description="Metadata for the requested dentist.")
    date: str = Field(..., description="ISO date (YYYY-MM-DD) queried.")
    appointments: list[Appointment] = Field(
        default_factory=list,
        description="Appointments scheduled for the dentist on the requested date.",
    )


class AvailableSlotsResponse(BaseModel):
    """Typed response for ``find_available_slots``."""

    status: Literal["ok"] = "ok"
    slots: list[AvailableSlot] = Field(
        default_factory=list,
        description="Conflict-free dentist and operatory time slots matching all constraints.",
    )


class AppointmentResponse(BaseModel):
    """Typed response for ``book_appointment``, ``reschedule_appointment``, and ``cancel_appointment``."""

    status: Literal["ok"] = "ok"
    appointment: Appointment = Field(
        ..., description="Persisted appointment record after mutation."
    )


class PatientChartResponse(BaseModel):
    """Typed response for ``get_patient_chart``."""

    status: Literal["ok"] = "ok"
    patient_id: str = Field(..., description="Synthetic patient identifier.")
    full_name: str = Field(..., description="Synthetic patient full name.")
    dob: str = Field(..., description="Synthetic date of birth (YYYY-MM-DD).")
    allergies: list[str] = Field(default_factory=list, description="Documented patient allergies.")
    anxiety_level: Literal["low", "moderate", "high"] = Field(
        ...,
        description="Dental anxiety tier ('high' requires +15m buffer per HB-SEC-02).",
    )
    preferred_channel: Literal["sms", "email"] = Field(
        ...,
        description="Preferred follow-up communication channel.",
    )
    preferred_time: Literal["morning", "afternoon"] = Field(
        ...,
        description="Preferred appointment time of day.",
    )
    medical_notes: str = Field(default="", description="Synthetic clinical notes.")
    active_plans: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Existing treatment plans associated with this patient.",
    )


class HandbookSearchHit(BaseModel):
    """Single cited handbook protocol excerpt returned by ``search_handbook``."""

    section_id: str = Field(..., description="Handbook section identifier (e.g., HB-SEC-04).")
    title: str = Field(..., description="Section heading from the synthetic clinical handbook.")
    excerpt: str = Field(..., description="Relevant protocol excerpt grounded in the handbook.")
    score: float = Field(..., description="Hybrid lexical/BM25 relevance score.")


class HandbookSearchResponse(BaseModel):
    """Typed response for ``search_handbook``."""

    status: Literal["ok"] = "ok"
    results: list[HandbookSearchHit] = Field(
        default_factory=list,
        description="Top-ranked handbook protocol excerpts with HB-SEC-xx citations.",
    )


class TreatmentPlanResponse(BaseModel):
    """Typed response for ``draft_treatment_plan`` and ``finalize_treatment_plan``."""

    status: Literal["ok"] = "ok"
    plan_id: str = Field(..., description="Unique treatment plan identifier.")
    patient_id: str = Field(..., description="Target patient identifier.")
    dentist_id: str = Field(..., description="Authoring or approving dentist identifier.")
    appointment_id: str | None = Field(default=None, description="Linked appointment identifier.")
    plan_status: Literal["draft", "pending_approval", "approved", "rejected"] = Field(
        ...,
        description="Lifecycle status of the treatment plan.",
    )
    requires_dentist_approval: bool = Field(
        default=True,
        description="True while plan awaits verified dentist HITL approval.",
    )
    phases: list[TreatmentPhase] = Field(
        default_factory=list,
        description="Ordered clinical treatment phases.",
    )
    citations: list[str] = Field(
        default_factory=list,
        description="Verified HB-SEC-xx handbook section citations.",
    )
    approval_id: str | None = Field(default=None, description="Verified dentist approval token ID.")
    approved_by: str | None = Field(
        default=None, description="Dentist actor ID who finalized the plan."
    )
    edits_note: str | None = Field(default=None, description="Optional dentist revision note.")


class ProcedureCatalogResponse(BaseModel):
    """Typed response for ``get_procedure_catalog``."""

    status: Literal["ok"] = "ok"
    items: list[ProcedureCode] = Field(
        default_factory=list,
        description="Matching synthetic BS-xxx procedure definitions and fee schedules.",
    )


class InsurancePolicyResponse(BaseModel):
    """Typed response for ``get_insurance_policy``."""

    status: Literal["ok"] = "ok"
    policy: InsurancePolicy = Field(..., description="Patient's synthetic insurance policy.")
    deductible_remaining_cents: int = Field(
        ...,
        ge=0,
        description="Remaining unmet annual deductible in exact integer cents.",
    )
    annual_max_remaining_cents: int = Field(
        ...,
        ge=0,
        description="Remaining annual insurance benefit cap in exact integer cents.",
    )


class QuoteCalculationResponse(BaseModel):
    """Typed response for ``calculate_quote``."""

    status: Literal["ok"] = "ok"
    patient_id: str = Field(..., description="Synthetic patient identifier.")
    mode: Literal["insurance", "self_pay", "split_benefit_year"] = Field(
        ...,
        description="Quoting mode applied.",
    )
    line_items: list[QuoteLineItem] = Field(
        default_factory=list,
        description="Itemized exact-cent breakdown per procedure.",
    )
    totals: QuoteTotals = Field(..., description="Aggregate exact-cent quote totals.")


class QuoteSnapshotResponse(BaseModel):
    """Typed response for ``save_quote_snapshot``."""

    status: Literal["ok"] = "ok"
    quote_id: str = Field(..., description="Immutable quote snapshot identifier.")
    patient_id: str = Field(..., description="Synthetic patient identifier.")
    plan_id: str | None = Field(default=None, description="Linked treatment plan identifier.")
    mode: Literal["insurance", "self_pay", "split_benefit_year"] = Field(
        ...,
        description="Quoting mode persisted.",
    )
    line_items: list[QuoteLineItem] = Field(default_factory=list)
    totals: QuoteTotals = Field(...)
    created_at: str = Field(..., description="ISO-8601 creation timestamp.")


class FollowupMessageResponse(BaseModel):
    """Typed response for ``schedule_followup``, ``dispatch_approved_message``, and ``cancel_followup``."""

    status: Literal["ok"] = "ok"
    message: FollowupMessage = Field(..., description="Persisted follow-up outbox record.")
    sent_at_iso: str | None = Field(
        default=None,
        description="ISO-8601 dispatch timestamp when immediately sent.",
    )


class PatientMessagesResponse(BaseModel):
    """Typed response for ``list_patient_messages``."""

    status: Literal["ok"] = "ok"
    patient_id: str = Field(..., description="Synthetic patient identifier.")
    messages: list[FollowupMessage] = Field(
        default_factory=list,
        description="All scheduled, sent, and cancelled follow-up messages for the patient.",
    )


class SafeToolExecutor:
    """Executes domain tool calls and converts exceptions into graceful ``ToolErrorResponse``."""

    _SUGGESTIONS: ClassVar[dict[str, str]] = {
        "ERR_SLOT_CONFLICT": "Call find_available_slots again and present fresh conflict-free options.",
        "ERR_DURATION_TOO_SHORT": "Increase duration_min to at least standard_duration_min (+15m for high anxiety).",
        "ERR_UNGROUNDED_PLAN": "Call search_handbook first and include valid HB-SEC-xx section citations.",
        "ERR_DISCOUNT_POLICY_VIOLATION": "Keep self_pay_discount_pct within the clinic policy range of 0..15%.",
        "ERR_APPROVAL_REQUIRED": "Pause for Dentist HITL approval before finalizing clinical plans or clinical messages.",
        "ERR_AUTH_REQUIRED": "Request a valid authenticated user session before invoking protected tools.",
        "ERR_FORBIDDEN": "Inform the user this action is outside their role or patient ownership scope.",
        "ERR_ALLERGY_CONTRAINDICATION": "Remove contraindicated medications/materials and consult HB-SEC-02.",
        "ERR_SERVICE_TIMEOUT": "Inform the user the downstream service is temporarily unavailable and offer retry.",
        "ERR_NOT_FOUND": "Verify the requested identifier against clinic records before retrying.",
    }

    @classmethod
    def run(
        cls,
        tool_name: str,
        fn: Callable[[], TModel],
    ) -> TModel | ToolErrorResponse:
        """Invoke ``fn`` and return either its typed Pydantic model or a graceful ``ToolErrorResponse``."""
        try:
            return fn()
        except BrightSmileError as exc:
            code = exc.code.value
            return ToolErrorResponse(
                tool_name=tool_name,
                error_code=code,
                message=exc.message,
                recoverable=code
                not in {"ERR_AUTH_REQUIRED", "ERR_FORBIDDEN", "ERR_INVALID_AGENT_IDENTITY"},
                suggested_action=cls._SUGGESTIONS.get(
                    code,
                    "Review the error details and adjust parameters or escalate to clinic staff.",
                ),
                details=exc.details,
            )
        except (ValidationError, ValueError) as exc:
            return ToolErrorResponse(
                tool_name=tool_name,
                error_code="ERR_VALIDATION",
                message=str(exc),
                recoverable=True,
                suggested_action="Correct the invalid tool arguments and retry.",
            )
        except Exception as exc:  # pragma: no cover - defensive fallback for LLM tool boundary
            return ToolErrorResponse(
                tool_name=tool_name,
                error_code="ERR_INTERNAL",
                message=f"Unexpected error in '{tool_name}': {exc}",
                recoverable=False,
                suggested_action="Report the failure gracefully to the user without retrying blindly.",
            )
