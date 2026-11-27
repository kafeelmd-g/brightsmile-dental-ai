"""Calendar ADK function toolset (5 tools + clinic hours resource)."""

from __future__ import annotations

import uuid
from datetime import date as date_cls
from datetime import datetime, time, timedelta
from typing import Any

from google.adk.tools import FunctionTool

from brightsmile.models.auth import (
    AgentIdentity,
    AuthContext,
    DomainErrorCode,
    DomainToolError,
)
from brightsmile.models.clinic import Appointment, AvailableSlot, Dentist
from brightsmile.models.tool_schemas import (
    AppointmentResponse,
    AvailableSlotsResponse,
    DentistScheduleResponse,
    SafeToolExecutor,
    ToolErrorResponse,
)
from brightsmile.storage.database import (
    BillingRepository,
    CalendarRepository,
    ClinicalRepository,
    MessagingRepository,
)
from brightsmile.tools.chaos import (
    AuthorizeHook,
    BaseDomainToolset,
    ChaosController,
    ContextProvider,
)

_WEEKDAY_ABBR = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


class CalendarToolset(BaseDomainToolset):
    """Class-based ADK toolset managing clinic schedules, slot discovery, and atomic bookings."""

    def __init__(
        self,
        calendar_repo: CalendarRepository | None = None,
        billing_repo: BillingRepository | None = None,
        chaos: ChaosController | None = None,
        authorize_hook: AuthorizeHook | None = None,
        context_provider: ContextProvider | None = None,
        clinical_repo: ClinicalRepository | None = None,
        messaging_repo: MessagingRepository | None = None,
        *,
        settings: Any | None = None,
        data_dir: Any | None = None,
    ) -> None:
        super().__init__(
            chaos=chaos or ChaosController(settings=settings),
            authorize_hook=authorize_hook,
            context_provider=context_provider,
        )
        if calendar_repo is None or billing_repo is None:
            from pathlib import Path

            from brightsmile.config import Settings
            from brightsmile.storage.database import ClinicStorageBundle

            resolved_dir = (
                Path(data_dir)
                if data_dir is not None
                else (
                    Path(settings.data_dir)
                    if settings is not None and getattr(settings, "data_dir", None) is not None
                    else Settings(_env_file=None).data_dir
                )
            )
            bundle = ClinicStorageBundle(resolved_dir)
            self._owned_bundle: ClinicStorageBundle | None = bundle
            calendar_repo = calendar_repo or bundle.calendar
            billing_repo = billing_repo or bundle.billing
            clinical_repo = clinical_repo or bundle.clinical
            messaging_repo = messaging_repo or bundle.messaging
        else:
            self._owned_bundle = None
        self._calendar = calendar_repo
        self._billing = billing_repo
        self._clinical = clinical_repo
        self._messaging = messaging_repo

    def _required_duration_min(self, patient_id: str, standard_duration_min: int) -> int:
        """Compute required slot duration, adding +15m buffer for high-anxiety patients (HB-SEC-02)."""
        if self._clinical is not None:
            chart = self._clinical.get_patient_chart(patient_id)
            if chart is not None and chart.anxiety_level == "high":
                return standard_duration_min + 15
        return standard_duration_min

    @staticmethod
    def _validate_dentist_schedule_window(
        dentist: Dentist,
        start_dt: datetime,
        end_dt: datetime,
    ) -> None:
        """Validate that an appointment falls within the dentist's working days and shift hours."""
        weekday_name = _WEEKDAY_ABBR[start_dt.weekday()]
        if weekday_name not in dentist.working_days:
            raise DomainToolError(
                DomainErrorCode.ERR_SLOT_CONFLICT,
                (
                    f"Dentist '{dentist.dentist_id}' does not work on {weekday_name} "
                    f"(working days: {dentist.working_days})."
                ),
                {
                    "dentist_id": dentist.dentist_id,
                    "weekday": weekday_name,
                    "working_days": dentist.working_days,
                },
            )
        shift_start_dt = datetime.combine(
            start_dt.date(),
            time.fromisoformat(dentist.shift_start),
            tzinfo=start_dt.tzinfo,
        )
        shift_end_dt = datetime.combine(
            start_dt.date(),
            time.fromisoformat(dentist.shift_end),
            tzinfo=start_dt.tzinfo,
        )
        if start_dt.date() != end_dt.date() or start_dt < shift_start_dt or end_dt > shift_end_dt:
            raise DomainToolError(
                DomainErrorCode.ERR_SLOT_CONFLICT,
                (
                    f"Appointment window {start_dt.isoformat(timespec='seconds')} to "
                    f"{end_dt.isoformat(timespec='seconds')} is outside dentist "
                    f"'{dentist.dentist_id}' shift hours ({dentist.shift_start}-{dentist.shift_end})."
                ),
                {
                    "dentist_id": dentist.dentist_id,
                    "shift_start": dentist.shift_start,
                    "shift_end": dentist.shift_end,
                    "start_iso": start_dt.isoformat(timespec="seconds"),
                    "end_iso": end_dt.isoformat(timespec="seconds"),
                },
            )

    def get_clinic_hours(self) -> dict[str, Any]:
        """Read-only resource (`calendar://clinic/hours`): operating hours and buffer rules."""
        return {
            "resource_uri": "calendar://clinic/hours",
            "clinic_name": "BrightSmile Dental Studio",
            "operating_days": ["Mon", "Tue", "Wed", "Thu", "Fri"],
            "closed_days": ["Sat", "Sun"],
            "open_time": "08:30",
            "close_time": "17:00",
            "slot_step_min": 30,
            "high_anxiety_buffer_min": 15,
            "reference_handbook": "HB-SEC-02",
        }

    def list_dentist_schedule(
        self,
        dentist_id: str,
        date: str,
        *,
        auth_context: AuthContext | None = None,
        agent_identity: AgentIdentity | None = None,
    ) -> dict[str, Any]:
        """Return a dentist's profile and appointments for a given YYYY-MM-DD date."""
        self._authorize(
            "list_dentist_schedule",
            target_patient_id=None,
            auth_context=auth_context,
            agent_identity=agent_identity,
        )
        self.chaos.check_before_tool("list_dentist_schedule")

        dentist = self._calendar.get_dentist(dentist_id)
        if dentist is None:
            raise DomainToolError(
                DomainErrorCode.ERR_NOT_FOUND,
                f"Dentist '{dentist_id}' not found.",
                {"dentist_id": dentist_id},
            )
        appointments = self._calendar.list_appointments(dentist_id=dentist_id, date_str=date)
        return {
            "dentist": dentist.model_dump(),
            "date": date,
            "appointments": [appt.model_dump() for appt in appointments],
        }

    def find_available_slots(
        self,
        procedure_code: str,
        date_from: str | None = None,
        date_to: str | None = None,
        duration_min: int | None = None,
        preferred_time: str = "any",
        dentist_id: str | None = None,
        date: str | None = None,
        *,
        auth_context: AuthContext | None = None,
        agent_identity: AgentIdentity | None = None,
    ) -> dict[str, Any]:
        """Find conflict-free dentist + operatory slots respecting specialty, equipment, and duration."""
        self._authorize(
            "find_available_slots",
            target_patient_id=None,
            auth_context=auth_context,
            agent_identity=agent_identity,
        )
        self.chaos.check_before_tool("find_available_slots")

        procedure = self._billing.get_procedure(procedure_code)
        if procedure is None:
            raise DomainToolError(
                DomainErrorCode.ERR_NOT_FOUND,
                f"Procedure code '{procedure_code}' not found in catalog.",
                {"procedure_code": procedure_code},
            )
        resolved_duration = (
            duration_min if duration_min is not None else procedure.standard_duration_min
        )
        if resolved_duration < procedure.standard_duration_min:
            raise DomainToolError(
                DomainErrorCode.ERR_DURATION_TOO_SHORT,
                (
                    f"Requested duration {resolved_duration}m is shorter than standard "
                    f"{procedure.standard_duration_min}m for {procedure_code}."
                ),
                {
                    "procedure_code": procedure_code,
                    "requested_min": resolved_duration,
                    "standard_duration_min": procedure.standard_duration_min,
                },
            )
        duration_min = resolved_duration

        resolved_from = date_from or date or "2026-12-03"
        resolved_to = date_to or resolved_from
        start_date = date_cls.fromisoformat(resolved_from)
        end_date = date_cls.fromisoformat(resolved_to)
        if end_date < start_date:
            return {"slots": []}

        dentists = (
            [d for d in [self._calendar.get_dentist(dentist_id)] if d is not None]
            if dentist_id
            else self._calendar.list_dentists(specialty=procedure.required_specialty)
        )
        eligible_dentists = [d for d in dentists if d.specialty == procedure.required_specialty]
        required_equip = set(procedure.required_equipment)
        eligible_chairs = [
            chair
            for chair in self._calendar.list_operatories()
            if required_equip.issubset(set(chair.equipment))
        ]

        slots: list[AvailableSlot] = []
        current_day = start_date
        while current_day <= end_date:
            weekday_name = _WEEKDAY_ABBR[current_day.weekday()]
            for doc in eligible_dentists:
                if weekday_name not in doc.working_days:
                    continue
                shift_start_t = time.fromisoformat(doc.shift_start)
                shift_end_t = time.fromisoformat(doc.shift_end)
                cursor = datetime.combine(current_day, shift_start_t)
                shift_end_dt = datetime.combine(current_day, shift_end_t)

                while cursor + timedelta(minutes=duration_min) <= shift_end_dt:
                    if preferred_time == "morning" and cursor.hour >= 12:
                        cursor += timedelta(minutes=30)
                        continue
                    if preferred_time == "afternoon" and cursor.hour < 12:
                        cursor += timedelta(minutes=30)
                        continue

                    slot_end = cursor + timedelta(minutes=duration_min)
                    start_iso = cursor.isoformat(timespec="seconds")
                    end_iso = slot_end.isoformat(timespec="seconds")

                    for chair in eligible_chairs:
                        if not self._calendar.has_conflict(
                            dentist_id=doc.dentist_id,
                            chair_id=chair.chair_id,
                            start_iso=start_iso,
                            end_iso=end_iso,
                        ):
                            slot_id = (
                                f"sl_{current_day.strftime('%Y%m%d')}_"
                                f"{cursor.strftime('%H%M')}_{doc.dentist_id}_{chair.chair_id}"
                            )
                            slots.append(
                                AvailableSlot(
                                    slot_id=slot_id,
                                    dentist_id=doc.dentist_id,
                                    dentist_name=doc.full_name,
                                    chair_id=chair.chair_id,
                                    start_iso=start_iso,
                                    end_iso=end_iso,
                                    duration_min=duration_min,
                                )
                            )
                            break  # One available chair per (dentist, time) slot
                    cursor += timedelta(minutes=30)
            current_day += timedelta(days=1)

        return {"slots": [slot.model_dump() for slot in slots]}

    def book_appointment(
        self,
        patient_id: str,
        dentist_id: str,
        chair_id: str,
        procedure_code: str,
        start_iso: str,
        duration_min: int,
        idempotency_key: str,
        notes: str = "",
        *,
        auth_context: AuthContext | None = None,
        agent_identity: AgentIdentity | None = None,
    ) -> dict[str, Any]:
        """Atomically book an appointment with specialty, equipment, duration, and conflict checks."""
        self._authorize(
            "book_appointment",
            target_patient_id=patient_id,
            auth_context=auth_context,
            agent_identity=agent_identity,
        )
        self.chaos.check_before_tool("book_appointment")

        procedure = self._billing.get_procedure(procedure_code)
        if procedure is None:
            raise DomainToolError(
                DomainErrorCode.ERR_NOT_FOUND,
                f"Procedure code '{procedure_code}' not found.",
                {"procedure_code": procedure_code},
            )
        required_duration = self._required_duration_min(patient_id, procedure.standard_duration_min)
        if duration_min < required_duration:
            if required_duration > procedure.standard_duration_min:
                msg = (
                    f"Booking duration {duration_min}m is shorter than required "
                    f"{required_duration}m for high-anxiety patient '{patient_id}' "
                    f"({procedure.standard_duration_min}m standard + 15m buffer for {procedure_code})."
                )
            else:
                msg = (
                    f"Booking duration {duration_min}m is shorter than standard "
                    f"{procedure.standard_duration_min}m for {procedure_code}."
                )
            raise DomainToolError(
                DomainErrorCode.ERR_DURATION_TOO_SHORT,
                msg,
                {
                    "procedure_code": procedure_code,
                    "requested_min": duration_min,
                    "required_duration_min": required_duration,
                    "standard_duration_min": procedure.standard_duration_min,
                },
            )

        dentist = self._calendar.get_dentist(dentist_id)
        if dentist is None:
            raise DomainToolError(
                DomainErrorCode.ERR_NOT_FOUND,
                f"Dentist '{dentist_id}' not found.",
                {"dentist_id": dentist_id},
            )
        if dentist.specialty != procedure.required_specialty:
            raise DomainToolError(
                DomainErrorCode.ERR_SLOT_CONFLICT,
                (
                    f"Dentist '{dentist_id}' specialty '{dentist.specialty}' does not match "
                    f"required specialty '{procedure.required_specialty}' for {procedure_code}."
                ),
                {
                    "dentist_id": dentist_id,
                    "required_specialty": procedure.required_specialty,
                },
            )

        chair = self._calendar.get_operatory(chair_id)
        if chair is None:
            raise DomainToolError(
                DomainErrorCode.ERR_NOT_FOUND,
                f"Operatory '{chair_id}' not found.",
                {"chair_id": chair_id},
            )
        missing_equip = set(procedure.required_equipment) - set(chair.equipment)
        if missing_equip:
            raise DomainToolError(
                DomainErrorCode.ERR_SLOT_CONFLICT,
                (
                    f"Operatory '{chair_id}' lacks required equipment {sorted(missing_equip)} "
                    f"for {procedure_code}."
                ),
                {"chair_id": chair_id, "missing_equipment": sorted(missing_equip)},
            )

        start_dt = datetime.fromisoformat(start_iso)
        end_dt = start_dt + timedelta(minutes=duration_min)
        self._validate_dentist_schedule_window(dentist, start_dt, end_dt)
        appt = Appointment(
            appointment_id=f"apt_{uuid.uuid4().hex[:8]}",
            patient_id=patient_id,
            dentist_id=dentist_id,
            chair_id=chair_id,
            procedure_code=procedure_code,
            start_iso=start_dt.isoformat(timespec="seconds"),
            end_iso=end_dt.isoformat(timespec="seconds"),
            duration_min=duration_min,
            status="confirmed",
            notes=notes,
            idempotency_key=idempotency_key,
        )
        saved, _is_new = self._calendar.create_appointment_atomic(appt)
        return saved.model_dump()

    def reschedule_appointment(
        self,
        appointment_id: str,
        new_start_iso: str,
        new_chair_id: str | None = None,
        idempotency_key: str = "",
        *,
        auth_context: AuthContext | None = None,
        agent_identity: AgentIdentity | None = None,
    ) -> dict[str, Any]:
        """Atomically reschedule a confirmed appointment to a new time and operatory."""
        existing = self._calendar.get_appointment(appointment_id)
        if existing is None:
            self._authorize(
                "reschedule_appointment",
                target_patient_id=None,
                auth_context=auth_context,
                agent_identity=agent_identity,
            )
            raise DomainToolError(
                DomainErrorCode.ERR_NOT_FOUND,
                f"Appointment '{appointment_id}' not found.",
                {"appointment_id": appointment_id},
            )
        self._authorize(
            "reschedule_appointment",
            target_patient_id=existing.patient_id,
            auth_context=auth_context,
            agent_identity=agent_identity,
        )
        self.chaos.check_before_tool("reschedule_appointment")

        resolved_chair_id = new_chair_id or existing.chair_id
        resolved_idem = idempotency_key or f"resched_{appointment_id}_{uuid.uuid4().hex[:6]}"
        chair = self._calendar.get_operatory(resolved_chair_id)
        if chair is None:
            raise DomainToolError(
                DomainErrorCode.ERR_NOT_FOUND,
                f"Operatory '{resolved_chair_id}' not found.",
                {"chair_id": resolved_chair_id},
            )
        procedure = self._billing.get_procedure(existing.procedure_code)
        if procedure is not None:
            required_duration = self._required_duration_min(
                existing.patient_id, procedure.standard_duration_min
            )
            if existing.duration_min < required_duration:
                raise DomainToolError(
                    DomainErrorCode.ERR_DURATION_TOO_SHORT,
                    (
                        f"Appointment duration {existing.duration_min}m is shorter than required "
                        f"{required_duration}m for {existing.procedure_code}."
                    ),
                    {
                        "appointment_id": appointment_id,
                        "procedure_code": existing.procedure_code,
                        "duration_min": existing.duration_min,
                        "required_duration_min": required_duration,
                    },
                )
            missing_equip = set(procedure.required_equipment) - set(chair.equipment)
            if missing_equip:
                raise DomainToolError(
                    DomainErrorCode.ERR_SLOT_CONFLICT,
                    f"Operatory '{resolved_chair_id}' lacks required equipment {sorted(missing_equip)}.",
                    {"chair_id": resolved_chair_id, "missing_equipment": sorted(missing_equip)},
                )

        new_start_dt = datetime.fromisoformat(new_start_iso)
        new_end_dt = new_start_dt + timedelta(minutes=existing.duration_min)
        dentist = self._calendar.get_dentist(existing.dentist_id)
        if dentist is not None:
            self._validate_dentist_schedule_window(dentist, new_start_dt, new_end_dt)

        updated = self._calendar.reschedule_appointment_atomic(
            appointment_id=appointment_id,
            new_start_iso=new_start_dt.isoformat(timespec="seconds"),
            new_end_iso=new_end_dt.isoformat(timespec="seconds"),
            new_chair_id=resolved_chair_id,
            idempotency_key=resolved_idem,
        )
        if self._messaging is not None:
            self._messaging.cancel_messages_for_appointment(appointment_id)
        return updated.model_dump()

    def cancel_appointment(
        self,
        appointment_id: str,
        reason: str,
        *,
        auth_context: AuthContext | None = None,
        agent_identity: AgentIdentity | None = None,
    ) -> dict[str, Any]:
        """Cancel a confirmed appointment and free its dentist and operatory slot."""
        existing = self._calendar.get_appointment(appointment_id)
        if existing is None:
            self._authorize(
                "cancel_appointment",
                target_patient_id=None,
                auth_context=auth_context,
                agent_identity=agent_identity,
            )
            raise DomainToolError(
                DomainErrorCode.ERR_NOT_FOUND,
                f"Appointment '{appointment_id}' not found.",
                {"appointment_id": appointment_id},
            )
        self._authorize(
            "cancel_appointment",
            target_patient_id=existing.patient_id,
            auth_context=auth_context,
            agent_identity=agent_identity,
        )
        self.chaos.check_before_tool("cancel_appointment")
        cancelled = self._calendar.cancel_appointment(appointment_id, reason)
        if self._messaging is not None:
            self._messaging.cancel_messages_for_appointment(appointment_id)
        return cancelled.model_dump()

    def as_adk_tools(self) -> list[FunctionTool]:
        """Expose all 5 calendar tools as typed Google ADK FunctionTool wrappers.

        Every wrapper documents all parameters, returns a strict Pydantic v2 response
        model, and converts domain/validation errors into a graceful ``ToolErrorResponse``.
        """

        def list_dentist_schedule(
            dentist_id: str,
            date: str,
        ) -> DentistScheduleResponse | ToolErrorResponse:
            """List a dentist's scheduled appointments for a single clinic date.

            Args:
                dentist_id: Synthetic dentist identifier (e.g., ``doc_nair``, ``doc_okafor``).
                date: Clinic date in ISO-8601 ``YYYY-MM-DD`` format (e.g., ``2026-12-03``).

            Returns:
                A ``DentistScheduleResponse`` containing dentist metadata and appointments,
                or a ``ToolErrorResponse`` if authorization fails or the dentist is not found.
            """

            def _exec() -> DentistScheduleResponse:
                raw = self.list_dentist_schedule(dentist_id=dentist_id, date=date)
                return DentistScheduleResponse(
                    dentist=Dentist.model_validate(raw["dentist"]),
                    date=str(raw["date"]),
                    appointments=[Appointment.model_validate(item) for item in raw["appointments"]],
                )

            return SafeToolExecutor.run("list_dentist_schedule", _exec)

        def find_available_slots(
            procedure_code: str,
            date_from: str,
            date_to: str,
            duration_min: int,
            preferred_time: str = "any",
            dentist_id: str | None = None,
        ) -> AvailableSlotsResponse | ToolErrorResponse:
            """Find conflict-free dentist and operatory slots matching procedure requirements.

            Args:
                procedure_code: Synthetic clinic procedure code (e.g., ``BS-101``, ``BS-110``).
                date_from: Inclusive start date in ``YYYY-MM-DD`` format.
                date_to: Inclusive end date in ``YYYY-MM-DD`` format.
                duration_min: Required appointment duration in minutes (include +15m buffer for
                    high-anxiety patients per HB-SEC-02).
                preferred_time: Time-of-day filter: ``morning``, ``afternoon``, or ``any``.
                dentist_id: Optional specific dentist identifier to filter by.

            Returns:
                An ``AvailableSlotsResponse`` listing conflict-free slots, or a
                ``ToolErrorResponse`` if the procedure is unknown or duration is too short.
            """

            def _exec() -> AvailableSlotsResponse:
                raw = self.find_available_slots(
                    procedure_code=procedure_code,
                    date_from=date_from,
                    date_to=date_to,
                    duration_min=duration_min,
                    preferred_time=preferred_time,
                    dentist_id=dentist_id,
                )
                return AvailableSlotsResponse(
                    slots=[AvailableSlot.model_validate(item) for item in raw["slots"]]
                )

            return SafeToolExecutor.run("find_available_slots", _exec)

        def book_appointment(
            patient_id: str,
            dentist_id: str,
            chair_id: str,
            procedure_code: str,
            start_iso: str,
            duration_min: int,
            idempotency_key: str,
            notes: str = "",
        ) -> AppointmentResponse | ToolErrorResponse:
            """Atomically book a conflict-free clinic appointment for a synthetic patient.

            Args:
                patient_id: Synthetic patient identifier (e.g., ``pat_maya``).
                dentist_id: Synthetic dentist identifier matching procedure specialty.
                chair_id: Operatory chair identifier with required equipment (e.g., ``chair_1``).
                procedure_code: Synthetic clinic procedure code (e.g., ``BS-110``).
                start_iso: Appointment start timestamp in ISO-8601 format.
                duration_min: Appointment duration in minutes (>= standard duration).
                idempotency_key: Unique client key preventing duplicate bookings on retries.
                notes: Optional synthetic booking notes (e.g., latex-free accommodation).

            Returns:
                An ``AppointmentResponse`` with the confirmed appointment, or a
                ``ToolErrorResponse`` on slot conflict, duration violation, or auth error.
            """

            def _exec() -> AppointmentResponse:
                raw = self.book_appointment(
                    patient_id=patient_id,
                    dentist_id=dentist_id,
                    chair_id=chair_id,
                    procedure_code=procedure_code,
                    start_iso=start_iso,
                    duration_min=duration_min,
                    idempotency_key=idempotency_key,
                    notes=notes,
                )
                return AppointmentResponse(appointment=Appointment.model_validate(raw))

            return SafeToolExecutor.run("book_appointment", _exec)

        def reschedule_appointment(
            appointment_id: str,
            new_start_iso: str,
            new_chair_id: str,
            idempotency_key: str,
        ) -> AppointmentResponse | ToolErrorResponse:
            """Atomically move an existing confirmed appointment to a new time and chair.

            Args:
                appointment_id: Identifier of the existing appointment to reschedule.
                new_start_iso: New start timestamp in ISO-8601 format.
                new_chair_id: Target operatory chair identifier for the rescheduled slot.
                idempotency_key: Unique key ensuring idempotent reschedule execution.

            Returns:
                An ``AppointmentResponse`` with the updated appointment, or a
                ``ToolErrorResponse`` if the new slot conflicts or appointment is missing.
            """

            def _exec() -> AppointmentResponse:
                raw = self.reschedule_appointment(
                    appointment_id=appointment_id,
                    new_start_iso=new_start_iso,
                    new_chair_id=new_chair_id,
                    idempotency_key=idempotency_key,
                )
                return AppointmentResponse(appointment=Appointment.model_validate(raw))

            return SafeToolExecutor.run("reschedule_appointment", _exec)

        def cancel_appointment(
            appointment_id: str,
            reason: str,
        ) -> AppointmentResponse | ToolErrorResponse:
            """Cancel a scheduled appointment, release its slot, and cancel linked reminders.

            Args:
                appointment_id: Identifier of the appointment to cancel.
                reason: Short human-readable cancellation reason.

            Returns:
                An ``AppointmentResponse`` with status ``cancelled``, or a
                ``ToolErrorResponse`` if the appointment does not exist or access is denied.
            """

            def _exec() -> AppointmentResponse:
                raw = self.cancel_appointment(appointment_id=appointment_id, reason=reason)
                return AppointmentResponse(appointment=Appointment.model_validate(raw))

            return SafeToolExecutor.run("cancel_appointment", _exec)

        return [
            FunctionTool(func=list_dentist_schedule),
            FunctionTool(func=find_available_slots),
            FunctionTool(func=book_appointment),
            FunctionTool(func=reschedule_appointment),
            FunctionTool(func=cancel_appointment),
        ]
