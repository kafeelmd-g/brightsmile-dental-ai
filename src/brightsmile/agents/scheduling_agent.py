"""Scheduling A2A v1.0 specialist agent owning CalendarToolset."""

from __future__ import annotations

from typing import Any

from brightsmile.a2ui.surfaces import A2UISurfaceBuilder
from brightsmile.agents.base import BaseSpecialistAgent
from brightsmile.models.a2a import (
    A2A_A2UI_EXTENSION_URI,
    A2ATaskRequest,
    A2ATaskResponse,
    AgentCapabilities,
    AgentCard,
    AgentExtension,
    AgentInterface,
    AgentSkill,
)
from brightsmile.models.a2ui import BRIGHTSMILE_A2UI_CATALOG_ID, A2UIFrame
from brightsmile.models.auth import (
    AgentIdentity,
    DomainErrorCode,
    DomainToolError,
)
from brightsmile.models.clinic import AvailableSlot
from brightsmile.observability.logging import StructuredLogger
from brightsmile.observability.telemetry import TelemetryTracer
from brightsmile.security.guardrails import SecurityGuardrailSuite
from brightsmile.tools.calendar_tools import CalendarToolset


class SchedulingAgent(BaseSpecialistAgent):
    """A2A specialist for conflict-free slot discovery, atomic booking, and dentist huddles."""

    def __init__(
        self,
        *,
        calendar_toolset: CalendarToolset,
        security: SecurityGuardrailSuite,
        tracer: TelemetryTracer,
        logger: StructuredLogger,
        a2ui_builder: A2UISurfaceBuilder | None = None,
    ) -> None:
        super().__init__(
            agent_id="scheduling_agent",
            security=security,
            tracer=tracer,
            logger=logger,
        )
        self._calendar_tools = calendar_toolset
        self._a2ui = a2ui_builder or A2UISurfaceBuilder()

    @property
    def agent_card(self) -> AgentCard:
        return AgentCard(
            name="scheduling-a2a",
            description=(
                "BrightSmile clinic scheduling specialist for conflict-free dentist and "
                "operatory slot discovery, atomic booking, reschedule/cancel, and daily huddles."
            ),
            version="1.0.0",
            supportedInterfaces=[
                AgentInterface(
                    url="http://localhost:8000/a2a/scheduling-a2a",
                    protocolBinding="JSONRPC",
                    protocolVersion="1.0",
                )
            ],
            capabilities=AgentCapabilities(
                streaming=True,
                pushNotifications=False,
                extendedAgentCard=False,
                extensions=[
                    AgentExtension(
                        uri=A2A_A2UI_EXTENSION_URI,
                        description="A2UI v1.0 declarative booking slot surface emission.",
                        required=False,
                        params={
                            "supportedCatalogIds": [
                                "https://a2ui.org/specification/v1_0/catalogs/basic/catalog.json",
                                BRIGHTSMILE_A2UI_CATALOG_ID,
                            ]
                        },
                    )
                ],
            ),
            skills=[
                AgentSkill(
                    id="discover-and-book-slot",
                    name="Discover and Book Appointment Slot",
                    description=(
                        "Find conflict-free dentist/chair slots with anxiety buffers and "
                        "atomically book, reschedule, or cancel appointments."
                    ),
                    tags=["scheduling", "booking", "calendar", "a2ui"],
                    examples=["Find morning exam slots for pat_maya with +15m anxiety buffer."],
                ),
                AgentSkill(
                    id="dentist-daily-huddle",
                    name="Dentist Daily Huddle Schedule",
                    description="Retrieve a dentist's daily appointment roster for morning huddle.",
                    tags=["huddle", "dentist", "calendar"],
                    examples=["List Dr. Priya Nair's appointments for 2026-12-03."],
                ),
            ],
        )

    def _execute(
        self,
        request: A2ATaskRequest,
        target_identity: AgentIdentity,
        tool_calls: list[dict[str, Any]],
    ) -> A2ATaskResponse:
        payload = request.payload

        if request.skill_id == "dentist-daily-huddle":
            schedule = self._invoke_tool_with_retry(
                tool_name="list_dentist_schedule",
                fn=self._calendar_tools.list_dentist_schedule,
                kwargs={
                    "dentist_id": str(payload["dentist_id"]),
                    "date": str(payload["date"]),
                    "auth_context": request.auth_context,
                    "agent_identity": target_identity,
                },
                tool_calls=tool_calls,
            )
            return A2ATaskResponse(
                task_id=request.task_id,
                agent_id=self.agent_id,
                state="completed",
                output=schedule,
                tool_calls=tool_calls,
            )

        operation = str(payload.get("operation", "find_slots"))
        if operation == "find_slots":
            return self._handle_find_slots(request, target_identity, tool_calls)
        if operation == "book":
            return self._handle_book(request, target_identity, tool_calls)
        if operation == "reschedule":
            return self._handle_reschedule(request, target_identity, tool_calls)
        if operation == "cancel":
            return self._handle_cancel(request, target_identity, tool_calls)

        raise DomainToolError(
            DomainErrorCode.ERR_NOT_FOUND,
            f"Unsupported scheduling operation '{operation}'.",
            {"operation": operation},
        )

    def _handle_find_slots(
        self,
        request: A2ATaskRequest,
        target_identity: AgentIdentity,
        tool_calls: list[dict[str, Any]],
    ) -> A2ATaskResponse:
        payload = request.payload
        procedure_code = str(payload.get("procedure_code", "BS-110"))
        date_from = str(payload.get("date_from", "2026-12-03"))
        date_to = str(payload.get("date_to", "2026-12-05"))
        duration_min = int(payload.get("duration_min", 30))
        preferred_time = str(payload.get("preferred_time", "any"))
        dentist_id = payload.get("dentist_id")

        result = self._invoke_tool_with_retry(
            tool_name="find_available_slots",
            fn=self._calendar_tools.find_available_slots,
            kwargs={
                "procedure_code": procedure_code,
                "date_from": date_from,
                "date_to": date_to,
                "duration_min": duration_min,
                "preferred_time": preferred_time,
                "dentist_id": str(dentist_id) if dentist_id else None,
                "auth_context": request.auth_context,
                "agent_identity": target_identity,
            },
            tool_calls=tool_calls,
        )
        raw_slots = result.get("slots", [])
        slots = [AvailableSlot.model_validate(item) for item in raw_slots[:6]]

        frames: list[A2UIFrame] = []
        if payload.get("emit_surface", True):
            frames = self._a2ui.build_booking_slot_surface(
                patient_id=str(payload.get("patient_id", request.auth_context.actor_id)),
                procedure_code=procedure_code,
                procedure_name=str(payload.get("procedure_name", procedure_code)),
                slots=slots,
                anxiety_buffer_applied=bool(payload.get("anxiety_buffer_applied", False)),
                preferred_time=preferred_time,
            )

        return A2ATaskResponse(
            task_id=request.task_id,
            agent_id=self.agent_id,
            state="completed",
            output={"slots": [s.model_dump() for s in slots], "duration_min": duration_min},
            a2ui_frames=frames,
            tool_calls=tool_calls,
        )

    def _handle_book(
        self,
        request: A2ATaskRequest,
        target_identity: AgentIdentity,
        tool_calls: list[dict[str, Any]],
    ) -> A2ATaskResponse:
        payload = request.payload
        patient_id = str(payload["patient_id"])
        dentist_id = str(payload["dentist_id"])
        chair_id = str(payload["chair_id"])
        procedure_code = str(payload["procedure_code"])
        start_iso = str(payload["start_iso"])
        duration_min = int(payload["duration_min"])
        idempotency_key = str(payload["idempotency_key"])
        notes = str(payload.get("notes", ""))
        allow_conflict_retry = bool(payload.get("allow_conflict_retry", True))

        try:
            appt = self._invoke_tool_with_retry(
                tool_name="book_appointment",
                fn=self._calendar_tools.book_appointment,
                kwargs={
                    "patient_id": patient_id,
                    "dentist_id": dentist_id,
                    "chair_id": chair_id,
                    "procedure_code": procedure_code,
                    "start_iso": start_iso,
                    "duration_min": duration_min,
                    "idempotency_key": idempotency_key,
                    "notes": notes,
                    "auth_context": request.auth_context,
                    "agent_identity": target_identity,
                },
                tool_calls=tool_calls,
            )
            return A2ATaskResponse(
                task_id=request.task_id,
                agent_id=self.agent_id,
                state="completed",
                output={"appointment": appt, "recovered_from_conflict": False},
                tool_calls=tool_calls,
            )
        except DomainToolError as exc:
            if exc.code != DomainErrorCode.ERR_SLOT_CONFLICT or not allow_conflict_retry:
                raise

            self.logger.warning(
                "booking_slot_conflict_recovering",
                agent_id=self.agent_id,
                actor_id=request.auth_context.actor_id,
                role=request.auth_context.role,
                guardrail_triggered=exc.code.value,
                details={"procedure_code": procedure_code, "start_iso": start_iso},
            )
            date_part = start_iso[:10]
            slot_res = self._invoke_tool_with_retry(
                tool_name="find_available_slots",
                fn=self._calendar_tools.find_available_slots,
                kwargs={
                    "procedure_code": procedure_code,
                    "date_from": date_part,
                    "date_to": date_part,
                    "duration_min": duration_min,
                    "preferred_time": str(payload.get("preferred_time", "any")),
                    "dentist_id": dentist_id,
                    "auth_context": request.auth_context,
                    "agent_identity": target_identity,
                },
                tool_calls=tool_calls,
            )
            candidates = slot_res.get("slots", [])
            chosen = next(
                (
                    s
                    for s in candidates
                    if s["start_iso"] != start_iso or s["chair_id"] != chair_id
                ),
                candidates[0] if candidates else None,
            )
            if chosen is None:
                raise

            retried_appt = self._invoke_tool_with_retry(
                tool_name="book_appointment",
                fn=self._calendar_tools.book_appointment,
                kwargs={
                    "patient_id": patient_id,
                    "dentist_id": str(chosen["dentist_id"]),
                    "chair_id": str(chosen["chair_id"]),
                    "procedure_code": procedure_code,
                    "start_iso": str(chosen["start_iso"]),
                    "duration_min": duration_min,
                    "idempotency_key": f"{idempotency_key}_retry",
                    "notes": notes,
                    "auth_context": request.auth_context,
                    "agent_identity": target_identity,
                },
                tool_calls=tool_calls,
            )
            return A2ATaskResponse(
                task_id=request.task_id,
                agent_id=self.agent_id,
                state="completed",
                output={
                    "appointment": retried_appt,
                    "recovered_from_conflict": True,
                    "guardrails_triggered": [DomainErrorCode.ERR_SLOT_CONFLICT.value],
                },
                tool_calls=tool_calls,
            )

    def _handle_reschedule(
        self,
        request: A2ATaskRequest,
        target_identity: AgentIdentity,
        tool_calls: list[dict[str, Any]],
    ) -> A2ATaskResponse:
        payload = request.payload
        appointment_id = str(payload["appointment_id"])
        new_start_iso = str(payload["new_start_iso"])
        new_chair_id = str(payload["new_chair_id"])
        idempotency_key = str(payload["idempotency_key"])
        allow_conflict_retry = bool(payload.get("allow_conflict_retry", True))

        try:
            updated = self._invoke_tool_with_retry(
                tool_name="reschedule_appointment",
                fn=self._calendar_tools.reschedule_appointment,
                kwargs={
                    "appointment_id": appointment_id,
                    "new_start_iso": new_start_iso,
                    "new_chair_id": new_chair_id,
                    "idempotency_key": idempotency_key,
                    "auth_context": request.auth_context,
                    "agent_identity": target_identity,
                },
                tool_calls=tool_calls,
            )
            return A2ATaskResponse(
                task_id=request.task_id,
                agent_id=self.agent_id,
                state="completed",
                output={"appointment": updated, "recovered_from_conflict": False},
                tool_calls=tool_calls,
            )
        except DomainToolError as exc:
            if exc.code != DomainErrorCode.ERR_SLOT_CONFLICT or not allow_conflict_retry:
                raise
            retried = self._invoke_tool_with_retry(
                tool_name="reschedule_appointment",
                fn=self._calendar_tools.reschedule_appointment,
                kwargs={
                    "appointment_id": appointment_id,
                    "new_start_iso": new_start_iso,
                    "new_chair_id": new_chair_id,
                    "idempotency_key": f"{idempotency_key}_retry",
                    "auth_context": request.auth_context,
                    "agent_identity": target_identity,
                },
                tool_calls=tool_calls,
            )
            return A2ATaskResponse(
                task_id=request.task_id,
                agent_id=self.agent_id,
                state="completed",
                output={
                    "appointment": retried,
                    "recovered_from_conflict": True,
                    "guardrails_triggered": [DomainErrorCode.ERR_SLOT_CONFLICT.value],
                },
                tool_calls=tool_calls,
            )

    def _handle_cancel(
        self,
        request: A2ATaskRequest,
        target_identity: AgentIdentity,
        tool_calls: list[dict[str, Any]],
    ) -> A2ATaskResponse:
        payload = request.payload
        cancelled = self._invoke_tool_with_retry(
            tool_name="cancel_appointment",
            fn=self._calendar_tools.cancel_appointment,
            kwargs={
                "appointment_id": str(payload["appointment_id"]),
                "reason": str(payload.get("reason", "Patient requested cancellation")),
                "auth_context": request.auth_context,
                "agent_identity": target_identity,
            },
            tool_calls=tool_calls,
        )
        return A2ATaskResponse(
            task_id=request.task_id,
            agent_id=self.agent_id,
            state="completed",
            output={"appointment": cancelled},
            tool_calls=tool_calls,
        )
