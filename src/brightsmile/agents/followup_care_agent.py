"""Follow-Up Care A2A v1.0 specialist agent owning MessagingToolset."""

from __future__ import annotations

from typing import Any

from brightsmile.agents.base import BaseSpecialistAgent
from brightsmile.models.a2a import (
    A2ATaskRequest,
    A2ATaskResponse,
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
)
from brightsmile.models.auth import (
    AgentIdentity,
    DomainErrorCode,
    DomainToolError,
)
from brightsmile.observability.logging import StructuredLogger
from brightsmile.observability.telemetry import TelemetryTracer
from brightsmile.security.guardrails import SecurityGuardrailSuite
from brightsmile.tools.messaging_tools import MessagingToolset


class FollowupCareAgent(BaseSpecialistAgent):
    """Non-UI A2A specialist for allergy-safe, channel-aware patient follow-up messaging."""

    def __init__(
        self,
        *,
        messaging_toolset: MessagingToolset,
        security: SecurityGuardrailSuite,
        tracer: TelemetryTracer,
        logger: StructuredLogger,
    ) -> None:
        super().__init__(
            agent_id="followup_care_agent",
            security=security,
            tracer=tracer,
            logger=logger,
        )
        self._messaging_tools = messaging_toolset

    @property
    def agent_card(self) -> AgentCard:
        return AgentCard(
            name="followup-care-a2a",
            description=(
                "BrightSmile background messaging specialist for allergy-checked, "
                "channel-aware pre-visit, post-op, plan summary, and 6-month recall follow-ups."
            ),
            version="1.0.0",
            supportedInterfaces=[
                AgentInterface(
                    url="http://localhost:8000/a2a/followup-care-a2a",
                    protocolBinding="JSONRPC",
                    protocolVersion="1.0",
                )
            ],
            capabilities=AgentCapabilities(
                streaming=True,
                pushNotifications=False,
                extendedAgentCard=False,
                extensions=[],
            ),
            skills=[
                AgentSkill(
                    id="schedule-patient-followups",
                    name="Schedule & Dispatch Patient Follow-Ups",
                    description=(
                        "Schedule channel-aware reminders, enforce allergy safety checks, "
                        "and dispatch dentist-approved post-op or plan summary messages."
                    ),
                    tags=["messaging", "followup", "recall", "allergy-safe"],
                    examples=["Schedule SMS pre-visit reminder for pat_maya."],
                )
            ],
        )

    def _execute(
        self,
        request: A2ATaskRequest,
        target_identity: AgentIdentity,
        tool_calls: list[dict[str, Any]],
    ) -> A2ATaskResponse:
        payload = request.payload
        operation = str(payload.get("operation", "schedule"))

        if operation == "schedule":
            body = str(payload["body"])
            allergies = list(payload.get("allergies", []))
            if allergies:
                self.security.check_allergy_safety(body, allergies, enforce=True)

            message = self._invoke_tool_with_retry(
                tool_name="schedule_followup",
                fn=self._messaging_tools.schedule_followup,
                kwargs={
                    "patient_id": str(payload["patient_id"]),
                    "channel": str(payload["channel"]),
                    "category": str(payload["category"]),
                    "scheduled_for_iso": str(payload["scheduled_for_iso"]),
                    "body": body,
                    "idempotency_key": str(payload["idempotency_key"]),
                    "appointment_id": payload.get("appointment_id"),
                    "plan_id": payload.get("plan_id"),
                    "approval_id": payload.get("approval_id"),
                    "auth_context": request.auth_context,
                    "agent_identity": target_identity,
                },
                tool_calls=tool_calls,
            )
            return A2ATaskResponse(
                task_id=request.task_id,
                agent_id=self.agent_id,
                state="completed",
                output={"message": message},
                tool_calls=tool_calls,
            )

        if operation == "dispatch":
            dispatched = self._invoke_tool_with_retry(
                tool_name="dispatch_approved_message",
                fn=self._messaging_tools.dispatch_approved_message,
                kwargs={
                    "message_id": str(payload["message_id"]),
                    "approval_id": str(payload["approval_id"]),
                    "auth_context": request.auth_context,
                    "agent_identity": target_identity,
                },
                tool_calls=tool_calls,
            )
            return A2ATaskResponse(
                task_id=request.task_id,
                agent_id=self.agent_id,
                state="completed",
                output={"message": dispatched},
                tool_calls=tool_calls,
            )

        if operation == "list":
            listed = self._invoke_tool_with_retry(
                tool_name="list_patient_messages",
                fn=self._messaging_tools.list_patient_messages,
                kwargs={
                    "patient_id": str(payload["patient_id"]),
                    "auth_context": request.auth_context,
                    "agent_identity": target_identity,
                },
                tool_calls=tool_calls,
            )
            return A2ATaskResponse(
                task_id=request.task_id,
                agent_id=self.agent_id,
                state="completed",
                output=listed,
                tool_calls=tool_calls,
            )

        if operation == "cancel":
            cancelled = self._invoke_tool_with_retry(
                tool_name="cancel_followup",
                fn=self._messaging_tools.cancel_followup,
                kwargs={
                    "message_id": str(payload["message_id"]),
                    "auth_context": request.auth_context,
                    "agent_identity": target_identity,
                },
                tool_calls=tool_calls,
            )
            return A2ATaskResponse(
                task_id=request.task_id,
                agent_id=self.agent_id,
                state="completed",
                output={"message": cancelled},
                tool_calls=tool_calls,
            )

        raise DomainToolError(
            DomainErrorCode.ERR_NOT_FOUND,
            f"Unsupported followup care operation '{operation}'.",
            {"operation": operation},
        )
