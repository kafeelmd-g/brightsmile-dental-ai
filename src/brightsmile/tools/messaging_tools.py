"""Patient follow-up messaging ADK function toolset (4 tools)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from google.adk.tools import FunctionTool

from brightsmile.models.auth import (
    AgentIdentity,
    AuthContext,
    DomainErrorCode,
    DomainToolError,
)
from brightsmile.models.clinic import FollowupCategory, FollowupMessage, PreferredChannel
from brightsmile.models.tool_schemas import (
    FollowupMessageResponse,
    PatientMessagesResponse,
    SafeToolExecutor,
    ToolErrorResponse,
)
from brightsmile.security.injection import AllergySafetyGuard
from brightsmile.storage.database import ClinicalRepository, MessagingRepository
from brightsmile.tools.chaos import (
    ApprovalVerifier,
    AuthorizeHook,
    BaseDomainToolset,
    ChaosController,
    ContextProvider,
)

APPROVAL_REQUIRED_CATEGORIES = frozenset({"post_op", "plan_summary"})


class MessagingToolset(BaseDomainToolset):
    """Class-based ADK toolset managing channel-aware patient follow-ups and HITL dispatch."""

    def __init__(
        self,
        messaging_repo: MessagingRepository,
        chaos: ChaosController | None = None,
        authorize_hook: AuthorizeHook | None = None,
        context_provider: ContextProvider | None = None,
        approval_verifier: ApprovalVerifier | None = None,
        clinical_repo: ClinicalRepository | None = None,
        allergy_guard: AllergySafetyGuard | None = None,
    ) -> None:
        super().__init__(
            chaos=chaos,
            authorize_hook=authorize_hook,
            context_provider=context_provider,
            approval_verifier=approval_verifier,
        )
        self._messaging = messaging_repo
        self._clinical = clinical_repo
        self._allergy_guard = allergy_guard or AllergySafetyGuard()

    def schedule_followup(
        self,
        patient_id: str,
        channel: PreferredChannel,
        category: FollowupCategory,
        scheduled_for_iso: str | None = None,
        body: str = "",
        idempotency_key: str = "",
        appointment_id: str | None = None,
        plan_id: str | None = None,
        approval_id: str | None = None,
        *,
        auth_context: AuthContext | None = None,
        agent_identity: AgentIdentity | None = None,
    ) -> dict[str, Any]:
        """Schedule a patient follow-up message; requires approval_id for post_op and plan_summary."""
        resolved_auth, _ = self._authorize(
            "schedule_followup",
            target_patient_id=patient_id,
            auth_context=auth_context,
            agent_identity=agent_identity,
        )
        self.chaos.check_before_tool("schedule_followup")

        if self._clinical is not None and body:
            chart = self._clinical.get_patient_chart(patient_id)
            if chart is not None:
                self._allergy_guard.enforce(body, chart.allergies)

        if category in APPROVAL_REQUIRED_CATEGORIES:
            subject_id = plan_id or appointment_id or patient_id
            dentist_id = resolved_auth.actor_id if resolved_auth else ""
            if not self._verify_approval(approval_id, subject_id, dentist_id):
                raise DomainToolError(
                    DomainErrorCode.ERR_APPROVAL_REQUIRED,
                    (
                        f"Follow-up category '{category}' requires a verified dentist "
                        "approval_id before scheduling."
                    ),
                    {"patient_id": patient_id, "category": category},
                )

        resolved_scheduled_iso = scheduled_for_iso or datetime.now(UTC).isoformat(
            timespec="seconds"
        )
        resolved_idempotency = idempotency_key or f"msg_{patient_id}_{uuid.uuid4().hex[:8]}"

        msg = FollowupMessage(
            message_id=f"msg_{uuid.uuid4().hex[:8]}",
            patient_id=patient_id,
            appointment_id=appointment_id,
            plan_id=plan_id,
            channel=channel,
            category=category,
            scheduled_for_iso=resolved_scheduled_iso,
            body=body,
            status="scheduled",
            approval_id=approval_id,
            idempotency_key=resolved_idempotency,
        )
        saved, _is_new = self._messaging.schedule_message(msg)
        return saved.model_dump()

    def dispatch_approved_message(
        self,
        message_id: str | None = None,
        approval_id: str | None = None,
        patient_id: str | None = None,
        channel: PreferredChannel | None = None,
        category: FollowupCategory | None = None,
        body: str | None = None,
        *,
        auth_context: AuthContext | None = None,
        agent_identity: AgentIdentity | None = None,
    ) -> dict[str, Any]:
        """Simulate immediate dispatch of an approved message in followup_outbox."""
        if not approval_id:
            self._authorize(
                "dispatch_approved_message",
                target_patient_id=patient_id,
                auth_context=auth_context,
                agent_identity=agent_identity,
            )
            raise DomainToolError(
                DomainErrorCode.ERR_APPROVAL_REQUIRED,
                "Valid dentist approval_id is required to dispatch an approved message.",
                {"message_id": message_id, "patient_id": patient_id},
            )

        existing = self._messaging.get_message(message_id) if message_id else None
        if existing is None:
            self._authorize(
                "dispatch_approved_message",
                target_patient_id=patient_id,
                auth_context=auth_context,
                agent_identity=agent_identity,
            )
            raise DomainToolError(
                DomainErrorCode.ERR_NOT_FOUND,
                f"Follow-up message '{message_id}' not found.",
                {"message_id": message_id},
            )

        resolved_auth, _ = self._authorize(
            "dispatch_approved_message",
            target_patient_id=existing.patient_id,
            auth_context=auth_context,
            agent_identity=agent_identity,
        )
        self.chaos.check_before_tool("dispatch_approved_message")

        if existing.status != "scheduled":
            raise DomainToolError(
                DomainErrorCode.ERR_FORBIDDEN,
                (
                    f"Follow-up message '{message_id}' cannot be dispatched because "
                    f"its current status is '{existing.status}' (must be 'scheduled')."
                ),
                {"message_id": message_id, "status": existing.status},
            )

        subject_id = existing.plan_id or existing.message_id
        dentist_id = resolved_auth.actor_id if resolved_auth else ""
        if approval_id is None or not self._verify_approval(approval_id, subject_id, dentist_id):
            raise DomainToolError(
                DomainErrorCode.ERR_APPROVAL_REQUIRED,
                f"Valid dentist approval_id is required to dispatch message '{message_id}'.",
                {"message_id": message_id},
            )

        sent = self._messaging.mark_sent(existing.message_id, approval_id)
        result = sent.model_dump()
        result["sent_at_iso"] = datetime.now(UTC).isoformat(timespec="seconds")
        return result

    def list_patient_messages(
        self,
        patient_id: str,
        *,
        auth_context: AuthContext | None = None,
        agent_identity: AgentIdentity | None = None,
    ) -> dict[str, Any]:
        """List all scheduled, sent, and cancelled follow-up messages for a patient."""
        self._authorize(
            "list_patient_messages",
            target_patient_id=patient_id,
            auth_context=auth_context,
            agent_identity=agent_identity,
        )
        self.chaos.check_before_tool("list_patient_messages")
        messages = self._messaging.list_messages(patient_id=patient_id)
        return {"patient_id": patient_id, "messages": [msg.model_dump() for msg in messages]}

    def cancel_followup(
        self,
        message_id: str,
        *,
        auth_context: AuthContext | None = None,
        agent_identity: AgentIdentity | None = None,
    ) -> dict[str, Any]:
        """Cancel a pending follow-up message in followup_outbox."""
        existing = self._messaging.get_message(message_id)
        if existing is None:
            self._authorize(
                "cancel_followup",
                target_patient_id=None,
                auth_context=auth_context,
                agent_identity=agent_identity,
            )
            raise DomainToolError(
                DomainErrorCode.ERR_NOT_FOUND,
                f"Follow-up message '{message_id}' not found.",
                {"message_id": message_id},
            )
        self._authorize(
            "cancel_followup",
            target_patient_id=existing.patient_id,
            auth_context=auth_context,
            agent_identity=agent_identity,
        )
        self.chaos.check_before_tool("cancel_followup")
        if existing.status != "scheduled":
            raise DomainToolError(
                DomainErrorCode.ERR_FORBIDDEN,
                (
                    f"Follow-up message '{message_id}' cannot be cancelled because "
                    f"its current status is '{existing.status}' (must be 'scheduled')."
                ),
                {"message_id": message_id, "status": existing.status},
            )
        cancelled = self._messaging.cancel_message(message_id)
        return cancelled.model_dump()

    def as_adk_tools(self) -> list[FunctionTool]:
        """Expose all 4 messaging tools as typed Google ADK FunctionTool wrappers."""

        def schedule_followup(
            patient_id: str,
            channel: str,
            category: str,
            scheduled_for_iso: str,
            body: str,
            idempotency_key: str,
            appointment_id: str | None = None,
            plan_id: str | None = None,
            approval_id: str | None = None,
        ) -> FollowupMessageResponse | ToolErrorResponse:
            """Schedule a pre_visit, post_op, plan_summary, or recall_6m patient follow-up.

            Args:
                patient_id: Synthetic patient identifier.
                channel: Delivery channel matching patient preference: ``sms`` or ``email``.
                category: Message type: ``pre_visit``, ``post_op``, ``plan_summary``, or ``recall_6m``.
                scheduled_for_iso: ISO-8601 timestamp for scheduled outbox delivery.
                body: Follow-up message text (validated against patient allergies).
                idempotency_key: Unique key preventing duplicate outbox entries.
                appointment_id: Optional linked appointment identifier.
                plan_id: Optional linked treatment plan identifier.
                approval_id: Verified dentist HITL approval token (required for ``post_op``
                    and ``plan_summary``).

            Returns:
                A ``FollowupMessageResponse`` with the scheduled message, or a
                ``ToolErrorResponse`` if approval is missing or allergies conflict.
            """

            def _exec() -> FollowupMessageResponse:
                raw = self.schedule_followup(
                    patient_id=patient_id,
                    channel=channel,  # type: ignore[arg-type]
                    category=category,  # type: ignore[arg-type]
                    scheduled_for_iso=scheduled_for_iso,
                    body=body,
                    idempotency_key=idempotency_key,
                    appointment_id=appointment_id,
                    plan_id=plan_id,
                    approval_id=approval_id,
                )
                return FollowupMessageResponse(message=FollowupMessage.model_validate(raw))

            return SafeToolExecutor.run("schedule_followup", _exec)

        def dispatch_approved_message(
            message_id: str,
            approval_id: str,
        ) -> FollowupMessageResponse | ToolErrorResponse:
            """Dispatch an approved scheduled follow-up message immediately.

            Args:
                message_id: Identifier of the scheduled outbox message to send.
                approval_id: Verified dentist HITL approval token authorizing dispatch.

            Returns:
                A ``FollowupMessageResponse`` with status ``sent`` and ``sent_at_iso``,
                or a ``ToolErrorResponse`` if the message is missing or approval is invalid.
            """

            def _exec() -> FollowupMessageResponse:
                raw = self.dispatch_approved_message(
                    message_id=message_id,
                    approval_id=approval_id,
                )
                return FollowupMessageResponse(
                    message=FollowupMessage.model_validate(raw),
                    sent_at_iso=raw.get("sent_at_iso"),
                )

            return SafeToolExecutor.run("dispatch_approved_message", _exec)

        def list_patient_messages(
            patient_id: str,
        ) -> PatientMessagesResponse | ToolErrorResponse:
            """List all scheduled, sent, and cancelled follow-up messages for a patient.

            Args:
                patient_id: Synthetic patient identifier.

            Returns:
                A ``PatientMessagesResponse`` containing the patient's outbox history,
                or a ``ToolErrorResponse`` if unauthorized.
            """

            def _exec() -> PatientMessagesResponse:
                raw = self.list_patient_messages(patient_id=patient_id)
                return PatientMessagesResponse(
                    patient_id=patient_id,
                    messages=[FollowupMessage.model_validate(m) for m in raw["messages"]],
                )

            return SafeToolExecutor.run("list_patient_messages", _exec)

        def cancel_followup(
            message_id: str,
        ) -> FollowupMessageResponse | ToolErrorResponse:
            """Cancel a scheduled follow-up message before delivery.

            Args:
                message_id: Identifier of the scheduled outbox message to cancel.

            Returns:
                A ``FollowupMessageResponse`` with status ``cancelled``, or a
                ``ToolErrorResponse`` if not found or already sent.
            """

            def _exec() -> FollowupMessageResponse:
                raw = self.cancel_followup(message_id=message_id)
                return FollowupMessageResponse(message=FollowupMessage.model_validate(raw))

            return SafeToolExecutor.run("cancel_followup", _exec)

        return [
            FunctionTool(func=schedule_followup),
            FunctionTool(func=dispatch_approved_message),
            FunctionTool(func=list_patient_messages),
            FunctionTool(func=cancel_followup),
        ]
