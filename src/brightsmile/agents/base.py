"""Shared base class for A2A v1.0 specialist agents and OrchestratorResponse contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from brightsmile.models.a2a import A2ATaskRequest, A2ATaskResponse, AgentCard
from brightsmile.models.a2ui import A2UIFrame
from brightsmile.models.auth import (
    AgentIdentity,
    AgentIdentityError,
    BrightSmileError,
    DomainErrorCode,
    DomainToolError,
)
from brightsmile.observability.logging import StructuredLogger
from brightsmile.observability.telemetry import TelemetryTracer
from brightsmile.security.guardrails import SecurityGuardrailSuite


class OrchestratorResponse(BaseModel):
    """Structured response returned by ClinicConciergeOrchestrator.handle_turn."""

    session_id: str
    trace_id: str
    text: str
    a2ui_frames: list[A2UIFrame] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    agent_hops: list[str] = Field(default_factory=list)
    guardrails_triggered: list[str] = Field(default_factory=list)
    pending_confirmation: dict[str, Any] | None = None
    status: Literal["completed", "input_required", "blocked", "error"]
    error_code: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class BaseSpecialistAgent(ABC):
    """Abstract A2A v1.0 specialist enforcing Boundary 2 identity verification and OTel spans."""

    def __init__(
        self,
        *,
        agent_id: str,
        security: SecurityGuardrailSuite,
        tracer: TelemetryTracer,
        logger: StructuredLogger,
    ) -> None:
        self.agent_id = agent_id
        self.security = security
        self.tracer = tracer
        self.logger = logger

    @property
    @abstractmethod
    def agent_card(self) -> AgentCard:
        """Expose this specialist's A2A v1.0 Agent Card."""

    def handle_task(self, request: A2ATaskRequest) -> A2ATaskResponse:
        """Verify Boundary 2 caller identity, propagate W3C traceparent, and execute task."""
        parent_carrier = {"traceparent": request.traceparent} if request.traceparent else None
        tool_calls: list[dict[str, Any]] = []

        with self.tracer.start_span(
            f"a2a.{self.agent_id}.{request.skill_id}",
            attributes={
                "agent_id": self.agent_id,
                "skill": request.skill_id,
                "actor_id": request.auth_context.actor_id,
                "role": request.auth_context.role,
                "session_id": request.session_id,
            },
            parent_carrier=parent_carrier,
        ) as span:
            try:
                target_identity = self.security.identity.delegate(
                    request.caller_identity,
                    self.agent_id,
                    skill=request.skill_id,
                )
            except AgentIdentityError as exc:
                span.set_attribute("guardrail_triggered", exc.code.value)
                self.logger.warning(
                    "a2a_identity_verification_failed",
                    agent_id=self.agent_id,
                    actor_id=request.auth_context.actor_id,
                    role=request.auth_context.role,
                    guardrail_triggered=exc.code.value,
                    details={"skill_id": request.skill_id, "reason": exc.message},
                )
                return A2ATaskResponse(
                    task_id=request.task_id,
                    agent_id=self.agent_id,
                    state="failed",
                    error_code=exc.code.value,
                    error_message=exc.message,
                    tool_calls=tool_calls,
                )

            try:
                response = self._execute(request, target_identity, tool_calls)
                if response.a2ui_frames:
                    first_surface = self._first_surface_id(response.a2ui_frames)
                    if first_surface:
                        span.set_attribute("a2ui_surface_id", first_surface)
                guardrails = response.output.get("guardrails_triggered")
                if isinstance(guardrails, list) and guardrails:
                    span.set_attribute("guardrail_triggered", str(guardrails[0]))
                return response
            except BrightSmileError as exc:
                span.set_attribute("guardrail_triggered", exc.code.value)
                self.logger.warning(
                    "a2a_task_failed",
                    agent_id=self.agent_id,
                    actor_id=request.auth_context.actor_id,
                    role=request.auth_context.role,
                    guardrail_triggered=exc.code.value,
                    details={
                        "skill_id": request.skill_id,
                        "error_code": exc.code.value,
                        "reason": exc.message,
                    },
                )
                return A2ATaskResponse(
                    task_id=request.task_id,
                    agent_id=self.agent_id,
                    state="failed",
                    error_code=exc.code.value,
                    error_message=exc.message,
                    tool_calls=tool_calls,
                )

    @abstractmethod
    def _execute(
        self,
        request: A2ATaskRequest,
        target_identity: AgentIdentity,
        tool_calls: list[dict[str, Any]],
    ) -> A2ATaskResponse:
        """Execute verified specialist logic and populate tool_calls."""

    def _invoke_tool_with_retry(
        self,
        *,
        tool_name: str,
        fn: Callable[..., dict[str, Any]],
        kwargs: dict[str, Any],
        tool_calls: list[dict[str, Any]],
        max_attempts: int = 2,
    ) -> dict[str, Any]:
        """Invoke a domain tool inside a child OTel span with fail-once timeout retry."""
        scrubbed_args = self.security.pii.redact_mapping(
            {k: v for k, v in kwargs.items() if k not in {"auth_context", "agent_identity"}}
        )
        attempt = 0
        while True:
            attempt += 1
            with self.tracer.start_span(
                f"tool.{tool_name}",
                attributes={
                    "agent_id": self.agent_id,
                    "tool": tool_name,
                    "attempt": attempt,
                },
            ) as span:
                try:
                    intent_rationale = (
                        f"Specialist '{self.agent_id}' executing domain tool "
                        f"'{tool_name}' (attempt {attempt})."
                    )
                    self.logger.log_intended_action(
                        agent_id=self.agent_id,
                        action=f"invoke_tool:{tool_name}",
                        tool_name=tool_name,
                        rationale=intent_rationale,
                        params=scrubbed_args,
                    )
                    self.tracer.record_intended_action(
                        span,
                        agent_id=self.agent_id,
                        action=f"invoke_tool:{tool_name}",
                        tool_name=tool_name,
                        rationale=intent_rationale,
                    )
                    result = fn(**kwargs)
                    tool_calls.append(
                        {
                            "tool": tool_name,
                            "agent_id": self.agent_id,
                            "status": "ok",
                            "attempt": attempt,
                            "args": scrubbed_args,
                        }
                    )
                    return result
                except DomainToolError as exc:
                    if exc.code == DomainErrorCode.ERR_SERVICE_TIMEOUT and attempt < max_attempts:
                        span.set_attribute("guardrail_triggered", exc.code.value)
                        tool_calls.append(
                            {
                                "tool": tool_name,
                                "agent_id": self.agent_id,
                                "status": "retry_timeout",
                                "attempt": attempt,
                                "error_code": exc.code.value,
                                "args": scrubbed_args,
                            }
                        )
                        self.logger.warning(
                            "tool_timeout_retrying",
                            agent_id=self.agent_id,
                            guardrail_triggered=exc.code.value,
                            details={"tool": tool_name, "attempt": attempt},
                        )
                        continue
                    span.set_attribute("guardrail_triggered", exc.code.value)
                    tool_calls.append(
                        {
                            "tool": tool_name,
                            "agent_id": self.agent_id,
                            "status": "error",
                            "attempt": attempt,
                            "error_code": exc.code.value,
                            "args": scrubbed_args,
                        }
                    )
                    raise
                except BrightSmileError as exc:
                    span.set_attribute("guardrail_triggered", exc.code.value)
                    tool_calls.append(
                        {
                            "tool": tool_name,
                            "agent_id": self.agent_id,
                            "status": "error",
                            "attempt": attempt,
                            "error_code": exc.code.value,
                            "args": scrubbed_args,
                        }
                    )
                    raise

    @staticmethod
    def _first_surface_id(frames: list[A2UIFrame]) -> str | None:
        for frame in frames:
            if frame.createSurface is not None:
                return frame.createSurface.surfaceId
            if frame.updateComponents is not None:
                return frame.updateComponents.surfaceId
            if frame.updateDataModel is not None:
                return frame.updateDataModel.surfaceId
        return None
