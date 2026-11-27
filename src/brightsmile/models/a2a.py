"""A2A v1.0 Agent Card, capability extension, and authenticated task models."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from brightsmile.models.a2ui import A2UIFrame
from brightsmile.models.auth import AgentIdentity, AuthContext

A2A_A2UI_EXTENSION_URI = "https://a2ui.org/a2a-extension/a2ui/v1.0"
A2ATaskState = Literal[
    "submitted",
    "working",
    "input-required",
    "completed",
    "failed",
    "canceled",
]


class AgentInterface(BaseModel):
    """A2A v1.0 supported protocol binding interface."""

    url: str = Field(..., min_length=1)
    protocolBinding: str = "JSONRPC"
    protocolVersion: str = "1.0"


class AgentExtension(BaseModel):
    """A2A v1.0 capability extension declaration (e.g., A2UI v1.0)."""

    uri: str = Field(..., min_length=1)
    description: str = ""
    required: bool = False
    params: dict[str, Any] = Field(default_factory=dict)


class AgentCapabilities(BaseModel):
    """A2A v1.0 agent capabilities block."""

    streaming: bool = True
    pushNotifications: bool = False
    extendedAgentCard: bool = False
    extensions: list[AgentExtension] = Field(default_factory=list)


class AgentSkill(BaseModel):
    """A2A v1.0 skill entry advertised by a specialist Agent Card."""

    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    tags: list[str] = Field(default_factory=list)
    examples: list[str] = Field(default_factory=list)


class AgentCard(BaseModel):
    """A2A v1.0 Agent Card exposed by each BrightSmile specialist agent."""

    name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    version: str = "1.0.0"
    supportedInterfaces: list[AgentInterface] = Field(default_factory=list)
    capabilities: AgentCapabilities = Field(default_factory=AgentCapabilities)
    defaultInputModes: list[str] = Field(
        default_factory=lambda: ["application/json", "text/plain"]
    )
    defaultOutputModes: list[str] = Field(default_factory=lambda: ["application/json"])
    skills: list[AgentSkill] = Field(default_factory=list)


class A2ATaskRequest(BaseModel):
    """Authenticated task envelope dispatched from Orchestrator to a Specialist Agent."""

    task_id: str = Field(..., min_length=1)
    skill_id: str = Field(..., min_length=1)
    payload: dict[str, Any] = Field(default_factory=dict)
    session_id: str = Field(..., min_length=1)
    traceparent: str | None = None
    auth_context: AuthContext
    caller_identity: AgentIdentity


class A2ATaskResponse(BaseModel):
    """Structured task result returned by a Specialist Agent to the Orchestrator."""

    task_id: str = Field(..., min_length=1)
    agent_id: str = Field(..., min_length=1)
    state: A2ATaskState
    output: dict[str, Any] = Field(default_factory=dict)
    a2ui_frames: list[A2UIFrame] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None
    pending_confirmation: dict[str, Any] | None = None
