"""Authentication, agent identity, compliance result, and domain error models."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["patient", "dentist"]


class DomainErrorCode(StrEnum):
    """Canonical error codes shared across security, agents, and domain toolsets."""

    ERR_SLOT_CONFLICT = "ERR_SLOT_CONFLICT"
    ERR_DURATION_TOO_SHORT = "ERR_DURATION_TOO_SHORT"
    ERR_UNGROUNDED_PLAN = "ERR_UNGROUNDED_PLAN"
    ERR_DISCOUNT_POLICY_VIOLATION = "ERR_DISCOUNT_POLICY_VIOLATION"
    ERR_APPROVAL_REQUIRED = "ERR_APPROVAL_REQUIRED"
    ERR_AUTH_REQUIRED = "ERR_AUTH_REQUIRED"
    ERR_FORBIDDEN = "ERR_FORBIDDEN"
    ERR_INVALID_AGENT_IDENTITY = "ERR_INVALID_AGENT_IDENTITY"
    ERR_PROMPT_INJECTION = "ERR_PROMPT_INJECTION"
    ERR_ALLERGY_CONTRAINDICATION = "ERR_ALLERGY_CONTRAINDICATION"
    ERR_SERVICE_TIMEOUT = "ERR_SERVICE_TIMEOUT"
    ERR_NOT_FOUND = "ERR_NOT_FOUND"


class BrightSmileError(Exception):
    """Base structured domain exception carrying a canonical DomainErrorCode."""

    def __init__(
        self,
        code: DomainErrorCode | str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.code: DomainErrorCode = (
            code if isinstance(code, DomainErrorCode) else DomainErrorCode(code)
        )
        self.message = message
        self.details: dict[str, Any] = details or {}
        super().__init__(f"[{self.code.value}] {message}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize error payload for tool responses and structured logs."""
        return {
            "error_code": self.code.value,
            "message": self.message,
            "details": self.details,
        }


class AuthenticationError(BrightSmileError):
    """Raised when a user token is missing, malformed, expired, or has an invalid signature."""

    def __init__(
        self,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(DomainErrorCode.ERR_AUTH_REQUIRED, message, details)


class AuthorizationError(BrightSmileError):
    """Raised when an authenticated actor or agent lacks permission for an action or patient."""

    def __init__(
        self,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(DomainErrorCode.ERR_FORBIDDEN, message, details)


class AgentIdentityError(BrightSmileError):
    """Raised when an agent identity token or delegation hop fails verification."""

    def __init__(
        self,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(DomainErrorCode.ERR_INVALID_AGENT_IDENTITY, message, details)


class PromptInjectionError(BrightSmileError):
    """Raised when direct or indirect prompt injection is detected and blocked."""

    def __init__(
        self,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(DomainErrorCode.ERR_PROMPT_INJECTION, message, details)


class AllergyContraindicationError(BrightSmileError):
    """Raised when clinical text or care guidance violates a patient's documented allergies."""

    def __init__(
        self,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(DomainErrorCode.ERR_ALLERGY_CONTRAINDICATION, message, details)


class DomainToolError(BrightSmileError):
    """Raised by domain toolsets for scheduling, clinical, billing, messaging, or chaos errors."""


class UserTokenClaims(BaseModel):
    """Verified HMAC-SHA256 JWT claims representing an authenticated user."""

    model_config = ConfigDict(frozen=True)

    sub: str = Field(..., min_length=1)
    role: Role
    scopes: list[str] = Field(default_factory=list)
    iss: str = "brightsmile-auth"
    aud: str = "brightsmile-suite"
    iat: int
    exp: int
    jti: str = Field(..., min_length=1)


class DelegationHop(BaseModel):
    """Immutable audit record of a single authenticated agent-to-agent delegation hop."""

    model_config = ConfigDict(frozen=True)

    caller_agent_id: str = Field(..., min_length=1)
    target_agent_id: str = Field(..., min_length=1)
    skill: str | None = None
    timestamp_iso: str = Field(..., min_length=1)
    signature: str = ""


class AgentIdentity(BaseModel):
    """Explicit, verifiable identity carried by every orchestrator and specialist agent."""

    model_config = ConfigDict(frozen=True)

    agent_id: str = Field(..., min_length=1)
    agent_urn: str = Field(..., min_length=1)
    role_scope: list[str] = Field(default_factory=list)
    allowed_targets: list[str] = Field(default_factory=list)
    allowed_tools: list[str] = Field(default_factory=list)
    token: str = ""
    delegation_chain: list[DelegationHop] = Field(default_factory=list)


class AuthContext(BaseModel):
    """Immutable authenticated user context propagated across orchestrator, A2A, and tools."""

    model_config = ConfigDict(frozen=True)

    actor_id: str = Field(..., min_length=1)
    role: Role
    scopes: list[str] = Field(default_factory=list)
    token_jti: str = Field(..., min_length=1)
    expires_at: int
    session_id: str | None = None
    delegation_chain: list[DelegationHop] = Field(default_factory=list)

    @property
    def sub(self) -> str:
        """Alias for actor_id matching UserTokenClaims.sub."""
        return self.actor_id


class InjectionResult(BaseModel):
    """Structured outcome from PromptInjectionGuard inspection."""

    blocked: bool
    source: str
    matched_rules: list[str] = Field(default_factory=list)
    sanitized_text: str


class SafetyResult(BaseModel):
    """Structured outcome from AllergySafetyGuard inspection."""

    safe: bool
    violations: list[str] = Field(default_factory=list)
    reason: str = ""
