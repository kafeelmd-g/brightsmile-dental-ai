"""Public exports for BrightSmile authentication, agent identity, RBAC, and compliance."""

from __future__ import annotations

from brightsmile.security.auth import AuthTokenService
from brightsmile.security.guardrails import (
    EmergencyRedFlagDetector,
    RedFlagResult,
    SecurityGuardrailSuite,
)
from brightsmile.security.identity import (
    DEFAULT_AGENT_SPECS,
    AgentIdentityRegistry,
    AgentSpec,
)
from brightsmile.security.injection import AllergySafetyGuard, PromptInjectionGuard
from brightsmile.security.pii import PIIRedactor
from brightsmile.security.rbac import TOOL_ACL_MATRIX, RBACAuthorizer, ToolACLRule

__all__ = [
    "DEFAULT_AGENT_SPECS",
    "TOOL_ACL_MATRIX",
    "AgentIdentityRegistry",
    "AgentSpec",
    "AllergySafetyGuard",
    "AuthTokenService",
    "EmergencyRedFlagDetector",
    "PIIRedactor",
    "PromptInjectionGuard",
    "RBACAuthorizer",
    "RedFlagResult",
    "SecurityGuardrailSuite",
    "ToolACLRule",
]
