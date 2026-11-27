"""Boundary 3 fail-closed RBAC and least-privilege 17-tool ACL enforcement."""

from __future__ import annotations

import time
from dataclasses import dataclass

from brightsmile.models.auth import (
    AgentIdentity,
    AgentIdentityError,
    AuthContext,
    AuthenticationError,
    AuthorizationError,
    Role,
)
from brightsmile.security.identity import AgentIdentityRegistry


@dataclass(frozen=True)
class ToolACLRule:
    """Least-privilege authorization policy for a single BrightSmile domain tool."""

    tool_name: str
    allowed_agents: tuple[str, ...]
    allowed_roles: tuple[Role, ...]
    require_patient_ownership: bool = False


TOOL_ACL_MATRIX: dict[str, ToolACLRule] = {
    # CalendarToolset (5 tools)
    "list_dentist_schedule": ToolACLRule(
        tool_name="list_dentist_schedule",
        allowed_agents=("scheduling_agent",),
        allowed_roles=("dentist",),
        require_patient_ownership=False,
    ),
    "find_available_slots": ToolACLRule(
        tool_name="find_available_slots",
        allowed_agents=("scheduling_agent",),
        allowed_roles=("patient", "dentist"),
        require_patient_ownership=False,
    ),
    "book_appointment": ToolACLRule(
        tool_name="book_appointment",
        allowed_agents=("scheduling_agent",),
        allowed_roles=("patient", "dentist"),
        require_patient_ownership=True,
    ),
    "reschedule_appointment": ToolACLRule(
        tool_name="reschedule_appointment",
        allowed_agents=("scheduling_agent",),
        allowed_roles=("patient", "dentist"),
        require_patient_ownership=True,
    ),
    "cancel_appointment": ToolACLRule(
        tool_name="cancel_appointment",
        allowed_agents=("scheduling_agent",),
        allowed_roles=("patient", "dentist"),
        require_patient_ownership=True,
    ),
    # ClinicalKBToolset (4 tools)
    "get_patient_chart": ToolACLRule(
        tool_name="get_patient_chart",
        allowed_agents=("clinical_planner_agent",),
        allowed_roles=("patient", "dentist"),
        require_patient_ownership=True,
    ),
    "search_handbook": ToolACLRule(
        tool_name="search_handbook",
        allowed_agents=("clinical_planner_agent",),
        allowed_roles=("patient", "dentist"),
        require_patient_ownership=False,
    ),
    "draft_treatment_plan": ToolACLRule(
        tool_name="draft_treatment_plan",
        allowed_agents=("clinical_planner_agent",),
        allowed_roles=("patient", "dentist"),
        require_patient_ownership=True,
    ),
    "finalize_treatment_plan": ToolACLRule(
        tool_name="finalize_treatment_plan",
        allowed_agents=("clinical_planner_agent",),
        allowed_roles=("dentist",),
        require_patient_ownership=False,
    ),
    # BillingToolset (4 tools)
    "get_procedure_catalog": ToolACLRule(
        tool_name="get_procedure_catalog",
        allowed_agents=("insurance_quote_agent",),
        allowed_roles=("patient", "dentist"),
        require_patient_ownership=False,
    ),
    "get_insurance_policy": ToolACLRule(
        tool_name="get_insurance_policy",
        allowed_agents=("insurance_quote_agent",),
        allowed_roles=("patient", "dentist"),
        require_patient_ownership=True,
    ),
    "calculate_quote": ToolACLRule(
        tool_name="calculate_quote",
        allowed_agents=("insurance_quote_agent",),
        allowed_roles=("patient", "dentist"),
        require_patient_ownership=True,
    ),
    "save_quote_snapshot": ToolACLRule(
        tool_name="save_quote_snapshot",
        allowed_agents=("insurance_quote_agent",),
        allowed_roles=("patient", "dentist"),
        require_patient_ownership=True,
    ),
    # MessagingToolset (4 tools)
    "schedule_followup": ToolACLRule(
        tool_name="schedule_followup",
        allowed_agents=("followup_care_agent",),
        allowed_roles=("patient", "dentist"),
        require_patient_ownership=True,
    ),
    "dispatch_approved_message": ToolACLRule(
        tool_name="dispatch_approved_message",
        allowed_agents=("followup_care_agent",),
        allowed_roles=("dentist",),
        require_patient_ownership=False,
    ),
    "list_patient_messages": ToolACLRule(
        tool_name="list_patient_messages",
        allowed_agents=("followup_care_agent",),
        allowed_roles=("patient", "dentist"),
        require_patient_ownership=True,
    ),
    "cancel_followup": ToolACLRule(
        tool_name="cancel_followup",
        allowed_agents=("followup_care_agent",),
        allowed_roles=("patient", "dentist"),
        require_patient_ownership=True,
    ),
}


class RBACAuthorizer:
    """Enforces fail-closed RBAC, agent least-privilege, and patient ownership."""

    def __init__(
        self,
        identity_registry: AgentIdentityRegistry | None = None,
        acl_matrix: dict[str, ToolACLRule] | None = None,
    ) -> None:
        self._identity_registry: AgentIdentityRegistry = (
            identity_registry if identity_registry is not None else AgentIdentityRegistry()
        )
        self._acl_matrix: dict[str, ToolACLRule] = dict(acl_matrix or TOOL_ACL_MATRIX)

    def authorize_tool(
        self,
        auth: AuthContext | None,
        agent: AgentIdentity | None,
        tool_name: str,
        target_patient_id: str | None = None,
    ) -> None:
        """Authorize a tool invocation or raise a structured BrightSmileError.

        Matches ``BaseDomainToolset``'s ``AuthorizeHook`` signature directly.
        """
        # 1. Authenticated user context check
        if auth is None:
            raise AuthenticationError(
                "Missing authenticated user context.",
                {"tool_name": tool_name},
            )
        if auth.expires_at <= int(time.time()):
            raise AuthenticationError(
                "Authenticated user context has expired.",
                {"tool_name": tool_name, "actor_id": auth.actor_id},
            )

        # 2. Cryptographic agent identity check
        if agent is None:
            raise AgentIdentityError(
                "Missing agent identity.",
                {"tool_name": tool_name},
            )
        self._identity_registry.verify_identity(agent)

        # 3. Fail-closed tool ACL lookup
        rule = self._acl_matrix.get(tool_name)
        if rule is None:
            raise AuthorizationError(
                f"Tool '{tool_name}' is not registered in the RBAC ACL matrix.",
                {"tool_name": tool_name},
            )

        # 4. Agent least-privilege check
        if agent.agent_id not in rule.allowed_agents or tool_name not in agent.allowed_tools:
            raise AuthorizationError(
                f"Agent '{agent.agent_id}' is not permitted to invoke tool '{tool_name}'.",
                {"agent_id": agent.agent_id, "tool_name": tool_name},
            )

        # 5. Role isolation check
        if auth.role not in rule.allowed_roles or auth.role not in agent.role_scope:
            raise AuthorizationError(
                f"Role '{auth.role}' is not permitted to invoke tool '{tool_name}'.",
                {"role": auth.role, "actor_id": auth.actor_id, "tool_name": tool_name},
            )

        # 6. Strict patient ownership check (fail-closed)
        if (
            rule.require_patient_ownership
            and auth.role == "patient"
            and (not target_patient_id or target_patient_id != auth.actor_id)
        ):
            raise AuthorizationError(
                f"Patient '{auth.actor_id}' is not authorized to access patient '{target_patient_id}'.",
                {
                    "actor_id": auth.actor_id,
                    "target_patient_id": target_patient_id,
                    "tool_name": tool_name,
                },
            )
