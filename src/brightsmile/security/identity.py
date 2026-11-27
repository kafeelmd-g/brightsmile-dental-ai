"""Boundary 2 explicit agent identity issuance, verification, and delegation chains."""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import ClassVar

from brightsmile.config import Settings
from brightsmile.models.auth import (
    AgentIdentity,
    AgentIdentityError,
    DelegationHop,
)


@dataclass(frozen=True)
class AgentSpec:
    """Declarative specification for a registered BrightSmile agent."""

    agent_id: str
    agent_urn: str
    role_scope: tuple[str, ...]
    allowed_targets: tuple[str, ...]
    allowed_skills: tuple[str, ...]
    allowed_tools: tuple[str, ...]


DEFAULT_AGENT_SPECS: dict[str, AgentSpec] = {
    "orchestrator": AgentSpec(
        agent_id="orchestrator",
        agent_urn="urn:brightsmile:agent:orchestrator",
        role_scope=("patient", "dentist"),
        allowed_targets=(
            "scheduling_agent",
            "clinical_planner_agent",
            "insurance_quote_agent",
            "followup_care_agent",
        ),
        allowed_skills=(),
        allowed_tools=(),
    ),
    "scheduling_agent": AgentSpec(
        agent_id="scheduling_agent",
        agent_urn="urn:brightsmile:agent:scheduling_agent",
        role_scope=("patient", "dentist"),
        allowed_targets=(),
        allowed_skills=("discover-and-book-slot", "dentist-daily-huddle"),
        allowed_tools=(
            "list_dentist_schedule",
            "find_available_slots",
            "book_appointment",
            "reschedule_appointment",
            "cancel_appointment",
        ),
    ),
    "clinical_planner_agent": AgentSpec(
        agent_id="clinical_planner_agent",
        agent_urn="urn:brightsmile:agent:clinical_planner_agent",
        role_scope=("patient", "dentist"),
        allowed_targets=(),
        allowed_skills=("draft-handbook-treatment-plan", "finalize-approved-plan"),
        allowed_tools=(
            "get_patient_chart",
            "search_handbook",
            "draft_treatment_plan",
            "finalize_treatment_plan",
        ),
    ),
    "insurance_quote_agent": AgentSpec(
        agent_id="insurance_quote_agent",
        agent_urn="urn:brightsmile:agent:insurance_quote_agent",
        role_scope=("patient", "dentist"),
        allowed_targets=(),
        allowed_skills=("generate-itemized-quote",),
        allowed_tools=(
            "get_procedure_catalog",
            "get_insurance_policy",
            "calculate_quote",
            "save_quote_snapshot",
        ),
    ),
    "followup_care_agent": AgentSpec(
        agent_id="followup_care_agent",
        agent_urn="urn:brightsmile:agent:followup_care_agent",
        role_scope=("patient", "dentist"),
        allowed_targets=(),
        allowed_skills=("schedule-patient-followups",),
        allowed_tools=(
            "schedule_followup",
            "dispatch_approved_message",
            "list_patient_messages",
            "cancel_followup",
        ),
    ),
}


class AgentIdentityRegistry:
    """Issues and cryptographically verifies AgentIdentity tokens and delegation hops."""

    MAX_DELEGATION_DEPTH = 4

    def __init__(
        self,
        secret: str | None = None,
        *,
        settings: Settings | None = None,
        specs: dict[str, AgentSpec] | None = None,
    ) -> None:
        resolved_secret = (
            secret
            if secret is not None
            else (
                settings.auth_secret
                if settings is not None
                else Settings(_env_file=None).auth_secret
            )
        )
        if not isinstance(resolved_secret, str) or not resolved_secret.strip():
            raise ValueError("identity secret must be a non-empty string")
        self._secret_bytes = resolved_secret.encode("utf-8")
        self._specs: dict[str, AgentSpec] = dict(specs or DEFAULT_AGENT_SPECS)

    @property
    def registered_agents(self) -> tuple[str, ...]:
        """Return all registered agent identifiers."""
        return tuple(self._specs.keys())

    _AGENT_ID_ALIASES: ClassVar[dict[str, str]] = {
        "clinic_concierge_orchestrator": "orchestrator",
    }

    def get_spec(self, agent_id: str) -> AgentSpec:
        """Return the registered AgentSpec or raise AgentIdentityError."""
        canonical_id = self._AGENT_ID_ALIASES.get(agent_id, agent_id)
        spec = self._specs.get(canonical_id)
        if spec is None:
            raise AgentIdentityError(
                f"Unregistered agent identity: '{agent_id}'.",
                {"agent_id": agent_id},
            )
        return spec

    def issue_identity(
        self,
        agent_id: str,
        delegation_chain: list[DelegationHop] | None = None,
    ) -> AgentIdentity:
        """Issue a signed AgentIdentity for a registered agent."""
        spec = self.get_spec(agent_id)
        chain = list(delegation_chain or [])
        if chain:
            self._verify_delegation_chain(chain, expected_terminal_agent=spec.agent_id)

        token = self._sign_identity_payload(
            agent_id=spec.agent_id,
            agent_urn=spec.agent_urn,
            role_scope=list(spec.role_scope),
            allowed_targets=list(spec.allowed_targets),
            allowed_tools=list(spec.allowed_tools),
        )
        return AgentIdentity(
            agent_id=spec.agent_id,
            agent_urn=spec.agent_urn,
            role_scope=list(spec.role_scope),
            allowed_targets=list(spec.allowed_targets),
            allowed_tools=list(spec.allowed_tools),
            token=token,
            delegation_chain=chain,
        )

    def verify_identity(self, identity: AgentIdentity | None) -> AgentIdentity:
        """Verify an AgentIdentity's registration, claims, signature, and delegation chain."""
        if identity is None:
            raise AgentIdentityError(
                "Missing agent identity.",
                {"reason": "missing_identity"},
            )

        spec = self.get_spec(identity.agent_id)

        if identity.agent_urn != spec.agent_urn:
            raise AgentIdentityError(
                f"Agent URN mismatch for '{identity.agent_id}'.",
                {"agent_id": identity.agent_id, "agent_urn": identity.agent_urn},
            )
        if tuple(identity.role_scope) != spec.role_scope:
            raise AgentIdentityError(
                f"Agent role_scope tampered for '{identity.agent_id}'.",
                {"agent_id": identity.agent_id},
            )
        if tuple(identity.allowed_targets) != spec.allowed_targets:
            raise AgentIdentityError(
                f"Agent allowed_targets tampered for '{identity.agent_id}'.",
                {"agent_id": identity.agent_id},
            )
        if tuple(identity.allowed_tools) != spec.allowed_tools:
            raise AgentIdentityError(
                f"Agent allowed_tools tampered for '{identity.agent_id}'.",
                {"agent_id": identity.agent_id},
            )

        expected_token = self._sign_identity_payload(
            agent_id=identity.agent_id,
            agent_urn=identity.agent_urn,
            role_scope=list(identity.role_scope),
            allowed_targets=list(identity.allowed_targets),
            allowed_tools=list(identity.allowed_tools),
        )
        if not identity.token or not hmac.compare_digest(identity.token, expected_token):
            raise AgentIdentityError(
                f"Invalid or forged agent identity token for '{identity.agent_id}'.",
                {"agent_id": identity.agent_id, "reason": "invalid_signature"},
            )

        if identity.delegation_chain:
            self._verify_delegation_chain(
                identity.delegation_chain,
                expected_terminal_agent=identity.agent_id,
            )

        return identity

    def verify_hop(
        self,
        caller: AgentIdentity | None,
        target_agent_id: str,
        skill: str | None = None,
    ) -> None:
        """Verify that caller is authorized to delegate a request to target_agent_id."""
        verified_caller = self.verify_identity(caller)

        if verified_caller.agent_id == target_agent_id:
            raise AgentIdentityError(
                f"Self-delegation is forbidden for agent '{verified_caller.agent_id}'.",
                {"caller_agent_id": verified_caller.agent_id, "target_agent_id": target_agent_id},
            )

        target_spec = self.get_spec(target_agent_id)

        if target_agent_id not in verified_caller.allowed_targets:
            raise AgentIdentityError(
                f"Agent '{verified_caller.agent_id}' is not permitted to invoke '{target_agent_id}'.",
                {"caller_agent_id": verified_caller.agent_id, "target_agent_id": target_agent_id},
            )

        if skill is not None and skill not in target_spec.allowed_skills:
            raise AgentIdentityError(
                f"Skill '{skill}' is not permitted on target agent '{target_agent_id}'.",
                {"target_agent_id": target_agent_id, "skill": skill},
            )

        if len(verified_caller.delegation_chain) >= self.MAX_DELEGATION_DEPTH:
            raise AgentIdentityError(
                "Maximum agent delegation depth exceeded.",
                {"depth": len(verified_caller.delegation_chain)},
            )

        visited = {hop.caller_agent_id for hop in verified_caller.delegation_chain}
        visited.add(verified_caller.agent_id)
        if target_agent_id in visited:
            raise AgentIdentityError(
                f"Delegation cycle detected targeting '{target_agent_id}'.",
                {"target_agent_id": target_agent_id},
            )

    def delegate(
        self,
        caller: AgentIdentity,
        target_agent_id: str,
        skill: str | None = None,
    ) -> AgentIdentity:
        """Verify an A2A hop and return a signed target AgentIdentity with appended hop."""
        self.verify_hop(caller, target_agent_id, skill=skill)
        timestamp_iso = datetime.now(UTC).isoformat(timespec="seconds")
        signature = self._sign_hop(
            caller_agent_id=caller.agent_id,
            target_agent_id=target_agent_id,
            skill=skill,
            timestamp_iso=timestamp_iso,
        )
        hop = DelegationHop(
            caller_agent_id=caller.agent_id,
            target_agent_id=target_agent_id,
            skill=skill,
            timestamp_iso=timestamp_iso,
            signature=signature,
        )
        return self.issue_identity(
            target_agent_id,
            delegation_chain=[*caller.delegation_chain, hop],
        )

    def _verify_delegation_chain(
        self,
        chain: list[DelegationHop],
        *,
        expected_terminal_agent: str,
    ) -> None:
        if len(chain) > self.MAX_DELEGATION_DEPTH:
            raise AgentIdentityError(
                "Delegation chain exceeds maximum allowed depth.",
                {"depth": len(chain)},
            )

        seen_callers: set[str] = set()
        for idx, hop in enumerate(chain):
            caller_spec = self.get_spec(hop.caller_agent_id)
            target_spec = self.get_spec(hop.target_agent_id)

            if hop.caller_agent_id == hop.target_agent_id:
                raise AgentIdentityError(
                    "Delegation chain contains a self-delegation hop.",
                    {"hop_index": idx, "agent_id": hop.caller_agent_id},
                )
            if hop.target_agent_id not in caller_spec.allowed_targets:
                raise AgentIdentityError(
                    f"Unauthorized hop from '{hop.caller_agent_id}' to '{hop.target_agent_id}'.",
                    {"hop_index": idx},
                )
            if hop.skill is not None and hop.skill not in target_spec.allowed_skills:
                raise AgentIdentityError(
                    f"Unauthorized skill '{hop.skill}' in delegation hop.",
                    {"hop_index": idx, "skill": hop.skill},
                )

            expected_sig = self._sign_hop(
                caller_agent_id=hop.caller_agent_id,
                target_agent_id=hop.target_agent_id,
                skill=hop.skill,
                timestamp_iso=hop.timestamp_iso,
            )
            if not hop.signature or not hmac.compare_digest(hop.signature, expected_sig):
                raise AgentIdentityError(
                    f"Invalid delegation hop signature at index {idx}.",
                    {"hop_index": idx, "reason": "invalid_hop_signature"},
                )

            if idx > 0 and chain[idx - 1].target_agent_id != hop.caller_agent_id:
                raise AgentIdentityError(
                    "Delegation chain is not contiguous.",
                    {"hop_index": idx},
                )

            if hop.caller_agent_id in seen_callers or hop.target_agent_id in seen_callers:
                raise AgentIdentityError(
                    "Delegation chain contains a cycle.",
                    {"hop_index": idx},
                )
            seen_callers.add(hop.caller_agent_id)

        if chain[-1].target_agent_id != expected_terminal_agent:
            raise AgentIdentityError(
                "Delegation chain terminal agent does not match identity.",
                {
                    "expected": expected_terminal_agent,
                    "actual": chain[-1].target_agent_id,
                },
            )

    def _sign_identity_payload(
        self,
        *,
        agent_id: str,
        agent_urn: str,
        role_scope: list[str],
        allowed_targets: list[str],
        allowed_tools: list[str],
    ) -> str:
        canonical = json.dumps(
            {
                "agent_id": agent_id,
                "agent_urn": agent_urn,
                "role_scope": role_scope,
                "allowed_targets": allowed_targets,
                "allowed_tools": allowed_tools,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hmac.new(
            self._secret_bytes,
            f"agent-id:{canonical}".encode(),
            hashlib.sha256,
        ).hexdigest()

    def _sign_hop(
        self,
        *,
        caller_agent_id: str,
        target_agent_id: str,
        skill: str | None,
        timestamp_iso: str,
    ) -> str:
        payload = (
            f"delegation-hop:{caller_agent_id}|{target_agent_id}|{skill or ''}|{timestamp_iso}"
        )
        return hmac.new(
            self._secret_bytes,
            payload.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
