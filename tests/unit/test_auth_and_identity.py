"""Unit and live M1-toolset integration tests for Boundary 1-3 Auth, Identity, and RBAC."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import jwt
import pytest

from brightsmile.config import Settings
from brightsmile.models import (
    AgentIdentity,
    AgentIdentityError,
    AuthContext,
    AuthenticationError,
    AuthorizationError,
    DelegationHop,
    DomainErrorCode,
    DomainToolError,
)
from brightsmile.security import (
    TOOL_ACL_MATRIX,
    AgentIdentityRegistry,
    AuthTokenService,
    RBACAuthorizer,
)
from brightsmile.storage import ClinicSeeder, ClinicStorageBundle, HandbookRAGService
from brightsmile.tools import (
    BillingToolset,
    CalendarToolset,
    ClinicalKBToolset,
    MessagingToolset,
)


class TestAuthTokenService:
    """Tests for Boundary 1 JWT issuance/verification and single-use HMAC approvals."""

    def test_issue_and_verify_patient_and_dentist_tokens(self) -> None:
        service = AuthTokenService(settings=Settings(_env_file=None))

        patient_token = service.issue_user_token(
            sub="pat_maya",
            role="patient",
            scopes=["appointments:write", "quotes:read"],
            ttl_seconds=600,
        )
        patient_ctx = service.verify_user_token(patient_token, session_id="sess_01")
        assert patient_ctx.actor_id == "pat_maya"
        assert patient_ctx.role == "patient"
        assert patient_ctx.scopes == ["appointments:write", "quotes:read"]
        assert patient_ctx.session_id == "sess_01"
        assert patient_ctx.token_jti.startswith("jti_")
        assert patient_ctx.expires_at > int(time.time())

        # Bearer prefix is accepted transparently
        dentist_token = service.issue_user_token(sub="doc_nair", role="dentist")
        dentist_ctx = service.verify_user_token(f"Bearer {dentist_token}")
        assert dentist_ctx.actor_id == "doc_nair"
        assert dentist_ctx.role == "dentist"

    @pytest.mark.parametrize("bad_token", [None, "", "   ", "Bearer   ", "not-a-jwt"])
    def test_reject_missing_or_malformed_tokens(self, bad_token: str | None) -> None:
        service = AuthTokenService()
        with pytest.raises(AuthenticationError) as exc_info:
            service.verify_user_token(bad_token)
        assert exc_info.value.code == DomainErrorCode.ERR_AUTH_REQUIRED

    def test_reject_expired_tampered_wrong_secret_alg_none_and_revoked(self) -> None:
        service = AuthTokenService(secret="synthetic-test-secret-with-32-plus-bytes-len")
        other_service = AuthTokenService(secret="different-synthetic-secret-with-32-plus-bytes")

        # Expired token
        expired = service.issue_user_token(sub="pat_maya", role="patient", ttl_seconds=-10)
        with pytest.raises(AuthenticationError) as exc_info:
            service.verify_user_token(expired)
        assert exc_info.value.code == DomainErrorCode.ERR_AUTH_REQUIRED

        # Wrong secret
        wrong_secret_tok = other_service.issue_user_token(sub="pat_maya", role="patient")
        with pytest.raises(AuthenticationError):
            service.verify_user_token(wrong_secret_tok)

        # Wrong issuer / audience
        wrong_iss = AuthTokenService(
            secret="synthetic-test-secret-with-32-plus-bytes-len",
            issuer="untrusted-issuer",
        ).issue_user_token(sub="pat_maya", role="patient")
        with pytest.raises(AuthenticationError):
            service.verify_user_token(wrong_iss)

        # Unsigned alg: "none" token
        now = int(time.time())
        unsigned = jwt.encode(
            {
                "sub": "doc_nair",
                "role": "dentist",
                "scopes": [],
                "iss": "brightsmile-auth",
                "aud": "brightsmile-suite",
                "iat": now,
                "exp": now + 300,
                "jti": "jti_unsigned",
            },
            key="",
            algorithm="none",
        )
        with pytest.raises(AuthenticationError):
            service.verify_user_token(unsigned)

        # Tampered signature
        valid_tok = service.issue_user_token(sub="pat_elena", role="patient")
        tampered_tok = f"{valid_tok[:-4]}xxxx"
        with pytest.raises(AuthenticationError):
            service.verify_user_token(tampered_tok)

        # Revoked token
        ctx = service.verify_user_token(valid_tok)
        service.revoke_token(ctx.token_jti)
        with pytest.raises(AuthenticationError) as rev_exc:
            service.verify_user_token(valid_tok)
        assert rev_exc.value.details.get("reason") == "revoked"

    def test_single_use_hmac_approval_tokens(self) -> None:
        service = AuthTokenService()
        approval_id = service.mint_approval_token(plan_id="pl_1001", dentist_id="doc_nair")
        assert approval_id.startswith("appr_")

        # Wrong plan or wrong dentist fails without consuming the token
        assert service.verify_approval_token(approval_id, "pl_9999", "doc_nair") is False
        assert service.verify_approval_token(approval_id, "pl_1001", "doc_okafor") is False
        assert service.verify_approval_token("appr_forged_token", "pl_1001", "doc_nair") is False

        # Valid verification succeeds once, then replay is rejected
        assert service.verify_approval_token(approval_id, "pl_1001", "doc_nair") is True
        assert service.verify_approval_token(approval_id, "pl_1001", "doc_nair") is False

        # Expired approval token is rejected
        expired_approval = service.mint_approval_token(
            plan_id="pl_1002",
            dentist_id="doc_nair",
            ttl_seconds=-5,
        )
        assert service.verify_approval_token(expired_approval, "pl_1002", "doc_nair") is False

    def test_approval_token_zero_ttl_delimiter_collision_and_thread_safety(self) -> None:
        service = AuthTokenService()

        # Boundary: ttl_seconds=0 (expires_at == now) is rejected consistently with JWT/RBAC
        zero_ttl = service.mint_approval_token("pl_zero", "doc_nair", ttl_seconds=0)
        assert service.verify_approval_token(zero_ttl, "pl_zero", "doc_nair") is False

        # Canonical JSON prevents pipe-delimiter collision between plan_id and dentist_id
        pipe_token = service.mint_approval_token("pl_1|doc_a", "doc_b")
        assert service.verify_approval_token(pipe_token, "pl_1", "doc_a|doc_b") is False
        assert service.verify_approval_token(pipe_token, "pl_1|doc_a", "doc_b") is True

        # Single-use lock prevents concurrent replay across threads
        concurrent_token = service.mint_approval_token("pl_race", "doc_nair")
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(
                pool.map(
                    lambda _: service.verify_approval_token(
                        concurrent_token,
                        "pl_race",
                        "doc_nair",
                    ),
                    range(8),
                )
            )
        assert results.count(True) == 1
        assert results.count(False) == 7


class TestAgentIdentityRegistry:
    """Tests for Boundary 2 explicit agent identity signing and A2A delegation chains."""

    def test_issue_and_verify_all_five_agents(self) -> None:
        registry = AgentIdentityRegistry()
        assert set(registry.registered_agents) == {
            "orchestrator",
            "scheduling_agent",
            "clinical_planner_agent",
            "insurance_quote_agent",
            "followup_care_agent",
        }
        for agent_id in registry.registered_agents:
            identity = registry.issue_identity(agent_id)
            verified = registry.verify_identity(identity)
            assert verified.agent_id == agent_id
            assert verified.agent_urn == f"urn:brightsmile:agent:{agent_id}"
            assert verified.token

    def test_reject_forged_escalated_and_unregistered_identities(self) -> None:
        registry = AgentIdentityRegistry()

        with pytest.raises(AgentIdentityError) as exc_info:
            registry.issue_identity("rogue_agent")
        assert exc_info.value.code == DomainErrorCode.ERR_INVALID_AGENT_IDENTITY

        with pytest.raises(AgentIdentityError):
            registry.verify_identity(None)

        sched = registry.issue_identity("scheduling_agent")

        # Forged signature
        forged = sched.model_copy(update={"token": "0" * 64})
        with pytest.raises(AgentIdentityError):
            registry.verify_identity(forged)

        # Escalated allowed_tools
        escalated = sched.model_copy(
            update={"allowed_tools": [*sched.allowed_tools, "finalize_treatment_plan"]}
        )
        with pytest.raises(AgentIdentityError):
            registry.verify_identity(escalated)

        # Forged DelegationHop signature
        bad_hop = DelegationHop(
            caller_agent_id="orchestrator",
            target_agent_id="scheduling_agent",
            skill="discover-and-book-slot",
            timestamp_iso="2026-12-03T10:00:00+00:00",
            signature="forged-signature",
        )
        with_bad_hop = sched.model_copy(update={"delegation_chain": [bad_hop]})
        with pytest.raises(AgentIdentityError):
            registry.verify_identity(with_bad_hop)

    def test_verify_hop_and_delegate_chain(self) -> None:
        registry = AgentIdentityRegistry()
        orchestrator = registry.issue_identity("orchestrator")

        # Valid orchestrator -> specialist delegations
        valid_hops = [
            ("scheduling_agent", "discover-and-book-slot"),
            ("clinical_planner_agent", "draft-handbook-treatment-plan"),
            ("insurance_quote_agent", "generate-itemized-quote"),
            ("followup_care_agent", "schedule-patient-followups"),
        ]
        for target_id, skill in valid_hops:
            delegated = registry.delegate(orchestrator, target_id, skill=skill)
            assert delegated.agent_id == target_id
            assert len(delegated.delegation_chain) == 1
            assert delegated.delegation_chain[0].caller_agent_id == "orchestrator"
            assert delegated.delegation_chain[0].target_agent_id == target_id
            assert delegated.delegation_chain[0].skill == skill
            registry.verify_identity(delegated)

        # Specialist -> specialist lateral hop is rejected
        sched = registry.delegate(orchestrator, "scheduling_agent", skill="discover-and-book-slot")
        with pytest.raises(AgentIdentityError):
            registry.verify_hop(
                sched, "clinical_planner_agent", skill="draft-handbook-treatment-plan"
            )

        # Invalid skill on valid target is rejected
        with pytest.raises(AgentIdentityError):
            registry.verify_hop(orchestrator, "scheduling_agent", skill="generate-itemized-quote")

        # Self-delegation is rejected
        with pytest.raises(AgentIdentityError):
            registry.verify_hop(orchestrator, "orchestrator")


class TestRBACAuthorizerAndM1ToolsetWiring:
    """Tests for Boundary 3 17-tool ACL matrix and live integration with all 4 M1 toolsets."""

    @pytest.fixture()
    def secured_clinic(
        self,
        tmp_path: Path,
    ) -> dict[str, Any]:
        storage = ClinicStorageBundle(tmp_path)
        ClinicSeeder(seed=42).seed_all(storage)
        rag = HandbookRAGService(Path("data/handbook"))

        auth = AuthTokenService()
        registry = AgentIdentityRegistry()
        rbac = RBACAuthorizer(identity_registry=registry)

        active_context: dict[str, Any] = {"auth": None, "agent": None}

        def context_provider() -> tuple[AuthContext | None, AgentIdentity | None]:
            return active_context["auth"], active_context["agent"]

        cal = CalendarToolset(
            storage.calendar,
            storage.billing,
            authorize_hook=rbac.authorize_tool,
            context_provider=context_provider,
        )
        clin = ClinicalKBToolset(
            storage.clinical,
            rag,
            authorize_hook=rbac.authorize_tool,
            context_provider=context_provider,
            approval_verifier=auth.verify_approval_token,
        )
        bill = BillingToolset(
            storage.billing,
            authorize_hook=rbac.authorize_tool,
            context_provider=context_provider,
        )
        msg = MessagingToolset(
            storage.messaging,
            authorize_hook=rbac.authorize_tool,
            context_provider=context_provider,
            approval_verifier=auth.verify_approval_token,
        )

        yield {
            "storage": storage,
            "auth": auth,
            "registry": registry,
            "rbac": rbac,
            "active_context": active_context,
            "cal": cal,
            "clin": clin,
            "bill": bill,
            "msg": msg,
        }
        storage.close()

    def test_acl_matrix_matches_all_17_m1_adk_tools(self, secured_clinic: dict[str, Any]) -> None:
        tool_names = set()
        for key in ("cal", "clin", "bill", "msg"):
            for fn_tool in secured_clinic[key].as_adk_tools():
                tool_names.add(fn_tool.name)
        assert len(TOOL_ACL_MATRIX) == 17
        assert set(TOOL_ACL_MATRIX.keys()) == tool_names

    def test_missing_auth_and_forged_identity_blocked_at_tool_boundary(
        self,
        secured_clinic: dict[str, Any],
    ) -> None:
        cal: CalendarToolset = secured_clinic["cal"]
        auth: AuthTokenService = secured_clinic["auth"]
        registry: AgentIdentityRegistry = secured_clinic["registry"]
        ctx_holder = secured_clinic["active_context"]

        # Unauthenticated call raises ERR_AUTH_REQUIRED
        ctx_holder["auth"] = None
        ctx_holder["agent"] = None
        with pytest.raises(AuthenticationError) as auth_exc:
            cal.find_available_slots("BS-110", "2026-12-03", "2026-12-03", 45)
        assert auth_exc.value.code == DomainErrorCode.ERR_AUTH_REQUIRED

        # Forged AgentIdentity raises ERR_INVALID_AGENT_IDENTITY
        maya_ctx = auth.verify_user_token(auth.issue_user_token("pat_maya", "patient"))
        forged_agent = registry.issue_identity("scheduling_agent").model_copy(
            update={"token": "tampered"}
        )
        ctx_holder["auth"] = maya_ctx
        ctx_holder["agent"] = forged_agent
        with pytest.raises(AgentIdentityError) as id_exc:
            cal.find_available_slots("BS-110", "2026-12-03", "2026-12-03", 45)
        assert id_exc.value.code == DomainErrorCode.ERR_INVALID_AGENT_IDENTITY

    def test_calendar_toolset_role_isolation_and_patient_ownership(
        self,
        secured_clinic: dict[str, Any],
    ) -> None:
        cal: CalendarToolset = secured_clinic["cal"]
        auth: AuthTokenService = secured_clinic["auth"]
        registry: AgentIdentityRegistry = secured_clinic["registry"]
        ctx_holder = secured_clinic["active_context"]

        maya_ctx = auth.verify_user_token(auth.issue_user_token("pat_maya", "patient"))
        dentist_ctx = auth.verify_user_token(auth.issue_user_token("doc_nair", "dentist"))
        sched_agent = registry.issue_identity("scheduling_agent")

        # Patient Maya can discover slots and book for herself
        ctx_holder["auth"] = maya_ctx
        ctx_holder["agent"] = sched_agent
        slots = cal.find_available_slots("BS-110", "2026-12-03", "2026-12-03", 45)
        assert slots["slots"]
        booked = cal.book_appointment(
            patient_id="pat_maya",
            dentist_id="doc_nair",
            chair_id="chair_1",
            procedure_code="BS-110",
            start_iso="2026-12-03T09:00:00",
            duration_min=45,
            idempotency_key="bk_rbac_maya",
        )
        assert booked["status"] == "confirmed"

        # Patient Maya cannot list dentist schedule or book for Elena
        with pytest.raises(AuthorizationError) as exc1:
            cal.list_dentist_schedule("doc_nair", "2026-12-03")
        assert exc1.value.code == DomainErrorCode.ERR_FORBIDDEN

        with pytest.raises(AuthorizationError) as exc2:
            cal.book_appointment(
                patient_id="pat_elena",
                dentist_id="doc_nair",
                chair_id="chair_1",
                procedure_code="BS-110",
                start_iso="2026-12-03T10:00:00",
                duration_min=30,
                idempotency_key="bk_cross_patient",
            )
        assert exc2.value.code == DomainErrorCode.ERR_FORBIDDEN

        # Dentist Dr. Nair succeeds on list_dentist_schedule
        ctx_holder["auth"] = dentist_ctx
        schedule = cal.list_dentist_schedule("doc_nair", "2026-12-03")
        assert schedule["dentist"]["dentist_id"] == "doc_nair"

    def test_clinical_toolset_hitl_approval_and_replay_protection(
        self,
        secured_clinic: dict[str, Any],
    ) -> None:
        clin: ClinicalKBToolset = secured_clinic["clin"]
        auth: AuthTokenService = secured_clinic["auth"]
        registry: AgentIdentityRegistry = secured_clinic["registry"]
        ctx_holder = secured_clinic["active_context"]

        maya_ctx = auth.verify_user_token(auth.issue_user_token("pat_maya", "patient"))
        dentist_ctx = auth.verify_user_token(auth.issue_user_token("doc_nair", "dentist"))
        clinical_agent = registry.issue_identity("clinical_planner_agent")

        # Patient Maya can view own chart, blocked from Carlos's chart
        ctx_holder["auth"] = maya_ctx
        ctx_holder["agent"] = clinical_agent
        chart = clin.get_patient_chart("pat_maya")
        assert chart["patient_id"] == "pat_maya"

        with pytest.raises(AuthorizationError):
            clin.get_patient_chart("pat_carlos")

        # Dentist drafts plan
        ctx_holder["auth"] = dentist_ctx
        plan = clin.draft_treatment_plan(
            patient_id="pat_maya",
            dentist_id="doc_nair",
            phases=[
                {
                    "phase_num": 1,
                    "title": "Diagnostic Exam & Root Canal",
                    "procedure_codes": ["BS-110", "BS-310"],
                    "rationale": "Latex-free operatory with non-penicillin comfort plan.",
                }
            ],
            citations=["HB-SEC-02", "HB-SEC-05"],
        )
        plan_id = plan["plan_id"]

        # Patient cannot finalize plan
        ctx_holder["auth"] = maya_ctx
        with pytest.raises(AuthorizationError):
            clin.finalize_treatment_plan(plan_id, "doc_nair", "appr_fake", "approved")

        # Dentist with forged approval_id gets ERR_APPROVAL_REQUIRED
        ctx_holder["auth"] = dentist_ctx
        with pytest.raises(DomainToolError) as forged_exc:
            clin.finalize_treatment_plan(plan_id, "doc_nair", "appr_forged_9042", "approved")
        assert forged_exc.value.code == DomainErrorCode.ERR_APPROVAL_REQUIRED

        # Dentist with minted HMAC approval_id succeeds
        valid_approval = auth.mint_approval_token(plan_id=plan_id, dentist_id="doc_nair")
        finalized = clin.finalize_treatment_plan(plan_id, "doc_nair", valid_approval, "approved")
        assert finalized["status"] == "approved"

        # Replaying the exact same single-use approval_id fails with ERR_APPROVAL_REQUIRED
        with pytest.raises(DomainToolError) as replay_exc:
            clin.finalize_treatment_plan(plan_id, "doc_nair", valid_approval, "approved")
        assert replay_exc.value.code == DomainErrorCode.ERR_APPROVAL_REQUIRED

    def test_billing_and_messaging_toolsets_least_privilege_and_hitl(
        self,
        secured_clinic: dict[str, Any],
    ) -> None:
        bill: BillingToolset = secured_clinic["bill"]
        msg: MessagingToolset = secured_clinic["msg"]
        auth: AuthTokenService = secured_clinic["auth"]
        registry: AgentIdentityRegistry = secured_clinic["registry"]
        ctx_holder = secured_clinic["active_context"]

        elena_ctx = auth.verify_user_token(auth.issue_user_token("pat_elena", "patient"))
        dentist_ctx = auth.verify_user_token(auth.issue_user_token("doc_nair", "dentist"))
        quote_agent = registry.issue_identity("insurance_quote_agent")
        sched_agent = registry.issue_identity("scheduling_agent")
        followup_agent = registry.issue_identity("followup_care_agent")

        # Billing: Elena succeeds on own policy/quote, blocked on Maya
        ctx_holder["auth"] = elena_ctx
        ctx_holder["agent"] = quote_agent
        policy = bill.get_insurance_policy("pat_elena")
        assert policy["patient_id"] == "pat_elena"
        quote = bill.calculate_quote("pat_elena", ["BS-101"])
        assert quote["patient_id"] == "pat_elena"

        with pytest.raises(AuthorizationError):
            bill.get_insurance_policy("pat_maya")

        # Wrong specialist agent (scheduling_agent) blocked from billing tools
        ctx_holder["agent"] = sched_agent
        with pytest.raises(AuthorizationError):
            bill.calculate_quote("pat_elena", ["BS-101"])

        # Messaging: Patient Elena can schedule pre_visit and list own messages, blocked from dispatch
        ctx_holder["auth"] = elena_ctx
        ctx_holder["agent"] = followup_agent
        pre_visit = msg.schedule_followup(
            patient_id="pat_elena",
            channel="sms",
            category="pre_visit",
            scheduled_for_iso="2026-12-02T10:00:00",
            body="Reminder for your cleaning tomorrow.",
            idempotency_key="msg_rbac_previsit_1",
        )
        assert pre_visit["status"] == "scheduled"
        assert msg.list_patient_messages("pat_elena")["messages"]

        with pytest.raises(AuthorizationError):
            msg.dispatch_approved_message(pre_visit["message_id"], "appr_any")

        # Dentist schedules & dispatches post_op message with distinct single-use HMAC approvals
        ctx_holder["auth"] = dentist_ctx
        sched_appr = auth.mint_approval_token(plan_id="pl_postop_1", dentist_id="doc_nair")
        post_op = msg.schedule_followup(
            patient_id="pat_elena",
            channel="sms",
            category="post_op",
            scheduled_for_iso="2026-12-03T18:00:00",
            body="Soft foods recommended for 24 hours.",
            idempotency_key="msg_rbac_postop_1",
            plan_id="pl_postop_1",
            approval_id=sched_appr,
        )
        assert post_op["status"] == "scheduled"

        dispatch_appr = auth.mint_approval_token(plan_id="pl_postop_1", dentist_id="doc_nair")
        dispatched = msg.dispatch_approved_message(post_op["message_id"], dispatch_appr)
        assert dispatched["status"] == "sent"

    def test_standalone_rbac_authorizer_fails_closed_on_forged_agent_identity(self) -> None:
        rbac = RBACAuthorizer()
        auth = AuthTokenService()
        carlos_ctx = auth.verify_user_token(auth.issue_user_token("pat_carlos", "patient"))

        forged_agent = AgentIdentity(
            agent_id="clinical_planner_agent",
            agent_urn="urn:brightsmile:agent:clinical_planner_agent",
            role_scope=["patient", "dentist"],
            allowed_targets=[],
            allowed_tools=["get_patient_chart"],
            token="forged_token_value",
        )
        with pytest.raises(AgentIdentityError) as exc_info:
            rbac.authorize_tool(carlos_ctx, forged_agent, "get_patient_chart", "pat_carlos")
        assert exc_info.value.code == DomainErrorCode.ERR_INVALID_AGENT_IDENTITY

        # Validly signed identity from default registry succeeds
        valid_agent = AgentIdentityRegistry().issue_identity("clinical_planner_agent")
        rbac.authorize_tool(carlos_ctx, valid_agent, "get_patient_chart", "pat_carlos")
