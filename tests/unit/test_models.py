"""Unit tests for BrightSmile configuration and Pydantic v2 domain/auth/A2UI/A2A models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from brightsmile.config import Settings
from brightsmile.models import (
    A2A_A2UI_EXTENSION_URI,
    BRIGHTSMILE_A2UI_CATALOG_ID,
    SYNTHETIC_DISCLAIMER_TEXT,
    A2ATaskRequest,
    A2ATaskResponse,
    A2UIAction,
    A2UIComponent,
    A2UIFrame,
    AgentCapabilities,
    AgentCard,
    AgentExtension,
    AgentIdentity,
    AgentIdentityError,
    AgentInterface,
    AgentSkill,
    AllergyContraindicationError,
    Appointment,
    AuthContext,
    AuthenticationError,
    AuthorizationError,
    CreateSurfacePayload,
    DelegationHop,
    DomainErrorCode,
    DomainToolError,
    InsurancePolicy,
    ProcedureCode,
    PromptInjectionError,
    TreatmentPhase,
    TreatmentPlan,
    UpdateComponentsPayload,
    UpdateDataModelPayload,
    UserTokenClaims,
)


class TestSettings:
    def test_defaults_are_keyless_replay_stub(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        settings = Settings(_env_file=None)
        assert settings.llm_provider == "replay_stub"
        assert settings.gemini_api_key is None
        assert settings.mcp_chaos_mode == "none"
        assert settings.memory_backend == "in_memory"
        assert settings.calendar_db_path.name == "calendar.db"
        assert settings.clinical_db_path.name == "clinical.db"
        assert settings.billing_db_path.name == "billing.db"
        assert settings.messaging_db_path.name == "messaging.db"

    def test_require_gemini_key_raises_when_missing(self) -> None:
        settings = Settings(_env_file=None, LLM_PROVIDER="gemini", GEMINI_API_KEY=None)
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            settings.require_gemini_key()

    def test_require_gemini_key_returns_value_when_set(self) -> None:
        settings = Settings(_env_file=None, LLM_PROVIDER="gemini", GEMINI_API_KEY="synthetic-key")
        assert settings.require_gemini_key() == "synthetic-key"


class TestAuthModelsAndErrors:
    def test_all_canonical_domain_error_codes_exist(self) -> None:
        expected = {
            "ERR_SLOT_CONFLICT",
            "ERR_DURATION_TOO_SHORT",
            "ERR_UNGROUNDED_PLAN",
            "ERR_DISCOUNT_POLICY_VIOLATION",
            "ERR_APPROVAL_REQUIRED",
            "ERR_AUTH_REQUIRED",
            "ERR_FORBIDDEN",
            "ERR_INVALID_AGENT_IDENTITY",
            "ERR_PROMPT_INJECTION",
            "ERR_ALLERGY_CONTRAINDICATION",
            "ERR_SERVICE_TIMEOUT",
        }
        actual = {code.value for code in DomainErrorCode}
        assert expected.issubset(actual)

    def test_exception_hierarchy_serializes_error_dict(self) -> None:
        auth_err = AuthenticationError("Missing token")
        assert auth_err.code == DomainErrorCode.ERR_AUTH_REQUIRED
        assert auth_err.to_dict()["error_code"] == "ERR_AUTH_REQUIRED"

        assert AuthorizationError("Forbidden").code == DomainErrorCode.ERR_FORBIDDEN
        assert AgentIdentityError("Bad hop").code == DomainErrorCode.ERR_INVALID_AGENT_IDENTITY
        assert PromptInjectionError("Blocked").code == DomainErrorCode.ERR_PROMPT_INJECTION
        assert (
            AllergyContraindicationError("Penicillin").code
            == DomainErrorCode.ERR_ALLERGY_CONTRAINDICATION
        )
        tool_err = DomainToolError(
            DomainErrorCode.ERR_SLOT_CONFLICT, "Overlap", {"chair": "chair_1"}
        )
        assert tool_err.to_dict() == {
            "error_code": "ERR_SLOT_CONFLICT",
            "message": "Overlap",
            "details": {"chair": "chair_1"},
        }

    def test_auth_models_are_frozen(self) -> None:
        hop = DelegationHop(
            caller_agent_id="orchestrator",
            target_agent_id="scheduling_agent",
            skill="discover-and-book-slot",
            timestamp_iso="2026-12-03T09:00:00Z",
            signature="sig_demo",
        )
        claims = UserTokenClaims(
            sub="pat_maya",
            role="patient",
            scopes=["patient:read", "patient:book"],
            iat=1700000000,
            exp=1700003600,
            jti="jti_1",
        )
        ctx = AuthContext(
            actor_id=claims.sub,
            role=claims.role,
            scopes=claims.scopes,
            token_jti=claims.jti,
            expires_at=claims.exp,
            session_id="sess_1",
            delegation_chain=[hop],
        )
        identity = AgentIdentity(
            agent_id="scheduling_agent",
            agent_urn="urn:brightsmile:agent:scheduling_agent",
            role_scope=["patient", "dentist"],
            allowed_tools=["find_available_slots", "book_appointment"],
            delegation_chain=[hop],
        )
        with pytest.raises(ValidationError):
            ctx.role = "dentist"  # type: ignore[misc]
        with pytest.raises(ValidationError):
            identity.agent_id = "other"  # type: ignore[misc]


class TestClinicModels:
    def test_procedure_code_accepts_synthetic_bs_codes(self) -> None:
        proc = ProcedureCode(
            procedure_code="BS-101",
            name="Routine Hygiene Cleaning",
            category="preventive",
            base_fee_cents=14000,
            standard_duration_min=45,
            required_specialty="hygiene",
            required_equipment=["hygiene"],
        )
        assert proc.procedure_code == "BS-101"

    @pytest.mark.parametrize(
        "bad_code",
        ["D" + "0120", "D" + "2740", "BS-12", "BS-1234", "CDT-101"],
    )
    def test_procedure_code_rejects_non_synthetic_codes(self, bad_code: str) -> None:
        with pytest.raises(ValidationError, match="BS-xxx"):
            ProcedureCode(
                procedure_code=bad_code,
                name="Invalid Code",
                category="diagnostic",
                base_fee_cents=10000,
                standard_duration_min=30,
                required_specialty="general",
            )

    def test_appointment_and_treatment_plan_validate_codes_and_citations(self) -> None:
        appt = Appointment(
            appointment_id="apt_1",
            patient_id="pat_maya",
            dentist_id="doc_nair",
            chair_id="chair_1",
            procedure_code="BS-110",
            start_iso="2026-12-03T09:00:00",
            end_iso="2026-12-03T09:45:00",
            duration_min=45,
        )
        assert appt.status == "confirmed"

        plan = TreatmentPlan(
            plan_id="pl_1",
            patient_id="pat_maya",
            dentist_id="doc_nair",
            phases=[
                TreatmentPhase(
                    phase_num=1,
                    title="Root Canal",
                    procedure_codes=["BS-310"],
                    min_gap_days=0,
                    rationale="Deep caries near pulp",
                )
            ],
            citations=["HB-SEC-04", "HB-SEC-05"],
            updated_at="2026-12-03T10:00:00Z",
        )
        assert plan.citations == ["HB-SEC-04", "HB-SEC-05"]

        with pytest.raises(ValidationError, match="HB-SEC-xx"):
            TreatmentPlan(
                plan_id="pl_bad",
                patient_id="pat_maya",
                dentist_id="doc_nair",
                citations=["SEC-4"],
                updated_at="2026-12-03T10:00:00Z",
            )

    def test_insurance_policy_remaining_properties(self) -> None:
        policy = InsurancePolicy(
            patient_id="pat_elena",
            payer_name="SynthCare Basic PPO",
            deductible_cents=5000,
            deductible_met_cents=5000,
            annual_max_cents=100000,
            annual_used_cents=85000,
            coverage_pct={"preventive": 100, "diagnostic": 100, "basic": 70, "major": 50},
            preauth_required_categories=["major"],
        )
        assert policy.deductible_remaining_cents == 0
        assert policy.annual_max_remaining_cents == 15000


class TestA2UIAndA2AModels:
    def test_a2ui_frame_enforces_exactly_one_payload(self) -> None:
        frame = A2UIFrame(
            createSurface=CreateSurfacePayload(
                surfaceId="booking-slot-surface",
                catalogId=BRIGHTSMILE_A2UI_CATALOG_ID,
            )
        )
        assert frame.version == "v1.0"

        comp_frame = A2UIFrame(
            updateComponents=UpdateComponentsPayload(
                surfaceId="booking-slot-surface",
                components=[
                    A2UIComponent(
                        id="banner",
                        component="DisclaimerBanner",
                        text=SYNTHETIC_DISCLAIMER_TEXT,
                    )
                ],
            )
        )
        assert comp_frame.updateComponents is not None

        with pytest.raises(ValidationError, match="exactly one"):
            A2UIFrame()

        with pytest.raises(ValidationError, match="exactly one"):
            A2UIFrame(
                createSurface=CreateSurfacePayload(surfaceId="booking-slot-surface"),
                userAction=A2UIAction(
                    surfaceId="booking-slot-surface",
                    action="confirm_booking_slot",
                ),
            )

    def test_a2ui_data_model_path_requires_leading_slash(self) -> None:
        valid = UpdateDataModelPayload(
            surfaceId="booking-slot-surface",
            path="/booking/heading",
            value="Available Slots",
        )
        assert valid.path == "/booking/heading"

        with pytest.raises(ValidationError, match="must start with '/'"):
            UpdateDataModelPayload(
                surfaceId="booking-slot-surface",
                path="booking/heading",
                value="Invalid",
            )

    def test_a2a_agent_card_and_task_envelopes(self) -> None:
        card = AgentCard(
            name="BrightSmile Scheduling Agent",
            description="Manages clinic schedules and bookings.",
            supportedInterfaces=[
                AgentInterface(
                    url="http://127.0.0.1:8201/a2a",
                    protocolBinding="JSONRPC",
                    protocolVersion="1.0",
                )
            ],
            capabilities=AgentCapabilities(
                streaming=True,
                extensions=[
                    AgentExtension(
                        uri=A2A_A2UI_EXTENSION_URI,
                        description="Streams A2UI slot picker surfaces.",
                    )
                ],
            ),
            skills=[
                AgentSkill(
                    id="discover-and-book-slot",
                    name="Discover & Book Slot",
                    description="Finds and books conflict-free slots.",
                    tags=["scheduling"],
                )
            ],
        )
        assert card.capabilities.extensions[0].uri == A2A_A2UI_EXTENSION_URI

        auth = AuthContext(
            actor_id="pat_maya",
            role="patient",
            scopes=["patient:book"],
            token_jti="jti_2",
            expires_at=1800000000,
        )
        caller = AgentIdentity(
            agent_id="orchestrator",
            agent_urn="urn:brightsmile:agent:orchestrator",
        )
        req = A2ATaskRequest(
            task_id="task_1",
            skill_id="discover-and-book-slot",
            payload={"procedure_code": "BS-110"},
            session_id="sess_1",
            auth_context=auth,
            caller_identity=caller,
        )
        resp = A2ATaskResponse(
            task_id=req.task_id,
            agent_id="scheduling_agent",
            state="completed",
            output={"booked": True},
        )
        assert resp.state == "completed"
