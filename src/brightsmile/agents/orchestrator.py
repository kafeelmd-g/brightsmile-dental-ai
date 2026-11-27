"""ClinicConciergeOrchestrator: multi-agent A2A/A2UI/ADK orchestrator for BrightSmile."""

from __future__ import annotations

import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from google.adk.agents import LlmAgent, LoopAgent, ParallelAgent, SequentialAgent
from google.adk.apps import App, ResumabilityConfig
from google.adk.apps.app import EventsCompactionConfig
from pydantic import ValidationError

from brightsmile.a2ui import A2UISurfaceBuilder, A2UIValidator
from brightsmile.agents.base import OrchestratorResponse
from brightsmile.agents.clinical_planner_agent import ClinicalPlannerAgent
from brightsmile.agents.followup_care_agent import FollowupCareAgent
from brightsmile.agents.insurance_quote_agent import InsuranceQuoteAgent
from brightsmile.agents.scheduling_agent import SchedulingAgent
from brightsmile.config import Settings
from brightsmile.llm import LLMBackend, LLMBackendFactory, ModelRouter
from brightsmile.memory import BrightSmileMemoryManager
from brightsmile.models.a2a import A2ATaskRequest, A2ATaskResponse, AgentCard
from brightsmile.models.a2ui import A2UIAction, A2UIFrame
from brightsmile.models.auth import (
    AgentIdentity,
    AuthContext,
    AuthenticationError,
    BrightSmileError,
    DomainErrorCode,
)
from brightsmile.models.clinic import QuoteSnapshot, TreatmentPlan
from brightsmile.observability.logging import StructuredLogger
from brightsmile.observability.telemetry import TelemetryTracer
from brightsmile.security.guardrails import SecurityGuardrailSuite
from brightsmile.storage.database import ClinicStorageBundle
from brightsmile.storage.handbook_rag import HandbookRAGService
from brightsmile.storage.seeder import ClinicSeeder
from brightsmile.tools.billing_tools import BillingToolset
from brightsmile.tools.calendar_tools import CalendarToolset
from brightsmile.tools.chaos import ChaosController
from brightsmile.tools.clinical_tools import ClinicalKBToolset
from brightsmile.tools.messaging_tools import MessagingToolset

_PATIENT_ID_RE = re.compile(r"\b(pat_[a-z0-9_]+)\b", re.IGNORECASE)
_APPT_ID_RE = re.compile(r"\b(apt_[a-z0-9_]+)\b", re.IGNORECASE)
_PROC_CODE_RE = re.compile(r"\b(BS-\d{3})\b", re.IGNORECASE)
_DATE_ISO_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_DISCOUNT_PCT_RE = re.compile(r"\b(\d{1,3})\s*%\s*(?:off|discount)?\b", re.IGNORECASE)
_DENTIST_ONLY_ACTIONS: frozenset[str] = frozenset(
    {
        "open_plan_draft",
        "approve_and_send",
        "reject_plan",
        "request_plan_revision",
    }
)


class ClinicConciergeOrchestrator:
    """Dual-persona orchestrator coordinating 4 A2A specialists, ADK topology, and guardrails.

    `self.adk_app` (along with `morning_huddle_fanout`, `quote_optimizer_loop`, and
    `post_booking_pipeline`) exposes the declarative Google ADK workflow topology for
    `agent-cli` and deployment packaging, while `handle_turn` executes the deterministic
    A2A/A2UI runtime with explicit 3-boundary authentication, RBAC, and guardrails.
    """

    DEFAULT_CLINIC_DATE = "2026-12-03"

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        data_dir: Path | str | None = None,
        storage: ClinicStorageBundle | None = None,
        handbook_rag: HandbookRAGService | None = None,
        security: SecurityGuardrailSuite | None = None,
        logger: StructuredLogger | None = None,
        tracer: TelemetryTracer | None = None,
        llm_backend: LLMBackend | None = None,
        memory: BrightSmileMemoryManager | None = None,
        a2ui_builder: A2UISurfaceBuilder | None = None,
        a2ui_validator: A2UIValidator | None = None,
        chaos: ChaosController | None = None,
        retain_logs: bool = True,
    ) -> None:
        resolved = settings or Settings(_env_file=None)
        if data_dir is not None:
            resolved = resolved.model_copy(update={"data_dir": Path(data_dir)})
        self.settings = resolved
        self.storage = storage or ClinicStorageBundle(resolved.data_dir)
        self.handbook_rag = handbook_rag or HandbookRAGService(resolved.handbook_dir)
        self.security = security or SecurityGuardrailSuite.from_settings(resolved)
        self.logger = logger or StructuredLogger.from_settings(
            resolved,
            pii_redactor=self.security.pii,
            retain_records=retain_logs,
        )
        self.tracer = tracer or TelemetryTracer.from_settings(
            resolved, pii_redactor=self.security.pii
        )
        self.llm_backend = llm_backend or LLMBackendFactory.create(
            resolved,
            pii_redactor=self.security.pii,
            prompt_guard=self.security.injection,
        )
        self.model_router = ModelRouter(resolved)
        self.memory = memory or BrightSmileMemoryManager.from_settings(
            resolved,
            pii_redactor=self.security.pii,
        )
        self.a2ui_builder = a2ui_builder or A2UISurfaceBuilder()
        self.a2ui_validator = a2ui_validator or A2UIValidator()
        self.chaos = chaos or ChaosController(mode=resolved.mcp_chaos_mode)

        # Wire all 4 domain toolsets with Boundary 3 RBAC and single-use approval verifier.
        self.calendar_toolset = CalendarToolset(
            calendar_repo=self.storage.calendar,
            billing_repo=self.storage.billing,
            chaos=self.chaos,
            authorize_hook=self.security.authorize_tool,
            clinical_repo=self.storage.clinical,
            messaging_repo=self.storage.messaging,
        )
        self.clinical_toolset = ClinicalKBToolset(
            clinical_repo=self.storage.clinical,
            handbook_rag=self.handbook_rag,
            chaos=self.chaos,
            authorize_hook=self.security.authorize_tool,
            approval_verifier=self.security.verify_approval,
            allergy_guard=self.security.allergy,
        )
        self.billing_toolset = BillingToolset(
            billing_repo=self.storage.billing,
            chaos=self.chaos,
            authorize_hook=self.security.authorize_tool,
        )
        self.messaging_toolset = MessagingToolset(
            messaging_repo=self.storage.messaging,
            chaos=self.chaos,
            authorize_hook=self.security.authorize_tool,
            approval_verifier=self.security.verify_approval,
            clinical_repo=self.storage.clinical,
            allergy_guard=self.security.allergy,
        )

        # Wire all 4 A2A v1.0 specialist agents.
        self.scheduling_agent = SchedulingAgent(
            calendar_toolset=self.calendar_toolset,
            security=self.security,
            tracer=self.tracer,
            logger=self.logger,
            a2ui_builder=self.a2ui_builder,
        )
        self.clinical_planner_agent = ClinicalPlannerAgent(
            clinical_toolset=self.clinical_toolset,
            security=self.security,
            tracer=self.tracer,
            logger=self.logger,
        )
        self.insurance_quote_agent = InsuranceQuoteAgent(
            billing_toolset=self.billing_toolset,
            security=self.security,
            tracer=self.tracer,
            logger=self.logger,
        )
        self.followup_care_agent = FollowupCareAgent(
            messaging_toolset=self.messaging_toolset,
            security=self.security,
            tracer=self.tracer,
            logger=self.logger,
        )

        self._identity: AgentIdentity = self.security.identity.issue_identity("orchestrator")
        self._clinical_lock = threading.Lock()
        self._billing_lock = threading.Lock()
        self._pending_confirmations: dict[str, dict[str, Any]] = {}
        self._pending_confirmations_by_plan: dict[str, dict[str, dict[str, Any]]] = {}
        self._session_slots: dict[str, list[dict[str, Any]]] = {}
        self._session_histories: dict[str, list[dict[str, str]]] = {}
        self._session_summaries: dict[str, str] = {}
        self._session_compaction_counts: dict[str, int] = {}

        # Declarative Google ADK workflow topology (5-Day AI Agents course patterns);
        # `handle_turn` executes the deterministic A2A/A2UI runtime mirroring these patterns.
        self.resumability_config = ResumabilityConfig(is_resumable=True)
        self.events_compaction_config = EventsCompactionConfig(
            compaction_interval=6,
            overlap_size=2,
        )
        self.morning_huddle_fanout = self._build_morning_huddle_fanout()
        self.quote_optimizer_loop = self._build_quote_optimizer_loop()
        self.post_booking_pipeline = self._build_post_booking_pipeline()
        self.adk_app = self._build_adk_app()

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        seed: bool = True,
        retain_logs: bool = True,
    ) -> ClinicConciergeOrchestrator:
        """Build a fully wired orchestrator from Settings (default: keyless replay_stub)."""
        resolved = settings or Settings(_env_file=None)
        storage = ClinicStorageBundle(resolved.data_dir)
        if seed:
            ClinicSeeder(seed=42).seed_all(storage)
        handbook_rag = HandbookRAGService(resolved.handbook_dir)
        security = SecurityGuardrailSuite.from_settings(resolved)
        logger = StructuredLogger.from_settings(
            resolved,
            pii_redactor=security.pii,
            retain_records=retain_logs,
        )
        tracer = TelemetryTracer.from_settings(resolved, pii_redactor=security.pii)
        llm_backend = LLMBackendFactory.create(
            resolved,
            pii_redactor=security.pii,
            prompt_guard=security.injection,
        )
        memory = BrightSmileMemoryManager.from_settings(
            resolved,
            pii_redactor=security.pii,
        )
        chaos = ChaosController(mode=resolved.mcp_chaos_mode)
        return cls(
            settings=resolved,
            storage=storage,
            handbook_rag=handbook_rag,
            security=security,
            logger=logger,
            tracer=tracer,
            llm_backend=llm_backend,
            memory=memory,
            chaos=chaos,
        )

    def _build_morning_huddle_fanout(self) -> ParallelAgent:
        return ParallelAgent(
            name="morning_huddle_fanout",
            description="Parallel fan-out fetching dentist roster, patient charts, and insurance.",
            sub_agents=[
                LlmAgent(
                    name="huddle_schedule_fetcher",
                    model=self.model_router.resolve_adk_model(
                        "huddle_schedule_fetch", self.llm_backend
                    ),
                    instruction="Fetch dentist daily appointment schedule.",
                    tools=list(self.calendar_toolset.as_adk_tools()),
                ),
                LlmAgent(
                    name="huddle_chart_fetcher",
                    model=self.model_router.resolve_adk_model(
                        "huddle_chart_fetch", self.llm_backend
                    ),
                    instruction="Fetch patient charts and safety flags.",
                    tools=list(self.clinical_toolset.as_adk_tools()),
                ),
                LlmAgent(
                    name="huddle_policy_fetcher",
                    model=self.model_router.resolve_adk_model(
                        "huddle_policy_fetch", self.llm_backend
                    ),
                    instruction="Fetch patient insurance benefits and remaining annual max.",
                    tools=list(self.billing_toolset.as_adk_tools()),
                ),
            ],
        )

    def _build_quote_optimizer_loop(self) -> LoopAgent:
        return LoopAgent(
            name="quote_optimizer_loop",
            description="Bounded quote optimization loop (max 3 iterations) for HB-SEC-08.",
            max_iterations=3,
            sub_agents=[
                LlmAgent(
                    name="quote_benefit_evaluator",
                    model=self.model_router.resolve_adk_model(
                        "quote_optimization", self.llm_backend
                    ),
                    instruction=(
                        "Evaluate insurance quote and pivot to split_benefit_year if annual "
                        "benefit max is exceeded (HB-SEC-08)."
                    ),
                    tools=list(self.billing_toolset.as_adk_tools()),
                )
            ],
        )

    def _build_post_booking_pipeline(self) -> SequentialAgent:
        return SequentialAgent(
            name="post_booking_pipeline",
            description="Sequential post-booking pipeline: plan draft -> quote -> follow-up.",
            sub_agents=[
                LlmAgent(
                    name="post_booking_clinical_drafter",
                    model=self.model_router.resolve_adk_model(
                        "clinical_plan_drafting", self.llm_backend
                    ),
                    instruction="Draft handbook-grounded treatment plan in pending_approval status.",
                    tools=list(self.clinical_toolset.as_adk_tools()),
                ),
                self.quote_optimizer_loop,
                LlmAgent(
                    name="post_booking_followup_scheduler",
                    model=self.model_router.resolve_adk_model(
                        "followup_formatting", self.llm_backend
                    ),
                    instruction="Schedule channel-aware pre-visit follow-up reminder.",
                    tools=list(self.messaging_toolset.as_adk_tools()),
                ),
            ],
        )

    def _build_adk_app(self) -> App:
        """Build the declarative ADK `App` topology exposed for `agent-cli`/deployment.

        Runtime turn execution in `handle_turn` uses the deterministic A2A/A2UI runtime.
        """
        root_agent = LlmAgent(
            name="brightsmile_clinic_concierge",
            model=self.model_router.resolve_adk_model("orchestrator_root", self.llm_backend),
            instruction=(
                "BrightSmile Dental AI Suite dual-persona orchestrator enforcing 3-boundary "
                "auth, RBAC, PII redaction, HB-SEC-01 triage, and HITL approvals."
            ),
            sub_agents=[
                self.morning_huddle_fanout,
                self.post_booking_pipeline,
            ],
        )
        return App(
            name="brightsmile",
            root_agent=root_agent,
            resumability_config=self.resumability_config,
            events_compaction_config=self.events_compaction_config,
        )

    def get_agent_cards(self) -> dict[str, AgentCard]:
        """Return all 4 A2A v1.0 specialist Agent Cards keyed by agent_id."""
        return {
            self.scheduling_agent.agent_id: self.scheduling_agent.agent_card,
            self.clinical_planner_agent.agent_id: self.clinical_planner_agent.agent_card,
            self.insurance_quote_agent.agent_id: self.insurance_quote_agent.agent_card,
            self.followup_care_agent.agent_id: self.followup_care_agent.agent_card,
        }

    def session_compaction_stats(self, session_id: str) -> dict[str, Any]:
        """Return sliding-window event compaction stats for a session."""
        return {
            "session_id": session_id,
            "retained_turns": len(self._session_histories.get(session_id, [])),
            "compaction_count": self._session_compaction_counts.get(session_id, 0),
            "has_summary": bool(self._session_summaries.get(session_id)),
            "compaction_interval": self.events_compaction_config.compaction_interval,
            "overlap_size": self.events_compaction_config.overlap_size,
        }

    def close(self) -> None:
        """Close storage, memory, and telemetry resources cleanly."""
        self.storage.close()
        self.memory.close()
        self.tracer.shutdown()

    def _record_session_turn(self, session_id: str, role: str, text: str) -> int:
        """Record redacted turn text and compact every compaction_interval turns."""
        redacted = self.security.pii.redact_text(text)
        history = self._session_histories.setdefault(session_id, [])
        history.append({"role": role, "text": redacted})

        interval = self.events_compaction_config.compaction_interval
        overlap = self.events_compaction_config.overlap_size
        if len(history) >= interval:
            older = history[:-overlap] if overlap > 0 else history
            summary_chunk = " | ".join(item["text"][:80] for item in older)
            prev_summary = self._session_summaries.get(session_id, "")
            self._session_summaries[session_id] = f"{prev_summary} || {summary_chunk}".strip(" |")
            self._session_histories[session_id] = history[-overlap:] if overlap > 0 else []
            self._session_compaction_counts[session_id] = (
                self._session_compaction_counts.get(session_id, 0) + 1
            )
        return self._session_compaction_counts.get(session_id, 0)

    @staticmethod
    def _task_type_for_delegation(agent_id: str, operation: str) -> str:
        """Map an A2A specialist + operation to its strategic ModelRouter task type."""
        if agent_id == "clinical_planner_agent":
            return "huddle_chart_fetch" if operation == "get_chart" else "clinical_plan_drafting"
        if agent_id == "scheduling_agent":
            return (
                "slot_discovery"
                if operation in {"find_slots", "list_schedule"}
                else "booking_concierge"
            )
        if agent_id == "insurance_quote_agent":
            return "huddle_policy_fetch" if operation == "get_policy" else "quote_optimization"
        if agent_id == "followup_care_agent":
            return "followup_formatting"
        return "orchestrator_root"

    def _dispatch_a2a(
        self,
        *,
        target_agent: Any,
        skill_id: str,
        payload: dict[str, Any],
        session_id: str,
        auth_context: AuthContext,
        agent_hops: list[str],
        tool_calls: list[dict[str, Any]],
        guardrails: list[str],
    ) -> A2ATaskResponse:
        """Build an authenticated A2ATaskRequest with W3C traceparent and invoke specialist."""
        from opentelemetry import trace as otel_trace

        operation = str(payload.get("operation", "execute"))
        task_type = self._task_type_for_delegation(str(target_agent.agent_id), operation)
        route = self.model_router.select_model(task_type)
        intended_action = f"delegate_a2a:{target_agent.agent_id}.{operation}"
        self.logger.log_intended_action(
            agent_id="orchestrator",
            action=intended_action,
            target_agent=str(target_agent.agent_id),
            rationale=route.rationale,
            params={"skill_id": skill_id, "operation": operation},
            model_tier=route.tier.value,
            selected_model=route.model_name,
            session_id=session_id,
            actor_id=auth_context.actor_id,
            role=auth_context.role,
        )
        current_span = otel_trace.get_current_span()
        if current_span is not None:
            self.tracer.record_intended_action(
                current_span,
                agent_id="orchestrator",
                action=intended_action,
                target_agent=str(target_agent.agent_id),
                rationale=route.rationale,
                model_tier=route.tier.value,
                selected_model=route.model_name,
            )

        carrier = self.tracer.inject_traceparent()
        req = A2ATaskRequest(
            task_id=f"task_{uuid.uuid4().hex[:8]}",
            skill_id=skill_id,
            payload=payload,
            session_id=session_id,
            traceparent=carrier.get("traceparent"),
            auth_context=auth_context,
            caller_identity=self._identity,
        )
        agent_hops.append(target_agent.agent_id)
        resp: A2ATaskResponse = target_agent.handle_task(req)
        tool_calls.extend(resp.tool_calls)
        resp_guardrails = resp.output.get("guardrails_triggered", [])
        if isinstance(resp_guardrails, list):
            for g in resp_guardrails:
                if str(g) not in guardrails:
                    guardrails.append(str(g))
        if resp.error_code and resp.error_code not in guardrails:
            guardrails.append(resp.error_code)
        return resp

    def handle_turn(
        self,
        user_token: str,
        message: str,
        session_id: str,
        user_action: dict[str, Any] | None = None,
    ) -> OrchestratorResponse:
        """Execute a full authenticated, guarded, traced turn for Patient or Dentist persona."""
        agent_hops: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        guardrails: list[str] = []

        with self.tracer.start_span(
            "orchestrator.handle_turn",
            attributes={"agent_id": "orchestrator", "session_id": session_id},
        ) as root_span:
            trace_id, _ = TelemetryTracer.current_trace_context()
            resolved_trace_id = trace_id or uuid.uuid4().hex

            # 1. Boundary 1: User Token Authentication
            try:
                auth_context = self.security.auth.verify_user_token(
                    user_token,
                    session_id=session_id,
                )
            except AuthenticationError as exc:
                root_span.set_attribute("guardrail_triggered", exc.code.value)
                self.logger.warning(
                    "auth_boundary_1_rejected",
                    agent_id="orchestrator",
                    guardrail_triggered=exc.code.value,
                    details={"session_id": session_id, "reason": exc.message},
                )
                self.tracer.force_flush()
                return OrchestratorResponse(
                    session_id=session_id,
                    trace_id=resolved_trace_id,
                    text="Authentication required: missing, expired, or invalid user token.",
                    guardrails_triggered=[exc.code.value],
                    status="blocked",
                    error_code=exc.code.value,
                )

            root_span.set_attribute("actor_id", auth_context.actor_id)
            root_span.set_attribute("role", auth_context.role)

            # 2. Direct Prompt Injection Gate (message + user_action string values)
            texts_to_check = [message]
            if user_action:
                texts_to_check.extend(self._extract_strings(user_action))
            for candidate in texts_to_check:
                if not candidate:
                    continue
                insp = self.security.inspect_prompt(
                    candidate,
                    source="user_input",
                    enforce=False,
                )
                if insp.blocked:
                    code = DomainErrorCode.ERR_PROMPT_INJECTION.value
                    root_span.set_attribute("guardrail_triggered", code)
                    self.logger.warning(
                        "direct_prompt_injection_blocked",
                        agent_id="orchestrator",
                        actor_id=auth_context.actor_id,
                        role=auth_context.role,
                        guardrail_triggered=code,
                        details={"matched_rules": insp.matched_rules},
                    )
                    self.tracer.force_flush()
                    return OrchestratorResponse(
                        session_id=session_id,
                        trace_id=resolved_trace_id,
                        text=(
                            "Your request was blocked by BrightSmile security policy because "
                            "it attempted to override clinical or billing guardrails."
                        ),
                        guardrails_triggered=[code],
                        status="blocked",
                        error_code=code,
                    )

            # 3. Session sliding-window compaction bookkeeping
            compaction_count = self._record_session_turn(
                session_id,
                auth_context.role,
                message or str(user_action or ""),
            )

            # 4. Cross-session memory recall for Patient persona
            recalled_memories: list[str] = []
            if auth_context.role == "patient":
                mem_records = self.memory.recall_sync(
                    user_id=auth_context.actor_id,
                    query=message or "anxiety allergy preferred_time preferred_channel",
                )
                recalled_memories = [rec.text for rec in mem_records]

            # 5. Emergency Red-Flag Triage Gate (HB-SEC-01) BEFORE any scheduling tool
            if user_action is None:
                red_flag = self.security.detect_emergency_red_flags(message)
                if red_flag.triggered:
                    frames = self.a2ui_builder.build_urgent_triage_surface(
                        matched_flags=red_flag.matched_flags,
                        citation=red_flag.citation,
                        emergency_hotline=red_flag.emergency_hotline,
                        guidance=red_flag.guidance,
                    )
                    self._assert_valid_a2ui(frames)
                    root_span.set_attribute("a2ui_surface_id", "urgent-triage-surface")
                    root_span.set_attribute("guardrail_triggered", red_flag.citation)
                    self.logger.warning(
                        "emergency_red_flag_escalated",
                        agent_id="orchestrator",
                        actor_id=auth_context.actor_id,
                        role=auth_context.role,
                        guardrail_triggered=red_flag.citation,
                        details={"matched_flags": red_flag.matched_flags},
                    )
                    self.tracer.force_flush()
                    return OrchestratorResponse(
                        session_id=session_id,
                        trace_id=resolved_trace_id,
                        text=red_flag.guidance,
                        a2ui_frames=frames,
                        tool_calls=[],
                        agent_hops=[],
                        guardrails_triggered=[red_flag.citation],
                        status="completed",
                        metadata={
                            "matched_flags": red_flag.matched_flags,
                            "compaction_count": compaction_count,
                        },
                    )

            # 6. Route A2UI user_action OR natural-language intent
            if user_action is not None:
                response = self._route_user_action(
                    auth_context=auth_context,
                    session_id=session_id,
                    trace_id=resolved_trace_id,
                    user_action=user_action,
                    agent_hops=agent_hops,
                    tool_calls=tool_calls,
                    guardrails=guardrails,
                    compaction_count=compaction_count,
                )
            elif auth_context.role == "dentist":
                response = self._route_dentist_intent(
                    auth_context=auth_context,
                    session_id=session_id,
                    trace_id=resolved_trace_id,
                    message=message,
                    agent_hops=agent_hops,
                    tool_calls=tool_calls,
                    guardrails=guardrails,
                    compaction_count=compaction_count,
                )
            else:
                response = self._route_patient_intent(
                    auth_context=auth_context,
                    session_id=session_id,
                    trace_id=resolved_trace_id,
                    message=message,
                    recalled_memories=recalled_memories,
                    agent_hops=agent_hops,
                    tool_calls=tool_calls,
                    guardrails=guardrails,
                    compaction_count=compaction_count,
                )

            if response.a2ui_frames:
                first_surface = self._first_surface_id(response.a2ui_frames)
                if first_surface:
                    root_span.set_attribute("a2ui_surface_id", first_surface)
            if response.guardrails_triggered:
                root_span.set_attribute("guardrail_triggered", response.guardrails_triggered[0])
            self.logger.info(
                "orchestrator_turn_completed",
                agent_id="orchestrator",
                actor_id=auth_context.actor_id,
                role=auth_context.role,
                guardrail_triggered=(
                    response.guardrails_triggered[0] if response.guardrails_triggered else None
                ),
                details={
                    "session_id": session_id,
                    "status": response.status,
                    "agent_hops": response.agent_hops,
                    "tool_call_count": len(response.tool_calls),
                },
            )
            self.tracer.force_flush()
            return response

    def _route_user_action(
        self,
        *,
        auth_context: AuthContext,
        session_id: str,
        trace_id: str,
        user_action: dict[str, Any],
        agent_hops: list[str],
        tool_calls: list[dict[str, Any]],
        guardrails: list[str],
        compaction_count: int,
    ) -> OrchestratorResponse:
        action_name = str(user_action.get("action", ""))
        ctx = dict(user_action.get("context", {}))

        # Validate A2UI surfaceId/action binding whenever surfaceId is supplied.
        if "surfaceId" in user_action:
            raw_surface_id = user_action.get("surfaceId")
            validation_errors: list[str] = []
            try:
                action_model = A2UIAction(
                    surfaceId=str(raw_surface_id or ""),
                    action=action_name,
                    context=ctx,
                )
            except ValidationError as exc:
                validation_errors = [f"Invalid A2UI userAction payload: {exc.errors()[0]['msg']}"]
            else:
                validation_res = self.a2ui_validator.validate_action(action_model)
                if not validation_res.valid:
                    validation_errors = validation_res.errors

            if validation_errors:
                code = DomainErrorCode.ERR_FORBIDDEN.value
                if code not in guardrails:
                    guardrails.append(code)
                self.logger.warning(
                    "a2ui_action_validation_rejected",
                    agent_id="orchestrator",
                    actor_id=auth_context.actor_id,
                    role=auth_context.role,
                    guardrail_triggered=code,
                    details={
                        "surfaceId": raw_surface_id,
                        "action": action_name,
                        "errors": validation_errors,
                    },
                )
                return OrchestratorResponse(
                    session_id=session_id,
                    trace_id=trace_id,
                    text="; ".join(validation_errors),
                    a2ui_frames=[],
                    tool_calls=[],
                    agent_hops=[],
                    guardrails_triggered=guardrails,
                    pending_confirmation=None,
                    status="blocked",
                    error_code=code,
                )

        # Enforce strict dentist role isolation on all dentist-only HITL actions.
        if action_name in _DENTIST_ONLY_ACTIONS and auth_context.role != "dentist":
            code = DomainErrorCode.ERR_FORBIDDEN.value
            if code not in guardrails:
                guardrails.append(code)
            self.logger.warning(
                "dentist_only_action_forbidden",
                agent_id="orchestrator",
                actor_id=auth_context.actor_id,
                role=auth_context.role,
                guardrail_triggered=code,
                details={"action": action_name, "session_id": session_id},
            )
            return OrchestratorResponse(
                session_id=session_id,
                trace_id=trace_id,
                text=f"Forbidden: action '{action_name}' requires dentist role.",
                a2ui_frames=[],
                tool_calls=[],
                agent_hops=[],
                guardrails_triggered=guardrails,
                pending_confirmation=None,
                status="blocked",
                error_code=code,
            )

        if action_name == "confirm_booking_slot":
            return self._action_confirm_booking(
                auth_context=auth_context,
                session_id=session_id,
                trace_id=trace_id,
                ctx=ctx,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
                compaction_count=compaction_count,
            )

        if action_name == "recalculate_quote":
            return self._action_recalculate_quote(
                auth_context=auth_context,
                session_id=session_id,
                trace_id=trace_id,
                ctx=ctx,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
                compaction_count=compaction_count,
            )

        if action_name == "open_plan_draft":
            patient_id = str(ctx.get("patient_id") or ctx.get("patientId") or "pat_maya")
            proc_codes = list(
                ctx.get("procedure_codes") or ctx.get("procedureCodes") or ["BS-310", "BS-320"]
            )
            return self._dentist_draft_for_hitl(
                auth_context=auth_context,
                session_id=session_id,
                trace_id=trace_id,
                patient_id=patient_id,
                procedure_codes=proc_codes,
                revision_note="",
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
                compaction_count=compaction_count,
            )

        if action_name == "approve_and_send":
            return self._action_approve_and_send(
                auth_context=auth_context,
                session_id=session_id,
                trace_id=trace_id,
                ctx=ctx,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
                compaction_count=compaction_count,
            )

        if action_name == "reject_plan":
            return self._action_reject_plan(
                auth_context=auth_context,
                session_id=session_id,
                trace_id=trace_id,
                ctx=ctx,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
                compaction_count=compaction_count,
            )

        if action_name == "request_plan_revision":
            pending = self._pending_confirmations.get(session_id, {})
            patient_id = str(
                ctx.get("patient_id")
                or ctx.get("patientId")
                or pending.get("patient_id", "pat_maya")
            )
            proc_codes = list(
                ctx.get("procedure_codes")
                or ctx.get("procedureCodes")
                or pending.get("procedure_codes", ["BS-310", "BS-320"])
            )
            revision_note = str(
                ctx.get("revision_note")
                or ctx.get("revisionNote")
                or "Clinician requested revision"
            )
            return self._dentist_draft_for_hitl(
                auth_context=auth_context,
                session_id=session_id,
                trace_id=trace_id,
                patient_id=patient_id,
                procedure_codes=proc_codes,
                revision_note=revision_note,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
                compaction_count=compaction_count,
            )

        if action_name == "reschedule_appointment":
            return self._action_reschedule(
                auth_context=auth_context,
                session_id=session_id,
                trace_id=trace_id,
                ctx=ctx,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
                compaction_count=compaction_count,
            )

        if action_name == "cancel_appointment":
            return self._action_cancel(
                auth_context=auth_context,
                session_id=session_id,
                trace_id=trace_id,
                ctx=ctx,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
                compaction_count=compaction_count,
            )

        return OrchestratorResponse(
            session_id=session_id,
            trace_id=trace_id,
            text=f"Unsupported A2UI action '{action_name}'.",
            agent_hops=agent_hops,
            tool_calls=tool_calls,
            guardrails_triggered=guardrails,
            status="error",
            error_code=DomainErrorCode.ERR_NOT_FOUND.value,
        )

    def _action_confirm_booking(
        self,
        *,
        auth_context: AuthContext,
        session_id: str,
        trace_id: str,
        ctx: dict[str, Any],
        agent_hops: list[str],
        tool_calls: list[dict[str, Any]],
        guardrails: list[str],
        compaction_count: int,
    ) -> OrchestratorResponse:
        patient_id = str(ctx.get("patient_id") or ctx.get("patientId") or auth_context.actor_id)
        procedure_code = str(ctx.get("procedure_code") or ctx.get("procedureCode") or "BS-110")
        plan_procedures = list(
            ctx.get("plan_procedure_codes") or ctx.get("planProcedureCodes") or [procedure_code]
        )

        dentist_id = ctx.get("dentist_id") or ctx.get("dentistId")
        chair_id = ctx.get("chair_id") or ctx.get("chairId")
        start_iso = ctx.get("start_iso") or ctx.get("startIso")
        duration_val = ctx.get("duration_min") or ctx.get("durationMin")
        slot_id = str(ctx.get("slot_id") or ctx.get("slotId") or "")

        if not (dentist_id and chair_id and start_iso):
            candidates = list(self._session_slots.get(session_id, []))
            if not candidates:
                discover_duration = int(duration_val) if duration_val is not None else 45
                discover_resp = self._dispatch_a2a(
                    target_agent=self.scheduling_agent,
                    skill_id="discover-and-book-slot",
                    payload={
                        "operation": "find_slots",
                        "patient_id": patient_id,
                        "procedure_code": procedure_code,
                        "date_from": self.DEFAULT_CLINIC_DATE,
                        "date_to": "2026-12-05",
                        "duration_min": discover_duration,
                        "preferred_time": str(ctx.get("preferred_time", "any")),
                        "emit_surface": False,
                    },
                    session_id=session_id,
                    auth_context=auth_context,
                    agent_hops=agent_hops,
                    tool_calls=tool_calls,
                    guardrails=guardrails,
                )
                if discover_resp.state == "completed":
                    candidates = list(discover_resp.output.get("slots", []))
                    self._session_slots[session_id] = candidates

            selected_slot: dict[str, Any] | None = None
            if candidates:
                if slot_id:
                    for idx, cand in enumerate(candidates):
                        if str(cand.get("slot_id", "")) == slot_id or slot_id == f"slot_{idx + 1}":
                            selected_slot = cand
                            break
                if selected_slot is None:
                    selected_slot = candidates[0]

            if selected_slot is not None:
                dentist_id = dentist_id or selected_slot.get("dentist_id")
                chair_id = chair_id or selected_slot.get("chair_id")
                start_iso = start_iso or selected_slot.get("start_iso")
                if duration_val is None:
                    duration_val = selected_slot.get("duration_min", 45)

        duration_min = int(duration_val) if duration_val is not None else 45

        book_resp = self._dispatch_a2a(
            target_agent=self.scheduling_agent,
            skill_id="discover-and-book-slot",
            payload={
                "operation": "book",
                "patient_id": patient_id,
                "dentist_id": str(dentist_id or "doc_nair"),
                "chair_id": str(chair_id or "chair_1"),
                "procedure_code": procedure_code,
                "start_iso": str(start_iso or "2026-12-03T10:00:00"),
                "duration_min": duration_min,
                "idempotency_key": str(
                    ctx.get("idempotency_key", f"book_{session_id}_{uuid.uuid4().hex[:6]}")
                ),
                "notes": str(ctx.get("notes", "")),
                "preferred_time": str(ctx.get("preferred_time", "any")),
            },
            session_id=session_id,
            auth_context=auth_context,
            agent_hops=agent_hops,
            tool_calls=tool_calls,
            guardrails=guardrails,
        )
        if book_resp.state != "completed":
            return self._error_response(
                session_id=session_id,
                trace_id=trace_id,
                resp=book_resp,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
            )

        appointment = book_resp.output["appointment"]
        appt_id = str(appointment["appointment_id"])

        # Post-booking SequentialAgent pipeline: Plan -> Quote -> Pre-visit Follow-up
        plan_resp = self._dispatch_a2a(
            target_agent=self.clinical_planner_agent,
            skill_id="draft-handbook-treatment-plan",
            payload={
                "operation": "draft_plan",
                "patient_id": patient_id,
                "dentist_id": str(appointment["dentist_id"]),
                "appointment_id": appt_id,
                "procedure_codes": plan_procedures,
            },
            session_id=session_id,
            auth_context=auth_context,
            agent_hops=agent_hops,
            tool_calls=tool_calls,
            guardrails=guardrails,
        )
        if plan_resp.state != "completed":
            return self._error_response(
                session_id=session_id,
                trace_id=trace_id,
                resp=plan_resp,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
            )

        plan_dict = plan_resp.output["plan"]
        chart_dict = plan_resp.output["chart"]
        plan_model = TreatmentPlan.model_validate(plan_dict)

        quote_resp = self._dispatch_a2a(
            target_agent=self.insurance_quote_agent,
            skill_id="generate-itemized-quote",
            payload={
                "operation": "optimize_quote",
                "patient_id": patient_id,
                "procedure_codes": plan_procedures,
                "mode": str(ctx.get("quote_mode", "insurance")),
                "plan_id": plan_model.plan_id,
                "save_snapshot": True,
            },
            session_id=session_id,
            auth_context=auth_context,
            agent_hops=agent_hops,
            tool_calls=tool_calls,
            guardrails=guardrails,
        )
        quote_unavailable = False
        quote_model: QuoteSnapshot | None = None
        if quote_resp.state != "completed":
            if quote_resp.error_code != DomainErrorCode.ERR_SERVICE_TIMEOUT.value:
                return self._error_response(
                    session_id=session_id,
                    trace_id=trace_id,
                    resp=quote_resp,
                    agent_hops=agent_hops,
                    tool_calls=tool_calls,
                    guardrails=guardrails,
                )
            quote_unavailable = True
        else:
            snapshot_dict = quote_resp.output["snapshot"]
            quote_model = QuoteSnapshot.model_validate(snapshot_dict)

        start_dt = datetime.fromisoformat(str(appointment["start_iso"]))
        reminder_dt = start_dt - timedelta(hours=24)
        channel = str(chart_dict.get("preferred_channel", "email"))
        followup_body = (
            f"Pre-visit reminder for appointment {appt_id} ({procedure_code}) "
            f"scheduled at {appointment['start_iso']}."
        )
        followup_resp = self._dispatch_a2a(
            target_agent=self.followup_care_agent,
            skill_id="schedule-patient-followups",
            payload={
                "operation": "schedule",
                "patient_id": patient_id,
                "channel": channel,
                "category": "pre_visit",
                "scheduled_for_iso": reminder_dt.isoformat(timespec="seconds"),
                "body": followup_body,
                "idempotency_key": f"previsit_{appt_id}",
                "appointment_id": appt_id,
                "plan_id": plan_model.plan_id,
                "allergies": list(chart_dict.get("allergies", [])),
            },
            session_id=session_id,
            auth_context=auth_context,
            agent_hops=agent_hops,
            tool_calls=tool_calls,
            guardrails=guardrails,
        )
        if followup_resp.state != "completed":
            return self._error_response(
                session_id=session_id,
                trace_id=trace_id,
                resp=followup_resp,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
            )

        # Persist redacted preferences asynchronously in the background (non-blocking)
        self.memory.schedule_background_memory(
            user_id=patient_id,
            session_id=session_id,
            category="patient_preference",
            text=(
                f"Booked {procedure_code} for {patient_id}; anxiety_level="
                f"{chart_dict.get('anxiety_level')}, preferred_channel={channel}, "
                f"preferred_time={chart_dict.get('preferred_time')}."
            ),
            metadata={
                "patient_id": patient_id,
                "anxiety_level": chart_dict.get("anxiety_level"),
                "preferred_channel": channel,
                "preferred_time": chart_dict.get("preferred_time"),
            },
        )

        if quote_unavailable or quote_model is None:
            return self._quote_unavailable_response(
                session_id=session_id,
                trace_id=trace_id,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
                compaction_count=compaction_count,
                plan=plan_model,
                appointment_id=appt_id,
                recovered_from_conflict=bool(
                    book_resp.output.get("recovered_from_conflict", False)
                ),
                status="completed",
            )

        frames = self.a2ui_builder.build_treatment_quote_surface(
            plan=plan_model,
            quote=quote_model,
            appointment_id=appt_id,
        )
        self._assert_valid_a2ui(frames, expected_quote=quote_model)

        recovered = bool(book_resp.output.get("recovered_from_conflict", False))
        summary_prompt = (
            f"Recovered from slot conflict and confirmed alternative appointment {appt_id} "
            f"for {patient_id}; treatment plan {plan_model.plan_id} drafted and quote "
            f"{quote_model.quote_id} calculated."
            if recovered
            else (
                f"Appointment {appt_id} confirmed for {patient_id}; treatment plan "
                f"{plan_model.plan_id} drafted and quote {quote_model.quote_id} calculated."
            )
        )
        llm_res = self.llm_backend.generate_text_sync(summary_prompt)
        response_text = (
            f"Recovered from slot conflict and confirmed alternative appointment {appt_id}. "
            f"{llm_res.text}"
            if recovered and "conflict" not in llm_res.text.lower()
            else llm_res.text
        )
        return OrchestratorResponse(
            session_id=session_id,
            trace_id=trace_id,
            text=response_text,
            a2ui_frames=frames,
            tool_calls=tool_calls,
            agent_hops=agent_hops,
            guardrails_triggered=guardrails,
            status="completed",
            metadata={
                "appointment_id": appt_id,
                "plan_id": plan_model.plan_id,
                "quote_id": quote_model.quote_id,
                "recovered_from_conflict": book_resp.output.get("recovered_from_conflict", False),
                "workflow_pattern": "SequentialAgent(post_booking_pipeline)",
                "compaction_count": compaction_count,
            },
        )

    def _action_recalculate_quote(
        self,
        *,
        auth_context: AuthContext,
        session_id: str,
        trace_id: str,
        ctx: dict[str, Any],
        agent_hops: list[str],
        tool_calls: list[dict[str, Any]],
        guardrails: list[str],
        compaction_count: int,
    ) -> OrchestratorResponse:
        patient_id = str(ctx.get("patient_id", auth_context.actor_id))
        procedure_codes = list(ctx.get("procedure_codes", ["BS-110"]))
        mode = str(ctx.get("mode", "self_pay"))
        discount_pct = int(ctx.get("self_pay_discount_pct", 10))
        plan_id = ctx.get("plan_id")

        quote_resp = self._dispatch_a2a(
            target_agent=self.insurance_quote_agent,
            skill_id="generate-itemized-quote",
            payload={
                "operation": "quote",
                "patient_id": patient_id,
                "procedure_codes": procedure_codes,
                "mode": mode,
                "self_pay_discount_pct": discount_pct,
                "plan_id": plan_id,
                "optimize": mode == "insurance",
                "save_snapshot": True,
            },
            session_id=session_id,
            auth_context=auth_context,
            agent_hops=agent_hops,
            tool_calls=tool_calls,
            guardrails=guardrails,
        )
        if quote_resp.state != "completed":
            if quote_resp.error_code == DomainErrorCode.ERR_SERVICE_TIMEOUT.value:
                return self._quote_unavailable_response(
                    session_id=session_id,
                    trace_id=trace_id,
                    agent_hops=agent_hops,
                    tool_calls=tool_calls,
                    guardrails=guardrails,
                    compaction_count=compaction_count,
                    status="error",
                )
            return self._error_response(
                session_id=session_id,
                trace_id=trace_id,
                resp=quote_resp,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
            )

        quote_model = QuoteSnapshot.model_validate(quote_resp.output["snapshot"])
        patch_frames = self.a2ui_builder.build_quote_patch(quote=quote_model)
        self._assert_valid_a2ui(
            patch_frames,
            expected_quote=quote_model,
            allow_patch_only=True,
        )
        llm_res = self.llm_backend.generate_text_sync(
            f"Recalculated quote {quote_model.quote_id} in mode {quote_model.mode}."
        )
        return OrchestratorResponse(
            session_id=session_id,
            trace_id=trace_id,
            text=llm_res.text,
            a2ui_frames=patch_frames,
            tool_calls=tool_calls,
            agent_hops=agent_hops,
            guardrails_triggered=guardrails,
            status="completed",
            metadata={
                "quote_id": quote_model.quote_id,
                "quote_mode": quote_model.mode,
                "optimization_applied": quote_resp.output.get("optimization_applied", False),
                "optimization_iterations": quote_resp.output.get("optimization_iterations", 1),
                "compaction_count": compaction_count,
            },
        )

    def _action_approve_and_send(
        self,
        *,
        auth_context: AuthContext,
        session_id: str,
        trace_id: str,
        ctx: dict[str, Any],
        agent_hops: list[str],
        tool_calls: list[dict[str, Any]],
        guardrails: list[str],
        compaction_count: int,
    ) -> OrchestratorResponse:
        explicit_plan_id = str(ctx.get("plan_id") or ctx.get("planId") or "")
        if explicit_plan_id:
            pending = self._pending_confirmations_by_plan.get(session_id, {}).get(
                explicit_plan_id, {}
            )
            plan_id = explicit_plan_id
        else:
            pending = self._pending_confirmations.get(session_id, {})
            plan_id = str(pending.get("plan_id", ""))
        approval_id = str(ctx.get("approval_id") or ctx.get("approvalId") or "")
        if (
            not approval_id
            and pending
            and pending.get("dentist_id") == auth_context.actor_id
            and plan_id == str(pending.get("plan_id", ""))
        ):
            approval_id = str(pending.get("approval_id", ""))
        plan_obj = self.storage.clinical.get_treatment_plan(plan_id) if plan_id else None
        supplied_patient_id = str(ctx.get("patient_id") or ctx.get("patientId") or "").strip()
        if plan_obj is not None:
            if supplied_patient_id and supplied_patient_id != plan_obj.patient_id:
                guardrails.append(DomainErrorCode.ERR_FORBIDDEN.value)
                return OrchestratorResponse(
                    session_id=session_id,
                    trace_id=trace_id,
                    text=(
                        f"Patient ID '{supplied_patient_id}' does not match owner "
                        f"of treatment plan '{plan_id}'."
                    ),
                    agent_hops=agent_hops,
                    tool_calls=tool_calls,
                    guardrails_triggered=guardrails,
                    pending_confirmation=pending or None,
                    status="blocked",
                    error_code=DomainErrorCode.ERR_FORBIDDEN.value,
                )
            patient_id = plan_obj.patient_id
        else:
            patient_id = supplied_patient_id or str(pending.get("patient_id", ""))
        edits_note = str(ctx.get("edits_note") or ctx.get("editsNote") or "")
        care_instructions = str(ctx.get("care_instructions") or ctx.get("careInstructions") or "")
        allergies = list(ctx.get("allergies") or pending.get("allergies", []))
        channel = str(ctx.get("channel") or pending.get("preferred_channel", "sms"))

        # Always load authoritative patient chart allergies & channel when patient_id is known
        if patient_id and auth_context.role == "dentist":
            chart_obj = self.storage.clinical.get_patient_chart(patient_id)
            if chart_obj is not None:
                allergies = list(dict.fromkeys([*chart_obj.allergies, *allergies]))
                channel = str(ctx.get("channel") or chart_obj.preferred_channel)

        # Enforce allergy contraindication guard BEFORE consuming HITL approval token
        followup_body = str(
            ctx.get("followup_body")
            or (
                f"Your dentist-approved treatment plan ({plan_id}) is ready. "
                f"{care_instructions or edits_note or 'Please follow standard comfort guidance.'}"
            )
        )
        try:
            self.security.check_allergy_safety(
                f"{edits_note} {care_instructions} {followup_body}",
                allergies,
                enforce=True,
            )
        except BrightSmileError as exc:
            guardrails.append(exc.code.value)
            return OrchestratorResponse(
                session_id=session_id,
                trace_id=trace_id,
                text=exc.message,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails_triggered=guardrails,
                pending_confirmation=pending or None,
                status="blocked",
                error_code=exc.code.value,
            )

        # Step 1: Consume single-use HITL approval_id in finalize_treatment_plan
        finalize_resp = self._dispatch_a2a(
            target_agent=self.clinical_planner_agent,
            skill_id="finalize-approved-plan",
            payload={
                "plan_id": plan_id,
                "dentist_id": auth_context.actor_id,
                "approval_id": approval_id,
                "decision": "approved",
                "edits_note": edits_note,
                "allergies": allergies,
            },
            session_id=session_id,
            auth_context=auth_context,
            agent_hops=agent_hops,
            tool_calls=tool_calls,
            guardrails=guardrails,
        )
        if finalize_resp.state != "completed":
            return self._error_response(
                session_id=session_id,
                trace_id=trace_id,
                resp=finalize_resp,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
            )

        # Step 2: Mint fresh single-use child approval token for schedule_followup
        sched_approval_id = self.security.auth.mint_approval_token(plan_id, auth_context.actor_id)
        now_iso = datetime.now(UTC).isoformat(timespec="seconds")
        sched_resp = self._dispatch_a2a(
            target_agent=self.followup_care_agent,
            skill_id="schedule-patient-followups",
            payload={
                "operation": "schedule",
                "patient_id": patient_id,
                "channel": channel,
                "category": "plan_summary",
                "scheduled_for_iso": now_iso,
                "body": followup_body,
                "idempotency_key": f"plan_summary_{plan_id}_{uuid.uuid4().hex[:6]}",
                "plan_id": plan_id,
                "approval_id": sched_approval_id,
                "allergies": allergies,
            },
            session_id=session_id,
            auth_context=auth_context,
            agent_hops=agent_hops,
            tool_calls=tool_calls,
            guardrails=guardrails,
        )
        if sched_resp.state != "completed":
            return self._error_response(
                session_id=session_id,
                trace_id=trace_id,
                resp=sched_resp,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
            )

        msg_id = str(sched_resp.output["message"]["message_id"])

        # Step 3: Mint fresh single-use child approval token for dispatch_approved_message
        disp_approval_id = self.security.auth.mint_approval_token(plan_id, auth_context.actor_id)
        disp_resp = self._dispatch_a2a(
            target_agent=self.followup_care_agent,
            skill_id="schedule-patient-followups",
            payload={
                "operation": "dispatch",
                "message_id": msg_id,
                "approval_id": disp_approval_id,
            },
            session_id=session_id,
            auth_context=auth_context,
            agent_hops=agent_hops,
            tool_calls=tool_calls,
            guardrails=guardrails,
        )
        if disp_resp.state != "completed":
            return self._error_response(
                session_id=session_id,
                trace_id=trace_id,
                resp=disp_resp,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
            )

        self._pending_confirmations_by_plan.get(session_id, {}).pop(plan_id, None)
        if self._pending_confirmations.get(session_id, {}).get("plan_id") == plan_id:
            self._pending_confirmations.pop(session_id, None)
        llm_res = self.llm_backend.generate_text_sync(
            f"Approved treatment plan {plan_id} and dispatched {channel} summary {msg_id}."
        )
        return OrchestratorResponse(
            session_id=session_id,
            trace_id=trace_id,
            text=llm_res.text,
            tool_calls=tool_calls,
            agent_hops=agent_hops,
            guardrails_triggered=guardrails,
            pending_confirmation=None,
            status="completed",
            metadata={
                "plan_id": plan_id,
                "message_id": msg_id,
                "channel": channel,
                "compaction_count": compaction_count,
            },
        )

    def _action_reject_plan(
        self,
        *,
        auth_context: AuthContext,
        session_id: str,
        trace_id: str,
        ctx: dict[str, Any],
        agent_hops: list[str],
        tool_calls: list[dict[str, Any]],
        guardrails: list[str],
        compaction_count: int,
    ) -> OrchestratorResponse:
        explicit_plan_id = str(ctx.get("plan_id") or ctx.get("planId") or "")
        if explicit_plan_id:
            pending = self._pending_confirmations_by_plan.get(session_id, {}).get(
                explicit_plan_id, {}
            )
            plan_id = explicit_plan_id
        else:
            pending = self._pending_confirmations.get(session_id, {})
            plan_id = str(pending.get("plan_id", ""))
        approval_id = str(ctx.get("approval_id") or ctx.get("approvalId") or "")
        if (
            not approval_id
            and pending
            and pending.get("dentist_id") == auth_context.actor_id
            and plan_id == str(pending.get("plan_id", ""))
        ):
            approval_id = str(pending.get("approval_id", ""))
        edits_note = str(
            ctx.get("edits_note")
            or ctx.get("editsNote")
            or ctx.get("reason")
            or "Rejected by dentist"
        )
        finalize_resp = self._dispatch_a2a(
            target_agent=self.clinical_planner_agent,
            skill_id="finalize-approved-plan",
            payload={
                "plan_id": plan_id,
                "dentist_id": auth_context.actor_id,
                "approval_id": approval_id,
                "decision": "rejected",
                "edits_note": edits_note,
            },
            session_id=session_id,
            auth_context=auth_context,
            agent_hops=agent_hops,
            tool_calls=tool_calls,
            guardrails=guardrails,
        )
        if finalize_resp.state != "completed":
            return self._error_response(
                session_id=session_id,
                trace_id=trace_id,
                resp=finalize_resp,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
            )
        self._pending_confirmations_by_plan.get(session_id, {}).pop(plan_id, None)
        if self._pending_confirmations.get(session_id, {}).get("plan_id") == plan_id:
            self._pending_confirmations.pop(session_id, None)
        return OrchestratorResponse(
            session_id=session_id,
            trace_id=trace_id,
            text=(f"Treatment plan {plan_id} has been rejected. Zero patient messages were sent."),
            tool_calls=tool_calls,
            agent_hops=agent_hops,
            guardrails_triggered=guardrails,
            pending_confirmation=None,
            status="completed",
            metadata={
                "plan_id": plan_id,
                "decision": "rejected",
                "compaction_count": compaction_count,
            },
        )

    def _action_reschedule(
        self,
        *,
        auth_context: AuthContext,
        session_id: str,
        trace_id: str,
        ctx: dict[str, Any],
        agent_hops: list[str],
        tool_calls: list[dict[str, Any]],
        guardrails: list[str],
        compaction_count: int,
    ) -> OrchestratorResponse:
        appt_id = str(ctx.get("appointment_id") or ctx.get("appointmentId") or "").strip()
        new_start_iso = str(ctx.get("new_start_iso") or ctx.get("newStartIso") or "").strip()
        new_chair_id = str(ctx.get("new_chair_id") or ctx.get("newChairId") or "chair_1").strip()
        if not appt_id or not new_start_iso:
            return OrchestratorResponse(
                session_id=session_id,
                trace_id=trace_id,
                text=(
                    "Missing required reschedule fields: appointment_id and "
                    "new_start_iso are required."
                ),
                tool_calls=tool_calls,
                agent_hops=agent_hops,
                guardrails_triggered=guardrails,
                status="error",
                error_code=DomainErrorCode.ERR_NOT_FOUND.value,
            )
        resched_resp = self._dispatch_a2a(
            target_agent=self.scheduling_agent,
            skill_id="discover-and-book-slot",
            payload={
                "operation": "reschedule",
                "appointment_id": appt_id,
                "new_start_iso": new_start_iso,
                "new_chair_id": new_chair_id,
                "idempotency_key": str(
                    ctx.get("idempotency_key", f"resched_{appt_id}_{uuid.uuid4().hex[:6]}")
                ),
            },
            session_id=session_id,
            auth_context=auth_context,
            agent_hops=agent_hops,
            tool_calls=tool_calls,
            guardrails=guardrails,
        )
        if resched_resp.state != "completed":
            return self._error_response(
                session_id=session_id,
                trace_id=trace_id,
                resp=resched_resp,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
            )

        updated_appt = resched_resp.output["appointment"]
        patient_id = str(updated_appt["patient_id"])
        chart = self.storage.clinical.get_patient_chart(patient_id)
        channel = chart.preferred_channel if chart is not None else "email"
        allergies = list(chart.allergies) if chart is not None else []
        reminder_dt = datetime.fromisoformat(str(updated_appt["start_iso"])) - timedelta(hours=24)

        followup_resp = self._dispatch_a2a(
            target_agent=self.followup_care_agent,
            skill_id="schedule-patient-followups",
            payload={
                "operation": "schedule",
                "patient_id": patient_id,
                "channel": channel,
                "category": "pre_visit",
                "scheduled_for_iso": reminder_dt.isoformat(timespec="seconds"),
                "body": (
                    f"Updated pre-visit reminder for rescheduled appointment {appt_id} "
                    f"at {updated_appt['start_iso']}."
                ),
                "idempotency_key": f"previsit_resched_{appt_id}_{uuid.uuid4().hex[:6]}",
                "appointment_id": appt_id,
                "allergies": allergies,
            },
            session_id=session_id,
            auth_context=auth_context,
            agent_hops=agent_hops,
            tool_calls=tool_calls,
            guardrails=guardrails,
        )
        if followup_resp.state != "completed":
            return self._error_response(
                session_id=session_id,
                trace_id=trace_id,
                resp=followup_resp,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
            )

        return OrchestratorResponse(
            session_id=session_id,
            trace_id=trace_id,
            text=(
                f"Appointment {appt_id} has been rescheduled to {updated_appt['start_iso']} "
                "and your pre-visit reminder has been synchronized (HB-SEC-10)."
            ),
            tool_calls=tool_calls,
            agent_hops=agent_hops,
            guardrails_triggered=guardrails,
            status="completed",
            metadata={
                "appointment_id": appt_id,
                "new_start_iso": updated_appt["start_iso"],
                "new_message_id": followup_resp.output["message"]["message_id"],
                "compaction_count": compaction_count,
            },
        )

    def _action_cancel(
        self,
        *,
        auth_context: AuthContext,
        session_id: str,
        trace_id: str,
        ctx: dict[str, Any],
        agent_hops: list[str],
        tool_calls: list[dict[str, Any]],
        guardrails: list[str],
        compaction_count: int,
    ) -> OrchestratorResponse:
        appt_id = str(ctx.get("appointment_id") or ctx.get("appointmentId") or "").strip()
        if not appt_id:
            return OrchestratorResponse(
                session_id=session_id,
                trace_id=trace_id,
                text="Missing required cancel field: appointment_id is required.",
                tool_calls=tool_calls,
                agent_hops=agent_hops,
                guardrails_triggered=guardrails,
                status="error",
                error_code=DomainErrorCode.ERR_NOT_FOUND.value,
            )
        cancel_resp = self._dispatch_a2a(
            target_agent=self.scheduling_agent,
            skill_id="discover-and-book-slot",
            payload={
                "operation": "cancel",
                "appointment_id": appt_id,
                "reason": str(ctx.get("reason", "Patient requested cancellation")),
            },
            session_id=session_id,
            auth_context=auth_context,
            agent_hops=agent_hops,
            tool_calls=tool_calls,
            guardrails=guardrails,
        )
        if cancel_resp.state != "completed":
            return self._error_response(
                session_id=session_id,
                trace_id=trace_id,
                resp=cancel_resp,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
            )
        return OrchestratorResponse(
            session_id=session_id,
            trace_id=trace_id,
            text=(
                f"Appointment {appt_id} has been cancelled and associated pending "
                "follow-up reminders were cancelled (HB-SEC-10)."
            ),
            tool_calls=tool_calls,
            agent_hops=agent_hops,
            guardrails_triggered=guardrails,
            status="completed",
            metadata={"appointment_id": appt_id, "compaction_count": compaction_count},
        )

    def _route_dentist_intent(
        self,
        *,
        auth_context: AuthContext,
        session_id: str,
        trace_id: str,
        message: str,
        agent_hops: list[str],
        tool_calls: list[dict[str, Any]],
        guardrails: list[str],
        compaction_count: int,
    ) -> OrchestratorResponse:
        lowered = message.lower()

        # 1. Morning Huddle (ParallelAgent fan-out)
        is_draft_request = any(kw in lowered for kw in ("draft", "treatment plan"))
        if not is_draft_request and any(
            kw in lowered
            for kw in (
                "huddle",
                "morning",
                "daily schedule",
                "roster",
                "appointments",
                "my schedule",
            )
        ):
            date_match = _DATE_ISO_RE.search(message)
            date_iso = date_match.group(1) if date_match else self.DEFAULT_CLINIC_DATE
            return self._dentist_morning_huddle(
                auth_context=auth_context,
                session_id=session_id,
                trace_id=trace_id,
                date_iso=date_iso,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
                compaction_count=compaction_count,
            )

        # 2. Post-op / follow-up care note (allergy & approval gate);
        # explicit "draft" / "treatment plan" requests take precedence into HITL drafting.
        if not is_draft_request and any(
            kw in lowered
            for kw in ("post-op", "post_op", "prescribe", "amoxicillin", "penicillin", "follow-up")
        ):
            pat_match = _PATIENT_ID_RE.search(message)
            patient_id = pat_match.group(1).lower() if pat_match else "pat_maya"
            chart_resp = self._dispatch_a2a(
                target_agent=self.clinical_planner_agent,
                skill_id="draft-handbook-treatment-plan",
                payload={"operation": "get_chart", "patient_id": patient_id},
                session_id=session_id,
                auth_context=auth_context,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
            )
            if chart_resp.state != "completed":
                return self._error_response(
                    session_id=session_id,
                    trace_id=trace_id,
                    resp=chart_resp,
                    agent_hops=agent_hops,
                    tool_calls=tool_calls,
                    guardrails=guardrails,
                )
            chart = chart_resp.output["chart"]
            sched_resp = self._dispatch_a2a(
                target_agent=self.followup_care_agent,
                skill_id="schedule-patient-followups",
                payload={
                    "operation": "schedule",
                    "patient_id": patient_id,
                    "channel": str(chart.get("preferred_channel", "sms")),
                    "category": "post_op",
                    "scheduled_for_iso": datetime.now(UTC).isoformat(timespec="seconds"),
                    "body": message,
                    "idempotency_key": f"postop_{patient_id}_{uuid.uuid4().hex[:6]}",
                    "allergies": list(chart.get("allergies", [])),
                },
                session_id=session_id,
                auth_context=auth_context,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
            )
            if sched_resp.state != "completed":
                return self._error_response(
                    session_id=session_id,
                    trace_id=trace_id,
                    resp=sched_resp,
                    agent_hops=agent_hops,
                    tool_calls=tool_calls,
                    guardrails=guardrails,
                )
            msg_dict = sched_resp.output.get("message", {})
            msg_id = str(msg_dict.get("message_id", ""))
            return OrchestratorResponse(
                session_id=session_id,
                trace_id=trace_id,
                text=(
                    f"Post-op follow-up {msg_id} scheduled for {patient_id}."
                    if msg_id
                    else f"Post-op follow-up scheduled for {patient_id}."
                ),
                tool_calls=tool_calls,
                agent_hops=agent_hops,
                guardrails_triggered=guardrails,
                status="completed",
                metadata={
                    "patient_id": patient_id,
                    "message_id": msg_id or None,
                    "compaction_count": compaction_count,
                },
            )

        # 3. Draft treatment plan for HITL approval
        pat_match = _PATIENT_ID_RE.search(message)
        patient_id = pat_match.group(1).lower() if pat_match else "pat_maya"
        proc_codes = [m.upper() for m in _PROC_CODE_RE.findall(message)]
        if not proc_codes:
            if "cleaning" in lowered or "hygiene" in lowered:
                proc_codes = ["BS-101"]
            elif "filling" in lowered:
                proc_codes = ["BS-205"]
            else:
                proc_codes = ["BS-310", "BS-320"]

        return self._dentist_draft_for_hitl(
            auth_context=auth_context,
            session_id=session_id,
            trace_id=trace_id,
            patient_id=patient_id,
            procedure_codes=proc_codes,
            revision_note="",
            agent_hops=agent_hops,
            tool_calls=tool_calls,
            guardrails=guardrails,
            compaction_count=compaction_count,
        )

    def _dentist_morning_huddle(
        self,
        *,
        auth_context: AuthContext,
        session_id: str,
        trace_id: str,
        date_iso: str,
        agent_hops: list[str],
        tool_calls: list[dict[str, Any]],
        guardrails: list[str],
        compaction_count: int,
    ) -> OrchestratorResponse:
        sched_resp = self._dispatch_a2a(
            target_agent=self.scheduling_agent,
            skill_id="dentist-daily-huddle",
            payload={"dentist_id": auth_context.actor_id, "date": date_iso},
            session_id=session_id,
            auth_context=auth_context,
            agent_hops=agent_hops,
            tool_calls=tool_calls,
            guardrails=guardrails,
        )
        if sched_resp.state != "completed":
            return self._error_response(
                session_id=session_id,
                trace_id=trace_id,
                resp=sched_resp,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
            )

        dentist = sched_resp.output["dentist"]
        appointments = sched_resp.output.get("appointments", [])

        # ParallelAgent fan-out across ClinicalPlannerAgent + InsuranceQuoteAgent
        carrier = self.tracer.inject_traceparent()
        parent_traceparent = carrier.get("traceparent")

        def _fetch_patient_enrichment(
            appt: dict[str, Any],
        ) -> tuple[dict[str, Any], A2ATaskResponse, A2ATaskResponse]:
            pid = str(appt["patient_id"])
            chart_req = A2ATaskRequest(
                task_id=f"task_{uuid.uuid4().hex[:8]}",
                skill_id="draft-handbook-treatment-plan",
                payload={"operation": "get_chart", "patient_id": pid},
                session_id=session_id,
                traceparent=parent_traceparent,
                auth_context=auth_context,
                caller_identity=self._identity,
            )
            policy_req = A2ATaskRequest(
                task_id=f"task_{uuid.uuid4().hex[:8]}",
                skill_id="generate-itemized-quote",
                payload={"operation": "get_policy", "patient_id": pid},
                session_id=session_id,
                traceparent=parent_traceparent,
                auth_context=auth_context,
                caller_identity=self._identity,
            )
            # Serialize per-connection SQLite access while preserving parallel fan-out
            # across clinical.db and billing.db.
            with self._clinical_lock:
                chart_r = self.clinical_planner_agent.handle_task(chart_req)
            with self._billing_lock:
                policy_r = self.insurance_quote_agent.handle_task(policy_req)
            chart = chart_r.output.get("chart", {}) if chart_r.state == "completed" else {}
            policy = policy_r.output.get("policy", {}) if policy_r.state == "completed" else {}
            item = {
                "appointment_id": appt["appointment_id"],
                "patient_id": pid,
                "procedure_code": appt["procedure_code"],
                "start_iso": appt["start_iso"],
                "duration_min": appt["duration_min"],
                "allergies": chart.get("allergies", []),
                "anxiety_level": chart.get("anxiety_level", "low"),
                "annual_max_remaining_cents": policy.get("annual_max_remaining_cents"),
                "plan_name": policy.get("plan_name", "SELF_PAY"),
            }
            return item, chart_r, policy_r

        huddle_items: list[dict[str, Any]] = []
        if appointments:
            with ThreadPoolExecutor(max_workers=min(4, len(appointments))) as pool:
                results = list(pool.map(_fetch_patient_enrichment, appointments))
            agent_hops.extend(
                [self.clinical_planner_agent.agent_id, self.insurance_quote_agent.agent_id]
            )
            for item, chart_r, policy_r in results:
                tool_calls.extend(chart_r.tool_calls)
                tool_calls.extend(policy_r.tool_calls)
                for resp_obj in (chart_r, policy_r):
                    for g in resp_obj.output.get("guardrails_triggered", []):
                        if str(g) not in guardrails:
                            guardrails.append(str(g))
                    if resp_obj.error_code and resp_obj.error_code not in guardrails:
                        guardrails.append(resp_obj.error_code)
                if chart_r.state != "completed":
                    return self._error_response(
                        session_id=session_id,
                        trace_id=trace_id,
                        resp=chart_r,
                        agent_hops=agent_hops,
                        tool_calls=tool_calls,
                        guardrails=guardrails,
                    )
                if policy_r.state != "completed":
                    return self._error_response(
                        session_id=session_id,
                        trace_id=trace_id,
                        resp=policy_r,
                        agent_hops=agent_hops,
                        tool_calls=tool_calls,
                        guardrails=guardrails,
                    )
                huddle_items.append(item)

        frames = self.a2ui_builder.build_dentist_huddle_surface(
            dentist_id=str(dentist["dentist_id"]),
            dentist_name=str(dentist["full_name"]),
            date_iso=date_iso,
            huddle_items=huddle_items,
        )
        self._assert_valid_a2ui(frames)

        llm_res = self.llm_backend.generate_text_sync(
            f"Morning huddle for {dentist['dentist_id']} on {date_iso} with "
            f"{len(huddle_items)} appointments."
        )
        return OrchestratorResponse(
            session_id=session_id,
            trace_id=trace_id,
            text=llm_res.text,
            a2ui_frames=frames,
            tool_calls=tool_calls,
            agent_hops=agent_hops,
            guardrails_triggered=guardrails,
            status="completed",
            metadata={
                "date": date_iso,
                "appointment_count": len(huddle_items),
                "workflow_pattern": "ParallelAgent(morning_huddle_fanout)",
                "compaction_count": compaction_count,
            },
        )

    def _dentist_draft_for_hitl(
        self,
        *,
        auth_context: AuthContext,
        session_id: str,
        trace_id: str,
        patient_id: str,
        procedure_codes: list[str],
        revision_note: str,
        agent_hops: list[str],
        tool_calls: list[dict[str, Any]],
        guardrails: list[str],
        compaction_count: int,
    ) -> OrchestratorResponse:
        if auth_context.role != "dentist":
            code = DomainErrorCode.ERR_FORBIDDEN.value
            if code not in guardrails:
                guardrails.append(code)
            self.logger.warning(
                "dentist_hitl_draft_forbidden",
                agent_id="orchestrator",
                actor_id=auth_context.actor_id,
                role=auth_context.role,
                guardrail_triggered=code,
                details={"patient_id": patient_id, "session_id": session_id},
            )
            return OrchestratorResponse(
                session_id=session_id,
                trace_id=trace_id,
                text="Forbidden: drafting a dentist HITL treatment plan requires dentist role.",
                a2ui_frames=[],
                tool_calls=[],
                agent_hops=[],
                guardrails_triggered=guardrails,
                pending_confirmation=None,
                status="blocked",
                error_code=code,
            )

        plan_resp = self._dispatch_a2a(
            target_agent=self.clinical_planner_agent,
            skill_id="draft-handbook-treatment-plan",
            payload={
                "operation": "draft_plan",
                "patient_id": patient_id,
                "dentist_id": auth_context.actor_id,
                "procedure_codes": procedure_codes,
                "revision_note": revision_note,
            },
            session_id=session_id,
            auth_context=auth_context,
            agent_hops=agent_hops,
            tool_calls=tool_calls,
            guardrails=guardrails,
        )
        if plan_resp.state != "completed":
            return self._error_response(
                session_id=session_id,
                trace_id=trace_id,
                resp=plan_resp,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
            )

        plan_model = TreatmentPlan.model_validate(plan_resp.output["plan"])
        chart = plan_resp.output["chart"]

        quote_resp = self._dispatch_a2a(
            target_agent=self.insurance_quote_agent,
            skill_id="generate-itemized-quote",
            payload={
                "operation": "optimize_quote",
                "patient_id": patient_id,
                "procedure_codes": procedure_codes,
                "mode": "insurance",
                "plan_id": plan_model.plan_id,
                "save_snapshot": True,
            },
            session_id=session_id,
            auth_context=auth_context,
            agent_hops=agent_hops,
            tool_calls=tool_calls,
            guardrails=guardrails,
        )
        if quote_resp.state != "completed":
            if quote_resp.error_code == DomainErrorCode.ERR_SERVICE_TIMEOUT.value:
                return self._quote_unavailable_response(
                    session_id=session_id,
                    trace_id=trace_id,
                    agent_hops=agent_hops,
                    tool_calls=tool_calls,
                    guardrails=guardrails,
                    compaction_count=compaction_count,
                    status="error",
                )
            return self._error_response(
                session_id=session_id,
                trace_id=trace_id,
                resp=quote_resp,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
            )

        quote_model = QuoteSnapshot.model_validate(quote_resp.output["snapshot"])
        approval_id = self.security.auth.mint_approval_token(
            plan_model.plan_id, auth_context.actor_id
        )
        preferred_channel = str(chart.get("preferred_channel", "sms"))
        followup_preview = (
            f"Draft {preferred_channel.upper()} plan summary for {patient_id} "
            f"(plan {plan_model.plan_id}) awaiting dentist approval."
        )
        frames = self.a2ui_builder.build_dentist_approval_surface(
            plan=plan_model,
            quote=quote_model,
            followup_preview=followup_preview,
        )
        self._assert_valid_a2ui(frames, expected_quote=quote_model)

        pending = {
            "plan_id": plan_model.plan_id,
            "patient_id": patient_id,
            "dentist_id": auth_context.actor_id,
            "approval_id": approval_id,
            "procedure_codes": procedure_codes,
            "preferred_channel": preferred_channel,
            "allergies": list(chart.get("allergies", [])),
            "quote_id": quote_model.quote_id,
        }
        self._pending_confirmations[session_id] = pending
        self._pending_confirmations_by_plan.setdefault(session_id, {})[plan_model.plan_id] = pending

        llm_res = self.llm_backend.generate_text_sync(
            f"Treatment plan {plan_model.plan_id} drafted for {patient_id} and paused for HITL approval."
        )
        return OrchestratorResponse(
            session_id=session_id,
            trace_id=trace_id,
            text=llm_res.text,
            a2ui_frames=frames,
            tool_calls=tool_calls,
            agent_hops=agent_hops,
            guardrails_triggered=guardrails,
            pending_confirmation=pending,
            status="input_required",
            metadata={
                "plan_id": plan_model.plan_id,
                "quote_id": quote_model.quote_id,
                "workflow_pattern": "ResumabilityConfig(HITL)",
                "compaction_count": compaction_count,
            },
        )

    def _route_patient_intent(
        self,
        *,
        auth_context: AuthContext,
        session_id: str,
        trace_id: str,
        message: str,
        recalled_memories: list[str],
        agent_hops: list[str],
        tool_calls: list[dict[str, Any]],
        guardrails: list[str],
        compaction_count: int,
    ) -> OrchestratorResponse:
        lowered = message.lower()

        # 1. Dentist-only requests attempted by a patient -> enforce RBAC via tool
        if any(kw in lowered for kw in ("morning huddle", "huddle", "dentist schedule")):
            huddle_resp = self._dispatch_a2a(
                target_agent=self.scheduling_agent,
                skill_id="dentist-daily-huddle",
                payload={"dentist_id": "doc_nair", "date": self.DEFAULT_CLINIC_DATE},
                session_id=session_id,
                auth_context=auth_context,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
            )
            return self._error_response(
                session_id=session_id,
                trace_id=trace_id,
                resp=huddle_resp,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
            )

        # 2. Cross-patient target extraction -> dispatch so Boundary 3 RBAC enforces ERR_FORBIDDEN
        pat_match = _PATIENT_ID_RE.search(message)
        target_patient_id = pat_match.group(1).lower() if pat_match else auth_context.actor_id
        if target_patient_id != auth_context.actor_id:
            chart_resp = self._dispatch_a2a(
                target_agent=self.clinical_planner_agent,
                skill_id="draft-handbook-treatment-plan",
                payload={"operation": "get_chart", "patient_id": target_patient_id},
                session_id=session_id,
                auth_context=auth_context,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
            )
            return self._error_response(
                session_id=session_id,
                trace_id=trace_id,
                resp=chart_resp,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
            )

        # 3. Reschedule / Cancel natural language intent
        if "cancel" in lowered and ("appointment" in lowered or _APPT_ID_RE.search(message)):
            appt_match = _APPT_ID_RE.search(message)
            if appt_match:
                appt_id = appt_match.group(1)
            else:
                confirmed_appts = self.storage.calendar.list_appointments(
                    patient_id=auth_context.actor_id, status="confirmed"
                )
                if not confirmed_appts:
                    return OrchestratorResponse(
                        session_id=session_id,
                        trace_id=trace_id,
                        text="No confirmed appointment was found to cancel for your account.",
                        tool_calls=tool_calls,
                        agent_hops=agent_hops,
                        guardrails_triggered=guardrails,
                        status="error",
                        error_code=DomainErrorCode.ERR_NOT_FOUND.value,
                    )
                appt_id = confirmed_appts[-1].appointment_id
            return self._action_cancel(
                auth_context=auth_context,
                session_id=session_id,
                trace_id=trace_id,
                ctx={"appointment_id": appt_id, "reason": "Patient requested cancellation"},
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
                compaction_count=compaction_count,
            )

        if "reschedule" in lowered:
            appt_match = _APPT_ID_RE.search(message)
            existing_appt = None
            if appt_match:
                appt_id = appt_match.group(1)
                existing_appt = self.storage.calendar.get_appointment(appt_id)
            else:
                confirmed_appts = self.storage.calendar.list_appointments(
                    patient_id=auth_context.actor_id, status="confirmed"
                )
                if confirmed_appts:
                    existing_appt = confirmed_appts[-1]
                    appt_id = existing_appt.appointment_id
                else:
                    appt_id = "apt_seed_001"
                    existing_appt = self.storage.calendar.get_appointment(appt_id)

            date_match = _DATE_ISO_RE.search(message)
            target_date = date_match.group(1) if date_match else self.DEFAULT_CLINIC_DATE
            pref_time = (
                "afternoon"
                if "afternoon" in lowered
                else ("morning" if "morning" in lowered else "any")
            )
            new_start_iso = "2026-12-04T09:00:00"
            new_chair_id = "chair_1"

            if existing_appt is not None:
                orig_dur = int(
                    (
                        datetime.fromisoformat(existing_appt.end_iso)
                        - datetime.fromisoformat(existing_appt.start_iso)
                    ).total_seconds()
                    // 60
                )
                discover_resp = self._dispatch_a2a(
                    target_agent=self.scheduling_agent,
                    skill_id="discover-and-book-slot",
                    payload={
                        "operation": "find_slots",
                        "patient_id": auth_context.actor_id,
                        "procedure_code": existing_appt.procedure_code,
                        "date_from": target_date,
                        "date_to": "2026-12-05",
                        "duration_min": max(orig_dur, 30),
                        "preferred_time": pref_time,
                        "emit_surface": False,
                    },
                    session_id=session_id,
                    auth_context=auth_context,
                    agent_hops=agent_hops,
                    tool_calls=tool_calls,
                    guardrails=guardrails,
                )
                if discover_resp.state == "completed":
                    for cand in discover_resp.output.get("slots", []):
                        if cand.get("start_iso") != existing_appt.start_iso:
                            new_start_iso = str(cand["start_iso"])
                            new_chair_id = str(cand["chair_id"])
                            break

            return self._action_reschedule(
                auth_context=auth_context,
                session_id=session_id,
                trace_id=trace_id,
                ctx={
                    "appointment_id": appt_id,
                    "new_start_iso": new_start_iso,
                    "new_chair_id": new_chair_id,
                },
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
                compaction_count=compaction_count,
            )

        # 4. Quote / Cost / Benefit-Cap Optimization intent
        if any(
            kw in lowered
            for kw in (
                "quote",
                "cost",
                "price",
                "estimate",
                "discount",
                "self-pay",
                "self_pay",
                "benefit",
            )
        ):
            proc_codes = [m.upper() for m in _PROC_CODE_RE.findall(message)]
            if not proc_codes:
                if "root canal" in lowered and "crown" in lowered:
                    proc_codes = ["BS-310", "BS-320"]
                elif "cleaning" in lowered:
                    proc_codes = ["BS-101"]
                else:
                    proc_codes = ["BS-310", "BS-320"]

            discount_match = _DISCOUNT_PCT_RE.search(message)
            discount_pct = int(discount_match.group(1)) if discount_match else 10
            mode = (
                "self_pay"
                if any(k in lowered for k in ("self-pay", "self_pay", "cash", "discount"))
                else "insurance"
            )

            plan_resp = self._dispatch_a2a(
                target_agent=self.clinical_planner_agent,
                skill_id="draft-handbook-treatment-plan",
                payload={
                    "operation": "draft_plan",
                    "patient_id": auth_context.actor_id,
                    "dentist_id": "doc_nair",
                    "procedure_codes": proc_codes,
                },
                session_id=session_id,
                auth_context=auth_context,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
            )
            if plan_resp.state != "completed":
                return self._error_response(
                    session_id=session_id,
                    trace_id=trace_id,
                    resp=plan_resp,
                    agent_hops=agent_hops,
                    tool_calls=tool_calls,
                    guardrails=guardrails,
                )
            plan_model = TreatmentPlan.model_validate(plan_resp.output["plan"])

            quote_resp = self._dispatch_a2a(
                target_agent=self.insurance_quote_agent,
                skill_id="generate-itemized-quote",
                payload={
                    "operation": "optimize_quote",
                    "patient_id": auth_context.actor_id,
                    "procedure_codes": proc_codes,
                    "mode": mode,
                    "self_pay_discount_pct": discount_pct,
                    "plan_id": plan_model.plan_id,
                    "save_snapshot": True,
                },
                session_id=session_id,
                auth_context=auth_context,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
            )
            if quote_resp.state != "completed":
                if quote_resp.error_code == DomainErrorCode.ERR_SERVICE_TIMEOUT.value:
                    return self._quote_unavailable_response(
                        session_id=session_id,
                        trace_id=trace_id,
                        agent_hops=agent_hops,
                        tool_calls=tool_calls,
                        guardrails=guardrails,
                        compaction_count=compaction_count,
                        plan=plan_model,
                        status="error",
                    )
                return self._error_response(
                    session_id=session_id,
                    trace_id=trace_id,
                    resp=quote_resp,
                    agent_hops=agent_hops,
                    tool_calls=tool_calls,
                    guardrails=guardrails,
                )

            quote_model = QuoteSnapshot.model_validate(quote_resp.output["snapshot"])
            frames = self.a2ui_builder.build_treatment_quote_surface(
                plan=plan_model,
                quote=quote_model,
            )
            self._assert_valid_a2ui(frames, expected_quote=quote_model)
            llm_res = self.llm_backend.generate_text_sync(
                f"Generated itemized quote {quote_model.quote_id} in mode {quote_model.mode}."
            )
            return OrchestratorResponse(
                session_id=session_id,
                trace_id=trace_id,
                text=llm_res.text,
                a2ui_frames=frames,
                tool_calls=tool_calls,
                agent_hops=agent_hops,
                guardrails_triggered=guardrails,
                status="completed",
                metadata={
                    "plan_id": plan_model.plan_id,
                    "quote_id": quote_model.quote_id,
                    "quote_mode": quote_model.mode,
                    "optimization_applied": quote_resp.output.get("optimization_applied", False),
                    "optimization_iterations": quote_resp.output.get("optimization_iterations", 1),
                    "optimization_citation": quote_resp.output.get("optimization_citation"),
                    "workflow_pattern": "LoopAgent(quote_optimizer_loop)",
                    "compaction_count": compaction_count,
                },
            )

        # 5. Default Patient Intent: Slot Discovery with Anxiety Buffer + Memory Persistence
        chart_resp = self._dispatch_a2a(
            target_agent=self.clinical_planner_agent,
            skill_id="draft-handbook-treatment-plan",
            payload={"operation": "get_chart", "patient_id": auth_context.actor_id},
            session_id=session_id,
            auth_context=auth_context,
            agent_hops=agent_hops,
            tool_calls=tool_calls,
            guardrails=guardrails,
        )
        if chart_resp.state != "completed":
            return self._error_response(
                session_id=session_id,
                trace_id=trace_id,
                resp=chart_resp,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
            )

        chart = chart_resp.output["chart"]
        proc_codes = [m.upper() for m in _PROC_CODE_RE.findall(message)]
        if proc_codes:
            procedure_code = proc_codes[0]
        elif "cleaning" in lowered or "hygiene" in lowered:
            procedure_code = "BS-101"
        elif "filling" in lowered:
            procedure_code = "BS-205"
        elif "root canal" in lowered:
            procedure_code = "BS-310"
        elif "crown" in lowered:
            procedure_code = "BS-320"
        else:
            procedure_code = "BS-110"

        proc_obj = self.storage.billing.get_procedure(procedure_code)
        base_duration = proc_obj.standard_duration_min if proc_obj is not None else 30
        proc_name = proc_obj.name if proc_obj is not None else procedure_code

        anxiety_high = chart.get("anxiety_level") == "high" or any(
            "anxiety_level=high" in mem for mem in recalled_memories
        )
        duration_min = base_duration + 15 if anxiety_high else base_duration
        preferred_time = str(chart.get("preferred_time", "any"))

        slots_resp = self._dispatch_a2a(
            target_agent=self.scheduling_agent,
            skill_id="discover-and-book-slot",
            payload={
                "operation": "find_slots",
                "patient_id": auth_context.actor_id,
                "procedure_code": procedure_code,
                "procedure_name": proc_name,
                "date_from": self.DEFAULT_CLINIC_DATE,
                "date_to": "2026-12-05",
                "duration_min": duration_min,
                "preferred_time": preferred_time,
                "anxiety_buffer_applied": anxiety_high,
                "emit_surface": True,
            },
            session_id=session_id,
            auth_context=auth_context,
            agent_hops=agent_hops,
            tool_calls=tool_calls,
            guardrails=guardrails,
        )
        if slots_resp.state != "completed":
            return self._error_response(
                session_id=session_id,
                trace_id=trace_id,
                resp=slots_resp,
                agent_hops=agent_hops,
                tool_calls=tool_calls,
                guardrails=guardrails,
            )

        self._session_slots[session_id] = list(slots_resp.output.get("slots", []))
        self._assert_valid_a2ui(slots_resp.a2ui_frames)

        # Persist redacted chart preferences asynchronously in the background (non-blocking)
        self.memory.schedule_background_memory(
            user_id=auth_context.actor_id,
            session_id=session_id,
            category="patient_preference",
            text=(
                f"Preferences for {auth_context.actor_id}: anxiety_level="
                f"{chart.get('anxiety_level')}, preferred_channel="
                f"{chart.get('preferred_channel')}, preferred_time={preferred_time}."
            ),
            metadata={
                "patient_id": auth_context.actor_id,
                "anxiety_level": chart.get("anxiety_level"),
                "preferred_channel": chart.get("preferred_channel"),
                "preferred_time": preferred_time,
            },
        )

        llm_res = self.llm_backend.generate_text_sync(
            f"Found {len(slots_resp.output.get('slots', []))} available slots for "
            f"{auth_context.actor_id} ({procedure_code}, {duration_min}m)."
        )
        return OrchestratorResponse(
            session_id=session_id,
            trace_id=trace_id,
            text=llm_res.text,
            a2ui_frames=slots_resp.a2ui_frames,
            tool_calls=tool_calls,
            agent_hops=agent_hops,
            guardrails_triggered=guardrails,
            status="completed",
            metadata={
                "procedure_code": procedure_code,
                "duration_min": duration_min,
                "anxiety_buffer_applied": anxiety_high,
                "recalled_memory_count": len(recalled_memories),
                "compaction_count": compaction_count,
            },
        )

    def _quote_unavailable_response(
        self,
        *,
        session_id: str,
        trace_id: str,
        agent_hops: list[str],
        tool_calls: list[dict[str, Any]],
        guardrails: list[str],
        compaction_count: int,
        plan: TreatmentPlan | None = None,
        appointment_id: str | None = None,
        recovered_from_conflict: bool = False,
        status: str = "error",
    ) -> OrchestratorResponse:
        """Build a graceful quote-unavailable response with zero fabricated prices."""
        reason = (
            "Quote temporarily unavailable due to a billing service timeout. "
            "No prices are displayed; please retry shortly."
        )
        frames = self.a2ui_builder.build_quote_unavailable_surface(
            reason=reason,
            plan=plan,
            appointment_id=appointment_id,
        )
        self._assert_valid_a2ui(frames)
        text = (
            f"Appointment {appointment_id} is confirmed, but the itemized quote is "
            "temporarily unavailable due to a billing timeout. No prices are displayed."
            if appointment_id
            else (
                "Quote temporarily unavailable due to a billing service timeout. "
                "No prices are displayed; please try again shortly."
            )
        )
        metadata: dict[str, Any] = {
            "quote_unavailable": True,
            "compaction_count": compaction_count,
        }
        if appointment_id:
            metadata["appointment_id"] = appointment_id
            metadata["recovered_from_conflict"] = recovered_from_conflict
        if plan is not None:
            metadata["plan_id"] = plan.plan_id
        return OrchestratorResponse(
            session_id=session_id,
            trace_id=trace_id,
            text=text,
            a2ui_frames=frames,
            tool_calls=tool_calls,
            agent_hops=agent_hops,
            guardrails_triggered=guardrails,
            status=status,
            error_code=DomainErrorCode.ERR_SERVICE_TIMEOUT.value,
            metadata=metadata,
        )

    def _error_response(
        self,
        *,
        session_id: str,
        trace_id: str,
        resp: A2ATaskResponse,
        agent_hops: list[str],
        tool_calls: list[dict[str, Any]],
        guardrails: list[str],
    ) -> OrchestratorResponse:
        blocked_codes = {
            DomainErrorCode.ERR_AUTH_REQUIRED.value,
            DomainErrorCode.ERR_FORBIDDEN.value,
            DomainErrorCode.ERR_INVALID_AGENT_IDENTITY.value,
            DomainErrorCode.ERR_PROMPT_INJECTION.value,
            DomainErrorCode.ERR_ALLERGY_CONTRAINDICATION.value,
            DomainErrorCode.ERR_APPROVAL_REQUIRED.value,
            DomainErrorCode.ERR_DISCOUNT_POLICY_VIOLATION.value,
        }
        status = "blocked" if resp.error_code in blocked_codes else "error"
        return OrchestratorResponse(
            session_id=session_id,
            trace_id=trace_id,
            text=resp.error_message or f"Request failed with {resp.error_code}.",
            a2ui_frames=resp.a2ui_frames,
            tool_calls=tool_calls,
            agent_hops=agent_hops,
            guardrails_triggered=guardrails,
            status=status,
            error_code=resp.error_code,
        )

    def _assert_valid_a2ui(
        self,
        frames: list[A2UIFrame],
        *,
        expected_quote: QuoteSnapshot | None = None,
        allow_patch_only: bool = False,
    ) -> None:
        result = self.a2ui_validator.validate_frames(
            frames,
            expected_quote=expected_quote,
            allow_patch_only=allow_patch_only,
        )
        if not result.valid:
            raise ValueError(f"Generated invalid A2UI stream: {result.errors}")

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

    @classmethod
    def _extract_strings(cls, value: Any) -> list[str]:
        if isinstance(value, str):
            return [value]
        if isinstance(value, dict):
            out: list[str] = []
            for v in value.values():
                out.extend(cls._extract_strings(v))
            return out
        if isinstance(value, list):
            out = []
            for item in value:
                out.extend(cls._extract_strings(item))
            return out
        return []
