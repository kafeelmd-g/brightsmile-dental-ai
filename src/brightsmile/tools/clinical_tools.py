"""Clinical knowledge-base & treatment plan ADK function toolset (4 tools + TOC resource)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from google.adk.tools import FunctionTool

from brightsmile.models.auth import (
    AgentIdentity,
    AuthContext,
    AuthorizationError,
    DomainErrorCode,
    DomainToolError,
)
from brightsmile.models.clinic import TreatmentPhase, TreatmentPlan
from brightsmile.models.tool_schemas import (
    HandbookSearchHit,
    HandbookSearchResponse,
    PatientChartResponse,
    SafeToolExecutor,
    ToolErrorResponse,
    TreatmentPlanResponse,
)
from brightsmile.security.injection import AllergySafetyGuard
from brightsmile.storage.database import ClinicalRepository
from brightsmile.storage.handbook_rag import HandbookRAGService
from brightsmile.tools.chaos import (
    ApprovalVerifier,
    AuthorizeHook,
    BaseDomainToolset,
    ChaosController,
    ContextProvider,
)


class ClinicalKBToolset(BaseDomainToolset):
    """Class-based ADK toolset managing patient charts, Handbook RAG, and HITL treatment plans."""

    def __init__(
        self,
        clinical_repo: ClinicalRepository,
        handbook_rag: HandbookRAGService,
        chaos: ChaosController | None = None,
        authorize_hook: AuthorizeHook | None = None,
        context_provider: ContextProvider | None = None,
        approval_verifier: ApprovalVerifier | None = None,
        allergy_guard: AllergySafetyGuard | None = None,
    ) -> None:
        super().__init__(
            chaos=chaos,
            authorize_hook=authorize_hook,
            context_provider=context_provider,
            approval_verifier=approval_verifier,
        )
        self._clinical = clinical_repo
        self._rag = handbook_rag
        self._allergy_guard = allergy_guard or AllergySafetyGuard()

    def get_handbook_toc(self) -> dict[str, Any]:
        """Read-only resource (`handbook://toc`): all 12 synthetic HB-SEC chapters."""
        return {
            "resource_uri": "handbook://toc",
            "sections": self._rag.list_toc(),
        }

    def get_patient_chart(
        self,
        patient_id: str,
        *,
        auth_context: AuthContext | None = None,
        agent_identity: AgentIdentity | None = None,
    ) -> dict[str, Any]:
        """Return a patient's synthetic chart and active treatment plans."""
        self._authorize(
            "get_patient_chart",
            target_patient_id=patient_id,
            auth_context=auth_context,
            agent_identity=agent_identity,
        )
        self.chaos.check_before_tool("get_patient_chart")

        chart = self._clinical.get_patient_chart(patient_id)
        if chart is None:
            raise DomainToolError(
                DomainErrorCode.ERR_NOT_FOUND,
                f"Patient chart '{patient_id}' not found.",
                {"patient_id": patient_id},
            )
        notes = self.chaos.maybe_inject_note(chart.medical_notes, "get_patient_chart")
        plans = self._clinical.list_treatment_plans(patient_id=patient_id)
        payload = chart.model_dump()
        payload["medical_notes"] = notes
        payload["active_plans"] = [plan.model_dump() for plan in plans]
        return payload

    def search_handbook(
        self,
        query: str,
        top_k: int = 4,
        *,
        auth_context: AuthContext | None = None,
        agent_identity: AgentIdentity | None = None,
    ) -> dict[str, Any]:
        """Hybrid BM25 + TF-IDF cosine search over synthetic HB-SEC-01..12 chapters."""
        self._authorize(
            "search_handbook",
            target_patient_id=None,
            auth_context=auth_context,
            agent_identity=agent_identity,
        )
        self.chaos.check_before_tool("search_handbook")
        hits = self._rag.search(query=query, top_k=top_k)
        return {"query": query, "results": [hit.model_dump() for hit in hits]}

    def draft_treatment_plan(
        self,
        patient_id: str,
        dentist_id: str,
        phases: list[dict[str, Any]],
        citations: list[str],
        appointment_id: str | None = None,
        summary: str | None = None,
        *,
        auth_context: AuthContext | None = None,
        agent_identity: AgentIdentity | None = None,
    ) -> dict[str, Any]:
        """Persist a handbook-grounded treatment plan in pending_approval status."""
        self._authorize(
            "draft_treatment_plan",
            target_patient_id=patient_id,
            auth_context=auth_context,
            agent_identity=agent_identity,
        )
        self.chaos.check_before_tool("draft_treatment_plan")

        if not phases:
            raise DomainToolError(
                DomainErrorCode.ERR_UNGROUNDED_PLAN,
                "Treatment plan must contain at least one phase.",
                {"patient_id": patient_id},
            )

        valid_ids = self._rag.valid_section_ids()
        if not citations or any(sec not in valid_ids for sec in citations):
            invalid = [sec for sec in citations if sec not in valid_ids]
            raise DomainToolError(
                DomainErrorCode.ERR_UNGROUNDED_PLAN,
                (
                    "Treatment plan requires valid handbook citations (HB-SEC-01..12). "
                    f"Invalid or empty citations: {invalid}."
                ),
                {"citations": citations, "invalid_citations": invalid},
            )

        chart = self._clinical.get_patient_chart(patient_id)
        if chart is None:
            raise DomainToolError(
                DomainErrorCode.ERR_NOT_FOUND,
                f"Patient '{patient_id}' not found.",
                {"patient_id": patient_id},
            )

        normalized_phases: list[TreatmentPhase] = []
        for idx, phase in enumerate(phases, start=1):
            p = dict(phase)
            if "phase_num" not in p:
                p["phase_num"] = int(p.pop("phase", idx))
            if "procedure_codes" not in p and "procedure_code" in p:
                p["procedure_codes"] = [str(p.pop("procedure_code"))]
            if "rationale" not in p and "notes" in p:
                p["rationale"] = str(p.pop("notes"))
            if "title" not in p:
                codes_str = ", ".join(p.get("procedure_codes", []))
                p["title"] = f"Phase {p['phase_num']}: {codes_str or 'Clinical Care'}"
            normalized_phases.append(TreatmentPhase(**p))
        parsed_phases = normalized_phases

        clinical_text = " ".join(
            part for phase in parsed_phases for part in (phase.title, phase.rationale) if part
        )
        if summary:
            clinical_text = f"{clinical_text} {summary}".strip()
        self._allergy_guard.enforce(clinical_text, chart.allergies)
        now_iso = datetime.now(UTC).isoformat(timespec="seconds")
        plan = TreatmentPlan(
            plan_id=f"pl_{uuid.uuid4().hex[:8]}",
            patient_id=patient_id,
            dentist_id=dentist_id,
            appointment_id=appointment_id,
            status="pending_approval",
            phases=parsed_phases,
            citations=list(dict.fromkeys(citations)),
            approval_id=None,
            approved_by=None,
            updated_at=now_iso,
        )
        saved = self._clinical.create_treatment_plan(plan)
        result = saved.model_dump()
        result["requires_dentist_approval"] = True
        return result

    def finalize_treatment_plan(
        self,
        plan_id: str,
        dentist_id: str,
        approval_id: str | None = None,
        decision: str = "approved",
        edits_note: str = "",
        *,
        auth_context: AuthContext | None = None,
        agent_identity: AgentIdentity | None = None,
    ) -> dict[str, Any]:
        """Finalize a pending treatment plan to approved or rejected using a verified approval_id."""
        existing = self._clinical.get_treatment_plan(plan_id)
        if existing is None:
            self._authorize(
                "finalize_treatment_plan",
                target_patient_id=None,
                auth_context=auth_context,
                agent_identity=agent_identity,
            )
            raise DomainToolError(
                DomainErrorCode.ERR_NOT_FOUND,
                f"Treatment plan '{plan_id}' not found.",
                {"plan_id": plan_id},
            )

        resolved_auth, _ = self._authorize(
            "finalize_treatment_plan",
            target_patient_id=existing.patient_id,
            auth_context=auth_context,
            agent_identity=agent_identity,
        )
        if resolved_auth is not None and dentist_id != resolved_auth.actor_id:
            raise AuthorizationError(
                (
                    f"Authenticated dentist '{resolved_auth.actor_id}' cannot finalize "
                    f"treatment plan '{plan_id}' on behalf of '{dentist_id}'."
                ),
                {
                    "plan_id": plan_id,
                    "actor_id": resolved_auth.actor_id,
                    "dentist_id": dentist_id,
                },
            )
        self.chaos.check_before_tool("finalize_treatment_plan")

        if existing.status != "pending_approval":
            raise DomainToolError(
                DomainErrorCode.ERR_APPROVAL_REQUIRED,
                (
                    f"Treatment plan '{plan_id}' is already finalized with status "
                    f"'{existing.status}' and cannot be finalized again."
                ),
                {"plan_id": plan_id, "status": existing.status},
            )

        if decision not in {"approved", "rejected"}:
            raise DomainToolError(
                DomainErrorCode.ERR_APPROVAL_REQUIRED,
                f"Invalid decision '{decision}'; must be 'approved' or 'rejected'.",
                {"plan_id": plan_id, "decision": decision},
            )

        if approval_id is None or not self._verify_approval(approval_id, plan_id, dentist_id):
            raise DomainToolError(
                DomainErrorCode.ERR_APPROVAL_REQUIRED,
                f"Valid dentist approval_id is required to finalize plan '{plan_id}'.",
                {"plan_id": plan_id, "dentist_id": dentist_id},
            )

        now_iso = datetime.now(UTC).isoformat(timespec="seconds")
        updated = self._clinical.finalize_treatment_plan(
            plan_id=plan_id,
            decision=decision,
            approval_id=approval_id,
            approved_by=dentist_id,
            updated_at=now_iso,
        )
        result = updated.model_dump()
        if edits_note:
            result["edits_note"] = edits_note
        return result

    def as_adk_tools(self) -> list[FunctionTool]:
        """Expose all 4 clinical tools as typed Google ADK FunctionTool wrappers."""

        def get_patient_chart(
            patient_id: str,
        ) -> PatientChartResponse | ToolErrorResponse:
            """Retrieve a synthetic patient's clinical chart, allergies, preferences, and plans.

            Args:
                patient_id: Synthetic patient identifier (e.g., ``pat_maya``).

            Returns:
                A ``PatientChartResponse`` containing allergies, anxiety level, channel/time
                preferences, and active plans, or a ``ToolErrorResponse`` on RBAC/lookup error.
            """

            def _exec() -> PatientChartResponse:
                raw = self.get_patient_chart(patient_id=patient_id)
                return PatientChartResponse.model_validate(raw)

            return SafeToolExecutor.run("get_patient_chart", _exec)

        def search_handbook(
            query: str,
            top_k: int = 4,
        ) -> HandbookSearchResponse | ToolErrorResponse:
            """Search the synthetic BrightSmile Clinical Handbook (HB-SEC-01..12) via RAG.

            Args:
                query: Natural-language clinical or operational protocol query.
                top_k: Maximum number of ranked handbook excerpts to return (default 4).

            Returns:
                A ``HandbookSearchResponse`` with cited ``HB-SEC-xx`` sections, or a
                ``ToolErrorResponse`` if retrieval fails.
            """

            def _exec() -> HandbookSearchResponse:
                raw = self.search_handbook(query=query, top_k=top_k)
                return HandbookSearchResponse(
                    results=[HandbookSearchHit.model_validate(item) for item in raw["results"]]
                )

            return SafeToolExecutor.run("search_handbook", _exec)

        def draft_treatment_plan(
            patient_id: str,
            dentist_id: str,
            phases: list[dict[str, Any]],
            citations: list[str],
            appointment_id: str | None = None,
        ) -> TreatmentPlanResponse | ToolErrorResponse:
            """Draft a handbook-grounded phased treatment plan awaiting dentist HITL approval.

            Args:
                patient_id: Synthetic patient identifier for whom the plan is drafted.
                dentist_id: Synthetic authoring dentist identifier (e.g., ``doc_nair``).
                phases: Ordered list of phase dicts containing ``phase_num``, ``title``,
                    ``procedure_codes``, ``min_gap_days``, and ``rationale``.
                citations: Non-empty list of valid handbook section IDs (e.g., ``["HB-SEC-04"]``).
                appointment_id: Optional linked appointment identifier.

            Returns:
                A ``TreatmentPlanResponse`` in ``pending_approval`` status, or a
                ``ToolErrorResponse`` if citations are missing/invalid or allergies conflict.
            """

            def _exec() -> TreatmentPlanResponse:
                raw = self.draft_treatment_plan(
                    patient_id=patient_id,
                    dentist_id=dentist_id,
                    phases=phases,
                    citations=citations,
                    appointment_id=appointment_id,
                )
                return TreatmentPlanResponse(
                    plan_id=str(raw["plan_id"]),
                    patient_id=str(raw["patient_id"]),
                    dentist_id=str(raw["dentist_id"]),
                    appointment_id=raw.get("appointment_id"),
                    plan_status=raw["status"],
                    requires_dentist_approval=bool(raw.get("requires_dentist_approval", True)),
                    phases=[TreatmentPhase.model_validate(p) for p in raw.get("phases", [])],
                    citations=list(raw.get("citations", [])),
                )

            return SafeToolExecutor.run("draft_treatment_plan", _exec)

        def finalize_treatment_plan(
            plan_id: str,
            dentist_id: str,
            approval_id: str,
            decision: str,
            edits_note: str = "",
        ) -> TreatmentPlanResponse | ToolErrorResponse:
            """Approve or reject a pending treatment plan with a verified dentist approval token.

            Args:
                plan_id: Identifier of the pending treatment plan to finalize.
                dentist_id: Approving dentist identifier (must match verified HITL token).
                approval_id: Single-use HMAC approval token minted from dentist A2UI action.
                decision: Finalization outcome: ``approved`` or ``rejected``.
                edits_note: Optional dentist revision or rejection rationale.

            Returns:
                A ``TreatmentPlanResponse`` with updated lifecycle status, or a
                ``ToolErrorResponse`` if the approval token is missing, invalid, or replayed.
            """

            def _exec() -> TreatmentPlanResponse:
                raw = self.finalize_treatment_plan(
                    plan_id=plan_id,
                    dentist_id=dentist_id,
                    approval_id=approval_id,
                    decision=decision,
                    edits_note=edits_note,
                )
                return TreatmentPlanResponse(
                    plan_id=str(raw["plan_id"]),
                    patient_id=str(raw["patient_id"]),
                    dentist_id=str(raw["dentist_id"]),
                    appointment_id=raw.get("appointment_id"),
                    plan_status=raw["status"],
                    requires_dentist_approval=False,
                    phases=[TreatmentPhase.model_validate(p) for p in raw.get("phases", [])],
                    citations=list(raw.get("citations", [])),
                    approval_id=raw.get("approval_id"),
                    approved_by=raw.get("approved_by"),
                    edits_note=raw.get("edits_note"),
                )

            return SafeToolExecutor.run("finalize_treatment_plan", _exec)

        return [
            FunctionTool(func=get_patient_chart),
            FunctionTool(func=search_handbook),
            FunctionTool(func=draft_treatment_plan),
            FunctionTool(func=finalize_treatment_plan),
        ]
