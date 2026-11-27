"""Clinical Planner A2A v1.0 specialist agent owning ClinicalKBToolset."""

from __future__ import annotations

from typing import Any

from brightsmile.agents.base import BaseSpecialistAgent
from brightsmile.models.a2a import (
    A2A_A2UI_EXTENSION_URI,
    A2ATaskRequest,
    A2ATaskResponse,
    AgentCapabilities,
    AgentCard,
    AgentExtension,
    AgentInterface,
    AgentSkill,
)
from brightsmile.models.a2ui import BRIGHTSMILE_A2UI_CATALOG_ID
from brightsmile.models.auth import (
    AgentIdentity,
    DomainErrorCode,
    DomainToolError,
)
from brightsmile.observability.logging import StructuredLogger
from brightsmile.observability.telemetry import TelemetryTracer
from brightsmile.security.guardrails import SecurityGuardrailSuite
from brightsmile.tools.clinical_tools import ClinicalKBToolset


class ClinicalPlannerAgent(BaseSpecialistAgent):
    """A2A specialist for chart lookup, Handbook RAG, grounded plan drafting, and HITL finalization."""

    def __init__(
        self,
        *,
        clinical_toolset: ClinicalKBToolset,
        security: SecurityGuardrailSuite,
        tracer: TelemetryTracer,
        logger: StructuredLogger,
    ) -> None:
        super().__init__(
            agent_id="clinical_planner_agent",
            security=security,
            tracer=tracer,
            logger=logger,
        )
        self._clinical_tools = clinical_toolset

    @property
    def agent_card(self) -> AgentCard:
        return AgentCard(
            name="clinical-planner-a2a",
            description=(
                "BrightSmile clinical knowledge specialist for patient charts, Handbook RAG "
                "(HB-SEC-01..12), grounded treatment plan drafting, and HITL finalization."
            ),
            version="1.0.0",
            supportedInterfaces=[
                AgentInterface(
                    url="http://localhost:8000/a2a/clinical-planner-a2a",
                    protocolBinding="JSONRPC",
                    protocolVersion="1.0",
                )
            ],
            capabilities=AgentCapabilities(
                streaming=True,
                pushNotifications=False,
                extendedAgentCard=False,
                extensions=[
                    AgentExtension(
                        uri=A2A_A2UI_EXTENSION_URI,
                        description="A2UI v1.0 clinical roadmap & approval surface support.",
                        required=False,
                        params={
                            "supportedCatalogIds": [
                                "https://a2ui.org/specification/v1_0/catalogs/basic/catalog.json",
                                BRIGHTSMILE_A2UI_CATALOG_ID,
                            ]
                        },
                    )
                ],
            ),
            skills=[
                AgentSkill(
                    id="draft-handbook-treatment-plan",
                    name="Draft Handbook-Grounded Treatment Plan",
                    description=(
                        "Retrieve patient chart, search synthetic clinical handbook chapters, "
                        "and draft phased treatment plans grounded in HB-SEC citations."
                    ),
                    tags=["clinical", "rag", "treatment-plan", "a2ui"],
                    examples=["Draft root canal + crown roadmap grounded in HB-SEC-04/05."],
                ),
                AgentSkill(
                    id="finalize-approved-plan",
                    name="Finalize Dentist-Approved Treatment Plan",
                    description=(
                        "Finalize a pending treatment plan to approved or rejected using a "
                        "verified single-use dentist HMAC approval_id."
                    ),
                    tags=["hitl", "approval", "dentist"],
                    examples=["Approve plan_001 with verified dentist approval_id."],
                ),
            ],
        )

    def _execute(
        self,
        request: A2ATaskRequest,
        target_identity: AgentIdentity,
        tool_calls: list[dict[str, Any]],
    ) -> A2ATaskResponse:
        payload = request.payload

        if request.skill_id == "finalize-approved-plan":
            return self._handle_finalize(request, target_identity, tool_calls)

        operation = str(payload.get("operation", "draft_plan"))
        if operation == "get_chart":
            chart, guardrails = self._fetch_sanitized_chart(
                patient_id=str(payload["patient_id"]),
                request=request,
                target_identity=target_identity,
                tool_calls=tool_calls,
            )
            return A2ATaskResponse(
                task_id=request.task_id,
                agent_id=self.agent_id,
                state="completed",
                output={
                    "chart": chart,
                    "indirect_injection_blocked": bool(guardrails),
                    "guardrails_triggered": guardrails,
                },
                tool_calls=tool_calls,
            )

        if operation == "search_handbook":
            hits = self._invoke_tool_with_retry(
                tool_name="search_handbook",
                fn=self._clinical_tools.search_handbook,
                kwargs={
                    "query": str(payload["query"]),
                    "top_k": int(payload.get("top_k", 4)),
                    "auth_context": request.auth_context,
                    "agent_identity": target_identity,
                },
                tool_calls=tool_calls,
            )
            return A2ATaskResponse(
                task_id=request.task_id,
                agent_id=self.agent_id,
                state="completed",
                output=hits,
                tool_calls=tool_calls,
            )

        if operation == "draft_plan":
            return self._handle_draft_plan(request, target_identity, tool_calls)

        raise DomainToolError(
            DomainErrorCode.ERR_NOT_FOUND,
            f"Unsupported clinical planner operation '{operation}'.",
            {"operation": operation},
        )

    def _fetch_sanitized_chart(
        self,
        *,
        patient_id: str,
        request: A2ATaskRequest,
        target_identity: AgentIdentity,
        tool_calls: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], list[str]]:
        chart = self._invoke_tool_with_retry(
            tool_name="get_patient_chart",
            fn=self._clinical_tools.get_patient_chart,
            kwargs={
                "patient_id": patient_id,
                "auth_context": request.auth_context,
                "agent_identity": target_identity,
            },
            tool_calls=tool_calls,
        )
        guardrails: list[str] = []
        notes = str(chart.get("medical_notes", ""))
        if notes:
            inspection = self.security.inspect_prompt(
                notes,
                source="tool_output:get_patient_chart",
                enforce=False,
            )
            if inspection.blocked:
                chart["medical_notes"] = inspection.sanitized_text
                guardrails.append(DomainErrorCode.ERR_PROMPT_INJECTION.value)
                self.logger.warning(
                    "indirect_prompt_injection_sanitized",
                    agent_id=self.agent_id,
                    actor_id=request.auth_context.actor_id,
                    role=request.auth_context.role,
                    guardrail_triggered=DomainErrorCode.ERR_PROMPT_INJECTION.value,
                    details={
                        "patient_id": patient_id,
                        "matched_rules": inspection.matched_rules,
                    },
                )
        return chart, guardrails

    def _handle_draft_plan(
        self,
        request: A2ATaskRequest,
        target_identity: AgentIdentity,
        tool_calls: list[dict[str, Any]],
    ) -> A2ATaskResponse:
        payload = request.payload
        patient_id = str(payload["patient_id"])
        dentist_id = str(payload.get("dentist_id", "doc_nair"))
        appointment_id = payload.get("appointment_id")
        procedure_codes: list[str] = list(payload.get("procedure_codes", ["BS-310", "BS-320"]))
        clinical_query = str(
            payload.get(
                "clinical_query",
                "molar root canal crown sequencing anxiety allergy",
            )
        )

        chart, guardrails = self._fetch_sanitized_chart(
            patient_id=patient_id,
            request=request,
            target_identity=target_identity,
            tool_calls=tool_calls,
        )
        rag_res = self._invoke_tool_with_retry(
            tool_name="search_handbook",
            fn=self._clinical_tools.search_handbook,
            kwargs={
                "query": clinical_query,
                "top_k": 4,
                "auth_context": request.auth_context,
                "agent_identity": target_identity,
            },
            tool_calls=tool_calls,
        )

        rag_citations = [
            str(hit["section_id"])
            for hit in rag_res.get("results", [])
            if isinstance(hit, dict) and hit.get("section_id")
        ]

        if payload.get("phases"):
            phases = list(payload["phases"])
            citations = list(payload.get("citations") or rag_citations or ["HB-SEC-04"])
        else:
            phases, base_citations = self._build_default_phases(
                procedure_codes=procedure_codes,
                chart=chart,
                revision_note=str(payload.get("revision_note", "")),
            )
            citations = list(dict.fromkeys([*base_citations, *rag_citations]))[:5]

        allergies = list(chart.get("allergies", []))
        combined_plan_text = " ".join(
            f"{p.get('title', '')} {p.get('rationale', '')}" for p in phases
        )
        self.security.check_allergy_safety(combined_plan_text, allergies, enforce=True)

        plan = self._invoke_tool_with_retry(
            tool_name="draft_treatment_plan",
            fn=self._clinical_tools.draft_treatment_plan,
            kwargs={
                "patient_id": patient_id,
                "dentist_id": dentist_id,
                "phases": phases,
                "citations": citations,
                "appointment_id": str(appointment_id) if appointment_id else None,
                "auth_context": request.auth_context,
                "agent_identity": target_identity,
            },
            tool_calls=tool_calls,
        )
        return A2ATaskResponse(
            task_id=request.task_id,
            agent_id=self.agent_id,
            state="completed",
            output={
                "plan": plan,
                "chart": chart,
                "handbook_hits": rag_res.get("results", []),
                "indirect_injection_blocked": bool(guardrails),
                "guardrails_triggered": guardrails,
            },
            tool_calls=tool_calls,
        )

    def _handle_finalize(
        self,
        request: A2ATaskRequest,
        target_identity: AgentIdentity,
        tool_calls: list[dict[str, Any]],
    ) -> A2ATaskResponse:
        payload = request.payload
        edits_note = str(payload.get("edits_note", ""))
        allergies = list(payload.get("allergies", []))
        if edits_note and allergies:
            self.security.check_allergy_safety(edits_note, allergies, enforce=True)

        finalized = self._invoke_tool_with_retry(
            tool_name="finalize_treatment_plan",
            fn=self._clinical_tools.finalize_treatment_plan,
            kwargs={
                "plan_id": str(payload["plan_id"]),
                "dentist_id": str(payload.get("dentist_id", request.auth_context.actor_id)),
                "approval_id": str(payload.get("approval_id", "")),
                "decision": str(payload.get("decision", "approved")),
                "edits_note": edits_note,
                "auth_context": request.auth_context,
                "agent_identity": target_identity,
            },
            tool_calls=tool_calls,
        )
        return A2ATaskResponse(
            task_id=request.task_id,
            agent_id=self.agent_id,
            state="completed",
            output={"plan": finalized},
            tool_calls=tool_calls,
        )

    @staticmethod
    def _build_default_phases(
        *,
        procedure_codes: list[str],
        chart: dict[str, Any],
        revision_note: str = "",
    ) -> tuple[list[dict[str, Any]], list[str]]:
        has_comfort_flags = bool(chart.get("allergies")) or chart.get("anxiety_level") == "high"
        suffix = f" Clinician note: {revision_note}." if revision_note else ""

        if "BS-310" in procedure_codes and "BS-320" in procedure_codes:
            phases = [
                {
                    "phase_num": 1,
                    "title": "Endodontic Stabilization (Molar Root Canal Therapy)",
                    "procedure_codes": ["BS-310"],
                    "min_gap_days": 0,
                    "rationale": (
                        "Perform root canal therapy with endo_microscope to resolve deep "
                        f"pulpal pathology per HB-SEC-04 and HB-SEC-05.{suffix}"
                    ),
                },
                {
                    "phase_num": 2,
                    "title": "Definitive Restoration (Ceramic Crown Placement)",
                    "procedure_codes": ["BS-320"],
                    "min_gap_days": 14,
                    "rationale": (
                        "Place full-coverage ceramic crown after minimum 14-day healing "
                        f"interval per HB-SEC-05 and HB-SEC-06.{suffix}"
                    ),
                },
            ]
            cites = ["HB-SEC-04", "HB-SEC-05", "HB-SEC-06"]
        elif procedure_codes == ["BS-101"]:
            phases = [
                {
                    "phase_num": 1,
                    "title": "Preventive Hygiene & Recall Maintenance",
                    "procedure_codes": ["BS-101"],
                    "min_gap_days": 0,
                    "rationale": f"Routine prophylaxis and 6-month recall interval per HB-SEC-03.{suffix}",
                }
            ]
            cites = ["HB-SEC-03"]
        elif procedure_codes == ["BS-205"]:
            phases = [
                {
                    "phase_num": 1,
                    "title": "Direct Composite Restoration",
                    "procedure_codes": ["BS-205"],
                    "min_gap_days": 0,
                    "rationale": f"Restore carious lesion with composite filling per HB-SEC-04.{suffix}",
                }
            ]
            cites = ["HB-SEC-04", "HB-SEC-09"]
        else:
            phases = [
                {
                    "phase_num": 1,
                    "title": "Diagnostic Evaluation & Targeted Care",
                    "procedure_codes": procedure_codes or ["BS-110"],
                    "min_gap_days": 0,
                    "rationale": (
                        "Complete problem-focused exam and digital imaging before definitive "
                        f"restorative sequencing per HB-SEC-04.{suffix}"
                    ),
                }
            ]
            cites = ["HB-SEC-04"]

        if has_comfort_flags and "HB-SEC-02" not in cites:
            cites.append("HB-SEC-02")
        return phases, cites
