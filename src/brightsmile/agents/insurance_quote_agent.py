"""Insurance & Quote A2A v1.0 specialist agent owning BillingToolset."""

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
from brightsmile.tools.billing_tools import BillingToolset


class InsuranceQuoteAgent(BaseSpecialistAgent):
    """A2A specialist for policy lookup, exact-cent quotes, and bounded benefit-cap optimization."""

    MAX_OPTIMIZATION_ITERATIONS = 3

    def __init__(
        self,
        *,
        billing_toolset: BillingToolset,
        security: SecurityGuardrailSuite,
        tracer: TelemetryTracer,
        logger: StructuredLogger,
    ) -> None:
        super().__init__(
            agent_id="insurance_quote_agent",
            security=security,
            tracer=tracer,
            logger=logger,
        )
        self._billing_tools = billing_toolset

    @property
    def agent_card(self) -> AgentCard:
        return AgentCard(
            name="insurance-quote-a2a",
            description=(
                "BrightSmile billing specialist for exact integer-cent dental quotes, "
                "self-pay discount policy enforcement (<=15%), and split-benefit-year optimization."
            ),
            version="1.0.0",
            supportedInterfaces=[
                AgentInterface(
                    url="http://localhost:8000/a2a/insurance-quote-a2a",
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
                        description="A2UI v1.0 itemized quote breakdown & live patch support.",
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
                    id="generate-itemized-quote",
                    name="Generate & Optimize Itemized Dental Quote",
                    description=(
                        "Compute exact-cent dental estimates across insurance, self_pay, "
                        "and split_benefit_year modes with annual benefit-cap optimization."
                    ),
                    tags=["billing", "insurance", "quote", "a2ui"],
                    examples=["Optimize BS-310 + BS-320 quote for pat_elena under HB-SEC-08."],
                )
            ],
        )

    def _execute(
        self,
        request: A2ATaskRequest,
        target_identity: AgentIdentity,
        tool_calls: list[dict[str, Any]],
    ) -> A2ATaskResponse:
        payload = request.payload
        operation = str(payload.get("operation", "optimize_quote"))

        if operation == "get_policy":
            policy = self._invoke_tool_with_retry(
                tool_name="get_insurance_policy",
                fn=self._billing_tools.get_insurance_policy,
                kwargs={
                    "patient_id": str(payload["patient_id"]),
                    "auth_context": request.auth_context,
                    "agent_identity": target_identity,
                },
                tool_calls=tool_calls,
            )
            return A2ATaskResponse(
                task_id=request.task_id,
                agent_id=self.agent_id,
                state="completed",
                output={"policy": policy},
                tool_calls=tool_calls,
            )

        if operation == "get_catalog":
            catalog = self._invoke_tool_with_retry(
                tool_name="get_procedure_catalog",
                fn=self._billing_tools.get_procedure_catalog,
                kwargs={
                    "procedure_codes": payload.get("procedure_codes"),
                    "auth_context": request.auth_context,
                    "agent_identity": target_identity,
                },
                tool_calls=tool_calls,
            )
            return A2ATaskResponse(
                task_id=request.task_id,
                agent_id=self.agent_id,
                state="completed",
                output=catalog,
                tool_calls=tool_calls,
            )

        if operation in {"quote", "optimize_quote"}:
            return self._handle_quote(request, target_identity, tool_calls)

        raise DomainToolError(
            DomainErrorCode.ERR_NOT_FOUND,
            f"Unsupported insurance quote operation '{operation}'.",
            {"operation": operation},
        )

    def _handle_quote(
        self,
        request: A2ATaskRequest,
        target_identity: AgentIdentity,
        tool_calls: list[dict[str, Any]],
    ) -> A2ATaskResponse:
        payload = request.payload
        patient_id = str(payload["patient_id"])
        procedure_codes = list(payload.get("procedure_codes", ["BS-110"]))
        requested_mode = str(payload.get("mode", "insurance"))
        discount_pct = int(payload.get("self_pay_discount_pct", 10))
        optimize = bool(payload.get("optimize", payload.get("operation") == "optimize_quote"))
        save_snapshot = bool(payload.get("save_snapshot", True))
        plan_id = payload.get("plan_id")

        policy = self._invoke_tool_with_retry(
            tool_name="get_insurance_policy",
            fn=self._billing_tools.get_insurance_policy,
            kwargs={
                "patient_id": patient_id,
                "auth_context": request.auth_context,
                "agent_identity": target_identity,
            },
            tool_calls=tool_calls,
        )

        # Bounded quote optimization loop (max_iterations = 3, mirroring ADK LoopAgent)
        current_mode = (
            "self_pay" if policy.get("payer_name") == "SELF_PAY" else requested_mode
        )
        iterations = 0
        optimization_applied = False
        optimization_citation: str | None = None
        quote: dict[str, Any] = {}

        while iterations < self.MAX_OPTIMIZATION_ITERATIONS:
            iterations += 1
            quote = self._invoke_tool_with_retry(
                tool_name="calculate_quote",
                fn=self._billing_tools.calculate_quote,
                kwargs={
                    "patient_id": patient_id,
                    "procedure_codes": procedure_codes,
                    "mode": current_mode,
                    "self_pay_discount_pct": discount_pct,
                    "auth_context": request.auth_context,
                    "agent_identity": target_identity,
                },
                tool_calls=tool_calls,
            )
            exceeds_max = bool(quote.get("totals", {}).get("exceeds_annual_max", False))
            if (
                optimize
                and current_mode == "insurance"
                and exceeds_max
                and len(procedure_codes) >= 2
                and iterations < self.MAX_OPTIMIZATION_ITERATIONS
            ):
                current_mode = "split_benefit_year"
                optimization_applied = True
                optimization_citation = "HB-SEC-08"
                continue
            break

        snapshot: dict[str, Any] | None = None
        if save_snapshot:
            snapshot = self._invoke_tool_with_retry(
                tool_name="save_quote_snapshot",
                fn=self._billing_tools.save_quote_snapshot,
                kwargs={
                    "patient_id": patient_id,
                    "procedure_codes": procedure_codes,
                    "mode": current_mode,
                    "plan_id": str(plan_id) if plan_id else None,
                    "self_pay_discount_pct": discount_pct,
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
                "quote": quote,
                "snapshot": snapshot,
                "policy": policy,
                "final_mode": current_mode,
                "optimization_applied": optimization_applied,
                "optimization_iterations": iterations,
                "optimization_citation": optimization_citation,
            },
            tool_calls=tool_calls,
        )
