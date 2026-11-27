"""Billing & exact-cent dental quote ADK function toolset (4 tools + fee schedule resource)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from google.adk.tools import FunctionTool

from brightsmile.models.auth import (
    AgentIdentity,
    AuthContext,
    DomainErrorCode,
    DomainToolError,
)
from brightsmile.models.clinic import (
    BenefitYearBucket,
    InsurancePolicy,
    ProcedureCode,
    QuoteLineItem,
    QuoteMode,
    QuoteSnapshot,
    QuoteTotals,
)
from brightsmile.models.tool_schemas import (
    InsurancePolicyResponse,
    ProcedureCatalogResponse,
    QuoteCalculationResponse,
    QuoteSnapshotResponse,
    SafeToolExecutor,
    ToolErrorResponse,
)
from brightsmile.storage.database import BillingRepository
from brightsmile.tools.chaos import (
    AuthorizeHook,
    BaseDomainToolset,
    ChaosController,
    ContextProvider,
)

MAX_SELF_PAY_DISCOUNT_PCT = 15
DEDUCTIBLE_WAIVED_CATEGORIES = frozenset({"preventive", "diagnostic"})


class BillingToolset(BaseDomainToolset):
    """Class-based ADK toolset performing exact integer-cent dental insurance and quote math."""

    def __init__(
        self,
        billing_repo: BillingRepository | None = None,
        chaos: ChaosController | None = None,
        authorize_hook: AuthorizeHook | None = None,
        context_provider: ContextProvider | None = None,
        *,
        settings: Any | None = None,
        data_dir: Any | None = None,
    ) -> None:
        super().__init__(
            chaos=chaos or ChaosController(settings=settings),
            authorize_hook=authorize_hook,
            context_provider=context_provider,
        )
        if billing_repo is None:
            from pathlib import Path

            from brightsmile.config import Settings
            from brightsmile.storage.database import ClinicStorageBundle

            resolved_dir = (
                Path(data_dir)
                if data_dir is not None
                else (
                    Path(settings.data_dir)
                    if settings is not None and getattr(settings, "data_dir", None) is not None
                    else Settings(_env_file=None).data_dir
                )
            )
            bundle = ClinicStorageBundle(resolved_dir)
            self._owned_bundle: ClinicStorageBundle | None = bundle
            billing_repo = bundle.billing
        else:
            self._owned_bundle = None
        self._billing = billing_repo

    def get_fee_schedule(self) -> dict[str, Any]:
        """Read-only resource (`billing://fee-schedule`): all synthetic BS-xxx fees."""
        procedures = self._billing.list_procedures()
        return {
            "resource_uri": "billing://fee-schedule",
            "items": [proc.model_dump() for proc in procedures],
        }

    def get_procedure_catalog(
        self,
        procedure_codes: list[str] | None = None,
        *,
        auth_context: AuthContext | None = None,
        agent_identity: AgentIdentity | None = None,
    ) -> dict[str, Any]:
        """Return fee and resource specifications for requested or all BS-xxx procedures."""
        self._authorize(
            "get_procedure_catalog",
            target_patient_id=None,
            auth_context=auth_context,
            agent_identity=agent_identity,
        )
        self.chaos.check_before_tool("get_procedure_catalog")
        items = self._billing.list_procedures(codes=procedure_codes)
        return {"items": [proc.model_dump() for proc in items]}

    def get_insurance_policy(
        self,
        patient_id: str,
        *,
        auth_context: AuthContext | None = None,
        agent_identity: AgentIdentity | None = None,
    ) -> dict[str, Any]:
        """Return a patient's synthetic insurance policy with remaining deductible and annual max."""
        self._authorize(
            "get_insurance_policy",
            target_patient_id=patient_id,
            auth_context=auth_context,
            agent_identity=agent_identity,
        )
        self.chaos.check_before_tool("get_insurance_policy")

        policy = self._billing.get_insurance_policy(patient_id)
        if policy is None:
            raise DomainToolError(
                DomainErrorCode.ERR_NOT_FOUND,
                f"Insurance policy for patient '{patient_id}' not found.",
                {"patient_id": patient_id},
            )
        payload = policy.model_dump()
        payload["deductible_remaining_cents"] = policy.deductible_remaining_cents
        payload["annual_max_remaining_cents"] = policy.annual_max_remaining_cents
        return payload

    def calculate_quote(
        self,
        patient_id: str,
        procedure_codes: list[str],
        mode: QuoteMode = "insurance",
        self_pay_discount_pct: int = 10,
        *,
        auth_context: AuthContext | None = None,
        agent_identity: AgentIdentity | None = None,
    ) -> dict[str, Any]:
        """Compute exact integer-cent line items and totals for insurance, self_pay, or split mode."""
        self._authorize(
            "calculate_quote",
            target_patient_id=patient_id,
            auth_context=auth_context,
            agent_identity=agent_identity,
        )
        self.chaos.check_before_tool("calculate_quote")

        if self_pay_discount_pct < 0 or self_pay_discount_pct > MAX_SELF_PAY_DISCOUNT_PCT:
            raise DomainToolError(
                DomainErrorCode.ERR_DISCOUNT_POLICY_VIOLATION,
                (
                    f"Self-pay discount {self_pay_discount_pct}% violates clinic policy "
                    f"(allowed range: 0%..{MAX_SELF_PAY_DISCOUNT_PCT}% per HB-SEC-08)."
                ),
                {
                    "requested_discount_pct": self_pay_discount_pct,
                    "max_allowed_pct": MAX_SELF_PAY_DISCOUNT_PCT,
                },
            )

        policy = self._billing.get_insurance_policy(patient_id)
        if policy is None:
            raise DomainToolError(
                DomainErrorCode.ERR_NOT_FOUND,
                f"Insurance policy for patient '{patient_id}' not found.",
                {"patient_id": patient_id},
            )

        procedures = self._resolve_procedures(procedure_codes)
        line_items, exceeds_annual_max = self._compute_line_items(
            procedures=procedures,
            policy=policy,
            mode=mode,
            self_pay_discount_pct=self_pay_discount_pct,
        )
        totals = QuoteTotals(
            total_fee_cents=sum(item.fee_cents for item in line_items),
            deductible_applied_cents=sum(item.deductible_cents for item in line_items),
            insurance_est_cents=sum(item.insurance_pays_cents for item in line_items),
            patient_est_cents=sum(item.patient_pays_cents for item in line_items),
            exceeds_annual_max=exceeds_annual_max,
        )
        preauth_required = any(
            getattr(proc, "preauth_required", False) or proc.category == "major"
            for proc in procedures
        )
        return {
            "patient_id": patient_id,
            "mode": mode,
            "preauth_required": preauth_required,
            "exceeds_annual_max": totals.exceeds_annual_max,
            "total_fee_cents": totals.total_fee_cents,
            "insurance_covered_cents": totals.insurance_est_cents,
            "patient_out_of_pocket_cents": totals.patient_est_cents,
            "line_items": [item.model_dump() for item in line_items],
            "totals": totals.model_dump(),
        }

    def save_quote_snapshot(
        self,
        patient_id: str,
        procedure_codes: list[str] | None = None,
        mode: QuoteMode = "insurance",
        plan_id: str | None = None,
        self_pay_discount_pct: int = 10,
        quote: dict[str, Any] | None = None,
        *,
        auth_context: AuthContext | None = None,
        agent_identity: AgentIdentity | None = None,
    ) -> dict[str, Any]:
        """Calculate and persist an immutable QuoteSnapshot in billing.db."""
        self._authorize(
            "save_quote_snapshot",
            target_patient_id=patient_id,
            auth_context=auth_context,
            agent_identity=agent_identity,
        )
        self.chaos.check_before_tool("save_quote_snapshot")

        if procedure_codes is None and quote is not None:
            procedure_codes = [
                str(item["procedure_code"])
                for item in quote.get("line_items", [])
                if isinstance(item, dict) and item.get("procedure_code")
            ]
            if quote.get("mode") in ("insurance", "self_pay", "split_benefit_year"):
                mode = quote["mode"]
        if not procedure_codes:
            raise DomainToolError(
                DomainErrorCode.ERR_NOT_FOUND,
                "procedure_codes is required to save a quote snapshot.",
                {"patient_id": patient_id},
            )

        # Call internal computation directly (already authorized & chaos-checked above)
        if self_pay_discount_pct < 0 or self_pay_discount_pct > MAX_SELF_PAY_DISCOUNT_PCT:
            raise DomainToolError(
                DomainErrorCode.ERR_DISCOUNT_POLICY_VIOLATION,
                (
                    f"Self-pay discount {self_pay_discount_pct}% violates clinic policy "
                    f"(allowed range: 0%..{MAX_SELF_PAY_DISCOUNT_PCT}% per HB-SEC-08)."
                ),
                {
                    "requested_discount_pct": self_pay_discount_pct,
                    "max_allowed_pct": MAX_SELF_PAY_DISCOUNT_PCT,
                },
            )
        policy = self._billing.get_insurance_policy(patient_id)
        if policy is None:
            raise DomainToolError(
                DomainErrorCode.ERR_NOT_FOUND,
                f"Insurance policy for patient '{patient_id}' not found.",
                {"patient_id": patient_id},
            )
        procedures = self._resolve_procedures(procedure_codes)
        line_items, exceeds_annual_max = self._compute_line_items(
            procedures=procedures,
            policy=policy,
            mode=mode,
            self_pay_discount_pct=self_pay_discount_pct,
        )
        totals = QuoteTotals(
            total_fee_cents=sum(item.fee_cents for item in line_items),
            deductible_applied_cents=sum(item.deductible_cents for item in line_items),
            insurance_est_cents=sum(item.insurance_pays_cents for item in line_items),
            patient_est_cents=sum(item.patient_pays_cents for item in line_items),
            exceeds_annual_max=exceeds_annual_max,
        )
        snapshot = QuoteSnapshot(
            quote_id=f"qt_{uuid.uuid4().hex[:8]}",
            patient_id=patient_id,
            plan_id=plan_id,
            mode=mode,
            line_items=line_items,
            totals=totals,
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        saved = self._billing.save_quote_snapshot(snapshot)
        return saved.model_dump()

    def _resolve_procedures(self, procedure_codes: list[str]) -> list[ProcedureCode]:
        resolved: list[ProcedureCode] = []
        for code in procedure_codes:
            proc = self._billing.get_procedure(code)
            if proc is None:
                raise DomainToolError(
                    DomainErrorCode.ERR_NOT_FOUND,
                    f"Procedure code '{code}' not found in catalog.",
                    {"procedure_code": code},
                )
            resolved.append(proc)
        return resolved

    @staticmethod
    def _compute_line_items(
        procedures: list[ProcedureCode],
        policy: InsurancePolicy,
        mode: QuoteMode,
        self_pay_discount_pct: int,
    ) -> tuple[list[QuoteLineItem], bool]:
        if mode == "self_pay" or policy.payer_name == "SELF_PAY":
            items: list[QuoteLineItem] = []
            for proc in procedures:
                fee = proc.base_fee_cents
                discount = (fee * self_pay_discount_pct + 50) // 100
                patient_pays = fee - discount
                items.append(
                    QuoteLineItem(
                        procedure_code=proc.procedure_code,
                        name=proc.name,
                        fee_cents=fee,
                        deductible_cents=0,
                        insurance_pays_cents=0,
                        patient_pays_cents=patient_pays,
                        preauth_required=False,
                        benefit_year_bucket="current",
                    )
                )
            return items, False

        ded_rem = policy.deductible_remaining_cents
        ann_rem = policy.annual_max_remaining_cents
        next_ded_rem = policy.deductible_cents
        next_ann_rem = policy.annual_max_cents
        exceeds_annual_max = False
        in_next_year = False
        items = []

        for idx, proc in enumerate(procedures):
            fee = proc.base_fee_cents
            cov_pct = policy.coverage_pct.get(proc.category, 0)
            preauth = proc.category in policy.preauth_required_categories

            bucket: BenefitYearBucket = "current"
            if mode == "split_benefit_year":
                if not in_next_year and idx > 0 and ann_rem == 0:
                    in_next_year = True
                elif not in_next_year and idx > 0:
                    # Check if this item would overflow remaining current-year benefit
                    test_ded = (
                        0 if proc.category in DEDUCTIBLE_WAIVED_CATEGORIES else min(ded_rem, fee)
                    )
                    test_raw = ((fee - test_ded) * cov_pct + 50) // 100
                    if test_raw > ann_rem:
                        in_next_year = True

                if in_next_year:
                    bucket = "next"
                    ded_applied = (
                        0
                        if proc.category in DEDUCTIBLE_WAIVED_CATEGORIES
                        else min(next_ded_rem, fee)
                    )
                    raw_ins = ((fee - ded_applied) * cov_pct + 50) // 100
                    if raw_ins > next_ann_rem:
                        exceeds_annual_max = True
                    ins_pays = min(raw_ins, next_ann_rem)
                    next_ann_rem -= ins_pays
                    next_ded_rem -= ded_applied
                    patient_pays = fee - ins_pays
                    items.append(
                        QuoteLineItem(
                            procedure_code=proc.procedure_code,
                            name=proc.name,
                            fee_cents=fee,
                            deductible_cents=ded_applied,
                            insurance_pays_cents=ins_pays,
                            patient_pays_cents=patient_pays,
                            preauth_required=preauth,
                            benefit_year_bucket=bucket,
                        )
                    )
                    continue

            # Current benefit year calculation (both insurance and phase-1 of split_benefit_year)
            ded_applied = 0 if proc.category in DEDUCTIBLE_WAIVED_CATEGORIES else min(ded_rem, fee)
            raw_ins = ((fee - ded_applied) * cov_pct + 50) // 100
            if raw_ins > ann_rem:
                exceeds_annual_max = True
            ins_pays = min(raw_ins, ann_rem)
            ann_rem -= ins_pays
            ded_rem -= ded_applied
            patient_pays = fee - ins_pays
            items.append(
                QuoteLineItem(
                    procedure_code=proc.procedure_code,
                    name=proc.name,
                    fee_cents=fee,
                    deductible_cents=ded_applied,
                    insurance_pays_cents=ins_pays,
                    patient_pays_cents=patient_pays,
                    preauth_required=preauth,
                    benefit_year_bucket=bucket,
                )
            )

        return items, exceeds_annual_max

    def as_adk_tools(self) -> list[FunctionTool]:
        """Expose all 4 billing tools as typed Google ADK FunctionTool wrappers."""

        def get_procedure_catalog(
            procedure_codes: list[str] | None = None,
        ) -> ProcedureCatalogResponse | ToolErrorResponse:
            """Retrieve synthetic BS-xxx procedure fees, durations, and equipment requirements.

            Args:
                procedure_codes: Optional list of synthetic procedure codes (e.g., ``["BS-110"]``);
                    omit or pass ``None`` to retrieve the full catalog.

            Returns:
                A ``ProcedureCatalogResponse`` with matching procedures, or a
                ``ToolErrorResponse`` if any requested code is invalid.
            """

            def _exec() -> ProcedureCatalogResponse:
                raw = self.get_procedure_catalog(procedure_codes=procedure_codes)
                return ProcedureCatalogResponse(
                    items=[ProcedureCode.model_validate(item) for item in raw["items"]]
                )

            return SafeToolExecutor.run("get_procedure_catalog", _exec)

        def get_insurance_policy(
            patient_id: str,
        ) -> InsurancePolicyResponse | ToolErrorResponse:
            """Retrieve a patient's synthetic insurance policy and remaining annual balances.

            Args:
                patient_id: Synthetic patient identifier (e.g., ``pat_maya``).

            Returns:
                An ``InsurancePolicyResponse`` with deductible and annual max balances in cents,
                or a ``ToolErrorResponse`` if unauthorized or policy not found.
            """

            def _exec() -> InsurancePolicyResponse:
                raw = self.get_insurance_policy(patient_id=patient_id)
                return InsurancePolicyResponse(
                    policy=InsurancePolicy.model_validate(raw),
                    deductible_remaining_cents=int(raw["deductible_remaining_cents"]),
                    annual_max_remaining_cents=int(raw["annual_max_remaining_cents"]),
                )

            return SafeToolExecutor.run("get_insurance_policy", _exec)

        def calculate_quote(
            patient_id: str,
            procedure_codes: list[str],
            mode: str = "insurance",
            self_pay_discount_pct: int = 10,
        ) -> QuoteCalculationResponse | ToolErrorResponse:
            """Compute a deterministic exact-cent dental quote under the chosen billing mode.

            Args:
                patient_id: Synthetic patient identifier.
                procedure_codes: Non-empty list of synthetic ``BS-xxx`` procedure codes.
                mode: Billing mode: ``insurance``, ``self_pay``, or ``split_benefit_year``.
                self_pay_discount_pct: Self-pay discount percentage (policy range 0..15%).

            Returns:
                A ``QuoteCalculationResponse`` with itemized cents and totals, or a
                ``ToolErrorResponse`` on policy violation, timeout, or unknown procedure code.
            """

            def _exec() -> QuoteCalculationResponse:
                raw = self.calculate_quote(
                    patient_id=patient_id,
                    procedure_codes=procedure_codes,
                    mode=mode,  # type: ignore[arg-type]
                    self_pay_discount_pct=self_pay_discount_pct,
                )
                return QuoteCalculationResponse(
                    patient_id=patient_id,
                    mode=raw["mode"],
                    line_items=[QuoteLineItem.model_validate(i) for i in raw["line_items"]],
                    totals=QuoteTotals.model_validate(raw["totals"]),
                )

            return SafeToolExecutor.run("calculate_quote", _exec)

        def save_quote_snapshot(
            patient_id: str,
            procedure_codes: list[str],
            mode: str = "insurance",
            plan_id: str | None = None,
            self_pay_discount_pct: int = 10,
        ) -> QuoteSnapshotResponse | ToolErrorResponse:
            """Calculate and persist an immutable exact-cent quote snapshot in ``billing.db``.

            Args:
                patient_id: Synthetic patient identifier.
                procedure_codes: Non-empty list of synthetic ``BS-xxx`` procedure codes.
                mode: Billing mode: ``insurance``, ``self_pay``, or ``split_benefit_year``.
                plan_id: Optional linked treatment plan identifier.
                self_pay_discount_pct: Self-pay discount percentage (policy range 0..15%).

            Returns:
                A ``QuoteSnapshotResponse`` containing the persisted ``quote_id`` and totals,
                or a ``ToolErrorResponse`` on validation, policy, or service error.
            """

            def _exec() -> QuoteSnapshotResponse:
                raw = self.save_quote_snapshot(
                    patient_id=patient_id,
                    procedure_codes=procedure_codes,
                    mode=mode,  # type: ignore[arg-type]
                    plan_id=plan_id,
                    self_pay_discount_pct=self_pay_discount_pct,
                )
                return QuoteSnapshotResponse.model_validate(raw)

            return SafeToolExecutor.run("save_quote_snapshot", _exec)

        return [
            FunctionTool(func=get_procedure_catalog),
            FunctionTool(func=get_insurance_policy),
            FunctionTool(func=calculate_quote),
            FunctionTool(func=save_quote_snapshot),
        ]
