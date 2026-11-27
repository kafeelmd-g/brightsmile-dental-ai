"""A2UI v1.0 schema, ordering, catalog, disclaimer, and exact-cent quote validator."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, Field

from brightsmile.a2ui.catalog import (
    ALLOWED_ACTIONS_BY_SURFACE,
    ALLOWED_CATALOG_IDS,
    ALLOWED_SURFACE_IDS,
    BrightSmileCatalog,
)
from brightsmile.models.a2ui import (
    A2UI_VERSION,
    SYNTHETIC_DISCLAIMER_TEXT,
    A2UIAction,
    A2UIComponent,
    A2UIFrame,
)
from brightsmile.models.clinic import QuoteSnapshot


class A2UIValidationResult(BaseModel):
    """Structured outcome of validating an A2UI v1.0 frame stream or action."""

    valid: bool
    errors: list[str] = Field(default_factory=list)
    surface_ids: list[str] = Field(default_factory=list)
    component_count: int = 0
    data_patch_count: int = 0


class A2UIValidator:
    """Validates BrightSmile A2UI v1.0 streams for catalog, safety, and cent-exact grounding."""

    def __init__(self, catalog: BrightSmileCatalog | None = None) -> None:
        self._catalog = catalog or BrightSmileCatalog()

    @staticmethod
    def _component_props(comp: A2UIComponent) -> dict[str, Any]:
        return comp.model_dump(exclude={"id", "component", "children"})

    def validate_action(self, action: A2UIAction) -> A2UIValidationResult:
        """Validate that an incoming A2UI userAction targets a known surface and allowed action."""
        errors: list[str] = []
        if action.surfaceId not in ALLOWED_SURFACE_IDS:
            errors.append(f"Unknown A2UI surfaceId '{action.surfaceId}'.")
        else:
            allowed = ALLOWED_ACTIONS_BY_SURFACE.get(action.surfaceId, frozenset())
            if action.action not in allowed:
                errors.append(
                    f"Action '{action.action}' is not allowed on surface '{action.surfaceId}' "
                    f"(allowed: {sorted(allowed)})."
                )
        return A2UIValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            surface_ids=[action.surfaceId] if action.surfaceId in ALLOWED_SURFACE_IDS else [],
        )

    def validate_frames(
        self,
        frames: Sequence[A2UIFrame],
        *,
        expected_quote: QuoteSnapshot | None = None,
        allow_patch_only: bool = False,
    ) -> A2UIValidationResult:
        """Validate an A2UI v1.0 frame sequence against catalog, disclaimer, and quote rules."""
        errors: list[str] = []
        if not frames:
            return A2UIValidationResult(valid=False, errors=["A2UI frame sequence is empty."])

        created_surfaces: set[str] = set()
        seen_surfaces: list[str] = []
        surface_components: dict[str, list[A2UIComponent]] = {}
        surface_data: dict[str, dict[str, Any]] = {}
        component_count = 0
        data_patch_count = 0

        for idx, frame in enumerate(frames):
            if frame.version != A2UI_VERSION:
                errors.append(
                    f"Frame[{idx}] version '{frame.version}' != required '{A2UI_VERSION}'."
                )

            if frame.createSurface is not None:
                cs = frame.createSurface
                if cs.surfaceId not in ALLOWED_SURFACE_IDS:
                    errors.append(f"Frame[{idx}] unknown surfaceId '{cs.surfaceId}'.")
                if cs.catalogId not in ALLOWED_CATALOG_IDS:
                    errors.append(f"Frame[{idx}] unknown catalogId '{cs.catalogId}'.")
                created_surfaces.add(cs.surfaceId)
                if cs.surfaceId not in seen_surfaces:
                    seen_surfaces.append(cs.surfaceId)

            elif frame.updateComponents is not None:
                uc = frame.updateComponents
                if uc.surfaceId not in ALLOWED_SURFACE_IDS:
                    errors.append(f"Frame[{idx}] unknown surfaceId '{uc.surfaceId}'.")
                if not allow_patch_only and uc.surfaceId not in created_surfaces:
                    errors.append(
                        f"Frame[{idx}] updateComponents for '{uc.surfaceId}' "
                        "appeared before createSurface."
                    )
                if uc.surfaceId not in seen_surfaces:
                    seen_surfaces.append(uc.surfaceId)
                surface_components.setdefault(uc.surfaceId, []).extend(uc.components)
                component_count += len(uc.components)

            elif frame.updateDataModel is not None:
                ud = frame.updateDataModel
                if ud.surfaceId not in ALLOWED_SURFACE_IDS:
                    errors.append(f"Frame[{idx}] unknown surfaceId '{ud.surfaceId}'.")
                if not allow_patch_only and ud.surfaceId not in created_surfaces:
                    errors.append(
                        f"Frame[{idx}] updateDataModel for '{ud.surfaceId}' "
                        "appeared before createSurface."
                    )
                if not ud.path.startswith("/") or "//" in ud.path:
                    errors.append(f"Frame[{idx}] invalid JSON Pointer path '{ud.path}'.")
                if ud.surfaceId not in seen_surfaces:
                    seen_surfaces.append(ud.surfaceId)
                surface_data.setdefault(ud.surfaceId, {})[ud.path] = ud.value
                data_patch_count += 1

            elif frame.userAction is not None:
                action_res = self.validate_action(frame.userAction)
                errors.extend(action_res.errors)
                if frame.userAction.surfaceId not in seen_surfaces:
                    seen_surfaces.append(frame.userAction.surfaceId)

        # Component-level validation per surface
        for surface_id, comps in surface_components.items():
            seen_ids: set[str] = set()
            has_valid_disclaimer = False
            allowed_actions = ALLOWED_ACTIONS_BY_SURFACE.get(surface_id, frozenset())

            for comp in comps:
                if comp.id in seen_ids:
                    errors.append(f"Surface '{surface_id}' has duplicate component id '{comp.id}'.")
                seen_ids.add(comp.id)

                entry = self._catalog.get(comp.component)
                if entry is None:
                    errors.append(
                        f"Surface '{surface_id}' uses unregistered component '{comp.component}'."
                    )
                    continue

                props = self._component_props(comp)
                for req_prop in entry.required_props:
                    if req_prop not in props or props[req_prop] is None:
                        errors.append(
                            f"Component '{comp.id}' ({comp.component}) on '{surface_id}' "
                            f"missing required property '{req_prop}'."
                        )

                if comp.component == "DisclaimerBanner":
                    if props.get("text") == SYNTHETIC_DISCLAIMER_TEXT:
                        has_valid_disclaimer = True
                    else:
                        errors.append(
                            f"DisclaimerBanner on '{surface_id}' has altered text "
                            f"(expected exact synthetic disclaimer)."
                        )

                if surface_id == "urgent-triage-surface" and comp.component == "SlotChipGroup":
                    errors.append(
                        "urgent-triage-surface MUST NOT contain SlotChipGroup or booking controls."
                    )

                action_prop = props.get("action")
                if isinstance(action_prop, str) and action_prop not in allowed_actions:
                    errors.append(
                        f"Component '{comp.id}' on '{surface_id}' declares disallowed action "
                        f"'{action_prop}'."
                    )
                actions_prop = props.get("actions")
                if isinstance(actions_prop, list):
                    for act in actions_prop:
                        if isinstance(act, str) and act not in allowed_actions:
                            errors.append(
                                f"Component '{comp.id}' on '{surface_id}' declares disallowed "
                                f"action '{act}'."
                            )

            for comp in comps:
                if comp.children:
                    for child_id in comp.children:
                        if child_id not in seen_ids:
                            errors.append(
                                f"Component '{comp.id}' on '{surface_id}' references "
                                f"dangling child id '{child_id}'."
                            )

            if not allow_patch_only and not has_valid_disclaimer:
                errors.append(
                    f"Surface '{surface_id}' is missing mandatory DisclaimerBanner "
                    f"with exact text '{SYNTHETIC_DISCLAIMER_TEXT}'."
                )

        if not allow_patch_only:
            for surface_id in created_surfaces:
                if surface_id not in surface_components:
                    errors.append(
                        f"Surface '{surface_id}' was created without updateComponents "
                        "(missing DisclaimerBanner)."
                    )

        # Exact-cent quote grounding validation
        for surface_id, data_map in surface_data.items():
            unavailable = data_map.get("/quote/unavailable") is True
            line_items = data_map.get("/quote/line_items")
            totals = data_map.get("/quote/totals")
            mode = data_map.get("/quote/mode")
            if unavailable and (line_items is not None or totals is not None):
                errors.append(
                    f"Surface '{surface_id}' marks /quote/unavailable=True but also emits "
                    "quote pricing data (/quote/line_items or /quote/totals)."
                )
            if line_items is not None and totals is not None:
                self._validate_quote_consistency(surface_id, line_items, totals, mode, errors)
            if expected_quote is not None and (line_items is not None or totals is not None):
                self._validate_against_expected_quote(surface_id, data_map, expected_quote, errors)

        if expected_quote is not None:
            has_any_quote_data = any(
                "/quote/totals" in dm or "/quote/line_items" in dm for dm in surface_data.values()
            )
            if not has_any_quote_data:
                errors.append(
                    "expected_quote was provided, but no /quote/line_items or /quote/totals "
                    "data frames were emitted."
                )

        return A2UIValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            surface_ids=seen_surfaces,
            component_count=component_count,
            data_patch_count=data_patch_count,
        )

    @staticmethod
    def _validate_quote_consistency(
        surface_id: str,
        line_items: Any,
        totals: Any,
        mode: Any,
        errors: list[str],
    ) -> None:
        if not isinstance(line_items, list) or not isinstance(totals, dict):
            errors.append(f"Surface '{surface_id}' quote data has invalid types.")
            return

        sum_fee = 0
        sum_ded = 0
        sum_ins = 0
        sum_pat = 0
        for idx, item in enumerate(line_items):
            if not isinstance(item, dict):
                errors.append(f"Surface '{surface_id}' quote line_items[{idx}] is not a dict.")
                continue
            fee = item.get("fee_cents")
            ded = item.get("deductible_cents")
            ins = item.get("insurance_pays_cents")
            pat = item.get("patient_pays_cents")
            if not (
                isinstance(fee, int)
                and not isinstance(fee, bool)
                and isinstance(ded, int)
                and not isinstance(ded, bool)
                and isinstance(ins, int)
                and not isinstance(ins, bool)
                and isinstance(pat, int)
                and not isinstance(pat, bool)
            ):
                errors.append(
                    f"Surface '{surface_id}' quote line_items[{idx}] must use exact integer cents."
                )
                continue
            if ins + pat != fee:
                # Only explicit self_pay mode may apply up to 15% discount to patient_pays_cents.
                max_discount = (fee * 15 + 50) // 100
                valid_self_pay_discount = (
                    mode == "self_pay" and ins == 0 and 0 <= (fee - pat) <= max_discount
                )
                if not valid_self_pay_discount:
                    errors.append(
                        f"Surface '{surface_id}' line_items[{idx}] cent mismatch: "
                        f"insurance_pays_cents ({ins}) + patient_pays_cents ({pat}) != fee_cents ({fee})."
                    )
            sum_fee += fee
            sum_ded += ded
            sum_ins += ins
            sum_pat += pat

        expected_totals = {
            "total_fee_cents": sum_fee,
            "deductible_applied_cents": sum_ded,
            "insurance_est_cents": sum_ins,
            "patient_est_cents": sum_pat,
        }
        for field_name, computed in expected_totals.items():
            actual = totals.get(field_name)
            if actual != computed:
                errors.append(
                    f"Surface '{surface_id}' quote total '{field_name}' mismatch: "
                    f"got {actual}, computed {computed}."
                )

    @staticmethod
    def _validate_against_expected_quote(
        surface_id: str,
        data_map: dict[str, Any],
        expected: QuoteSnapshot,
        errors: list[str],
    ) -> None:
        mode = data_map.get("/quote/mode")
        if mode is not None and mode != expected.mode:
            errors.append(
                f"Surface '{surface_id}' /quote/mode '{mode}' != expected '{expected.mode}'."
            )

        actual_totals = data_map.get("/quote/totals")
        expected_totals = expected.totals.model_dump()
        if actual_totals != expected_totals:
            errors.append(
                f"Surface '{surface_id}' /quote/totals drift: got {actual_totals}, "
                f"expected {expected_totals}."
            )

        actual_items = data_map.get("/quote/line_items")
        expected_items = [item.model_dump() for item in expected.line_items]
        if actual_items != expected_items:
            errors.append(
                f"Surface '{surface_id}' /quote/line_items drift against expected QuoteSnapshot."
            )
