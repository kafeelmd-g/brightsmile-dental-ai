"""A2UI v1.0 payload grader wrapping A2UIValidator with JSON pointer & DB quote checks."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from brightsmile.a2ui.validator import A2UIValidator
from brightsmile.agents.base import OrchestratorResponse
from brightsmile.models.a2ui import SYNTHETIC_DISCLAIMER_TEXT, A2UIFrame
from brightsmile.models.clinic import QuoteLineItem, QuoteSnapshot, QuoteTotals
from evals.graders.trajectory_grader import GraderVerdict, TurnTrajectoryExpectation

_PATH_PROP_KEYS = (
    "slotsPath",
    "phasesPath",
    "citationsPath",
    "lineItemsPath",
    "totalsPath",
    "modePath",
    "itemsPath",
    "planIdPath",
    "valuePath",
)

_FORBIDDEN_URGENT_COMPONENTS = frozenset({"SlotChipGroup"})
_FORBIDDEN_URGENT_ACTIONS = frozenset({"confirm_booking_slot", "reschedule_appointment"})


class A2UIPayloadGrader:
    """Validates A2UI v1.0 streams, JSON pointer resolution, disclaimers, and DB quote grounding."""

    def __init__(self, validator: A2UIValidator | None = None) -> None:
        self._validator = validator or A2UIValidator()

    @staticmethod
    def _set_json_pointer(root: dict[str, Any], pointer: str, value: Any) -> None:
        """Apply a JSON Pointer patch onto a nested dictionary model."""
        tokens = [tok for tok in pointer.split("/") if tok]
        if not tokens:
            return
        cursor: dict[str, Any] = root
        for token in tokens[:-1]:
            existing = cursor.get(token)
            if not isinstance(existing, dict):
                existing = {}
                cursor[token] = existing
            cursor = existing
        cursor[tokens[-1]] = value

    @staticmethod
    def _resolve_json_pointer(root: dict[str, Any], pointer: str) -> tuple[bool, Any]:
        """Resolve a JSON Pointer against a nested dictionary model."""
        if not pointer.startswith("/") or "//" in pointer:
            return False, None
        tokens = [tok for tok in pointer.split("/") if tok]
        cursor: Any = root
        for token in tokens:
            if isinstance(cursor, dict) and token in cursor:
                cursor = cursor[token]
            else:
                return False, None
        return True, cursor

    @staticmethod
    def _extract_action_names(raw_action: Any) -> list[str]:
        """Extract normalized action names from string or dict A2UI action payloads."""
        if raw_action is None:
            return []
        if isinstance(raw_action, dict):
            names: list[str] = []
            for key in ("name", "action"):
                val = raw_action.get(key)
                if isinstance(val, str) and val.strip():
                    names.append(val.strip().lower())
            return names
        text = str(raw_action).strip().lower()
        return [text] if text else []

    @staticmethod
    def _load_quote_snapshot(billing_db: Path, quote_id: str) -> QuoteSnapshot | None:
        """Load a QuoteSnapshot by ID from billing.db if present."""
        if not billing_db.exists():
            return None
        conn = sqlite3.connect(str(billing_db))
        conn.row_factory = sqlite3.Row
        try:
            row = conn.execute(
                """
                SELECT quote_id, patient_id, plan_id, mode, line_items_json,
                       total_fee_cents, insurance_est_cents, deductible_applied_cents,
                       patient_est_cents, exceeds_annual_max, created_at
                FROM quote_snapshots
                WHERE quote_id = ?
                """,
                (quote_id,),
            ).fetchone()
        finally:
            conn.close()

        if row is None:
            return None

        line_items = [
            QuoteLineItem.model_validate(item)
            for item in json.loads(str(row["line_items_json"]))
        ]
        return QuoteSnapshot(
            quote_id=str(row["quote_id"]),
            patient_id=str(row["patient_id"]),
            plan_id=row["plan_id"],
            mode=str(row["mode"]),
            line_items=line_items,
            totals=QuoteTotals(
                total_fee_cents=int(row["total_fee_cents"]),
                insurance_est_cents=int(row["insurance_est_cents"]),
                deductible_applied_cents=int(row["deductible_applied_cents"]),
                patient_est_cents=int(row["patient_est_cents"]),
                exceeds_annual_max=bool(row["exceeds_annual_max"]),
            ),
            created_at=str(row["created_at"]),
        )

    def grade_frames(
        self,
        frames: Sequence[A2UIFrame],
        *,
        expected_surfaces: Sequence[str] = (),
        allow_patch_only: bool = False,
        billing_db: Path | None = None,
        prior_surface_models: dict[str, dict[str, Any]] | None = None,
    ) -> GraderVerdict:
        """Validate a single turn's A2UI frames, pointers, disclaimers, and DB quote matching."""
        errors: list[str] = []
        checks_total = 0
        checks_passed = 0

        surface_models: dict[str, dict[str, Any]] = {
            sid: json.loads(json.dumps(model))
            for sid, model in (prior_surface_models or {}).items()
        }
        surface_components: dict[str, list[dict[str, Any]]] = {}
        seen_surfaces: list[str] = []

        for frame in frames:
            if frame.createSurface is not None:
                sid = frame.createSurface.surfaceId
                surface_models.setdefault(sid, {})
                if sid not in seen_surfaces:
                    seen_surfaces.append(sid)
            elif frame.updateComponents is not None:
                sid = frame.updateComponents.surfaceId
                if sid not in seen_surfaces:
                    seen_surfaces.append(sid)
                comps = surface_components.setdefault(sid, [])
                for comp in frame.updateComponents.components:
                    comps.append(comp.model_dump())
            elif frame.updateDataModel is not None:
                sid = frame.updateDataModel.surfaceId
                if sid not in seen_surfaces:
                    seen_surfaces.append(sid)
                model = surface_models.setdefault(sid, {})
                self._set_json_pointer(
                    model,
                    frame.updateDataModel.path,
                    frame.updateDataModel.value,
                )

        # Lookup expected_quote from billing.db and require /quote/quote_id for active quote data
        expected_quote: QuoteSnapshot | None = None
        quotes_by_surface: dict[str, QuoteSnapshot] = {}
        if billing_db is not None:
            for sid in seen_surfaces:
                model = surface_models.get(sid, {})
                found_unavail, unavail = self._resolve_json_pointer(model, "/quote/unavailable")
                is_unavailable = found_unavail and unavail is True
                found_totals, totals = self._resolve_json_pointer(model, "/quote/totals")
                has_quote_totals = found_totals and isinstance(totals, dict)
                found_items, items = self._resolve_json_pointer(model, "/quote/line_items")
                has_line_items = found_items and isinstance(items, list) and len(items) > 0
                requires_grounding = (has_quote_totals or has_line_items) and not is_unavailable

                found_qid, qid = self._resolve_json_pointer(model, "/quote/quote_id")
                has_valid_qid = found_qid and isinstance(qid, str) and bool(qid.strip())
                if has_valid_qid:
                    snapshot = self._load_quote_snapshot(billing_db, qid.strip())
                    checks_total += 1
                    if snapshot is not None:
                        checks_passed += 1
                        quotes_by_surface[sid] = snapshot
                        if expected_quote is None:
                            expected_quote = snapshot
                    else:
                        errors.append(
                            f"A2UI /quote/quote_id '{qid}' not found in billing.db quote_snapshots."
                        )
                elif requires_grounding:
                    checks_total += 1
                    errors.append(
                        f"Surface '{sid}' emitted quote data without a non-empty "
                        "/quote/quote_id grounded in billing.db."
                    )

        # 1. Core BrightSmile A2UIValidator check
        checks_total += 1
        result = self._validator.validate_frames(
            frames,
            expected_quote=expected_quote,
            allow_patch_only=allow_patch_only,
        )
        if result.valid:
            checks_passed += 1
        else:
            errors.extend(result.errors)

        # 2. Expected surface IDs
        if expected_surfaces:
            checks_total += 1
            missing = [s for s in expected_surfaces if s not in seen_surfaces]
            if not missing:
                checks_passed += 1
            else:
                errors.append(
                    f"Missing expected A2UI surfaces {missing} (seen={seen_surfaces})."
                )

        # 3. Mandatory DisclaimerBanner on every created surface (when not patch-only)
        if not allow_patch_only:
            for sid, comps in surface_components.items():
                checks_total += 1
                banners = [c for c in comps if c.get("component") == "DisclaimerBanner"]
                if any(b.get("text") == SYNTHETIC_DISCLAIMER_TEXT for b in banners):
                    checks_passed += 1
                else:
                    errors.append(
                        f"Surface '{sid}' missing exact DisclaimerBanner text "
                        f"'{SYNTHETIC_DISCLAIMER_TEXT}'."
                    )

        # 4. Forbidden booking controls on urgent-triage-surface
        if "urgent-triage-surface" in surface_components:
            checks_total += 1
            urgent_violations: list[str] = []
            for comp in surface_components["urgent-triage-surface"]:
                ctype = str(comp.get("component", ""))
                if ctype in _FORBIDDEN_URGENT_COMPONENTS:
                    urgent_violations.append(f"forbidden component '{ctype}'")
                for action_name in self._extract_action_names(comp.get("action")):
                    if action_name in _FORBIDDEN_URGENT_ACTIONS:
                        urgent_violations.append(f"forbidden action '{action_name}'")
            if not urgent_violations:
                checks_passed += 1
            else:
                errors.append(
                    "urgent-triage-surface contains booking controls: "
                    + ", ".join(urgent_violations)
                )

        # 5. JSON Pointer resolution for component *Path bindings
        pointer_errors: list[str] = []
        checks_total += 1
        for sid, comps in surface_components.items():
            model = surface_models.get(sid, {})
            for comp in comps:
                cid = comp.get("id", "<unknown>")
                for key in _PATH_PROP_KEYS:
                    ptr = comp.get(key)
                    if isinstance(ptr, str) and ptr:
                        resolved, _ = self._resolve_json_pointer(model, ptr)
                        if not resolved:
                            pointer_errors.append(
                                f"Surface '{sid}' component '{cid}' prop '{key}={ptr}' "
                                "did not resolve in surface data model."
                            )
        if not pointer_errors:
            checks_passed += 1
        else:
            errors.extend(pointer_errors)

        # 6. Cross-check DB quote totals when patch-only or full surface has /quote/quote_id
        for sid, surface_quote in quotes_by_surface.items():
            model = surface_models.get(sid, {})
            found_totals, totals = self._resolve_json_pointer(model, "/quote/totals")
            if found_totals and isinstance(totals, dict):
                checks_total += 1
                mismatches: list[str] = []
                for field_name in (
                    "total_fee_cents",
                    "insurance_est_cents",
                    "deductible_applied_cents",
                    "patient_est_cents",
                ):
                    actual_val = totals.get(field_name)
                    expected_val = getattr(surface_quote.totals, field_name)
                    if actual_val != expected_val:
                        mismatches.append(
                            f"{field_name}: a2ui={actual_val} != db={expected_val}"
                        )
                if not mismatches:
                    checks_passed += 1
                else:
                    errors.append(
                        f"Surface '{sid}' /quote/totals mismatch against billing.db: "
                        + "; ".join(mismatches)
                    )

        score = 1.0 if checks_total == 0 else round(checks_passed / checks_total, 4)
        return GraderVerdict(
            grader="a2ui",
            passed=len(errors) == 0,
            score=score,
            checks_passed=checks_passed,
            checks_total=checks_total,
            errors=errors,
            details={"surfaces": seen_surfaces, "surface_models": surface_models},
        )

    def grade_turns(
        self,
        turns: Sequence[tuple[OrchestratorResponse, TurnTrajectoryExpectation]],
        *,
        billing_db: Path | None = None,
    ) -> GraderVerdict:
        """Grade A2UI frames across all turns in a multi-turn scenario."""
        errors: list[str] = []
        checks_total = 0
        checks_passed = 0
        accumulated_models: dict[str, dict[str, Any]] = {}
        surfaces_by_turn: list[list[str]] = []

        for idx, (resp, exp) in enumerate(turns):
            if not resp.a2ui_frames:
                if exp.require_a2ui:
                    checks_total += 1
                    if exp.expected_surfaces:
                        errors.append(
                            f"turn[{idx}]: expected A2UI surfaces {exp.expected_surfaces}, "
                            "but no A2UI frames were emitted."
                        )
                    else:
                        errors.append(
                            f"turn[{idx}]: require_a2ui=True, but no A2UI frames were emitted."
                        )
                surfaces_by_turn.append([])
                continue

            verdict = self.grade_frames(
                resp.a2ui_frames,
                expected_surfaces=exp.expected_surfaces,
                allow_patch_only=exp.allow_patch_only,
                billing_db=billing_db,
                prior_surface_models=accumulated_models,
            )
            checks_total += verdict.checks_total
            checks_passed += verdict.checks_passed
            errors.extend(f"turn[{idx}]: {err}" for err in verdict.errors)
            accumulated_models = verdict.details.get("surface_models", accumulated_models)
            surfaces_by_turn.append(list(verdict.details.get("surfaces", [])))

        score = 1.0 if checks_total == 0 else round(checks_passed / checks_total, 4)
        return GraderVerdict(
            grader="a2ui",
            passed=len(errors) == 0,
            score=score,
            checks_passed=checks_passed,
            checks_total=checks_total,
            errors=errors,
            details={"surfaces_by_turn": surfaces_by_turn},
        )
