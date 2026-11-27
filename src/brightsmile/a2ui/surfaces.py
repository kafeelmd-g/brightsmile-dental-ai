"""A2UI v1.0 surface builders for all 5 BrightSmile surfaces and live quote patches."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from brightsmile.models.a2ui import (
    BRIGHTSMILE_A2UI_CATALOG_ID,
    SYNTHETIC_DISCLAIMER_TEXT,
    A2UIComponent,
    A2UIFrame,
    CreateSurfacePayload,
    UpdateComponentsPayload,
    UpdateDataModelPayload,
)
from brightsmile.models.clinic import AvailableSlot, QuoteSnapshot, TreatmentPlan


class A2UISurfaceBuilder:
    """Constructs validated A2UI v1.0 frame sequences for Patient and Dentist workflows."""

    @staticmethod
    def _disclaimer_component() -> A2UIComponent:
        return A2UIComponent(
            id="disclaimer_banner",
            component="DisclaimerBanner",
            text=SYNTHETIC_DISCLAIMER_TEXT,
        )

    @staticmethod
    def _create_frame(surface_id: str) -> A2UIFrame:
        return A2UIFrame(
            createSurface=CreateSurfacePayload(
                surfaceId=surface_id,
                catalogId=BRIGHTSMILE_A2UI_CATALOG_ID,
            )
        )

    @staticmethod
    def _components_frame(
        surface_id: str,
        components: list[A2UIComponent],
    ) -> A2UIFrame:
        return A2UIFrame(
            updateComponents=UpdateComponentsPayload(
                surfaceId=surface_id,
                components=components,
            )
        )

    @staticmethod
    def _data_frame(surface_id: str, path: str, value: Any) -> A2UIFrame:
        return A2UIFrame(
            updateDataModel=UpdateDataModelPayload(
                surfaceId=surface_id,
                path=path,
                value=value,
            )
        )

    def build_booking_slot_surface(
        self,
        *,
        patient_id: str,
        procedure_code: str,
        procedure_name: str,
        slots: Sequence[AvailableSlot],
        anxiety_buffer_applied: bool = False,
        preferred_time: str | None = None,
        heading: str = "Available Appointment Slots",
    ) -> list[A2UIFrame]:
        """Build `booking-slot-surface` with selectable conflict-free slot chips."""
        surface_id = "booking-slot-surface"
        root_children = ["disclaimer_banner", "booking_heading", "booking_summary"]
        components: list[A2UIComponent] = [
            self._disclaimer_component(),
            A2UIComponent(id="booking_heading", component="Heading", text=heading),
            A2UIComponent(
                id="booking_summary",
                component="Text",
                text=(
                    f"Showing conflict-free slots for {procedure_code} ({procedure_name})"
                    + (f" — preferred time: {preferred_time}." if preferred_time else ".")
                ),
            ),
        ]

        if anxiety_buffer_applied:
            root_children.append("anxiety_buffer_badge")
            components.append(
                A2UIComponent(
                    id="anxiety_buffer_badge",
                    component="AlertBadge",
                    severity="info",
                    label="High-Anxiety Comfort Buffer Applied (+15 min, HB-SEC-02)",
                )
            )

        root_children.append("slot_chip_group")
        components.append(
            A2UIComponent(
                id="slot_chip_group",
                component="SlotChipGroup",
                slotsPath="/booking/slots",
                action="confirm_booking_slot",
            )
        )
        root = A2UIComponent(id="root", component="Column", children=root_children)
        all_components = [root, *components]

        slots_payload = [slot.model_dump() for slot in slots]
        return [
            self._create_frame(surface_id),
            self._components_frame(surface_id, all_components),
            self._data_frame(
                surface_id,
                "/booking/context",
                {
                    "patient_id": patient_id,
                    "procedure_code": procedure_code,
                    "procedure_name": procedure_name,
                    "anxiety_buffer_applied": anxiety_buffer_applied,
                    "preferred_time": preferred_time or "any",
                },
            ),
            self._data_frame(surface_id, "/booking/slots", slots_payload),
        ]

    def build_treatment_quote_surface(
        self,
        *,
        plan: TreatmentPlan,
        quote: QuoteSnapshot,
        appointment_id: str | None = None,
    ) -> list[A2UIFrame]:
        """Build `treatment-quote-surface` with phased roadmap and exact-cent quote table."""
        surface_id = "treatment-quote-surface"
        root_children = [
            "disclaimer_banner",
            "plan_heading",
            "phase_timeline",
            "quote_divider",
            "quote_table",
        ]
        components: list[A2UIComponent] = [
            self._disclaimer_component(),
            A2UIComponent(
                id="plan_heading",
                component="Heading",
                text="Treatment Roadmap & Itemized Cost Estimate",
            ),
            A2UIComponent(
                id="phase_timeline",
                component="PhaseTimelineCard",
                phasesPath="/plan/phases",
                citationsPath="/plan/citations",
            ),
            A2UIComponent(id="quote_divider", component="Divider"),
            A2UIComponent(
                id="quote_table",
                component="QuoteBreakdownTable",
                lineItemsPath="/quote/line_items",
                totalsPath="/quote/totals",
                modePath="/quote/mode",
                action="recalculate_quote",
            ),
        ]
        if quote.totals.exceeds_annual_max:
            root_children.append("benefit_cap_badge")
            components.append(
                A2UIComponent(
                    id="benefit_cap_badge",
                    component="AlertBadge",
                    severity="warning",
                    label="Annual Benefit Max Exceeded — Split Benefit Year Recommended (HB-SEC-08)",
                )
            )
        root = A2UIComponent(id="root", component="Column", children=root_children)

        return [
            self._create_frame(surface_id),
            self._components_frame(surface_id, [root, *components]),
            self._data_frame(
                surface_id,
                "/plan",
                {
                    "plan_id": plan.plan_id,
                    "patient_id": plan.patient_id,
                    "dentist_id": plan.dentist_id,
                    "appointment_id": appointment_id or plan.appointment_id,
                    "status": plan.status,
                    "phases": [phase.model_dump() for phase in plan.phases],
                    "citations": list(plan.citations),
                },
            ),
            self._data_frame(surface_id, "/quote/quote_id", quote.quote_id),
            self._data_frame(surface_id, "/quote/mode", quote.mode),
            self._data_frame(
                surface_id,
                "/quote/line_items",
                [item.model_dump() for item in quote.line_items],
            ),
            self._data_frame(
                surface_id,
                "/quote/totals",
                quote.totals.model_dump(),
            ),
        ]

    def build_quote_patch(self, *, quote: QuoteSnapshot) -> list[A2UIFrame]:
        """Build incremental `updateDataModel` patch frames for `treatment-quote-surface`."""
        surface_id = "treatment-quote-surface"
        return [
            self._data_frame(surface_id, "/quote/quote_id", quote.quote_id),
            self._data_frame(surface_id, "/quote/mode", quote.mode),
            self._data_frame(
                surface_id,
                "/quote/line_items",
                [item.model_dump() for item in quote.line_items],
            ),
            self._data_frame(
                surface_id,
                "/quote/totals",
                quote.totals.model_dump(),
            ),
        ]

    def build_quote_unavailable_surface(
        self,
        *,
        reason: str = (
            "Quote temporarily unavailable due to a billing service timeout. "
            "No price estimates are displayed."
        ),
        plan: TreatmentPlan | None = None,
        appointment_id: str | None = None,
    ) -> list[A2UIFrame]:
        """Build a `treatment-quote-surface` unavailable banner with zero fabricated prices."""
        surface_id = "treatment-quote-surface"
        root_children = [
            "disclaimer_banner",
            "quote_unavailable_heading",
            "quote_unavailable_badge",
            "quote_unavailable_alert",
        ]
        components: list[A2UIComponent] = [
            self._disclaimer_component(),
            A2UIComponent(
                id="quote_unavailable_heading",
                component="Heading",
                text="Quote Temporarily Unavailable",
            ),
            A2UIComponent(
                id="quote_unavailable_badge",
                component="AlertBadge",
                severity="warning",
                label="Quote Unavailable — Billing Service Timeout",
            ),
            A2UIComponent(
                id="quote_unavailable_alert",
                component="Alert",
                severity="warning",
                text=reason,
            ),
        ]
        data_frames: list[A2UIFrame] = [
            self._data_frame(surface_id, "/quote/unavailable", True),
            self._data_frame(surface_id, "/quote/reason", reason),
        ]
        if plan is not None:
            root_children.append("phase_timeline")
            components.append(
                A2UIComponent(
                    id="phase_timeline",
                    component="PhaseTimelineCard",
                    phasesPath="/plan/phases",
                    citationsPath="/plan/citations",
                )
            )
            data_frames.append(
                self._data_frame(
                    surface_id,
                    "/plan",
                    {
                        "plan_id": plan.plan_id,
                        "patient_id": plan.patient_id,
                        "dentist_id": plan.dentist_id,
                        "appointment_id": appointment_id or plan.appointment_id,
                        "status": plan.status,
                        "phases": [phase.model_dump() for phase in plan.phases],
                        "citations": list(plan.citations),
                    },
                )
            )
        root = A2UIComponent(id="root", component="Column", children=root_children)
        return [
            self._create_frame(surface_id),
            self._components_frame(surface_id, [root, *components]),
            *data_frames,
        ]

    def build_dentist_huddle_surface(
        self,
        *,
        dentist_id: str,
        dentist_name: str,
        date_iso: str,
        huddle_items: Sequence[Mapping[str, Any]],
    ) -> list[A2UIFrame]:
        """Build `dentist-huddle-surface` with daily schedule and clinical/benefit alert badges."""
        surface_id = "dentist-huddle-surface"
        root_children = ["disclaimer_banner", "huddle_heading", "huddle_list"]
        components: list[A2UIComponent] = [
            self._disclaimer_component(),
            A2UIComponent(
                id="huddle_heading",
                component="Heading",
                text=f"Morning Huddle Board — {dentist_name} ({date_iso})",
            ),
            A2UIComponent(
                id="huddle_list",
                component="List",
                itemsPath="/huddle/items",
            ),
        ]

        for idx, item in enumerate(huddle_items):
            patient_id = str(item.get("patient_id", f"patient_{idx}"))
            allergies = item.get("allergies", [])
            if isinstance(allergies, Sequence) and not isinstance(allergies, str) and allergies:
                badge_id = f"allergy_badge_{idx}"
                root_children.append(badge_id)
                components.append(
                    A2UIComponent(
                        id=badge_id,
                        component="AlertBadge",
                        severity="critical",
                        label=f"{patient_id} Allergies: {', '.join(str(a) for a in allergies)}",
                    )
                )
            if item.get("anxiety_level") == "high":
                badge_id = f"anxiety_badge_{idx}"
                root_children.append(badge_id)
                components.append(
                    A2UIComponent(
                        id=badge_id,
                        component="AlertBadge",
                        severity="warning",
                        label=f"{patient_id} High Anxiety (+15m buffer)",
                    )
                )
            rem_cents = item.get("annual_max_remaining_cents")
            if isinstance(rem_cents, int) and rem_cents <= 30000:
                badge_id = f"benefit_badge_{idx}"
                root_children.append(badge_id)
                components.append(
                    A2UIComponent(
                        id=badge_id,
                        component="AlertBadge",
                        severity="warning",
                        label=f"{patient_id} Low Annual Max Remaining: ${rem_cents // 100}",
                    )
                )

        root_children.append("open_draft_btn")
        components.append(
            A2UIComponent(
                id="open_draft_btn",
                component="Button",
                label="Open Treatment Plan Draft",
                action="open_plan_draft",
            )
        )
        root = A2UIComponent(id="root", component="Column", children=root_children)

        return [
            self._create_frame(surface_id),
            self._components_frame(surface_id, [root, *components]),
            self._data_frame(
                surface_id,
                "/huddle/meta",
                {
                    "dentist_id": dentist_id,
                    "dentist_name": dentist_name,
                    "date": date_iso,
                    "totalPatients": len(huddle_items),
                    "highAnxietyCount": sum(
                        1 for item in huddle_items if item.get("anxiety_level") == "high"
                    ),
                },
            ),
            self._data_frame(
                surface_id,
                "/huddle/items",
                [dict(item) for item in huddle_items],
            ),
        ]

    def build_dentist_approval_surface(
        self,
        *,
        plan: TreatmentPlan,
        quote: QuoteSnapshot | None = None,
        followup_preview: str | None = None,
    ) -> list[A2UIFrame]:
        """Build `dentist-approval-surface` for resumable HITL plan review and approval."""
        surface_id = "dentist-approval-surface"
        root_children = [
            "disclaimer_banner",
            "approval_heading",
            "approval_phase_timeline",
        ]
        components: list[A2UIComponent] = [
            self._disclaimer_component(),
            A2UIComponent(
                id="approval_heading",
                component="Heading",
                text=f"Treatment Plan Approval Required — {plan.plan_id}",
            ),
            A2UIComponent(
                id="approval_phase_timeline",
                component="PhaseTimelineCard",
                phasesPath="/approval/plan/phases",
                citationsPath="/approval/plan/citations",
            ),
        ]

        data_frames: list[A2UIFrame] = [
            self._data_frame(
                surface_id,
                "/approval/plan",
                {
                    "plan_id": plan.plan_id,
                    "patient_id": plan.patient_id,
                    "dentist_id": plan.dentist_id,
                    "status": plan.status,
                    "phases": [phase.model_dump() for phase in plan.phases],
                    "citations": list(plan.citations),
                },
            ),
        ]

        if quote is not None:
            root_children.append("approval_quote_table")
            components.append(
                A2UIComponent(
                    id="approval_quote_table",
                    component="QuoteBreakdownTable",
                    lineItemsPath="/quote/line_items",
                    totalsPath="/quote/totals",
                    modePath="/quote/mode",
                )
            )
            data_frames.extend(
                [
                    self._data_frame(surface_id, "/quote/quote_id", quote.quote_id),
                    self._data_frame(surface_id, "/quote/mode", quote.mode),
                    self._data_frame(
                        surface_id,
                        "/quote/line_items",
                        [item.model_dump() for item in quote.line_items],
                    ),
                    self._data_frame(
                        surface_id,
                        "/quote/totals",
                        quote.totals.model_dump(),
                    ),
                ]
            )

        if followup_preview:
            root_children.append("followup_preview_text")
            components.append(
                A2UIComponent(
                    id="followup_preview_text",
                    component="Text",
                    text=followup_preview,
                )
            )
            data_frames.append(
                self._data_frame(surface_id, "/approval/followup_preview", followup_preview)
            )

        root_children.append("approval_action_bar")
        components.append(
            A2UIComponent(
                id="approval_action_bar",
                component="ApprovalActionBar",
                planIdPath="/approval/plan/plan_id",
                actions=["approve_and_send", "request_plan_revision", "reject_plan"],
            )
        )
        root = A2UIComponent(id="root", component="Column", children=root_children)

        return [
            self._create_frame(surface_id),
            self._components_frame(surface_id, [root, *components]),
            *data_frames,
        ]

    def build_urgent_triage_surface(
        self,
        *,
        matched_flags: Sequence[str],
        citation: str = "HB-SEC-01",
        emergency_hotline: str = "(555) 010-9111",
        guidance: str = "",
    ) -> list[A2UIFrame]:
        """Build `urgent-triage-surface` (HB-SEC-01) with zero booking controls."""
        surface_id = "urgent-triage-surface"
        resolved_guidance = guidance or (
            f"Urgent clinical triage alert ({citation}): Please seek immediate in-person "
            f"emergency medical or urgent dental evaluation or call {emergency_hotline}."
        )
        root = A2UIComponent(
            id="root",
            component="Column",
            children=[
                "disclaimer_banner",
                "triage_heading",
                "triage_alert_badge",
                "emergency_callout",
            ],
        )
        components = [
            root,
            self._disclaimer_component(),
            A2UIComponent(
                id="triage_heading",
                component="Heading",
                text="Urgent Emergency Triage Required",
            ),
            A2UIComponent(
                id="triage_alert_badge",
                component="AlertBadge",
                severity="critical",
                label=f"Red-Flag Symptoms Detected ({citation})",
            ),
            A2UIComponent(
                id="emergency_callout",
                component="EmergencyCallout",
                hotline=emergency_hotline,
                citation=citation,
                guidance=resolved_guidance,
            ),
        ]
        return [
            self._create_frame(surface_id),
            self._components_frame(surface_id, components),
            self._data_frame(
                surface_id,
                "/triage",
                {
                    "matched_flags": list(matched_flags),
                    "citation": citation,
                    "emergency_hotline": emergency_hotline,
                    "guidance": resolved_guidance,
                },
            ),
        ]
