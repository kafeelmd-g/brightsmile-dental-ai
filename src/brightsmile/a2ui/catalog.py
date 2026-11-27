"""A2UI v1.0 component catalog and surface/action allowlists for BrightSmile."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict

from brightsmile.models.a2ui import (
    A2UI_BASIC_CATALOG_ID,
    A2UI_VERSION,
    BRIGHTSMILE_A2UI_CATALOG_ID,
    SYNTHETIC_DISCLAIMER_TEXT,
)

ALLOWED_SURFACE_IDS: frozenset[str] = frozenset(
    {
        "booking-slot-surface",
        "treatment-quote-surface",
        "dentist-huddle-surface",
        "dentist-approval-surface",
        "urgent-triage-surface",
    }
)

ALLOWED_CATALOG_IDS: frozenset[str] = frozenset(
    {
        BRIGHTSMILE_A2UI_CATALOG_ID,
        A2UI_BASIC_CATALOG_ID,
    }
)

ALLOWED_ACTIONS_BY_SURFACE: dict[str, frozenset[str]] = {
    "booking-slot-surface": frozenset(
        {"confirm_booking_slot", "reschedule_appointment", "cancel_appointment"}
    ),
    "treatment-quote-surface": frozenset({"recalculate_quote"}),
    "dentist-huddle-surface": frozenset({"open_plan_draft"}),
    "dentist-approval-surface": frozenset(
        {"approve_and_send", "request_plan_revision", "reject_plan"}
    ),
    "urgent-triage-surface": frozenset(),
}


class ComponentCatalogEntry(BaseModel):
    """Immutable metadata describing a registered A2UI v1.0 component."""

    model_config = ConfigDict(frozen=True)

    name: str
    catalog_id: str
    required_props: tuple[str, ...] = ()
    allowed_actions: tuple[str, ...] = ()
    description: str


_DEFAULT_ENTRIES: tuple[ComponentCatalogEntry, ...] = (
    # Standard A2UI v1.0 basic catalog components
    ComponentCatalogEntry(
        name="Column",
        catalog_id=A2UI_BASIC_CATALOG_ID,
        description="Vertical layout container.",
    ),
    ComponentCatalogEntry(
        name="Row",
        catalog_id=A2UI_BASIC_CATALOG_ID,
        description="Horizontal layout container.",
    ),
    ComponentCatalogEntry(
        name="Card",
        catalog_id=A2UI_BASIC_CATALOG_ID,
        description="Framed surface card container.",
    ),
    ComponentCatalogEntry(
        name="Text",
        catalog_id=A2UI_BASIC_CATALOG_ID,
        required_props=("text",),
        description="Body text block.",
    ),
    ComponentCatalogEntry(
        name="Heading",
        catalog_id=A2UI_BASIC_CATALOG_ID,
        required_props=("text",),
        description="Section heading.",
    ),
    ComponentCatalogEntry(
        name="Button",
        catalog_id=A2UI_BASIC_CATALOG_ID,
        required_props=("label", "action"),
        description="Interactive action trigger button.",
    ),
    ComponentCatalogEntry(
        name="Badge",
        catalog_id=A2UI_BASIC_CATALOG_ID,
        required_props=("label",),
        description="Compact status badge.",
    ),
    ComponentCatalogEntry(
        name="Divider",
        catalog_id=A2UI_BASIC_CATALOG_ID,
        description="Horizontal visual separator.",
    ),
    ComponentCatalogEntry(
        name="List",
        catalog_id=A2UI_BASIC_CATALOG_ID,
        required_props=("itemsPath",),
        description="Data-bound list view.",
    ),
    ComponentCatalogEntry(
        name="Alert",
        catalog_id=A2UI_BASIC_CATALOG_ID,
        required_props=("severity", "text"),
        description="Contextual callout banner.",
    ),
    # BrightSmile custom catalog (urn:brightsmile:a2ui:catalog:v1)
    ComponentCatalogEntry(
        name="DisclaimerBanner",
        catalog_id=BRIGHTSMILE_A2UI_CATALOG_ID,
        required_props=("text",),
        description="Mandatory synthetic clinic non-medical-advice banner.",
    ),
    ComponentCatalogEntry(
        name="SlotChipGroup",
        catalog_id=BRIGHTSMILE_A2UI_CATALOG_ID,
        required_props=("slotsPath", "action"),
        allowed_actions=("confirm_booking_slot",),
        description="Selectable conflict-free appointment slot chips.",
    ),
    ComponentCatalogEntry(
        name="PhaseTimelineCard",
        catalog_id=BRIGHTSMILE_A2UI_CATALOG_ID,
        required_props=("phasesPath", "citationsPath"),
        description="Phased dental treatment roadmap grounded in HB-SEC handbook citations.",
    ),
    ComponentCatalogEntry(
        name="QuoteBreakdownTable",
        catalog_id=BRIGHTSMILE_A2UI_CATALOG_ID,
        required_props=("lineItemsPath", "totalsPath", "modePath"),
        allowed_actions=("recalculate_quote",),
        description="Exact-cent itemized dental quote table with payment mode switcher.",
    ),
    ComponentCatalogEntry(
        name="AlertBadge",
        catalog_id=BRIGHTSMILE_A2UI_CATALOG_ID,
        required_props=("severity", "label"),
        description="Clinical safety badge for allergies, high anxiety, or benefit caps.",
    ),
    ComponentCatalogEntry(
        name="ApprovalActionBar",
        catalog_id=BRIGHTSMILE_A2UI_CATALOG_ID,
        required_props=("planIdPath", "actions"),
        allowed_actions=("approve_and_send", "request_plan_revision", "reject_plan"),
        description="Dentist HITL approval bar for approving, revising, or rejecting a plan.",
    ),
    ComponentCatalogEntry(
        name="EmergencyCallout",
        catalog_id=BRIGHTSMILE_A2UI_CATALOG_ID,
        required_props=("hotline", "citation", "guidance"),
        description="HB-SEC-01 emergency red-flag escalation callout (booking prohibited).",
    ),
)


class BrightSmileCatalog:
    """Registry of allowed A2UI v1.0 basic and BrightSmile custom components."""

    def __init__(self, entries: tuple[ComponentCatalogEntry, ...] = _DEFAULT_ENTRIES) -> None:
        self._entries: dict[str, ComponentCatalogEntry] = {
            entry.name: entry for entry in entries
        }

    def is_registered(self, component_name: str) -> bool:
        """Return True if component_name exists in the BrightSmile A2UI catalog."""
        return component_name in self._entries

    def get(self, component_name: str) -> ComponentCatalogEntry | None:
        """Look up a ComponentCatalogEntry by name."""
        return self._entries.get(component_name)

    def list_components(self) -> list[ComponentCatalogEntry]:
        """Return all registered component catalog entries sorted by name."""
        return sorted(self._entries.values(), key=lambda item: item.name)

    def export_manifest(self) -> dict[str, Any]:
        """Export a JSON-serializable catalog manifest for A2UI v1.0 negotiation."""
        return {
            "version": A2UI_VERSION,
            "catalogId": BRIGHTSMILE_A2UI_CATALOG_ID,
            "baseCatalogId": A2UI_BASIC_CATALOG_ID,
            "mandatoryDisclaimer": SYNTHETIC_DISCLAIMER_TEXT,
            "allowedSurfaces": sorted(ALLOWED_SURFACE_IDS),
            "components": [entry.model_dump() for entry in self.list_components()],
        }
