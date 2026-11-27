"""A2UI v1.0 streaming surface, component, and user action models."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

A2UI_VERSION = "v1.0"
A2UI_BASIC_CATALOG_ID = "https://a2ui.org/specification/v1_0/catalogs/basic/catalog.json"
BRIGHTSMILE_A2UI_CATALOG_ID = "urn:brightsmile:a2ui:catalog:v1"
SYNTHETIC_DISCLAIMER_TEXT = "Synthetic Demo Clinic — Fictional Data Only, Not Medical Advice."

SurfaceId = Literal[
    "booking-slot-surface",
    "treatment-quote-surface",
    "dentist-huddle-surface",
    "dentist-approval-surface",
    "urgent-triage-surface",
]


class A2UIComponent(BaseModel):
    """Flat A2UI v1.0 component node supporting standard and BrightSmile catalog properties."""

    model_config = ConfigDict(extra="allow")

    id: str = Field(..., min_length=1)
    component: str = Field(..., min_length=1)
    children: list[str] | None = None


class CreateSurfacePayload(BaseModel):
    """A2UI createSurface frame payload."""

    surfaceId: str = Field(..., min_length=1)
    catalogId: str = BRIGHTSMILE_A2UI_CATALOG_ID


class UpdateComponentsPayload(BaseModel):
    """A2UI updateComponents frame payload."""

    surfaceId: str = Field(..., min_length=1)
    components: list[A2UIComponent] = Field(default_factory=list)


class UpdateDataModelPayload(BaseModel):
    """A2UI updateDataModel JSON-Pointer patch payload."""

    surfaceId: str = Field(..., min_length=1)
    path: str = Field(..., min_length=1)
    value: Any

    @field_validator("path")
    @classmethod
    def _check_json_pointer(cls, value: str) -> str:
        if not value.startswith("/"):
            raise ValueError(f"A2UI data model path must start with '/': got '{value}'")
        return value


class A2UIAction(BaseModel):
    """Client-to-agent A2UI userAction payload."""

    surfaceId: str = Field(..., min_length=1)
    action: str = Field(..., min_length=1)
    context: dict[str, Any] = Field(default_factory=dict)


class A2UIFrame(BaseModel):
    """Envelope carrying exactly one A2UI v1.0 message payload."""

    version: Literal["v1.0"] = "v1.0"
    createSurface: CreateSurfacePayload | None = None
    updateComponents: UpdateComponentsPayload | None = None
    updateDataModel: UpdateDataModelPayload | None = None
    userAction: A2UIAction | None = None

    @model_validator(mode="after")
    def _exactly_one_payload(self) -> A2UIFrame:
        populated = [
            name
            for name in ("createSurface", "updateComponents", "updateDataModel", "userAction")
            if getattr(self, name) is not None
        ]
        if len(populated) != 1:
            raise ValueError(
                "A2UIFrame must set exactly one of "
                "createSurface, updateComponents, updateDataModel, or userAction "
                f"(got {len(populated)}: {populated})"
            )
        return self
