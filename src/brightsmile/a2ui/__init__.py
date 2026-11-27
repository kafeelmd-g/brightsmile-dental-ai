"""A2UI v1.0 catalog, surface builders, and validator package."""

from __future__ import annotations

from brightsmile.a2ui.catalog import (
    ALLOWED_ACTIONS_BY_SURFACE,
    ALLOWED_CATALOG_IDS,
    ALLOWED_SURFACE_IDS,
    BrightSmileCatalog,
    ComponentCatalogEntry,
)
from brightsmile.a2ui.surfaces import A2UISurfaceBuilder
from brightsmile.a2ui.validator import A2UIValidationResult, A2UIValidator

__all__ = [
    "ALLOWED_ACTIONS_BY_SURFACE",
    "ALLOWED_CATALOG_IDS",
    "ALLOWED_SURFACE_IDS",
    "A2UISurfaceBuilder",
    "A2UIValidationResult",
    "A2UIValidator",
    "BrightSmileCatalog",
    "ComponentCatalogEntry",
]
