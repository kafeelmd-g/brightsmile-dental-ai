"""Strategic task-based ModelRouter selecting fast, standard, or reasoning models."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from brightsmile.config import Settings
from brightsmile.llm.base import LLMBackend


class ModelTier(StrEnum):
    """Latency/capability tiers for strategic multi-agent model routing."""

    FAST = "fast"
    STANDARD = "standard"
    REASONING = "reasoning"


class ModelRouteDecision(BaseModel):
    """Auditable routing decision emitted in telemetry and orchestrator metadata."""

    model_config = ConfigDict(extra="forbid")

    task_type: str = Field(..., description="Logical task or sub-agent role being routed.")
    tier: ModelTier = Field(
        ..., description="Selected capability tier (fast, standard, reasoning)."
    )
    model_name: str = Field(..., description="Concrete model identifier selected for execution.")
    provider: str = Field(..., description="Active LLM provider ('replay_stub' or 'gemini').")
    rationale: str = Field(..., description="Brief explanation of why this tier was selected.")


class ModelRouter:
    """Dynamically selects optimal models by task complexity and clinical risk."""

    TASK_TIERS: ClassVar[dict[str, tuple[ModelTier, str]]] = {
        # Fast tier: deterministic/low-latency lookups, formatting, and routing
        "intent_classification": (
            ModelTier.FAST,
            "Low-latency intent routing does not require deep multi-step reasoning.",
        ),
        "slot_discovery": (
            ModelTier.FAST,
            "Calendar slot filtering and schedule lookups are structured and latency-sensitive.",
        ),
        "huddle_schedule_fetch": (
            ModelTier.FAST,
            "Parallel morning huddle roster fetch benefits from fast low-cost execution.",
        ),
        "huddle_policy_fetch": (
            ModelTier.FAST,
            "Insurance eligibility lookup is structured data retrieval.",
        ),
        "followup_formatting": (
            ModelTier.FAST,
            "Templated pre-visit/recall reminders require fast, concise generation.",
        ),
        # Standard tier: balanced conversational concierge and quote optimization
        "orchestrator_root": (
            ModelTier.STANDARD,
            "Root concierge balances conversational quality, delegation accuracy, and latency.",
        ),
        "booking_concierge": (
            ModelTier.STANDARD,
            "Multi-turn booking coordination requires balanced instruction following.",
        ),
        "quote_calculation": (
            ModelTier.STANDARD,
            "Itemized billing explanation and mode toggling require balanced accuracy.",
        ),
        "quote_optimization": (
            ModelTier.STANDARD,
            "Iterative benefit-cap LoopAgent evaluation fits the standard tier.",
        ),
        "huddle_chart_fetch": (
            ModelTier.STANDARD,
            "Synthesizing allergy and anxiety alerts requires reliable clinical fidelity.",
        ),
        # Reasoning tier: high-stakes clinical RAG synthesis and HITL review
        "clinical_plan_drafting": (
            ModelTier.REASONING,
            "Multi-phase RAG-grounded clinical planning requires deep reasoning and citation fidelity.",
        ),
        "rag_protocol_synthesis": (
            ModelTier.REASONING,
            "Cross-referencing HB-SEC handbook protocols with patient allergies requires high reasoning.",
        ),
        "hitl_clinical_review": (
            ModelTier.REASONING,
            "Pre-approval clinical safety verification demands maximum reasoning reliability.",
        ),
        "emergency_triage_reasoning": (
            ModelTier.REASONING,
            "High-stakes symptom triage requires conservative, high-accuracy reasoning.",
        ),
    }

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings(_env_file=None)

    def select_model(self, task_type: str) -> ModelRouteDecision:
        """Select the optimal model tier and concrete model name for ``task_type``."""
        tier, rationale = self.TASK_TIERS.get(
            task_type,
            (ModelTier.STANDARD, "Defaulting to standard balanced tier for general tasks."),
        )
        if self._settings.llm_provider == "replay_stub":
            model_name = f"replay-stub-{tier.value}"
        elif tier == ModelTier.FAST:
            model_name = self._settings.gemini_fast_model
        elif tier == ModelTier.REASONING:
            model_name = self._settings.gemini_reasoning_model
        else:
            model_name = self._settings.gemini_model

        return ModelRouteDecision(
            task_type=task_type,
            tier=tier,
            model_name=model_name,
            provider=self._settings.llm_provider,
            rationale=rationale,
        )

    def resolve_adk_model(self, task_type: str, backend: LLMBackend) -> Any:
        """Return an ADK-compatible model handle routed for ``task_type``."""
        decision = self.select_model(task_type)
        if self._settings.llm_provider == "replay_stub":
            return backend.as_adk_llm()
        return decision.model_name
