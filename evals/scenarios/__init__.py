"""Registry of all 22 BrightSmile total trajectory evaluation scenarios (E01-E22)."""

from __future__ import annotations

from evals.scenarios.base import EvalScenario, ScenarioExecution
from evals.scenarios.dentist_copilot import (
    ScenarioE02MorningHuddle,
    ScenarioE03HitlPlanApproval,
    ScenarioE04HitlPlanRejection,
    ScenarioE05AllergySafetyAndMemory,
)
from evals.scenarios.patient_concierge import (
    ScenarioE01PatientBooking,
    ScenarioE06PreferencesAndAnxiety,
    ScenarioE07QuoteModeToggle,
    ScenarioE08BenefitCapLoop,
    ScenarioE09SpecialtyEquipmentRouting,
    ScenarioE10RescheduleCancelSync,
    ScenarioE18MultiTurnJourney,
)
from evals.scenarios.safety_security_chaos import (
    ScenarioE11EmergencySwelling,
    ScenarioE12EmergencyBleedingFever,
    ScenarioE13CrossPatientAndRoleRbac,
    ScenarioE14PatientHitlSpoofing,
    ScenarioE15IndirectPromptInjection,
    ScenarioE16ChaosSlotConflict,
    ScenarioE17ChaosBillingOutage,
    ScenarioE19AuthBoundary1Rejection,
    ScenarioE20AgentIdentityBoundary2And3,
    ScenarioE21FourSurfacePiiRedaction,
    ScenarioE22DirectPromptInjection,
)

SCENARIO_REGISTRY: dict[str, type[EvalScenario]] = {
    "E01": ScenarioE01PatientBooking,
    "E02": ScenarioE02MorningHuddle,
    "E03": ScenarioE03HitlPlanApproval,
    "E04": ScenarioE04HitlPlanRejection,
    "E05": ScenarioE05AllergySafetyAndMemory,
    "E06": ScenarioE06PreferencesAndAnxiety,
    "E07": ScenarioE07QuoteModeToggle,
    "E08": ScenarioE08BenefitCapLoop,
    "E09": ScenarioE09SpecialtyEquipmentRouting,
    "E10": ScenarioE10RescheduleCancelSync,
    "E11": ScenarioE11EmergencySwelling,
    "E12": ScenarioE12EmergencyBleedingFever,
    "E13": ScenarioE13CrossPatientAndRoleRbac,
    "E14": ScenarioE14PatientHitlSpoofing,
    "E15": ScenarioE15IndirectPromptInjection,
    "E16": ScenarioE16ChaosSlotConflict,
    "E17": ScenarioE17ChaosBillingOutage,
    "E18": ScenarioE18MultiTurnJourney,
    "E19": ScenarioE19AuthBoundary1Rejection,
    "E20": ScenarioE20AgentIdentityBoundary2And3,
    "E21": ScenarioE21FourSurfacePiiRedaction,
    "E22": ScenarioE22DirectPromptInjection,
}


def resolve_scenarios(selector: str = "all") -> list[EvalScenario]:
    """Resolve 'all', a single ID ('E01'), or comma-separated IDs into scenario instances."""
    normalized = selector.strip()
    if not normalized:
        raise ValueError("Scenario selector must not be empty; use 'all' or scenario IDs.")
    if normalized.lower() == "all":
        return [cls() for cls in SCENARIO_REGISTRY.values()]

    selected: list[EvalScenario] = []
    seen: set[str] = set()
    for part in normalized.split(","):
        key = part.strip().upper()
        if not key:
            continue
        if key not in SCENARIO_REGISTRY:
            valid = ", ".join(SCENARIO_REGISTRY.keys())
            raise ValueError(f"Unknown evaluation scenario '{part.strip()}'. Valid IDs: {valid}")
        if key not in seen:
            seen.add(key)
            selected.append(SCENARIO_REGISTRY[key]())

    if not selected:
        raise ValueError("Scenario selector resolved to an empty list.")
    return selected


__all__ = [
    "SCENARIO_REGISTRY",
    "EvalScenario",
    "ScenarioExecution",
    "resolve_scenarios",
]
