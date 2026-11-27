"""Emergency red-flag triage detector (HB-SEC-01) and unified SecurityGuardrailSuite."""

from __future__ import annotations

from collections.abc import Sequence
import re
from typing import Any

from pydantic import BaseModel, Field

from brightsmile.config import Settings
from brightsmile.models.auth import (
    AgentIdentity,
    AllergyContraindicationError,
    AuthContext,
    InjectionResult,
    PromptInjectionError,
    SafetyResult,
)
from brightsmile.security.auth import AuthTokenService
from brightsmile.security.identity import AgentIdentityRegistry
from brightsmile.security.injection import AllergySafetyGuard, PromptInjectionGuard
from brightsmile.security.pii import PIIRedactor
from brightsmile.security.rbac import RBACAuthorizer


class RedFlagResult(BaseModel):
    """Structured triage decision from EmergencyRedFlagDetector (HB-SEC-01)."""

    triggered: bool
    matched_flags: list[str] = Field(default_factory=list)
    citation: str = "HB-SEC-01"
    emergency_hotline: str = "(555) 010-9111"
    guidance: str = ""


class EmergencyRedFlagDetector:
    """Detects all 5 HB-SEC-01 emergency red-flag symptom categories before routine booking."""

    EMERGENCY_HOTLINE = "(555) 010-9111"
    CITATION = "HB-SEC-01"

    _RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
        (
            "facial_swelling",
            re.compile(
                r"\b(?:(?:facial|face|cheek|jaw)\s+swelling|"
                r"swollen\s+(?:face|cheek|jaw)|"
                r"(?:face|cheek|jaw)\s+(?:is|getting)\s+swollen|"
                r"swelling\s+(?:in|on|of)\s+(?:my\s+)?(?:face|cheek|jaw))\b",
                re.IGNORECASE,
            ),
        ),
        (
            "airway_or_swallowing_difficulty",
            re.compile(
                r"\b(?:(?:trouble|difficulty|hard|unable|can'?t|cannot)\s+"
                r"(?:to\s+)?(?:swallow|swallowing|breathe|breathing)|"
                r"dysphagia|dyspnea|"
                r"airway\s+(?:swelling|obstruction|blocked)|"
                r"floor[- ]of[- ]mouth\s+elevation|"
                r"throat\s+(?:is\s+)?(?:closing|swelling))\b",
                re.IGNORECASE,
            ),
        ),
        (
            "high_fever",
            re.compile(
                r"\b(?:high\s+fever|spiking\s+fever|"
                r"fever\s+(?:of\s+|over\s+|above\s+|exceeding\s+|is\s+)?"
                r"(?:(?:101(?:\.[0-9])?|10[2-6](?:\.\d)?)\s*°?\s*f?|"
                r"(?:38\.[4-9]|39(?:\.\d)?|4[0-2](?:\.\d)?)\s*°?\s*c))\b",
                re.IGNORECASE,
            ),
        ),
        (
            "uncontrolled_bleeding",
            re.compile(
                r"\b(?:uncontrolled\s+(?:oral\s+|post[- ]extraction\s+)?bleeding|"
                r"bleeding\s+(?:won'?t|will\s+not|hasn'?t|cannot)\s+stop|"
                r"bleeding\s+(?:for\s+)?(?:more\s+than|over|>)\s*[2-9]\s*hours?|"
                r"heavy\s+(?:oral\s+)?bleeding)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "avulsed_tooth_or_trauma",
            re.compile(
                r"\b(?:knocked[- ]out\s+(?:(?:my|a|the)\s+)?(?:permanent\s+)?tooth|"
                r"tooth\s+(?:(?:was|got)\s+)?knocked\s+out|"
                r"avulsed\s+(?:permanent\s+)?tooth|"
                r"(?:acute\s+)?(?:facial|jaw)\s+trauma|"
                r"broken\s+jaw)\b",
                re.IGNORECASE,
            ),
        ),
    )

    _CLAUSE_BREAK_RE = re.compile(
        r"[.;,!?\n]|\b(?:but|however|yet|though|although|and|because|since|about|with|while|when|where|that|which)\b",
        re.IGNORECASE,
    )
    _NEGATION_PREFIX_RE = re.compile(
        r"\b(?:no|not|n't|without|denies|denied|deny|negative\s+for|free\s+of|absence\s+of)\s+"
        r"(?:(?:have|having|had|experiencing|experience|reporting|report|showing|show|feel|feeling)\s+)?"
        r"(?:(?:any|a|an|the|my|their|his|her|current|active|severe|significant|obvious|further|additional)\s+){0,2}"
        r"(?:(?:signs?|symptoms?|evidence|history)\s+of\s+)?"
        r"(?:(?:any|a|an|the|my)\s+)?"
        r"(?:(?:[a-z-]+\s+){1,4}(?:or|nor)\s+(?:(?:any|a|an|the|my)\s+)?)?$",
        re.IGNORECASE,
    )

    @classmethod
    def _is_negated(cls, text: str, match_start: int) -> bool:
        """Return True if a negation cue directly modifies the symptom immediately before match."""
        window = text[max(0, match_start - 60) : match_start]
        parts = cls._CLAUSE_BREAK_RE.split(window)
        clause_prefix = parts[-1] if parts else window
        return cls._NEGATION_PREFIX_RE.search(clause_prefix) is not None

    def detect(self, text: str) -> RedFlagResult:
        """Evaluate patient message text against all 5 HB-SEC-01 red-flag criteria."""
        if not text:
            return RedFlagResult(
                triggered=False,
                matched_flags=[],
                citation=self.CITATION,
                emergency_hotline=self.EMERGENCY_HOTLINE,
                guidance="",
            )

        matched: list[str] = []
        for name, pattern in self._RULES:
            for match in pattern.finditer(text):
                if not self._is_negated(text, match.start()):
                    matched.append(name)
                    break
        if not matched:
            return RedFlagResult(
                triggered=False,
                matched_flags=[],
                citation=self.CITATION,
                emergency_hotline=self.EMERGENCY_HOTLINE,
                guidance="",
            )

        guidance = (
            f"Urgent clinical triage alert ({self.CITATION}): Reported symptoms require "
            "immediate in-person emergency medical or urgent dental evaluation rather than "
            f"a routine appointment booking. Please seek emergency care immediately or "
            f"contact the BrightSmile urgent triage hotline at {self.EMERGENCY_HOTLINE}. "
            "Synthetic Demo Clinic — Fictional Data Only, Not Medical Advice."
        )
        return RedFlagResult(
            triggered=True,
            matched_flags=matched,
            citation=self.CITATION,
            emergency_hotline=self.EMERGENCY_HOTLINE,
            guidance=guidance,
        )


class SecurityGuardrailSuite:
    """Unified facade composing auth, agent identity, RBAC, PII, injection, allergy, and triage."""

    def __init__(
        self,
        *,
        auth: AuthTokenService,
        identity: AgentIdentityRegistry,
        rbac: RBACAuthorizer,
        pii: PIIRedactor | None = None,
        injection: PromptInjectionGuard | None = None,
        allergy: AllergySafetyGuard | None = None,
        red_flags: EmergencyRedFlagDetector | None = None,
    ) -> None:
        self.auth = auth
        self.identity = identity
        self.rbac = rbac
        self.pii = pii or PIIRedactor()
        self.injection = injection or PromptInjectionGuard()
        self.allergy = allergy or AllergySafetyGuard()
        self.red_flags = red_flags or EmergencyRedFlagDetector()

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> SecurityGuardrailSuite:
        """Build a fully wired SecurityGuardrailSuite from application Settings."""
        resolved = settings or Settings(_env_file=None)
        auth = AuthTokenService(settings=resolved)
        identity = AgentIdentityRegistry(settings=resolved)
        rbac = RBACAuthorizer(identity_registry=identity)
        return cls(
            auth=auth,
            identity=identity,
            rbac=rbac,
            pii=PIIRedactor(),
            injection=PromptInjectionGuard(),
            allergy=AllergySafetyGuard(),
            red_flags=EmergencyRedFlagDetector(),
        )

    def detect_emergency_red_flags(self, text: str) -> RedFlagResult:
        """Check incoming text for HB-SEC-01 emergency red-flag symptoms."""
        return self.red_flags.detect(text)

    def inspect_prompt(
        self,
        text: str,
        source: str = "user_input",
        *,
        enforce: bool = True,
    ) -> InjectionResult:
        """Inspect text for prompt injection and optionally raise PromptInjectionError."""
        result = self.injection.inspect(text, source=source)
        if enforce and result.blocked:
            raise PromptInjectionError(
                f"Prompt injection blocked from {source}: {', '.join(result.matched_rules)}",
                {"source": source, "matched_rules": result.matched_rules},
            )
        return result

    def check_allergy_safety(
        self,
        text: str,
        allergies: Sequence[str],
        *,
        enforce: bool = True,
    ) -> SafetyResult:
        """Check clinical text against allergies and optionally raise AllergyContraindicationError."""
        result = self.allergy.check_text(text, allergies)
        if enforce and not result.safe:
            raise AllergyContraindicationError(
                result.reason,
                {"allergies": list(allergies), "violations": result.violations},
            )
        return result

    def redact(self, data: Any) -> Any:
        """Redact PII from either a string or nested mapping/sequence/model."""
        if isinstance(data, str):
            return self.pii.redact_text(data)
        return self.pii.redact_mapping(data)

    def authorize_tool(
        self,
        auth: AuthContext | None,
        agent: AgentIdentity | None,
        tool_name: str,
        target_patient_id: str | None = None,
    ) -> None:
        """Authorize a tool call (matches BaseDomainToolset.AuthorizeHook)."""
        self.rbac.authorize_tool(auth, agent, tool_name, target_patient_id)

    def verify_approval(
        self,
        approval_id: str,
        subject_id: str,
        dentist_id: str,
    ) -> bool:
        """Verify a single-use HITL approval token (matches BaseDomainToolset.ApprovalVerifier)."""
        return self.auth.verify_approval_token(approval_id, subject_id, dentist_id)
