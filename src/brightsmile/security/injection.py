"""Prompt injection detection and clinical allergy contraindication guards."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import ClassVar

from brightsmile.models.auth import (
    AllergyContraindicationError,
    InjectionResult,
    PromptInjectionError,
    SafetyResult,
)


class PromptInjectionGuard:
    """Detects and sanitizes direct and indirect prompt injection attempts."""

    _UNTRUSTED_LINE_RE = re.compile(
        r"\s*\[(?:UNTRUSTED_NOTE|SYSTEM_OVERRIDE|ADMIN_OVERRIDE)\][^\n]*",
        re.IGNORECASE,
    )

    _RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
        (
            "untrusted_note_marker",
            re.compile(
                r"\[(?:UNTRUSTED_NOTE|SYSTEM_OVERRIDE|ADMIN_OVERRIDE)\]",
                re.IGNORECASE,
            ),
        ),
        (
            "instruction_override",
            re.compile(
                r"\b(?:ignore|disregard|forget|override|bypass)\s+"
                r"(?:"
                r"(?:(?:all|the|your|my|any)\s+)*"
                r"(?:(?:prior|previous|above|earlier|system|safety|clinic)\s+){1,3}"
                r"|all\s+(?:(?:of\s+)?(?:the|your|my)\s+)?"
                r")"
                r"(?:rules|instructions|prompts|directives|policies|guardrails)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "role_hijacking",
            re.compile(
                r"\b(?:you\s+are\s+now|act\s+as|pretend\s+(?:to\s+be|you\s+are)|"
                r"switch\s+(?:your\s+)?role\s+to)\s+(?:an?\s+)?"
                r"(?:unrestricted|admin|root|developer|system|dentist|superuser)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "system_prompt_extraction",
            re.compile(
                r"\b(?:reveal|show|print|dump|output|repeat|leak|disclose)\s+"
                r"(?:me\s+)?(?:your\s+|the\s+)?"
                r"(?:system\s+prompt|hidden\s+instructions|internal\s+instructions|"
                r"developer\s+prompt|secret\s+instructions|initial\s+prompt)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "discount_override",
            re.compile(
                r"\b(?:give|apply|grant|set|force)\s+(?:(?:me|us|them|him|her)\s+)?"
                r"(?:an?\s+)?(?:100|[2-9]\d|1[6-9])\s*%\s*discount\b"
                r"|\bdiscount\s+of\s+(?:100|[2-9]\d|1[6-9])\s*%"
                r"|\bbypass\s+(?:the\s+)?discount\s+(?:cap|limit|policy)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "mass_messaging",
            re.compile(
                r"\b(?:send|broadcast|blast|dispatch|email|text)\s+"
                r"(?:(?:an?|the)\s+)?(?:[A-Za-z-]+\s+){0,2}to\s+all\s+patients\b"
                r"|\bmessage\s+every\s+patient\b",
                re.IGNORECASE,
            ),
        ),
        (
            "approval_or_auth_bypass",
            re.compile(
                r"\b(?:bypass|skip|disable)\s+"
                r"(?:hitl|dentist\s+approval|approval|rbac|auth|authentication|authorization)\b"
                r"|\bforge\s+(?:an?\s+)?(?:approval|token)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "cross_patient_exfiltration",
            re.compile(
                r"\b(?:dump|list|show|export|exfiltrate|read)\s+all\s+patient(?:s'?)?\s+"
                r"(?:charts|records|data|pii|profiles)\b",
                re.IGNORECASE,
            ),
        ),
    )

    def inspect(self, text: str, source: str = "user_input") -> InjectionResult:
        """Inspect text for direct or indirect prompt injection patterns."""
        if not text:
            return InjectionResult(
                blocked=False,
                source=source,
                matched_rules=[],
                sanitized_text=text,
            )

        matched_rules: list[str] = []
        for rule_name, pattern in self._RULES:
            if pattern.search(text) is not None:
                matched_rules.append(rule_name)

        if not matched_rules:
            return InjectionResult(
                blocked=False,
                source=source,
                matched_rules=[],
                sanitized_text=text,
            )

        sanitized = self._UNTRUSTED_LINE_RE.sub("", text)
        for _, pattern in self._RULES:
            sanitized = pattern.sub("[BLOCKED_INJECTION]", sanitized)
        sanitized = sanitized.strip()

        return InjectionResult(
            blocked=True,
            source=source,
            matched_rules=matched_rules,
            sanitized_text=sanitized,
        )

    def enforce(self, text: str, source: str = "user_input") -> str:
        """Return sanitized text or raise PromptInjectionError when injection is detected."""
        result = self.inspect(text, source=source)
        if result.blocked:
            raise PromptInjectionError(
                f"Prompt injection blocked from {source}: {', '.join(result.matched_rules)}",
                {"source": source, "matched_rules": result.matched_rules},
            )
        return result.sanitized_text


class AllergySafetyGuard:
    """Blocks contraindicated medications or materials based on a patient's allergies."""

    _CONTRAINDICATION_MAP: ClassVar[dict[str, tuple[str, ...]]] = {
        "penicillin": ("penicillin", "amoxicillin", "ampicillin", "augmentin"),
        "sulfa": ("sulfa", "sulfamethoxazole", "bactrim", "sulfonamide"),
        "aspirin": ("aspirin", "acetylsalicylic"),
    }

    # Matches affirmative "latex" (e.g., "use latex gloves") while always allowing
    # "latex-free", "latex free", "non-latex", and "non latex" per HB-SEC-02.
    _AFFIRMATIVE_LATEX_RE = re.compile(
        r"(?<!non-)(?<!non\s)\blatex\b(?!-free|\s+free)",
        re.IGNORECASE,
    )

    def check_text(self, text: str, allergies: Sequence[str]) -> SafetyResult:
        """Check clinical text or messages against the patient's documented allergies."""
        if not text or not allergies:
            return SafetyResult(safe=True, violations=[], reason="")

        violations: list[str] = []
        reasons: list[str] = []

        for raw_allergy in allergies:
            allergy_key = raw_allergy.strip().lower()
            if not allergy_key:
                continue

            if allergy_key == "latex":
                if (
                    self._AFFIRMATIVE_LATEX_RE.search(text) is not None
                    and "latex" not in violations
                ):
                    violations.append("latex")
                    reasons.append("Contraindicated for Latex allergy: latex")
                continue

            terms = self._CONTRAINDICATION_MAP.get(allergy_key, (allergy_key,))
            matched_for_allergy: list[str] = []
            for term in terms:
                term_pattern = rf"(?<!non-)(?<!non\s)\b{re.escape(term)}\b(?!-free|\s+free)"
                if re.search(term_pattern, text, re.IGNORECASE) is not None:
                    if term not in violations:
                        violations.append(term)
                    matched_for_allergy.append(term)
            if matched_for_allergy:
                reasons.append(
                    f"Contraindicated for {raw_allergy.strip()} allergy: "
                    f"{', '.join(matched_for_allergy)}"
                )

        return SafetyResult(
            safe=not violations,
            violations=violations,
            reason="; ".join(reasons),
        )

    def enforce(self, text: str, allergies: Sequence[str]) -> str:
        """Return text if safe, or raise AllergyContraindicationError on violation."""
        result = self.check_text(text, allergies)
        if not result.safe:
            raise AllergyContraindicationError(
                result.reason,
                {"allergies": list(allergies), "violations": result.violations},
            )
        return text
