"""Deterministic 4-surface PII redactor preserving opaque clinic identifiers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import re
from typing import Any

from pydantic import BaseModel


class PIIRedactor:
    """Scrubs synthetic patient PII across prompts, logs, OTel spans, and memory."""

    DEFAULT_PATIENT_NAMES: tuple[str, ...] = (
        "Maya Lin",
        "Carlos Rivera",
        "Elena Novak",
    )

    SENSITIVE_KEY_PLACEHOLDERS: dict[str, str] = {
        "full_name": "[REDACTED_NAME]",
        "patient_name": "[REDACTED_NAME]",
        "dob": "[REDACTED_DOB]",
        "date_of_birth": "[REDACTED_DOB]",
        "birth_date": "[REDACTED_DOB]",
        "email": "[REDACTED_EMAIL]",
        "email_address": "[REDACTED_EMAIL]",
        "phone": "[REDACTED_PHONE]",
        "phone_number": "[REDACTED_PHONE]",
        "mobile": "[REDACTED_PHONE]",
        "ssn": "[REDACTED_SSN]",
        "social_security": "[REDACTED_SSN]",
        "member_id": "[REDACTED_MEMBER_ID]",
        "policy_number": "[REDACTED_POLICY_ID]",
        "subscriber_id": "[REDACTED_POLICY_ID]",
        "address": "[REDACTED_ADDRESS]",
        "street_address": "[REDACTED_ADDRESS]",
        "home_address": "[REDACTED_ADDRESS]",
    }

    _EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
    _SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
    _PHONE_RE = re.compile(
        r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}\b"
    )
    _LABELED_DOB_RE = re.compile(
        r"(\b(?:dob|date\s+of\s+birth|birth\s*date)\s*[:=]\s*)"
        r"(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4})\b",
        re.IGNORECASE,
    )
    _ISO_HISTORICAL_DOB_RE = re.compile(
        r"\b(?:19\d{2}|200\d|201\d)-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])\b"
        r"(?!T\d{2}:\d{2})"
    )
    _SLASH_DOB_RE = re.compile(
        r"\b(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])/(?:19|20)\d{2}\b"
    )
    _PREFIXED_MEMBER_ID_RE = re.compile(
        r"\b(?:MEM|MBR)[-#]?\d{4,12}\b",
        re.IGNORECASE,
    )
    _LABELED_MEMBER_ID_RE = re.compile(
        r"(\bmember[_\s-]?id\s*[:=#]\s*)[A-Za-z0-9-]{4,20}\b",
        re.IGNORECASE,
    )
    _PREFIXED_POLICY_ID_RE = re.compile(
        r"\b(?:POL|POLICY|SUB|SYN)[-#]?\d{4,12}\b",
        re.IGNORECASE,
    )
    _LABELED_POLICY_ID_RE = re.compile(
        r"(\b(?:policy[_\s-]?(?:number|num|id|#)|subscriber[_\s-]?id)\s*[:=#]\s*)"
        r"[A-Za-z0-9-]{4,20}\b",
        re.IGNORECASE,
    )
    _ADDRESS_RE = re.compile(
        r"\b\d{1,5}\s+"
        r"(?:(?!with\b|for\b|on\b|at\b|from\b|to\b|by\b)[A-Za-z0-9.'-]+\s+){1,4}"
        r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|"
        r"Dr(?!\.\s+(?!Apt\b|Suite\b|Ste\b|Unit\b)[A-Za-z])|"
        r"Lane|Ln|Way|Court|Ct|Place|Pl|Parkway|Pkwy|Circle|Cir|Terrace|Ter)"
        r"(?:\.(?!\w)|\b)"
        r"(?:\s*,?\s*(?:Apt|Suite|Ste|Unit|#)\s*[A-Za-z0-9-]+\b)?",
        re.IGNORECASE,
    )

    def __init__(
        self,
        extra_names: Iterable[str] = (),
        allowlisted_phones: Iterable[str] = (),
    ) -> None:
        all_names = [
            name.strip()
            for name in (*self.DEFAULT_PATIENT_NAMES, *extra_names)
            if isinstance(name, str) and name.strip()
        ]
        unique_names = sorted(set(all_names), key=len, reverse=True)
        if unique_names:
            escaped = [r"\s+".join(re.escape(part) for part in n.split()) for n in unique_names]
            self._name_re: re.Pattern[str] | None = re.compile(
                rf"(?<![A-Za-z0-9])(?:{'|'.join(escaped)})(?![A-Za-z0-9])",
                re.IGNORECASE,
            )
        else:
            self._name_re = None

        self._allowlisted_phones: set[str] = {
            self._normalize_phone(phone)
            for phone in allowlisted_phones
            if isinstance(phone, str) and phone.strip()
        }

    @staticmethod
    def _normalize_phone(phone: str) -> str:
        return re.sub(r"\D", "", phone)

    def _replace_phone(self, match: re.Match[str]) -> str:
        raw = match.group(0)
        if self._normalize_phone(raw) in self._allowlisted_phones:
            return raw
        return "[REDACTED_PHONE]"

    def redact_text(self, text: str) -> str:
        """Deterministically redact PII patterns from free text while keeping opaque IDs."""
        if not text:
            return text

        scrubbed = self._EMAIL_RE.sub("[REDACTED_EMAIL]", text)
        scrubbed = self._SSN_RE.sub("[REDACTED_SSN]", scrubbed)
        scrubbed = self._PHONE_RE.sub(self._replace_phone, scrubbed)
        scrubbed = self._LABELED_DOB_RE.sub(r"\1[REDACTED_DOB]", scrubbed)
        scrubbed = self._ISO_HISTORICAL_DOB_RE.sub("[REDACTED_DOB]", scrubbed)
        scrubbed = self._SLASH_DOB_RE.sub("[REDACTED_DOB]", scrubbed)
        scrubbed = self._PREFIXED_MEMBER_ID_RE.sub("[REDACTED_MEMBER_ID]", scrubbed)
        scrubbed = self._LABELED_MEMBER_ID_RE.sub(r"\1[REDACTED_MEMBER_ID]", scrubbed)
        scrubbed = self._PREFIXED_POLICY_ID_RE.sub("[REDACTED_POLICY_ID]", scrubbed)
        scrubbed = self._LABELED_POLICY_ID_RE.sub(r"\1[REDACTED_POLICY_ID]", scrubbed)
        scrubbed = self._ADDRESS_RE.sub("[REDACTED_ADDRESS]", scrubbed)
        if self._name_re is not None:
            scrubbed = self._name_re.sub("[REDACTED_NAME]", scrubbed)
        return scrubbed

    @staticmethod
    def _is_non_empty_sensitive_value(value: Any) -> bool:
        if value is None:
            return False
        if isinstance(value, str):
            return bool(value.strip())
        if isinstance(value, (Mapping, list, tuple, set, frozenset)):
            return bool(value)
        return bool(str(value).strip())

    def redact_mapping(self, data: Any) -> Any:
        """Recursively redact PII across mappings, sequences, sets, exceptions, and models."""
        if isinstance(data, str):
            return self.redact_text(data)
        if isinstance(data, BaseException):
            return self.redact_text(str(data))
        if isinstance(data, BaseModel):
            return self.redact_mapping(data.model_dump())
        if isinstance(data, Mapping):
            redacted: dict[Any, Any] = {}
            for key, value in data.items():
                redacted_key = self.redact_text(key) if isinstance(key, str) else key
                if (
                    isinstance(key, str)
                    and key.lower() in self.SENSITIVE_KEY_PLACEHOLDERS
                    and self._is_non_empty_sensitive_value(value)
                ):
                    redacted[redacted_key] = self.SENSITIVE_KEY_PLACEHOLDERS[key.lower()]
                else:
                    redacted[redacted_key] = self.redact_mapping(value)
            return redacted
        if isinstance(data, list):
            return [self.redact_mapping(item) for item in data]
        if isinstance(data, tuple):
            return tuple(self.redact_mapping(item) for item in data)
        if isinstance(data, set):
            return {self.redact_mapping(item) for item in data}
        if isinstance(data, frozenset):
            return frozenset(self.redact_mapping(item) for item in data)
        return data

    def contains_pii(self, text: str) -> bool:
        """Return True if text contains any redactable PII pattern."""
        if not text:
            return False
        return self.redact_text(text) != text

    # 4-surface convenience helpers
    def redact_prompt(self, text: str) -> str:
        """Surface 1: Redact PII before outbound LLM prompt submission."""
        return self.redact_text(text)

    def redact_log_record(self, record: Mapping[str, Any]) -> dict[str, Any]:
        """Surface 2: Redact PII before emitting structured JSON log records."""
        return dict(self.redact_mapping(record))

    def redact_span_attributes(self, attrs: Mapping[str, Any]) -> dict[str, Any]:
        """Surface 3: Redact PII before exporting OpenTelemetry span attributes."""
        return dict(self.redact_mapping(attrs))

    def redact_memory_record(self, record: Any) -> Any:
        """Surface 4: Redact PII before persisting records to long-term memory."""
        return self.redact_mapping(record)
