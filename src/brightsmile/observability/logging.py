"""Thread-safe, PII-scrubbed structured JSON logging with OTel trace correlation."""

from __future__ import annotations

import json
import sys
import threading
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TextIO

from opentelemetry import trace

from brightsmile.config import Settings
from brightsmile.security.pii import PIIRedactor

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]

_LEVEL_WEIGHTS: dict[str, int] = {
    "DEBUG": 10,
    "INFO": 20,
    "WARNING": 30,
    "ERROR": 40,
}


class StructuredLogger:
    """Emits single-line JSON log records scrubbed by PIIRedactor and correlated to OTel."""

    def __init__(
        self,
        name: str = "brightsmile",
        level: LogLevel = "INFO",
        pii_redactor: PIIRedactor | None = None,
        stream: TextIO | None = None,
        log_file: Path | None = None,
        retain_records: bool = False,
    ) -> None:
        self.name = name
        self.level: LogLevel = level
        self._min_weight = _LEVEL_WEIGHTS.get(level.upper(), _LEVEL_WEIGHTS["INFO"])
        self._pii_redactor = pii_redactor or PIIRedactor()
        self._stream: TextIO = stream if stream is not None else sys.stderr
        self._log_file = log_file
        self._retain_records = retain_records
        self._records: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        name: str = "brightsmile",
        pii_redactor: PIIRedactor | None = None,
        stream: TextIO | None = None,
        log_file: Path | None = None,
        retain_records: bool = False,
    ) -> StructuredLogger:
        """Instantiate a StructuredLogger configured from application Settings."""
        resolved = settings or Settings(_env_file=None)
        return cls(
            name=name,
            level=resolved.log_level,
            pii_redactor=pii_redactor,
            stream=stream,
            log_file=log_file,
            retain_records=retain_records,
        )

    @property
    def records(self) -> list[dict[str, Any]]:
        """Return a shallow copy of retained structured log records."""
        with self._lock:
            return list(self._records)

    @staticmethod
    def _active_trace_ids() -> tuple[str | None, str | None]:
        span = trace.get_current_span()
        if span is None:
            return None, None
        ctx = span.get_span_context()
        if ctx is None or not ctx.is_valid:
            return None, None
        return format(ctx.trace_id, "032x"), format(ctx.span_id, "016x")

    def log(
        self,
        level: LogLevel,
        event: str,
        *,
        trace_id: str | None = None,
        span_id: str | None = None,
        session_id: str | None = None,
        agent_id: str | None = None,
        actor_id: str | None = None,
        role: str | None = None,
        guardrail_triggered: str | None = None,
        details: Mapping[str, Any] | None = None,
        **extra: Any,
    ) -> dict[str, Any] | None:
        """Build, redact, and emit a structured JSON log record if level is enabled."""
        normalized_level = level.upper()
        weight = _LEVEL_WEIGHTS.get(normalized_level, _LEVEL_WEIGHTS["INFO"])
        if weight < self._min_weight:
            return None

        active_trace_id, active_span_id = self._active_trace_ids()
        merged_details: dict[str, Any] = dict(details) if details is not None else {}
        if extra:
            merged_details.update(extra)
        raw_record: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "level": normalized_level,
            "logger": self.name,
            "event": event,
            "trace_id": trace_id if trace_id is not None else active_trace_id,
            "span_id": span_id if span_id is not None else active_span_id,
            "session_id": session_id,
            "agent_id": agent_id,
            "actor_id": actor_id,
            "role": role,
            "guardrail_triggered": guardrail_triggered,
            "details": merged_details,
        }

        scrubbed_record = self._pii_redactor.redact_log_record(raw_record)
        serialized = json.dumps(
            scrubbed_record,
            default=lambda obj: self._pii_redactor.redact_text(str(obj)),
            ensure_ascii=False,
        )
        normalized_record: dict[str, Any] = json.loads(serialized)

        with self._lock:
            if self._retain_records:
                self._records.append(normalized_record)

            try:
                self._stream.write(f"{serialized}\n")
                self._stream.flush()
            except Exception:
                pass

            if self._log_file is not None:
                try:
                    self._log_file.parent.mkdir(parents=True, exist_ok=True)
                    with self._log_file.open("a", encoding="utf-8") as handle:
                        handle.write(f"{serialized}\n")
                except Exception:
                    pass

        return normalized_record

    def debug(self, event: str, **kwargs: Any) -> dict[str, Any] | None:
        """Emit a DEBUG structured log record."""
        return self.log("DEBUG", event, **kwargs)

    def info(self, event: str, **kwargs: Any) -> dict[str, Any] | None:
        """Emit an INFO structured log record."""
        return self.log("INFO", event, **kwargs)

    def log_intended_action(
        self,
        *,
        agent_id: str,
        action: str,
        rationale: str = "",
        target_agent: str | None = None,
        tool_name: str | None = None,
        params: Mapping[str, Any] | None = None,
        model_tier: str | None = None,
        selected_model: str | None = None,
        session_id: str | None = None,
        actor_id: str | None = None,
        role: str | None = None,
    ) -> dict[str, Any] | None:
        """Explicitly log an agent's intended action and rationale BEFORE execution."""
        details: dict[str, Any] = {
            "intended_action": action,
            "rationale": rationale,
        }
        if target_agent is not None:
            details["target_agent"] = target_agent
        if tool_name is not None:
            details["tool_name"] = tool_name
        if params is not None:
            details["params"] = dict(params)
        if model_tier is not None:
            details["model_tier"] = model_tier
        if selected_model is not None:
            details["selected_model"] = selected_model
        return self.log(
            "INFO",
            "agent_action_intended",
            session_id=session_id,
            agent_id=agent_id,
            actor_id=actor_id,
            role=role,
            details=details,
        )

    def warning(self, event: str, **kwargs: Any) -> dict[str, Any] | None:
        """Emit a WARNING structured log record."""
        return self.log("WARNING", event, **kwargs)

    def error(self, event: str, **kwargs: Any) -> dict[str, Any] | None:
        """Emit an ERROR structured log record."""
        return self.log("ERROR", event, **kwargs)
