"""OpenTelemetry tracing with PII-redacting span processor, W3C propagation, and JSONL export."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan, Span, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import (
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import SpanKind, Status, StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from brightsmile.config import Settings
from brightsmile.security.pii import PIIRedactor


def _coerce_otel_attribute(value: Any, pii_redactor: PIIRedactor) -> Any:
    """Convert and PII-redact an attribute value into an OTel-compatible primitive or sequence."""
    if isinstance(value, str):
        return pii_redactor.redact_text(value)
    if isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, (list, tuple)):
        coerced = [
            pii_redactor.redact_text(item)
            if isinstance(item, str)
            else item
            if isinstance(item, (bool, int, float))
            else pii_redactor.redact_text(str(item))
            for item in value
        ]
        # OTel sequences must be homogeneous primitives; fall back to list[str] if mixed.
        types = {type(item) for item in coerced}
        if len(types) > 1:
            return [str(item) for item in coerced]
        return coerced
    if isinstance(value, Mapping):
        scrubbed = pii_redactor.redact_mapping(value)
        return json.dumps(scrubbed, default=str, ensure_ascii=False)
    return pii_redactor.redact_text(str(value))


def _scrub_attributes(
    attrs: Mapping[str, Any] | None,
    pii_redactor: PIIRedactor,
) -> dict[str, Any]:
    """Scrub a span or event attribute mapping while keeping OTel-compatible value types."""
    if not attrs:
        return {}
    scrubbed: dict[str, Any] = {}
    for key, value in attrs.items():
        if (
            isinstance(key, str)
            and key.lower() in PIIRedactor.SENSITIVE_KEY_PLACEHOLDERS
            and value is not None
            and (not isinstance(value, str) or value.strip() != "")
        ):
            scrubbed[key] = PIIRedactor.SENSITIVE_KEY_PLACEHOLDERS[key.lower()]
        else:
            scrubbed[key] = _coerce_otel_attribute(value, pii_redactor)
    return scrubbed


class PIIRedactingSpanProcessor(SpanProcessor):
    """Wraps a downstream SpanProcessor and scrubs PII from spans before export."""

    def __init__(
        self,
        downstream: SpanProcessor,
        pii_redactor: PIIRedactor | None = None,
    ) -> None:
        self._downstream = downstream
        self._pii = pii_redactor or PIIRedactor()

    def on_start(
        self,
        span: Span,
        parent_context: otel_context.Context | None = None,
    ) -> None:
        self._downstream.on_start(span, parent_context)

    def on_end(self, span: ReadableSpan) -> None:
        scrubbed_attrs = _scrub_attributes(span.attributes, self._pii)
        scrubbed_events = [
            Event(
                name=self._pii.redact_text(ev.name),
                attributes=_scrub_attributes(ev.attributes, self._pii),
                timestamp=ev.timestamp,
            )
            for ev in (span.events or ())
        ]
        status = span.status
        if status.description:
            scrubbed_status = Status(
                status_code=status.status_code,
                description=self._pii.redact_text(status.description),
            )
        else:
            scrubbed_status = status

        cloned_span = ReadableSpan(
            name=self._pii.redact_text(span.name),
            context=span.context,
            parent=span.parent,
            resource=span.resource,
            attributes=scrubbed_attrs,
            events=scrubbed_events,
            links=span.links,
            kind=span.kind,
            status=scrubbed_status,
            start_time=span.start_time,
            end_time=span.end_time,
            instrumentation_scope=span.instrumentation_scope,
        )
        self._downstream.on_end(cloned_span)

    def shutdown(self) -> None:
        self._downstream.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._downstream.force_flush(timeout_millis)


class JSONLSpanExporter(SpanExporter):
    """Fault-tolerant OpenTelemetry exporter appending one JSON object per span."""

    def __init__(self, trace_file: Path) -> None:
        self._trace_file = Path(trace_file)
        self._lock = threading.Lock()

    @staticmethod
    def _extract_attr(attrs: Mapping[str, Any], *keys: str) -> Any:
        for key in keys:
            if key in attrs:
                return attrs[key]
        return None

    def _serialize_span(self, span: ReadableSpan) -> dict[str, Any]:
        ctx = span.get_span_context()
        attrs = dict(span.attributes or {})
        start_ns = span.start_time or 0
        end_ns = span.end_time or start_ns
        latency_ms = round(max(end_ns - start_ns, 0) / 1_000_000.0, 3)

        events_payload = [
            {
                "name": ev.name,
                "timestamp_ns": ev.timestamp,
                "attributes": dict(ev.attributes or {}),
            }
            for ev in (span.events or ())
        ]

        return {
            "trace_id": format(ctx.trace_id, "032x") if ctx else None,
            "span_id": format(ctx.span_id, "016x") if ctx else None,
            "parent_span_id": (
                format(span.parent.span_id, "016x") if span.parent is not None else None
            ),
            "name": span.name,
            "kind": span.kind.name,
            "agent_id": self._extract_attr(attrs, "agent_id", "brightsmile.agent_id", "agent.id"),
            "skill": self._extract_attr(attrs, "skill", "brightsmile.skill", "a2a.skill"),
            "tool": self._extract_attr(attrs, "tool", "tool_name", "brightsmile.tool"),
            "latency_ms": latency_ms,
            "a2ui_surface_id": self._extract_attr(
                attrs,
                "a2ui_surface_id",
                "brightsmile.a2ui_surface_id",
            ),
            "guardrail_triggered": self._extract_attr(
                attrs,
                "guardrail_triggered",
                "brightsmile.guardrail_triggered",
            ),
            "start_time_ns": start_ns,
            "end_time_ns": end_ns,
            "status_code": span.status.status_code.name,
            "status_description": span.status.description or "",
            "attributes": attrs,
            "events": events_payload,
            "resource": dict(span.resource.attributes) if span.resource else {},
        }

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            with self._lock:
                self._trace_file.parent.mkdir(parents=True, exist_ok=True)
                with self._trace_file.open("a", encoding="utf-8") as handle:
                    for span in spans:
                        record = self._serialize_span(span)
                        handle.write(f"{json.dumps(record, default=str, ensure_ascii=False)}\n")
            return SpanExportResult.SUCCESS
        except Exception:
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


class TelemetryTracer:
    """Isolated OpenTelemetry tracer with PII redaction, W3C traceparent, and JSONL export."""

    def __init__(
        self,
        trace_file: Path | None = None,
        service_name: str = "brightsmile-dental-ai",
        pii_redactor: PIIRedactor | None = None,
        extra_exporter: SpanExporter | None = None,
    ) -> None:
        self._pii = pii_redactor or PIIRedactor()
        self._trace_file = Path(trace_file) if trace_file is not None else Path("logs/traces.jsonl")
        self._propagator = TraceContextTextMapPropagator()
        self._provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        jsonl_processor = PIIRedactingSpanProcessor(
            SimpleSpanProcessor(JSONLSpanExporter(self._trace_file)),
            pii_redactor=self._pii,
        )
        self._provider.add_span_processor(jsonl_processor)

        if extra_exporter is not None:
            extra_processor = PIIRedactingSpanProcessor(
                SimpleSpanProcessor(extra_exporter),
                pii_redactor=self._pii,
            )
            self._provider.add_span_processor(extra_processor)

        self._tracer = self._provider.get_tracer(service_name)

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        service_name: str = "brightsmile-dental-ai",
        pii_redactor: PIIRedactor | None = None,
        extra_exporter: SpanExporter | None = None,
    ) -> TelemetryTracer:
        """Build a TelemetryTracer bound to Settings.trace_file."""
        resolved = settings or Settings(_env_file=None)
        return cls(
            trace_file=resolved.trace_file,
            service_name=service_name,
            pii_redactor=pii_redactor,
            extra_exporter=extra_exporter,
        )

    @property
    def trace_file(self) -> Path:
        """Return the configured JSONL trace output path."""
        return self._trace_file

    def inject_traceparent(
        self,
        carrier: dict[str, str] | None = None,
    ) -> dict[str, str]:
        """Inject W3C traceparent (and tracestate if present) into a carrier dict."""
        target = carrier if carrier is not None else {}
        self._propagator.inject(target)
        return target

    def extract_context(self, carrier: Mapping[str, str]) -> otel_context.Context:
        """Extract an OpenTelemetry Context from a W3C traceparent carrier mapping."""
        return self._propagator.extract(dict(carrier))

    @contextmanager
    def start_span(
        self,
        name: str,
        *,
        attributes: Mapping[str, Any] | None = None,
        parent_carrier: Mapping[str, str] | None = None,
        kind: SpanKind = SpanKind.INTERNAL,
    ) -> Iterator[trace.Span]:
        """Start an active span, optionally linked to an incoming W3C traceparent carrier."""
        parent_ctx = self.extract_context(parent_carrier) if parent_carrier is not None else None
        with self._tracer.start_as_current_span(
            name,
            context=parent_ctx,
            kind=kind,
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            if attributes:
                for key, value in _scrub_attributes(attributes, self._pii).items():
                    span.set_attribute(key, value)
            try:
                yield span
            except Exception as exc:
                scrubbed_msg = self._pii.redact_text(str(exc))
                span.add_event(
                    "exception",
                    attributes={
                        "exception.type": type(exc).__qualname__,
                        "exception.message": scrubbed_msg,
                    },
                )
                span.set_status(Status(StatusCode.ERROR, scrubbed_msg))
                raise

    def record_intended_action(
        self,
        span: trace.Span,
        *,
        agent_id: str,
        action: str,
        rationale: str = "",
        target_agent: str | None = None,
        tool_name: str | None = None,
        model_tier: str | None = None,
        selected_model: str | None = None,
    ) -> None:
        """Record a PII-scrubbed pre-execution ``agent.action.intended`` event on ``span``."""
        raw_attrs: dict[str, Any] = {
            "agent_id": agent_id,
            "intended_action": action,
            "rationale": rationale,
        }
        if target_agent is not None:
            raw_attrs["target_agent"] = target_agent
        if tool_name is not None:
            raw_attrs["tool_name"] = tool_name
        if model_tier is not None:
            raw_attrs["model_tier"] = model_tier
        if selected_model is not None:
            raw_attrs["selected_model"] = selected_model
        span.add_event(
            "agent.action.intended",
            attributes=_scrub_attributes(raw_attrs, self._pii),
        )

    @staticmethod
    def current_trace_context() -> tuple[str | None, str | None]:
        """Return (trace_id_hex, span_id_hex) for the currently active span, if valid."""
        span = trace.get_current_span()
        if span is None:
            return None, None
        ctx = span.get_span_context()
        if ctx is None or not ctx.is_valid:
            return None, None
        return format(ctx.trace_id, "032x"), format(ctx.span_id, "016x")

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        """Flush all attached span processors."""
        return self._provider.force_flush(timeout_millis)

    def shutdown(self) -> None:
        """Shutdown the isolated TracerProvider and its processors."""
        self._provider.shutdown()
