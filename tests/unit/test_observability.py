"""Unit tests for PII-scrubbed StructuredLogger and OpenTelemetry TelemetryTracer."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from opentelemetry.sdk.trace.export import SpanExportResult

from brightsmile.config import Settings
from brightsmile.observability import (
    JSONLSpanExporter,
    StructuredLogger,
    TelemetryTracer,
)


class TestStructuredLogger:
    """Tests for StructuredLogger JSON schema, PII redaction, filtering, and trace correlation."""

    def test_emits_required_schema_and_redacts_pii(self, tmp_path: Path) -> None:
        stream = io.StringIO()
        log_file = tmp_path / "logs" / "app.jsonl"
        logger = StructuredLogger(
            name="brightsmile.test",
            level="INFO",
            stream=stream,
            log_file=log_file,
            retain_records=True,
        )

        # DEBUG is suppressed when level="INFO"
        assert logger.debug("suppressed_event", details={"note": "debug"}) is None

        record = logger.info(
            "Booking confirmed for Maya Lin (pat_maya)",
            agent_id="scheduling_agent",
            actor_id="pat_maya",
            role="patient",
            guardrail_triggered=None,
            details={
                "email": "maya.lin@example.org",
                "phone": "(555) 222-3333",
                "dob": "1988-04-12",
                "procedure_code": "BS-110",
                "citation": "HB-SEC-01",
            },
        )
        assert record is not None
        lines = stream.getvalue().strip().splitlines()
        assert len(lines) == 1
        parsed = json.loads(lines[0])

        for key in (
            "timestamp",
            "level",
            "event",
            "trace_id",
            "span_id",
            "agent_id",
            "actor_id",
            "role",
            "guardrail_triggered",
            "details",
        ):
            assert key in parsed

        # PII scrubbed while opaque IDs preserved
        assert "Maya Lin" not in parsed["event"]
        assert "[REDACTED_NAME]" in parsed["event"]
        assert "pat_maya" in parsed["event"]
        assert parsed["details"]["email"] == "[REDACTED_EMAIL]"
        assert parsed["details"]["phone"] == "[REDACTED_PHONE]"
        assert parsed["details"]["dob"] == "[REDACTED_DOB]"
        assert parsed["details"]["procedure_code"] == "BS-110"
        assert parsed["details"]["citation"] == "HB-SEC-01"

        # Written to log_file and retained in memory
        assert log_file.exists()
        assert len(logger.records) == 1

    def test_auto_correlates_with_active_otel_span(self, tmp_path: Path) -> None:
        trace_file = tmp_path / "logs" / "traces.jsonl"
        tracer = TelemetryTracer(trace_file=trace_file)
        stream = io.StringIO()
        logger = StructuredLogger.from_settings(
            Settings(_env_file=None, log_level="DEBUG"),
            stream=stream,
        )

        with tracer.start_span(
            "orchestrator.turn",
            attributes={"agent_id": "orchestrator"},
        ) as span:
            span_ctx = span.get_span_context()
            expected_trace_id = format(span_ctx.trace_id, "032x")
            expected_span_id = format(span_ctx.span_id, "016x")
            record = logger.warning(
                "guardrail_alert",
                agent_id="orchestrator",
                actor_id="pat_maya",
                role="patient",
                guardrail_triggered="HB-SEC-01",
            )
            assert record is not None
            assert record["trace_id"] == expected_trace_id
            assert record["span_id"] == expected_span_id
            assert record["guardrail_triggered"] == "HB-SEC-01"

        tracer.shutdown()

    def test_fault_tolerant_io_never_raises(self, tmp_path: Path) -> None:
        class BrokenStream(io.StringIO):
            def write(self, s: str) -> int:
                raise OSError("broken pipe")

        # Pointing log_file at an existing directory triggers IsADirectoryError internally
        logger = StructuredLogger(
            stream=BrokenStream(),
            log_file=tmp_path,
            retain_records=True,
        )
        record = logger.error("io_failure_test", details={"ok": True})
        assert record is not None
        assert len(logger.records) == 1

    def test_redacts_pii_in_exceptions_and_non_json_objects_in_stream_and_records(self) -> None:
        class CustomPayload:
            def __init__(self, text: str) -> None:
                self._text = text

            def __str__(self) -> str:
                return self._text

        stream = io.StringIO()
        logger = StructuredLogger(stream=stream, retain_records=True)
        record = logger.error(
            "patient_Maya Lin_lookup",
            details={
                "exc": RuntimeError("Failed for Maya Lin 123-45-6789"),
                "custom": CustomPayload("Email maya.lin@example.org"),
            },
        )
        assert record is not None
        raw_line = stream.getvalue().strip()
        for sensitive in ("Maya Lin", "123-45-6789", "maya.lin@example.org"):
            assert sensitive not in raw_line
            assert sensitive not in json.dumps(record)
            assert sensitive not in json.dumps(logger.records[0])

        assert "[REDACTED_NAME]" in record["event"]
        assert "[REDACTED_NAME]" in record["details"]["exc"]
        assert "[REDACTED_SSN]" in record["details"]["exc"]
        assert "[REDACTED_EMAIL]" in record["details"]["custom"]
        assert logger.records[0] == record


class TestTelemetryTracer:
    """Tests for TelemetryTracer, PIIRedactingSpanProcessor, W3C propagation, and JSONL export."""

    def test_exports_pii_scrubbed_jsonl_spans_with_required_fields(self, tmp_path: Path) -> None:
        trace_file = tmp_path / "logs" / "traces.jsonl"
        settings = Settings(_env_file=None, trace_file=trace_file)
        tracer = TelemetryTracer.from_settings(settings)

        with tracer.start_span(
            "tool.book_appointment",
            attributes={
                "agent_id": "scheduling_agent",
                "skill": "discover-and-book-slot",
                "tool": "book_appointment",
                "a2ui_surface_id": "booking-slot-surface",
                "guardrail_triggered": "none",
                "patient_id": "pat_maya",
                "patient_name": "Maya Lin",
                "procedure_code": "BS-110",
                "note": "Contact maya.lin@example.org or (555) 123-4567",
            },
        ) as span:
            span.add_event(
                "slot_checked",
                attributes={"summary": "Checked Maya Lin dob 1988-04-12 for doc_nair"},
            )

        # Record an exception containing PII to verify status_description & event scrubbing
        with (
            pytest.raises(RuntimeError),
            tracer.start_span("tool.fail_case", attributes={"agent_id": "orchestrator"}),
        ):
            raise RuntimeError("Failed for Carlos Rivera SSN 123-45-6789")

        tracer.force_flush()
        tracer.shutdown()

        assert trace_file.exists()
        rows = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 2

        first = rows[0]
        for key in (
            "trace_id",
            "span_id",
            "parent_span_id",
            "name",
            "agent_id",
            "skill",
            "tool",
            "latency_ms",
            "a2ui_surface_id",
            "guardrail_triggered",
            "attributes",
            "events",
            "status_code",
            "status_description",
        ):
            assert key in first

        assert first["agent_id"] == "scheduling_agent"
        assert first["skill"] == "discover-and-book-slot"
        assert first["tool"] == "book_appointment"
        assert first["a2ui_surface_id"] == "booking-slot-surface"
        assert first["latency_ms"] >= 0.0

        # PII scrubbed everywhere, opaque IDs preserved
        raw_jsonl = trace_file.read_text(encoding="utf-8")
        assert "Maya Lin" not in raw_jsonl
        assert "maya.lin@example.org" not in raw_jsonl
        assert "123-4567" not in raw_jsonl
        assert "1988-04-12" not in raw_jsonl
        assert "Carlos Rivera" not in raw_jsonl
        assert "123-45-6789" not in raw_jsonl

        assert first["attributes"]["patient_id"] == "pat_maya"
        assert first["attributes"]["procedure_code"] == "BS-110"
        assert first["attributes"]["patient_name"] == "[REDACTED_NAME]"
        assert "[REDACTED_NAME]" in first["events"][0]["attributes"]["summary"]
        assert "doc_nair" in first["events"][0]["attributes"]["summary"]

        second = rows[1]
        assert second["status_code"] == "ERROR"
        assert "[REDACTED_NAME]" in second["status_description"]
        assert "[REDACTED_SSN]" in second["status_description"]

    def test_w3c_traceparent_propagation_links_parent_and_child(self, tmp_path: Path) -> None:
        trace_file = tmp_path / "logs" / "w3c_traces.jsonl"
        tracer = TelemetryTracer(trace_file=trace_file)

        carrier: dict[str, str] = {}
        with tracer.start_span("orchestrator.dispatch", attributes={"agent_id": "orchestrator"}):
            parent_trace_id, parent_span_id = tracer.current_trace_context()
            tracer.inject_traceparent(carrier)

        assert "traceparent" in carrier
        parts = carrier["traceparent"].split("-")
        assert len(parts) == 4
        assert parts[0] == "00"
        assert parts[1] == parent_trace_id
        assert parts[2] == parent_span_id

        with tracer.start_span(
            "specialist.handle",
            attributes={"agent_id": "scheduling_agent"},
            parent_carrier=carrier,
        ):
            child_trace_id, child_span_id = tracer.current_trace_context()

        tracer.force_flush()
        tracer.shutdown()

        assert child_trace_id == parent_trace_id
        assert child_span_id != parent_span_id

        rows = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
        child_row = next(row for row in rows if row["name"] == "specialist.handle")
        assert child_row["trace_id"] == parent_trace_id
        assert child_row["parent_span_id"] == parent_span_id

    def test_jsonl_exporter_fault_tolerance_on_unwritable_path(self, tmp_path: Path) -> None:
        # Passing an existing directory as trace_file causes open() to fail cleanly
        exporter = JSONLSpanExporter(trace_file=tmp_path)
        assert exporter.export([]) == SpanExportResult.FAILURE

    def test_redacts_snake_case_span_and_event_names(self, tmp_path: Path) -> None:
        trace_file = tmp_path / "logs" / "snake_case_traces.jsonl"
        tracer = TelemetryTracer(trace_file=trace_file)

        with tracer.start_span(
            "handle_Maya Lin_turn", attributes={"agent_id": "orchestrator"}
        ) as span:
            span.add_event("event_for_Elena Novak", attributes={"note": "checked"})

        tracer.force_flush()
        tracer.shutdown()

        raw_jsonl = trace_file.read_text(encoding="utf-8")
        assert "Maya Lin" not in raw_jsonl
        assert "Elena Novak" not in raw_jsonl
        rows = [json.loads(line) for line in raw_jsonl.splitlines()]
        assert rows[0]["name"] == "handle_[REDACTED_NAME]_turn"
        assert rows[0]["events"][0]["name"] == "event_for_[REDACTED_NAME]"
