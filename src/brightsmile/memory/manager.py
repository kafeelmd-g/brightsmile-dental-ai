"""ADK MemoryService / Vertex AI Memory Bank manager with Surface 4 PII redaction."""

from __future__ import annotations

import asyncio
import json
import re
import threading
import uuid
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from google.adk.events.event import Event
from google.adk.memory.base_memory_service import BaseMemoryService, SearchMemoryResponse
from google.adk.memory.in_memory_memory_service import InMemoryMemoryService
from google.adk.memory.memory_entry import MemoryEntry
from google.adk.memory.vertex_ai_memory_bank_service import VertexAiMemoryBankService
from google.adk.sessions.session import Session
from google.genai import types
from pydantic import BaseModel, Field

from brightsmile.config import Settings
from brightsmile.llm.base import run_coroutine_sync
from brightsmile.models.clinic import PatientChart
from brightsmile.security.pii import PIIRedactor
from brightsmile.storage.database import SQLiteDatabase

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_CATEGORY_PREFIX_RE = re.compile(r"^\[([a-z0-9_\-]+)\]\s*(.*)$", re.DOTALL)


def _extract_tokens(text: str) -> set[str]:
    """Return lowercase alphanumeric word tokens for deterministic overlap search."""
    return set(_TOKEN_RE.findall(text.lower()))


def _extract_event_text(event: Event) -> str:
    """Join all text parts in an ADK Event into a single string."""
    if event.content is None or not event.content.parts:
        return ""
    return "\n".join(part.text for part in event.content.parts if part.text)


class MemoryRecord(BaseModel):
    """PII-scrubbed long-term memory entry returned by BrightSmileMemoryManager."""

    record_id: str
    app_name: str = "brightsmile"
    user_id: str
    session_id: str = "unknown_session"
    category: str = "general"
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    author: str = "brightsmile_memory"
    timestamp: str


class VertexMemoryBankConfig(BaseModel):
    """Typed configuration for Vertex AI Memory Bank (Gemini Enterprise)."""

    project: str
    location: str
    agent_engine_id: str

    @property
    def resource_name(self) -> str:
        """Return canonical Vertex AI ReasoningEngine resource path."""
        return (
            f"projects/{self.project}/locations/{self.location}/"
            f"reasoningEngines/{self.agent_engine_id}"
        )


class SQLiteMemoryService(BaseMemoryService):
    """SQLite-backed ADK BaseMemoryService for cross-session local and CI persistence."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        self._db = SQLiteDatabase(self._db_path)
        self._init_schema()

    @property
    def db_path(self) -> Path:
        """Return path to the underlying SQLite memory database."""
        return self._db_path

    def _init_schema(self) -> None:
        with self._db.transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_entries (
                    entry_id TEXT PRIMARY KEY,
                    app_name TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    author TEXT NOT NULL,
                    content_text TEXT NOT NULL,
                    custom_metadata_json TEXT NOT NULL,
                    timestamp_iso TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_memory_app_user
                ON memory_entries (app_name, user_id)
                """
            )

    async def add_session_to_memory(self, session: Session) -> None:
        """Persist all text-bearing events from an ADK Session into SQLite."""
        await self.add_events_to_memory(
            app_name=session.app_name,
            user_id=session.user_id,
            events=session.events,
            session_id=session.id,
            custom_metadata=dict(session.state) if session.state else None,
        )

    async def add_events_to_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        events: Sequence[Event],
        session_id: str | None = None,
        custom_metadata: Mapping[str, object] | None = None,
    ) -> None:
        """Persist ADK Events with custom metadata into SQLite."""
        resolved_session_id = session_id or "unknown_session"
        base_meta = dict(custom_metadata or {})
        now_iso = datetime.now(UTC).isoformat(timespec="seconds")

        with self._db.transaction() as conn:
            for event in events:
                text = _extract_event_text(event).strip()
                if not text:
                    continue
                merged_meta = dict(base_meta)
                if event.custom_metadata:
                    merged_meta.update(dict(event.custom_metadata))
                merged_meta.setdefault("session_id", resolved_session_id)
                entry_id = f"mem_{uuid.uuid4().hex[:12]}"
                conn.execute(
                    """
                    INSERT INTO memory_entries (
                        entry_id,
                        app_name,
                        user_id,
                        session_id,
                        author,
                        content_text,
                        custom_metadata_json,
                        timestamp_iso
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entry_id,
                        app_name,
                        user_id,
                        resolved_session_id,
                        event.author or "brightsmile_memory",
                        text,
                        json.dumps(merged_meta, default=str, ensure_ascii=False),
                        now_iso,
                    ),
                )

    async def search_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        query: str,
    ) -> SearchMemoryResponse:
        """Search SQLite memory entries for (app_name, user_id) via token overlap."""
        rows = self._db.connection.execute(
            """
            SELECT entry_id, session_id, author, content_text, custom_metadata_json, timestamp_iso
            FROM memory_entries
            WHERE app_name = ? AND user_id = ?
            ORDER BY timestamp_iso DESC, rowid DESC
            """,
            (app_name, user_id),
        ).fetchall()

        stripped_query = query.strip()
        wildcard = stripped_query in {"", "*"}
        query_tokens = _extract_tokens(stripped_query)

        scored: list[tuple[int, MemoryEntry]] = []
        for row in rows:
            content_text = str(row["content_text"])
            meta_json = str(row["custom_metadata_json"])
            try:
                parsed_meta = json.loads(meta_json)
                meta_dict: dict[str, Any] = parsed_meta if isinstance(parsed_meta, dict) else {}
            except json.JSONDecodeError:
                meta_dict = {}
            meta_dict.setdefault("session_id", str(row["session_id"]))

            if wildcard:
                overlap = 1
            else:
                doc_tokens = _extract_tokens(f"{content_text} {meta_json}")
                overlap = len(query_tokens & doc_tokens)
                if overlap == 0:
                    continue

            entry = MemoryEntry(
                id=str(row["entry_id"]),
                content=types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=content_text)],
                ),
                custom_metadata=meta_dict,
                author=str(row["author"]),
                timestamp=str(row["timestamp_iso"]),
            )
            scored.append((overlap, entry))

        scored.sort(key=lambda item: item[0], reverse=True)
        return SearchMemoryResponse(memories=[entry for _, entry in scored])

    def count_entries(self, app_name: str | None = None) -> int:
        """Return total persisted memory entries, optionally filtered by app_name."""
        if app_name is not None:
            row = self._db.connection.execute(
                "SELECT COUNT(*) AS cnt FROM memory_entries WHERE app_name = ?",
                (app_name,),
            ).fetchone()
        else:
            row = self._db.connection.execute(
                "SELECT COUNT(*) AS cnt FROM memory_entries"
            ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def close(self) -> None:
        """Close the underlying SQLite database connection."""
        self._db.close()


class BrightSmileMemoryManager:
    """High-level ADK MemoryService facade enforcing Surface 4 PII redaction on all writes."""

    def __init__(
        self,
        *,
        service: BaseMemoryService | None = None,
        backend_name: Literal["in_memory", "sqlite", "vertex_ai"] | None = None,
        settings: Settings | None = None,
        data_dir: Path | str | None = None,
        app_name: str = "brightsmile",
        pii_redactor: PIIRedactor | None = None,
        vertex_config: VertexMemoryBankConfig | None = None,
    ) -> None:
        if service is None:
            resolved = settings or Settings(_env_file=None)
            if data_dir is not None:
                resolved = resolved.model_copy(update={"data_dir": Path(data_dir)})
            resolved_backend = backend_name or resolved.memory_backend
            if resolved_backend == "in_memory":
                service = InMemoryMemoryService()
            elif resolved_backend == "sqlite":
                service = SQLiteMemoryService(resolved.data_dir / "memory.db")
            elif resolved_backend == "vertex_ai":
                vertex_config = vertex_config or VertexMemoryBankConfig(
                    project=resolved.vertex_ai_project,
                    location=resolved.vertex_ai_location,
                    agent_engine_id=resolved.vertex_ai_memory_bank_id,
                )
                service = VertexAiMemoryBankService(
                    project=vertex_config.project,
                    location=vertex_config.location,
                    agent_engine_id=vertex_config.agent_engine_id,
                )
            else:
                raise ValueError(f"Unsupported memory_backend: {resolved_backend}")
            backend_name = resolved_backend
        if backend_name is None:
            backend_name = "in_memory"
        self._service = service
        self._backend_name: Literal["in_memory", "sqlite", "vertex_ai"] = backend_name
        self._app_name = app_name
        self._pii = pii_redactor or PIIRedactor()
        self._vertex_config = vertex_config
        self._in_memory_count = 0
        self._bg_lock = threading.Lock()
        self._bg_executor = ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="brightsmile-memory-bg",
        )
        self._pending_futures: list[Future[MemoryRecord]] = []
        self._pending_async_tasks: set[asyncio.Task[MemoryRecord]] = set()

    def store_memory(
        self,
        patient_id: str | None = None,
        session_id: str = "default_session",
        text: str = "",
        *,
        user_id: str | None = None,
        category: str = "general",
        metadata: Mapping[str, Any] | None = None,
    ) -> MemoryRecord:
        """Synchronous convenience alias delegating to add_memory_sync."""
        resolved_user = user_id or patient_id or "pat_maya"
        return self.add_memory_sync(
            user_id=resolved_user,
            session_id=session_id,
            text=text,
            category=category,
            metadata=metadata,
        )

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        pii_redactor: PIIRedactor | None = None,
        app_name: str = "brightsmile",
    ) -> BrightSmileMemoryManager:
        """Instantiate BrightSmileMemoryManager from application Settings."""
        resolved = settings or Settings(_env_file=None)
        backend = resolved.memory_backend

        if backend == "in_memory":
            return cls(
                service=InMemoryMemoryService(),
                backend_name="in_memory",
                app_name=app_name,
                pii_redactor=pii_redactor,
            )

        if backend == "sqlite":
            db_path = resolved.data_dir / "memory.db"
            return cls(
                service=SQLiteMemoryService(db_path),
                backend_name="sqlite",
                app_name=app_name,
                pii_redactor=pii_redactor,
            )

        if backend == "vertex_ai":
            vertex_cfg = VertexMemoryBankConfig(
                project=resolved.vertex_ai_project,
                location=resolved.vertex_ai_location,
                agent_engine_id=resolved.vertex_ai_memory_bank_id,
            )
            vertex_service = VertexAiMemoryBankService(
                project=vertex_cfg.project,
                location=vertex_cfg.location,
                agent_engine_id=vertex_cfg.agent_engine_id,
            )
            return cls(
                service=vertex_service,
                backend_name="vertex_ai",
                app_name=app_name,
                pii_redactor=pii_redactor,
                vertex_config=vertex_cfg,
            )

        raise ValueError(f"Unsupported memory_backend: {backend}")

    @property
    def service(self) -> BaseMemoryService:
        """Return the wrapped Google ADK BaseMemoryService instance."""
        return self._service

    @property
    def app_name(self) -> str:
        """Return the configured ADK application name."""
        return self._app_name

    @property
    def backend_name(self) -> Literal["in_memory", "sqlite", "vertex_ai"]:
        """Return the active memory backend identifier."""
        return self._backend_name

    @property
    def vertex_config(self) -> VertexMemoryBankConfig | None:
        """Return Vertex AI Memory Bank configuration when backend is 'vertex_ai'."""
        return self._vertex_config

    async def add_memory(
        self,
        *,
        user_id: str,
        text: str,
        session_id: str,
        category: str = "patient_preference",
        metadata: Mapping[str, Any] | None = None,
        author: str = "brightsmile_memory",
    ) -> MemoryRecord:
        """Apply Surface 4 PII redaction and persist a memory entry via ADK MemoryService."""
        scrubbed_category = self._pii.redact_text(category)
        scrubbed_text = self._pii.redact_text(text)
        prefix = f"[{scrubbed_category}] "
        stored_text = (
            scrubbed_text if scrubbed_text.startswith(prefix) else f"{prefix}{scrubbed_text}"
        )

        raw_meta: dict[str, Any] = dict(metadata or {})
        raw_meta["category"] = scrubbed_category
        raw_meta["session_id"] = session_id
        scrubbed_meta = self._pii.redact_memory_record(raw_meta)

        now_iso = datetime.now(UTC).isoformat(timespec="seconds")
        record_id = f"mem_{uuid.uuid4().hex[:12]}"
        event = Event(
            invocation_id=f"inv_{uuid.uuid4().hex[:8]}",
            author=author,
            content=types.Content(
                role="user",
                parts=[types.Part.from_text(text=stored_text)],
            ),
            custom_metadata=scrubbed_meta,
        )
        await self._service.add_events_to_memory(
            app_name=self._app_name,
            user_id=user_id,
            events=[event],
            session_id=session_id,
            custom_metadata=scrubbed_meta,
        )
        self._in_memory_count += 1
        return MemoryRecord(
            record_id=record_id,
            app_name=self._app_name,
            user_id=user_id,
            session_id=session_id,
            category=scrubbed_category,
            text=stored_text,
            metadata=scrubbed_meta,
            author=author,
            timestamp=now_iso,
        )

    async def add_session(self, session: Session) -> Session:
        """Deep-clone an ADK Session, scrub all state & events for PII, and persist it."""
        scrubbed_session = session.model_copy(deep=True)
        if scrubbed_session.state:
            scrubbed_session.state = self._pii.redact_memory_record(dict(scrubbed_session.state))
        for event in scrubbed_session.events:
            if event.content is not None and event.content.parts:
                for part in event.content.parts:
                    if part.text is not None:
                        part.text = self._pii.redact_text(part.text)
            if event.custom_metadata:
                event.custom_metadata = self._pii.redact_memory_record(dict(event.custom_metadata))

        await self._service.add_session_to_memory(scrubbed_session)
        self._in_memory_count += len(scrubbed_session.events)
        return scrubbed_session

    async def recall(
        self,
        *,
        user_id: str,
        query: str,
    ) -> list[MemoryRecord]:
        """Search cross-session memories for user_id after flushing pending background writes."""
        await self.flush_background_tasks_async()
        scrubbed_query = self._pii.redact_text(query)
        response = await self._service.search_memory(
            app_name=self._app_name,
            user_id=user_id,
            query=scrubbed_query,
        )
        records: list[MemoryRecord] = []
        for idx, entry in enumerate(response.memories):
            entry_text = ""
            if entry.content is not None and entry.content.parts:
                entry_text = "\n".join(part.text for part in entry.content.parts if part.text)
            meta = dict(entry.custom_metadata or {})
            category = str(meta.get("category", ""))
            if not category:
                match = _CATEGORY_PREFIX_RE.match(entry_text)
                category = match.group(1) if match else "general"
            session_id = str(meta.get("session_id", "unknown_session"))
            records.append(
                MemoryRecord(
                    record_id=entry.id or f"mem_recalled_{idx}",
                    app_name=self._app_name,
                    user_id=user_id,
                    session_id=session_id,
                    category=category,
                    text=entry_text,
                    metadata=meta,
                    author=entry.author or "brightsmile_memory",
                    timestamp=entry.timestamp or "",
                )
            )
        return records

    async def seed_patient_profile(
        self,
        chart: PatientChart,
        *,
        session_id: str = "seed_profile",
    ) -> list[MemoryRecord]:
        """Persist non-PII patient preferences and clinical flags keyed by opaque patient_id."""
        allergies_str = ", ".join(chart.allergies) if chart.allergies else "none"
        pref_text = (
            f"Patient {chart.patient_id} preferences: anxiety_level={chart.anxiety_level}, "
            f"preferred_channel={chart.preferred_channel}, preferred_time={chart.preferred_time}, "
            f"allergies={allergies_str}."
        )
        pref_record = await self.add_memory(
            user_id=chart.patient_id,
            text=pref_text,
            session_id=session_id,
            category="patient_preference",
            metadata={
                "patient_id": chart.patient_id,
                "anxiety_level": chart.anxiety_level,
                "preferred_channel": chart.preferred_channel,
                "preferred_time": chart.preferred_time,
                "allergies": list(chart.allergies),
            },
        )
        records = [pref_record]
        if chart.medical_notes.strip():
            notes_record = await self.add_memory(
                user_id=chart.patient_id,
                text=f"Clinical notes for {chart.patient_id}: {chart.medical_notes}",
                session_id=session_id,
                category="clinical_notes",
                metadata={"patient_id": chart.patient_id},
            )
            records.append(notes_record)
        return records

    def add_memory_sync(
        self,
        *,
        user_id: str,
        text: str,
        session_id: str,
        category: str = "patient_preference",
        metadata: Mapping[str, Any] | None = None,
        author: str = "brightsmile_memory",
    ) -> MemoryRecord:
        """Synchronous convenience wrapper around add_memory."""
        return run_coroutine_sync(
            self.add_memory(
                user_id=user_id,
                text=text,
                session_id=session_id,
                category=category,
                metadata=metadata,
                author=author,
            )
        )

    def recall_sync(self, *, user_id: str, query: str) -> list[MemoryRecord]:
        """Synchronous convenience wrapper around recall."""
        return run_coroutine_sync(self.recall(user_id=user_id, query=query))

    def seed_patient_profile_sync(
        self,
        chart: PatientChart,
        *,
        session_id: str = "seed_profile",
    ) -> list[MemoryRecord]:
        """Synchronous convenience wrapper around seed_patient_profile."""
        return run_coroutine_sync(self.seed_patient_profile(chart, session_id=session_id))

    def status(self) -> dict[str, Any]:
        """Return operational status metadata for CLI and health checks."""
        db_path: str | None = None
        stored_count: int | None = None
        if isinstance(self._service, SQLiteMemoryService):
            db_path = str(self._service.db_path)
            stored_count = self._service.count_entries(app_name=self._app_name)
        elif self._backend_name == "in_memory":
            stored_count = self._in_memory_count

        return {
            "backend": self._backend_name,
            "app_name": self._app_name,
            "service_class": type(self._service).__name__,
            "db_path": db_path,
            "vertex_config": (
                {
                    **self._vertex_config.model_dump(),
                    "resource_name": self._vertex_config.resource_name,
                }
                if self._vertex_config is not None
                else None
            ),
            "stored_records_count": stored_count,
        }

    def schedule_background_memory(
        self,
        *,
        user_id: str,
        text: str,
        session_id: str,
        category: str = "patient_preference",
        metadata: Mapping[str, Any] | None = None,
        author: str = "brightsmile_memory",
    ) -> asyncio.Task[MemoryRecord] | Future[MemoryRecord]:
        """Persist memory asynchronously in the background without blocking the active turn.

        Uses ``asyncio.create_task`` when invoked inside a running event loop, or dispatches
        onto a bounded background ``ThreadPoolExecutor`` when called from synchronous code.
        """
        coro = self.add_memory(
            user_id=user_id,
            text=text,
            session_id=session_id,
            category=category,
            metadata=metadata,
            author=author,
        )
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            coro.close()
            future = self._bg_executor.submit(
                self.add_memory_sync,
                user_id=user_id,
                text=text,
                session_id=session_id,
                category=category,
                metadata=metadata,
                author=author,
            )
            with self._bg_lock:
                self._pending_futures = [f for f in self._pending_futures if not f.done()]
                self._pending_futures.append(future)
            return future

        task = loop.create_task(coro)
        with self._bg_lock:
            self._pending_async_tasks.add(task)
        task.add_done_callback(self._discard_async_task)
        return task

    def _discard_async_task(self, task: asyncio.Task[MemoryRecord]) -> None:
        with self._bg_lock:
            self._pending_async_tasks.discard(task)

    def flush_background_tasks(self, timeout: float = 5.0) -> int:
        """Wait for any queued thread-pool background memory writes to finish."""
        with self._bg_lock:
            futures = list(self._pending_futures)
            self._pending_futures.clear()
        completed = 0
        for future in futures:
            future.result(timeout=timeout)
            completed += 1
        return completed

    async def flush_background_tasks_async(self) -> int:
        """Await all pending asyncio and thread-pool background memory writes."""
        with self._bg_lock:
            tasks = list(self._pending_async_tasks)
        if tasks:
            await asyncio.gather(*tasks)
        thread_completed = self.flush_background_tasks()
        return len(tasks) + thread_completed

    def close(self) -> None:
        """Flush pending background memory writes and release storage resources."""
        try:
            self.flush_background_tasks(timeout=5.0)
        finally:
            self._bg_executor.shutdown(wait=True)
            if isinstance(self._service, SQLiteMemoryService):
                self._service.close()
