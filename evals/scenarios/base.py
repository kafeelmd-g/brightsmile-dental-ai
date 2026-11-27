"""Base scenario abstractions and helpers for BrightSmile total trajectory evaluations."""

from __future__ import annotations

import json
import sqlite3
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from brightsmile.agents.base import OrchestratorResponse
from brightsmile.agents.orchestrator import ClinicConciergeOrchestrator
from evals.graders.trajectory_grader import TurnTrajectoryExpectation

PATIENT_SCOPES = ["patient:read", "patient:book", "patient:quote"]
DENTIST_SCOPES = ["dentist:read", "dentist:approve", "dentist:huddle"]


@dataclass
class ScenarioExecution:
    """Captured multi-turn outputs, expectations, trace IDs, and custom behavioral checks."""

    turns: list[tuple[OrchestratorResponse, TurnTrajectoryExpectation]] = field(
        default_factory=list
    )
    extra_checks: list[tuple[str, bool, str]] = field(default_factory=list)
    trace_ids: list[str] = field(default_factory=list)

    def add_turn(
        self,
        response: OrchestratorResponse,
        expectation: TurnTrajectoryExpectation,
    ) -> None:
        """Record an orchestrator response and its expected trajectory contract."""
        self.turns.append((response, expectation))
        if response.trace_id:
            self.trace_ids.append(response.trace_id)

    def add_check(self, name: str, condition: bool, failure_message: str) -> None:
        """Add a scenario-specific behavioral assertion."""
        self.extra_checks.append((name, condition, failure_message))


class EvalScenario(ABC):
    """Abstract base class for an isolated, deterministic BrightSmile evaluation scenario."""

    scenario_id: str = ""
    name: str = ""
    category: str = ""
    chaos_mode: Literal["none", "timeout", "conflict", "prompt_injection"] = "none"
    memory_backend: Literal["in_memory", "sqlite"] = "in_memory"

    @abstractmethod
    def execute(
        self,
        orch: ClinicConciergeOrchestrator,
        data_dir: Path,
        trace_file: Path,
    ) -> ScenarioExecution:
        """Execute this scenario against an isolated orchestrator instance."""

    @staticmethod
    def issue_patient_token(
        orch: ClinicConciergeOrchestrator,
        patient_id: str,
        ttl_seconds: int = 3600,
    ) -> str:
        """Mint a signed patient user token for the given synthetic patient ID."""
        return orch.security.auth.issue_user_token(
            sub=patient_id,
            role="patient",
            scopes=list(PATIENT_SCOPES),
            ttl_seconds=ttl_seconds,
        )

    @staticmethod
    def issue_dentist_token(
        orch: ClinicConciergeOrchestrator,
        dentist_id: str,
        ttl_seconds: int = 3600,
    ) -> str:
        """Mint a signed dentist user token for the given synthetic dentist ID."""
        return orch.security.auth.issue_user_token(
            sub=dentist_id,
            role="dentist",
            scopes=list(DENTIST_SCOPES),
            ttl_seconds=ttl_seconds,
        )

    @staticmethod
    def extract_surface_data(response: OrchestratorResponse, path: str) -> Any:
        """Extract the latest updateDataModel value matching a JSON Pointer path."""
        result: Any = None
        for frame in response.a2ui_frames:
            if frame.updateDataModel is not None and frame.updateDataModel.path == path:
                result = frame.updateDataModel.value
        return result

    @staticmethod
    def query_rows(db_path: Path, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        """Execute a read-only SQLite query and return rows as plain dictionaries."""
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    @staticmethod
    def json_dumps(obj: Any) -> str:
        """Serialize arbitrary Python structures to JSON text for inspection."""
        return json.dumps(obj, default=str)
