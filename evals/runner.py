"""Total trajectory evaluation runner orchestrating E01-E22 across all four graders."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from brightsmile.agents.orchestrator import ClinicConciergeOrchestrator
from brightsmile.config import Settings
from evals.graders.a2ui_validator import A2UIPayloadGrader
from evals.graders.db_invariants import DBInvariantsGrader
from evals.graders.otel_budget_grader import OTelBudgetConfig, OTelBudgetGrader
from evals.graders.trajectory_grader import GraderVerdict, TrajectoryGrader
from evals.scenarios import EvalScenario, resolve_scenarios

LLMProvider = Literal["replay_stub", "gemini"]


class EvalConfig(BaseModel):
    """Typed configuration parsed from evals/test_config.json."""

    tool_trajectory_threshold: float = 0.9
    response_match_score: float = 0.7
    rubric_quality_threshold: float = 0.85
    otel_budgets: OTelBudgetConfig = Field(default_factory=OTelBudgetConfig)
    seed: int = 42

    @classmethod
    def from_file(cls, path: Path) -> EvalConfig:
        """Load EvalConfig from an ADK-compatible test_config.json file."""
        raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        criteria = raw.get("criteria", {})
        traj_cfg = criteria.get("tool_trajectory_avg_score", {})
        rubric_cfg = criteria.get("rubric_based_final_response_quality_v1", {})
        otel_cfg = raw.get("otel_budgets", {})
        suite_cfg = raw.get("suite", {})
        return cls(
            tool_trajectory_threshold=float(traj_cfg.get("threshold", 0.9)),
            response_match_score=float(criteria.get("response_match_score", 0.7)),
            rubric_quality_threshold=float(rubric_cfg.get("threshold", 0.85)),
            otel_budgets=OTelBudgetConfig.model_validate(otel_cfg),
            seed=int(suite_cfg.get("seed", 42)),
        )


class ScenarioEvalResult(BaseModel):
    """Per-scenario evaluation result containing all four grader verdicts and diagnostics."""

    scenario_id: str
    name: str
    category: str
    passed: bool
    duration_ms: float
    trajectory: GraderVerdict
    db_invariants: GraderVerdict
    a2ui: GraderVerdict
    otel_budget: GraderVerdict
    errors: list[str] = Field(default_factory=list)


class EvalSuiteReport(BaseModel):
    """Aggregated suite report returned by TrajectoryEvalRunner.run()."""

    passed: bool
    provider: str
    total: int
    passed_count: int
    failed_count: int
    results: list[ScenarioEvalResult] = Field(default_factory=list)


class TrajectoryEvalRunner:
    """Executes BrightSmile trajectory scenarios (E01-E22) in isolated seeded sandboxes."""

    def __init__(
        self,
        provider: LLMProvider = "replay_stub",
        config_path: Path | None = None,
    ) -> None:
        self.provider: LLMProvider = provider
        resolved_cfg = config_path or Path(__file__).with_name("test_config.json")
        self.config = EvalConfig.from_file(resolved_cfg)
        self._trajectory_grader = TrajectoryGrader()
        self._db_grader = DBInvariantsGrader()
        self._a2ui_grader = A2UIPayloadGrader()
        self._otel_grader = OTelBudgetGrader(budget=self.config.otel_budgets)

    @staticmethod
    def _resolve_handbook_dir() -> Path:
        cwd_path = Path("data/handbook")
        if cwd_path.exists():
            return cwd_path
        repo_path = Path(__file__).resolve().parent.parent / "data" / "handbook"
        return repo_path

    def _run_scenario(self, scenario: EvalScenario) -> ScenarioEvalResult:
        """Execute a single scenario in an isolated temporary directory and grade all 4 axes."""
        started = time.perf_counter()
        handbook_dir = self._resolve_handbook_dir()

        with tempfile.TemporaryDirectory(prefix=f"brightsmile_eval_{scenario.scenario_id}_") as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "runtime"
            trace_file = tmp_path / "logs" / "traces.jsonl"
            settings = Settings(
                _env_file=None,
                LLM_PROVIDER=self.provider,
                BRIGHTSMILE_DATA_DIR=data_dir,
                BRIGHTSMILE_HANDBOOK_DIR=handbook_dir,
                BRIGHTSMILE_MEMORY_BACKEND=scenario.memory_backend,
                MCP_CHAOS_MODE=scenario.chaos_mode,
                BRIGHTSMILE_TRACE_FILE=trace_file,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                orch = ClinicConciergeOrchestrator.from_settings(
                    settings,
                    seed=True,
                    retain_logs=True,
                )
                try:
                    execution = scenario.execute(orch, data_dir, trace_file)
                    orch.tracer.force_flush()

                    traj_verdict = self._trajectory_grader.grade(
                        execution.turns,
                        extra_checks=execution.extra_checks,
                        min_score=self.config.tool_trajectory_threshold,
                    )
                    db_verdict = self._db_grader.grade(data_dir)
                    a2ui_verdict = self._a2ui_grader.grade_turns(
                        execution.turns,
                        billing_db=data_dir / "billing.db",
                    )
                    otel_verdict = self._otel_grader.grade(
                        trace_file,
                        expected_trace_ids=execution.trace_ids,
                    )
                finally:
                    orch.close()

        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        all_errors: list[str] = []
        for verdict in (traj_verdict, db_verdict, a2ui_verdict, otel_verdict):
            for err in verdict.errors:
                all_errors.append(f"[{verdict.grader}] {err}")

        passed = (
            traj_verdict.passed
            and db_verdict.passed
            and a2ui_verdict.passed
            and otel_verdict.passed
        )
        return ScenarioEvalResult(
            scenario_id=scenario.scenario_id,
            name=scenario.name,
            category=scenario.category,
            passed=passed,
            duration_ms=duration_ms,
            trajectory=traj_verdict,
            db_invariants=db_verdict,
            a2ui=a2ui_verdict,
            otel_budget=otel_verdict,
            errors=all_errors,
        )

    def run(self, scenario: str = "all") -> EvalSuiteReport:
        """Run one, several (comma-separated), or all 22 trajectory evaluation scenarios."""
        scenarios = resolve_scenarios(scenario)
        results = [self._run_scenario(item) for item in scenarios]
        passed_count = sum(1 for r in results if r.passed)
        failed_count = len(results) - passed_count
        return EvalSuiteReport(
            passed=failed_count == 0 and len(results) > 0,
            provider=self.provider,
            total=len(results),
            passed_count=passed_count,
            failed_count=failed_count,
            results=results,
        )
