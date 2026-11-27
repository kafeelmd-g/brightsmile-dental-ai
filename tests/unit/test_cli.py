"""Unit tests for the ``agent-cli`` Typer entrypoint and ``AgentCLIController``."""

from __future__ import annotations

import importlib
import io
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

from brightsmile.cli import commands as cli_commands
from brightsmile.cli.commands import AgentCLIController
from brightsmile.cli.main import app

cli_main = importlib.import_module("brightsmile.cli.main")

runner = CliRunner()


@pytest.fixture(autouse=True)
def _isolate_runtime_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep CLI tests isolated from repository runtime databases and trace logs."""
    monkeypatch.setenv("LLM_PROVIDER", "replay_stub")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("BRIGHTSMILE_DATA_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("BRIGHTSMILE_TRACE_FILE", str(tmp_path / "logs" / "traces.jsonl"))


def test_cli_help_lists_core_commands() -> None:
    """Top-level ``agent-cli --help`` exposes all required workflows."""
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    for command_name in ("run", "memory", "test", "eval", "deploy", "adk", "scan", "lint"):
        assert command_name in result.output


def test_cli_run_patient_concierge_keyless_json() -> None:
    """``agent-cli run`` executes a keyless patient turn and emits valid JSON with A2UI frames."""
    result = runner.invoke(
        app,
        [
            "run",
            "--persona",
            "patient",
            "--actor",
            "pat_maya",
            "--message",
            "I have cold sensitivity on my lower right molar, can I book Thursday morning?",
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["status"] == "completed"
    assert payload["trace_id"]
    assert len(payload["a2ui_frames"]) > 0


def test_cli_run_dentist_huddle_keyless_json() -> None:
    """``agent-cli run`` executes a keyless dentist morning huddle turn."""
    result = runner.invoke(
        app,
        [
            "run",
            "--persona",
            "dentist",
            "--actor",
            "doc_nair",
            "--message",
            "Show my morning huddle schedule for 2026-12-03",
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["status"] == "completed"
    assert len(payload["a2ui_frames"]) > 0


def test_cli_run_gemini_without_api_key_fails_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    """Requesting ``--provider gemini`` without GEMINI_API_KEY exits non-zero with guidance."""
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    result = runner.invoke(
        app,
        [
            "run",
            "--persona",
            "patient",
            "--actor",
            "pat_maya",
            "--message",
            "Hello",
            "--provider",
            "gemini",
        ],
    )

    assert result.exit_code != 0
    assert "GEMINI_API_KEY" in result.output


def test_cli_memory_status_seed_and_recall(tmp_path: Path) -> None:
    """``agent-cli memory status|seed|recall`` round-trips SQLite memory records cleanly."""
    data_dir = tmp_path / "mem_runtime"

    status_res = runner.invoke(
        app,
        ["memory", "status", "--backend", "sqlite", "--data-dir", str(data_dir), "--json"],
    )
    assert status_res.exit_code == 0, status_res.output
    status_payload = json.loads(status_res.output)
    assert status_payload["backend"] == "sqlite"

    seed_res = runner.invoke(
        app,
        ["memory", "seed", "--backend", "sqlite", "--data-dir", str(data_dir), "--json"],
    )
    assert seed_res.exit_code == 0, seed_res.output
    seed_payload = json.loads(seed_res.output)
    assert seed_payload["patients_seeded"] == 3
    assert seed_payload["memory_records_seeded"] >= 3

    recall_res = runner.invoke(
        app,
        [
            "memory",
            "recall",
            "--patient",
            "pat_maya",
            "--query",
            "anxiety",
            "--backend",
            "sqlite",
            "--data-dir",
            str(data_dir),
            "--json",
        ],
    )
    assert recall_res.exit_code == 0, recall_res.output
    recall_payload = json.loads(recall_res.output)
    assert recall_payload["patient_id"] == "pat_maya"
    assert recall_payload["count"] >= 1


def test_cli_deploy_validate_and_prepare(tmp_path: Path) -> None:
    """``agent-cli deploy validate`` and ``deploy prepare`` succeed offline."""
    validate_res = runner.invoke(app, ["deploy", "validate", "--json"])
    assert validate_res.exit_code == 0, validate_res.output
    validate_payload = json.loads(validate_res.output)
    assert validate_payload["valid"] is True

    bundle_out = tmp_path / "bundle.json"
    prepare_res = runner.invoke(
        app,
        ["deploy", "prepare", "--output", str(bundle_out), "--json"],
    )
    assert prepare_res.exit_code == 0, prepare_res.output
    prepare_payload = json.loads(prepare_res.output)
    assert prepare_payload["dry_run"] is True
    assert prepare_payload["validation_passed"] is True
    assert bundle_out.is_file()


def test_cli_scan_and_lint_pass_on_repository() -> None:
    """``agent-cli scan`` and ``agent-cli lint`` pass with zero findings on the repo."""
    scan_res = runner.invoke(app, ["scan", "--json"])
    assert scan_res.exit_code == 0, scan_res.output
    scan_payload = json.loads(scan_res.output)
    assert scan_payload["passed"] is True
    assert scan_payload["findings"] == []

    lint_res = runner.invoke(app, ["lint", "--json"])
    assert lint_res.exit_code == 0, lint_res.output
    lint_payload = json.loads(lint_res.output)
    assert lint_payload["passed"] is True
    assert lint_payload["checks"]["compileall"]["passed"] is True
    assert lint_payload["checks"]["type_annotations"]["passed"] is True
    assert lint_payload["checks"]["hygiene"]["passed"] is True


def test_cli_eval_handles_missing_runner_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pre-M5 ``agent-cli eval`` exits cleanly with diagnostic message if evals.runner is absent."""

    def _missing_loader() -> Any:
        raise ModuleNotFoundError("No module named 'evals'")

    controller = AgentCLIController(eval_runner_loader=_missing_loader)
    monkeypatch.setattr(cli_main, "get_controller", lambda: controller)

    result = runner.invoke(app, ["eval", "--scenario", "all", "--provider", "replay_stub"])

    assert result.exit_code == 2
    assert "evals.runner" in result.output


def test_cli_eval_invokes_wired_trajectory_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    """When ``evals.runner.TrajectoryEvalRunner`` is present, ``agent-cli eval`` invokes it."""
    calls: list[tuple[str, str]] = []

    class _FakeRunner:
        def __init__(self, *, provider: str) -> None:
            self.provider = provider

        def run(self, *, scenario: str) -> SimpleNamespace:
            calls.append((scenario, self.provider))
            return SimpleNamespace(passed=True)

    fake_module = SimpleNamespace(TrajectoryEvalRunner=_FakeRunner)
    controller = AgentCLIController(eval_runner_loader=lambda: fake_module)
    monkeypatch.setattr(cli_main, "get_controller", lambda: controller)

    result = runner.invoke(app, ["eval", "--scenario", "E01", "--provider", "replay_stub"])

    assert result.exit_code == 0, result.output
    assert calls == [("E01", "replay_stub")]
    assert "PASS" in result.output


def test_cli_test_invokes_pytest_in_keyless_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """``agent-cli test`` delegates to pytest with LLM_PROVIDER=replay_stub."""
    captured: dict[str, Any] = {}

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        captured["env"] = kwargs.get("env", {})
        return subprocess.CompletedProcess(args=cmd, returncode=0)

    controller = AgentCLIController(subprocess_runner=_fake_run)
    monkeypatch.setattr(cli_main, "get_controller", lambda: controller)

    result = runner.invoke(app, ["test", "--path", "tests/unit/test_models.py"])

    assert result.exit_code == 0
    assert "-m" in captured["cmd"]
    assert "pytest" in captured["cmd"]
    assert "tests/unit/test_models.py" in captured["cmd"]
    assert captured["env"]["LLM_PROVIDER"] == "replay_stub"


def test_cli_adk_passthrough_version(monkeypatch: pytest.MonkeyPatch) -> None:
    """``agent-cli adk --version`` forwards arguments to the ADK CLI."""
    captured: list[list[str]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured.append(cmd)
        return subprocess.CompletedProcess(args=cmd, returncode=0)

    controller = AgentCLIController(subprocess_runner=_fake_run)
    monkeypatch.setattr(cli_main, "get_controller", lambda: controller)

    result = runner.invoke(app, ["adk", "--version"])

    assert result.exit_code == 0
    assert len(captured) == 1
    assert "--version" in captured[0]
    assert cli_commands._PERSONA_SCOPES["patient"]


def test_cli_memory_recall_default_table_mode_renders_records(tmp_path: Path) -> None:
    """``agent-cli memory recall`` without ``--json`` renders recalled records cleanly."""
    data_dir = tmp_path / "mem_table"
    seed_res = runner.invoke(
        app,
        ["memory", "seed", "--backend", "sqlite", "--data-dir", str(data_dir), "--reset"],
    )
    assert seed_res.exit_code == 0, seed_res.output

    recall_res = runner.invoke(
        app,
        [
            "memory",
            "recall",
            "--patient",
            "pat_maya",
            "--query",
            "penicillin",
            "--backend",
            "sqlite",
            "--data-dir",
            str(data_dir),
        ],
    )
    assert recall_res.exit_code == 0, recall_res.output
    assert "Penicillin" in recall_res.output


def test_emit_json_preserves_rich_markup_brackets_verbatim() -> None:
    """``AgentCLIController._emit_json`` does not strip or corrupt Rich markup tags."""
    buf = io.StringIO()
    controller = AgentCLIController(console=Console(file=buf, force_terminal=False))
    controller._emit_json({"msg": "Hello [bold]world[/bold] and [red]alert[/red]"})

    parsed = json.loads(buf.getvalue())
    assert parsed["msg"] == "Hello [bold]world[/bold] and [red]alert[/red]"


def test_cli_rejects_invalid_provider_and_backend_without_traceback() -> None:
    """Invalid ``--provider`` and ``--backend`` options exit 2 with no Python traceback."""
    bad_provider = runner.invoke(
        app,
        [
            "run",
            "--persona",
            "patient",
            "--actor",
            "pat_maya",
            "--message",
            "hi",
            "--provider",
            "bogus_llm",
        ],
    )
    assert bad_provider.exit_code == 2
    assert "Traceback" not in bad_provider.output

    bad_backend = runner.invoke(app, ["memory", "status", "--backend", "bogus"])
    assert bad_backend.exit_code == 2
    assert "Traceback" not in bad_backend.output
