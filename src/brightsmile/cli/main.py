"""Typer CLI entrypoint for ``agent-cli`` wrapping Google ADK and Gemini Enterprise."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from brightsmile.cli.commands import (
    AgentCLIController,
    LLMProvider,
    MemoryBackend,
    Persona,
)

app = typer.Typer(
    name="agent-cli",
    help="BrightSmile Dental AI Suite CLI wrapping Google ADK and Gemini Enterprise workflows.",
    no_args_is_help=True,
)
memory_app = typer.Typer(
    name="memory",
    help="Manage ADK MemoryService / Vertex AI Memory Bank status, seeding, and recall.",
    no_args_is_help=True,
)
deploy_app = typer.Typer(
    name="deploy",
    help="Validate and prepare Gemini Enterprise deployment packages offline.",
    no_args_is_help=True,
)
app.add_typer(memory_app, name="memory")
app.add_typer(deploy_app, name="deploy")

_default_controller = AgentCLIController()


def get_controller() -> AgentCLIController:
    """Return the active ``AgentCLIController`` instance (patchable in tests)."""
    return _default_controller


@app.command("run")
def run_command(
    persona: Annotated[
        Persona,
        typer.Option("--persona", help="Active persona: 'patient' or 'dentist'."),
    ] = "patient",
    actor: Annotated[
        str,
        typer.Option("--actor", help="Synthetic actor ID (e.g., pat_maya or doc_nair)."),
    ] = "pat_maya",
    message: Annotated[
        str,
        typer.Option("--message", help="User message to send to the clinic orchestrator."),
    ] = ...,
    provider: Annotated[
        LLMProvider | None,
        typer.Option("--provider", help="LLM provider override: 'replay_stub' or 'gemini'."),
    ] = None,
    session: Annotated[
        str | None,
        typer.Option("--session", help="Optional session ID for multi-turn continuity."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit response as structured JSON."),
    ] = False,
) -> None:
    """Run a single multi-agent conversation turn in keyless or live Gemini mode."""
    code, _ = get_controller().run_turn(
        persona=persona,
        actor=actor,
        message=message,
        provider=provider,
        session_id=session,
        json_output=json_output,
    )
    if code != 0:
        raise typer.Exit(code=code)


@memory_app.command("status")
def memory_status_command(
    backend: Annotated[
        MemoryBackend | None,
        typer.Option("--backend", help="Memory backend override (in_memory|sqlite|vertex_ai)."),
    ] = None,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Optional runtime data directory override."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit memory status as JSON."),
    ] = False,
) -> None:
    """Display configured ADK MemoryService / Vertex AI Memory Bank status."""
    code, _ = get_controller().memory_status(
        backend=backend,
        data_dir=data_dir,
        json_output=json_output,
    )
    if code != 0:
        raise typer.Exit(code=code)


@memory_app.command("seed")
def memory_seed_command(
    backend: Annotated[
        MemoryBackend | None,
        typer.Option("--backend", help="Memory backend override (in_memory|sqlite|vertex_ai)."),
    ] = None,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Optional runtime data directory override."),
    ] = None,
    reset: Annotated[
        bool,
        typer.Option("--reset", help="Reset synthetic SQLite databases before seeding."),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit seed summary as JSON."),
    ] = False,
) -> None:
    """Seed synthetic patient charts and long-term memory records."""
    code, _ = get_controller().memory_seed(
        backend=backend,
        data_dir=data_dir,
        reset=reset,
        json_output=json_output,
    )
    if code != 0:
        raise typer.Exit(code=code)


@memory_app.command("recall")
def memory_recall_command(
    patient: Annotated[
        str,
        typer.Option("--patient", help="Synthetic patient ID (e.g., pat_maya)."),
    ],
    query: Annotated[
        str,
        typer.Option("--query", help="Memory recall query string."),
    ],
    backend: Annotated[
        MemoryBackend | None,
        typer.Option("--backend", help="Memory backend override (in_memory|sqlite|vertex_ai)."),
    ] = None,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Optional runtime data directory override."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit recalled memories as JSON."),
    ] = False,
) -> None:
    """Recall PII-redacted long-term memories for a synthetic patient."""
    code, _ = get_controller().memory_recall(
        patient_id=patient,
        query=query,
        backend=backend,
        data_dir=data_dir,
        json_output=json_output,
    )
    if code != 0:
        raise typer.Exit(code=code)


@app.command("test")
def test_command(
    path: Annotated[
        str | None,
        typer.Option("--path", help="Optional test file or directory path."),
    ] = None,
) -> None:
    """Run the keyless TDD pytest suite."""
    code = get_controller().run_tests(path=path)
    if code != 0:
        raise typer.Exit(code=code)


@app.command("eval")
def eval_command(
    scenario: Annotated[
        str,
        typer.Option("--scenario", help="Scenario ID (E01..E22) or 'all'."),
    ] = "all",
    provider: Annotated[
        LLMProvider,
        typer.Option("--provider", help="LLM provider: 'replay_stub' or 'gemini'."),
    ] = "replay_stub",
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit evaluation result as JSON."),
    ] = False,
) -> None:
    """Run total trajectory evaluations across A2UI flows."""
    code = get_controller().run_eval(
        scenario=scenario,
        provider=provider,
        json_output=json_output,
    )
    if code != 0:
        raise typer.Exit(code=code)


@deploy_app.command("validate")
def deploy_validate_command(
    deploy_dir: Annotated[
        Path,
        typer.Option("--dir", help="Path to Gemini Enterprise deployment directory."),
    ] = Path("deploy/gemini_enterprise"),
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit validation report as JSON."),
    ] = False,
) -> None:
    """Validate Gemini Enterprise manifests, schemas, A2A cards, and scripts offline."""
    code, _ = get_controller().deploy_validate(deploy_dir=deploy_dir, json_output=json_output)
    if code != 0:
        raise typer.Exit(code=code)


@deploy_app.command("prepare")
def deploy_prepare_command(
    deploy_dir: Annotated[
        Path,
        typer.Option("--dir", help="Path to Gemini Enterprise deployment directory."),
    ] = Path("deploy/gemini_enterprise"),
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Optional output path to write bundle manifest JSON."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit prepared bundle manifest as JSON."),
    ] = False,
) -> None:
    """Prepare a deterministic offline dry-run Gemini Enterprise deployment bundle."""
    code, _ = get_controller().deploy_prepare(
        deploy_dir=deploy_dir,
        output_path=output,
        json_output=json_output,
    )
    if code != 0:
        raise typer.Exit(code=code)


@app.command(
    "adk",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    add_help_option=False,
)
def adk_command(ctx: typer.Context) -> None:
    """Pass arguments directly to Google's ADK CLI (``adk``)."""
    code = get_controller().run_adk(list(ctx.args))
    if code != 0:
        raise typer.Exit(code=code)


@app.command("scan")
def scan_command(
    root: Annotated[
        Path,
        typer.Option("--root", help="Repository root directory to scan."),
    ] = Path("."),
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit hygiene scan report as JSON."),
    ] = False,
) -> None:
    """Scan repository for secrets, Google-internal refs, CDT codes, and real PHI."""
    code, _ = get_controller().run_scan(root=root, json_output=json_output)
    if code != 0:
        raise typer.Exit(code=code)


@app.command("lint")
def lint_command(
    root: Annotated[
        Path,
        typer.Option("--root", help="Repository root directory to lint."),
    ] = Path("."),
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit lint report as JSON."),
    ] = False,
) -> None:
    """Run syntax, type-annotation, hygiene, and optional ruff/mypy checks."""
    code, _ = get_controller().run_lint(root=root, json_output=json_output)
    if code != 0:
        raise typer.Exit(code=code)


def main() -> None:
    """Console script entrypoint for ``agent-cli``."""
    app()
