"""Class-based controller implementing all ``agent-cli`` workflows."""

from __future__ import annotations

import ast
import compileall
import importlib
import json
import os
import shutil
import subprocess
import sys
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from brightsmile.agents.orchestrator import ClinicConciergeOrchestrator
from brightsmile.config import Settings
from brightsmile.deploy import GeminiEnterprisePackager, GeminiEnterpriseValidator
from brightsmile.hygiene import SyntheticHygieneScanner
from brightsmile.memory.manager import BrightSmileMemoryManager
from brightsmile.storage.database import ClinicStorageBundle
from brightsmile.storage.seeder import ClinicSeeder

Persona = Literal["patient", "dentist"]
LLMProvider = Literal["replay_stub", "gemini"]
MemoryBackend = Literal["in_memory", "sqlite", "vertex_ai"]

_PERSONA_SCOPES: dict[Persona, list[str]] = {
    "patient": ["patient:read", "patient:book", "patient:quote"],
    "dentist": ["dentist:read", "dentist:approve", "dentist:huddle"],
}


def _default_eval_runner_loader() -> Any:
    return importlib.import_module("evals.runner")


class AgentCLIController:
    """Orchestrates all ``agent-cli`` commands with clean dependency injection."""

    def __init__(
        self,
        *,
        settings_factory: Callable[..., Settings] = Settings,
        console: Console | None = None,
        deploy_validator_factory: Callable[[Path], GeminiEnterpriseValidator] = (
            GeminiEnterpriseValidator
        ),
        deploy_packager_factory: Callable[[Path], GeminiEnterprisePackager] = (
            GeminiEnterprisePackager
        ),
        hygiene_scanner_factory: Callable[[], SyntheticHygieneScanner] = SyntheticHygieneScanner,
        subprocess_runner: Callable[..., subprocess.CompletedProcess[Any]] = subprocess.run,
        eval_runner_loader: Callable[[], Any] = _default_eval_runner_loader,
    ) -> None:
        self._settings_factory = settings_factory
        self._console: Console = console if console is not None else Console()
        self._deploy_validator_factory = deploy_validator_factory
        self._deploy_packager_factory = deploy_packager_factory
        self._hygiene_scanner_factory = hygiene_scanner_factory
        self._subprocess_runner = subprocess_runner
        self._eval_runner_loader = eval_runner_loader

    def _build_settings(
        self,
        *,
        provider: LLMProvider | None = None,
        memory_backend: MemoryBackend | None = None,
        data_dir: Path | None = None,
    ) -> Settings:
        overrides: dict[str, Any] = {}
        if provider is not None:
            overrides["LLM_PROVIDER"] = provider
        if memory_backend is not None:
            overrides["BRIGHTSMILE_MEMORY_BACKEND"] = memory_backend
        if data_dir is not None:
            overrides["BRIGHTSMILE_DATA_DIR"] = data_dir
        return self._settings_factory(**overrides)

    def _emit_json(self, payload: dict[str, Any]) -> None:
        self._console.print(
            json.dumps(payload, indent=2, sort_keys=True),
            soft_wrap=True,
            markup=False,
            highlight=False,
        )

    def run_turn(
        self,
        *,
        persona: Persona,
        actor: str,
        message: str,
        provider: LLMProvider | None = None,
        session_id: str | None = None,
        json_output: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        """Execute a single multi-agent turn via ``ClinicConciergeOrchestrator``."""
        settings = self._build_settings(provider=provider)
        if settings.llm_provider == "gemini" and not settings.resolved_gemini_api_key:
            error_payload: dict[str, Any] = {
                "status": "error",
                "error": "GEMINI_API_KEY is required when LLM_PROVIDER=gemini.",
            }
            if json_output:
                self._emit_json(error_payload)
            else:
                self._console.print(
                    "[bold red]Error:[/bold red] GEMINI_API_KEY is required when "
                    "LLM_PROVIDER=gemini. Set GEMINI_API_KEY or use --provider replay_stub."
                )
            return 1, error_payload

        resolved_session = session_id or f"cli_{uuid.uuid4().hex[:10]}"
        orch = ClinicConciergeOrchestrator.from_settings(settings, seed=True, retain_logs=True)
        try:
            token = orch.security.auth.issue_user_token(
                sub=actor,
                role=persona,
                scopes=_PERSONA_SCOPES[persona],
            )
            response = orch.handle_turn(
                user_token=token,
                message=message,
                session_id=resolved_session,
            )
            payload = response.model_dump(mode="json")
        finally:
            orch.close()

        if json_output:
            self._emit_json(payload)
        else:
            surfaces = [
                frame.createSurface.surfaceId
                for frame in response.a2ui_frames
                if frame.createSurface is not None
            ]
            body = (
                f"[bold]Status:[/bold] {response.status}\n"
                f"[bold]Session:[/bold] {response.session_id}\n"
                f"[bold]Trace ID:[/bold] {response.trace_id}\n"
                f"[bold]Agent Hops:[/bold] {', '.join(response.agent_hops) or 'none'}\n"
                f"[bold]A2UI Surfaces:[/bold] {', '.join(surfaces) or 'none'}\n\n"
                f"{response.text}"
            )
            self._console.print(Panel(body, title=f"BrightSmile ({persona}: {actor})"))

        exit_code = 0 if response.status in {"completed", "input_required", "blocked"} else 1
        return exit_code, payload

    def memory_status(
        self,
        *,
        backend: MemoryBackend | None = None,
        data_dir: Path | None = None,
        json_output: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        """Report configured ADK MemoryService / Vertex AI Memory Bank status."""
        settings = self._build_settings(memory_backend=backend, data_dir=data_dir)
        manager = BrightSmileMemoryManager.from_settings(settings)
        try:
            status = manager.status()
        finally:
            manager.close()

        if json_output:
            self._emit_json(status)
        else:
            table = Table(title="BrightSmile Memory Service Status")
            table.add_column("Key", style="bold cyan")
            table.add_column("Value")
            for key, value in status.items():
                rendered = json.dumps(value) if isinstance(value, dict) else str(value)
                table.add_row(str(key), rendered)
            self._console.print(table)
        return 0, status

    def memory_seed(
        self,
        *,
        backend: MemoryBackend | None = None,
        data_dir: Path | None = None,
        reset: bool = False,
        json_output: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        """Seed synthetic clinic SQLite databases and patient memory profiles."""
        settings = self._build_settings(memory_backend=backend, data_dir=data_dir)
        storage = ClinicStorageBundle(settings.data_dir)
        manager = BrightSmileMemoryManager.from_settings(settings)
        try:
            seed_summary = ClinicSeeder(seed=42).seed_all(storage, reset=reset)
            charts = storage.clinical.list_patient_charts()
            records_seeded = 0
            for chart in charts:
                seeded = manager.seed_patient_profile_sync(chart)
                records_seeded += len(seeded)
            payload: dict[str, Any] = {
                "seed_summary": seed_summary.model_dump(mode="json"),
                "patients_seeded": len(charts),
                "memory_records_seeded": records_seeded,
                "memory_status": manager.status(),
            }
        finally:
            manager.close()
            storage.close()

        if json_output:
            self._emit_json(payload)
        else:
            self._console.print(
                f"[green]Seeded {payload['patients_seeded']} synthetic patient profiles "
                f"({records_seeded} memory records) into backend "
                f"'{payload['memory_status']['backend']}'.[/green]"
            )
        return 0, payload

    def memory_recall(
        self,
        *,
        patient_id: str,
        query: str,
        backend: MemoryBackend | None = None,
        data_dir: Path | None = None,
        json_output: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        """Recall PII-redacted long-term memory records for a synthetic patient."""
        settings = self._build_settings(memory_backend=backend, data_dir=data_dir)
        manager = BrightSmileMemoryManager.from_settings(settings)
        try:
            records = manager.recall_sync(user_id=patient_id, query=query)
            payload: dict[str, Any] = {
                "patient_id": patient_id,
                "query": query,
                "backend": manager.backend_name,
                "count": len(records),
                "records": [record.model_dump(mode="json") for record in records],
            }
        finally:
            manager.close()

        if json_output:
            self._emit_json(payload)
        else:
            table = Table(title=f"Memory Recall ({patient_id})")
            table.add_column("Category", style="cyan")
            table.add_column("Content")
            for record in payload["records"]:
                table.add_row(str(record["category"]), str(record["text"]))
            self._console.print(table)
        return 0, payload

    def run_tests(
        self,
        *,
        path: str | None = None,
        extra_args: list[str] | None = None,
    ) -> int:
        """Execute pytest in keyless deterministic replay mode."""
        targets = [path] if path else ["tests/unit", "tests/integration", "tests/test_hygiene.py"]
        cmd = [sys.executable, "-m", "pytest", *targets, *(extra_args or [])]
        env = dict(os.environ)
        env["LLM_PROVIDER"] = "replay_stub"
        result = self._subprocess_runner(cmd, env=env, check=False)
        return int(result.returncode)

    def run_eval(
        self,
        *,
        scenario: str = "all",
        provider: LLMProvider = "replay_stub",
        json_output: bool = False,
    ) -> int:
        """Execute total trajectory evaluations via ``evals.runner`` when installed."""
        try:
            runner_module = self._eval_runner_loader()
        except ModuleNotFoundError:
            msg = (
                "Evaluation runner (evals.runner) is not installed yet. "
                "Trajectory evaluation scenarios will be enabled in Milestone M5."
            )
            if json_output:
                self._emit_json({"status": "unavailable", "message": msg, "scenario": scenario})
            else:
                self._console.print(f"[yellow]{msg}[/yellow]")
            return 2

        if hasattr(runner_module, "TrajectoryEvalRunner"):
            runner = runner_module.TrajectoryEvalRunner(provider=provider)
            report = runner.run(scenario=scenario)
            passed = bool(getattr(report, "passed", False))
            if json_output:
                payload = (
                    report.model_dump(mode="json")
                    if hasattr(report, "model_dump")
                    else {"passed": passed, "scenario": scenario, "provider": provider}
                )
                self._emit_json(payload)
            else:
                state = "PASS" if passed else "FAIL"
                self._console.print(
                    f"Trajectory Evaluation ({scenario}, provider={provider}): {state}"
                )
            return 0 if passed else 1

        if hasattr(runner_module, "run_evaluations"):
            exit_code = int(runner_module.run_evaluations(scenario=scenario, provider=provider))
            return exit_code

        self._console.print("[red]evals.runner does not expose TrajectoryEvalRunner.[/red]")
        return 1

    def deploy_validate(
        self,
        *,
        deploy_dir: Path = Path("deploy/gemini_enterprise"),
        json_output: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        """Validate Gemini Enterprise manifests, schemas, RBAC, A2A cards, and scripts offline."""
        validator = self._deploy_validator_factory(deploy_dir)
        report = validator.validate_all()
        payload = report.to_dict()

        if json_output:
            self._emit_json(payload)
        else:
            status = (
                "[bold green]PASS[/bold green]" if report.valid else "[bold red]FAIL[/bold red]"
            )
            self._console.print(
                f"Gemini Enterprise Validation: {status} "
                f"({len(report.checked_files)} files checked, {len(report.issues)} issues)"
            )
            for issue in report.issues:
                self._console.print(
                    f"  - [{issue.severity.upper()}] {issue.file} ({issue.check}): {issue.message}"
                )
        return (0 if report.valid else 1), payload

    def deploy_prepare(
        self,
        *,
        deploy_dir: Path = Path("deploy/gemini_enterprise"),
        output_path: Path | None = None,
        json_output: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        """Prepare a deterministic offline dry-run Gemini Enterprise deployment bundle."""
        packager = self._deploy_packager_factory(deploy_dir)
        try:
            bundle = packager.prepare_bundle(output_path=output_path)
        except ValueError as exc:
            error_payload: dict[str, Any] = {"valid": False, "error": str(exc)}
            if json_output:
                self._emit_json(error_payload)
            else:
                self._console.print(f"[bold red]Deploy prepare failed:[/bold red] {exc}")
            return 1, error_payload

        payload = bundle.to_dict()
        if json_output:
            self._emit_json(payload)
        else:
            self._console.print(
                f"[bold green]Prepared offline dry-run bundle[/bold green] for "
                f"{bundle.package_name} v{bundle.version} "
                f"({len(bundle.files)} files, {len(bundle.agent_inventory)} agents)."
            )
            if output_path is not None:
                self._console.print(f"Bundle manifest written to: {output_path}")
        return 0, payload

    def run_adk(self, args: list[str]) -> int:
        """Pass arguments through to Google's ADK CLI (``adk``) with ``.env`` loaded."""
        from dotenv import load_dotenv

        env_path = Path.cwd() / ".env"
        if env_path.is_file():
            load_dotenv(env_path, override=False)
        env = dict(os.environ)
        if env.get("GEMINI_API_KEY") and not env.get("GOOGLE_API_KEY"):
            env["GOOGLE_API_KEY"] = env["GEMINI_API_KEY"]
        elif env.get("GOOGLE_API_KEY") and not env.get("GEMINI_API_KEY"):
            env["GEMINI_API_KEY"] = env["GOOGLE_API_KEY"]

        venv_adk = Path(sys.executable).parent / "adk"
        if venv_adk.is_file():
            cmd = [str(venv_adk), *args]
        else:
            which_adk = shutil.which("adk")
            if which_adk is not None:
                cmd = [which_adk, *args]
            else:
                cmd = [
                    sys.executable,
                    "-c",
                    "import sys; from google.adk.cli import main; sys.exit(main())",
                    *args,
                ]
        result = self._subprocess_runner(cmd, env=env, check=False)
        return int(result.returncode)

    def run_scan(
        self,
        *,
        root: Path = Path("."),
        json_output: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        """Run the synthetic hygiene, secret, and internal-reference scanner."""
        scanner = self._hygiene_scanner_factory()
        report = scanner.scan_directory(root)
        payload = report.to_dict()

        if json_output:
            self._emit_json(payload)
        else:
            status = (
                "[bold green]PASS[/bold green]" if report.passed else "[bold red]FAIL[/bold red]"
            )
            self._console.print(
                f"Synthetic Hygiene Scan: {status} "
                f"({report.files_scanned} files scanned, {len(report.findings)} findings)"
            )
            for finding in report.findings:
                self._console.print(
                    f"  - [{finding.rule_id}] {finding.file_path}:{finding.line_number} "
                    f"— {finding.message}"
                )
        return (0 if report.passed else 1), payload

    def _check_public_type_annotations(self, src_dir: Path) -> list[str]:
        issues: list[str] = []
        if not src_dir.is_dir():
            return issues
        for py_file in sorted(src_dir.rglob("*.py")):
            try:
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            except (OSError, SyntaxError) as exc:
                issues.append(f"{py_file.as_posix()}: syntax error ({exc})")
                continue

            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.name.startswith("_") and node.name != "__init__":
                        continue
                    if node.returns is None:
                        issues.append(
                            f"{py_file.as_posix()}:{node.lineno} '{node.name}' missing return type"
                        )
                    all_args = [
                        *node.args.posonlyargs,
                        *node.args.args,
                        *node.args.kwonlyargs,
                    ]
                    for arg in all_args:
                        if arg.arg in {"self", "cls"}:
                            continue
                        if arg.annotation is None:
                            issues.append(
                                f"{py_file.as_posix()}:{node.lineno} '{node.name}' "
                                f"param '{arg.arg}' missing type annotation"
                            )
        return issues

    def run_lint(
        self,
        *,
        root: Path = Path("."),
        json_output: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        """Run static syntax, type-annotation, hygiene, and optional ruff/mypy checks."""
        resolved_root = Path(root).resolve()
        checks: dict[str, Any] = {}
        overall_ok = True

        # 1. Bytecode syntax compilation check
        compile_ok = True
        for subdir in ("src", "tests", "deploy"):
            target = resolved_root / subdir
            if target.is_dir():
                ok = compileall.compile_dir(str(target), quiet=2, force=False)
                if not ok:
                    compile_ok = False
        checks["compileall"] = {"passed": compile_ok}
        if not compile_ok:
            overall_ok = False

        # 2. Public function type-annotation AST check
        annotation_issues = self._check_public_type_annotations(
            resolved_root / "src" / "brightsmile"
        )
        checks["type_annotations"] = {
            "passed": len(annotation_issues) == 0,
            "issues": annotation_issues,
        }
        if annotation_issues:
            overall_ok = False

        # 3. Synthetic hygiene scan
        hygiene_report = self._hygiene_scanner_factory().scan_directory(resolved_root)
        checks["hygiene"] = {
            "passed": hygiene_report.passed,
            "files_scanned": hygiene_report.files_scanned,
            "findings_count": len(hygiene_report.findings),
        }
        if not hygiene_report.passed:
            overall_ok = False

        # 4. Optional external ruff and mypy when available in active venv or on PATH
        for tool_name, args in (
            ("ruff", ["check", "src", "tests"]),
            ("mypy", ["src"]),
        ):
            venv_tool = Path(sys.executable).parent / tool_name
            tool_bin = str(venv_tool) if venv_tool.is_file() else shutil.which(tool_name)
            if tool_bin is None:
                checks[tool_name] = {"passed": True, "skipped": True, "reason": "not installed"}
            else:
                proc = self._subprocess_runner(
                    [tool_bin, *args],
                    cwd=str(resolved_root),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                tool_ok = proc.returncode == 0
                checks[tool_name] = {
                    "passed": tool_ok,
                    "skipped": False,
                    "returncode": proc.returncode,
                }
                if not tool_ok:
                    overall_ok = False

        payload: dict[str, Any] = {
            "passed": overall_ok,
            "root": str(resolved_root),
            "checks": checks,
        }

        if json_output:
            self._emit_json(payload)
        else:
            status = "[bold green]PASS[/bold green]" if overall_ok else "[bold red]FAIL[/bold red]"
            self._console.print(f"BrightSmile Lint & Static Checks: {status}")
            for name, detail in checks.items():
                if detail.get("skipped"):
                    self._console.print(f"  - {name}: SKIPPED ({detail.get('reason')})")
                else:
                    label = "PASS" if detail["passed"] else "FAIL"
                    self._console.print(f"  - {name}: {label}")
            for issue in annotation_issues[:10]:
                self._console.print(f"    * {issue}")

        return (0 if overall_ok else 1), payload
