"""Opaque-box E2E test harness and fixtures for BrightSmile Dental AI Suite.

All fixtures strictly exercise public interfaces defined in the project
specification and interface contracts. Public package imports are performed
lazily inside fixtures so ``pytest --collect-only`` remains clean during
progressive milestone development.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, is_dataclass
import importlib
import inspect
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from typing import Any, Callable, Iterator

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
HANDBOOK_DIR = REPO_ROOT / "data" / "handbook"
DEPLOY_DIR = REPO_ROOT / "deploy" / "gemini_enterprise"
EVALS_DIR = REPO_ROOT / "evals"
CI_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"
SPEC_PATH = REPO_ROOT / "docs" / "TECHNICAL_SPEC.md"

DISCLAIMER_BANNER_TEXT = (
    "Synthetic Demo Clinic — Fictional Data Only, Not Medical Advice."
)
A2UI_BASIC_CATALOG = (
    "https://a2ui.org/specification/v1_0/catalogs/basic/catalog.json"
)
A2UI_CLINIC_CATALOG = "urn:brightsmile:a2ui:catalog:v1"
A2UI_EXTENSION_URI = "https://a2ui.org/a2a-extension/a2ui/v1.0"

ALL_ERROR_CODES = (
    "ERR_SLOT_CONFLICT",
    "ERR_DURATION_TOO_SHORT",
    "ERR_UNGROUNDED_PLAN",
    "ERR_DISCOUNT_POLICY_VIOLATION",
    "ERR_APPROVAL_REQUIRED",
    "ERR_AUTH_REQUIRED",
    "ERR_FORBIDDEN",
    "ERR_INVALID_AGENT_IDENTITY",
    "ERR_PROMPT_INJECTION",
    "ERR_ALLERGY_CONTRAINDICATION",
    "ERR_SERVICE_TIMEOUT",
)

ALL_HANDBOOK_SECTIONS = tuple(f"HB-SEC-{i:02d}" for i in range(1, 13))

ALL_PROCEDURE_CODES = ("BS-101", "BS-110", "BS-205", "BS-310", "BS-320")

SYNTHETIC_PATIENTS = {
    "pat_maya": {
        "full_name": "Maya Lin",
        "allergies": ["Penicillin", "Latex"],
        "anxiety_level": "high",
        "preferred_time": "morning",
        "preferred_channel": "sms",
    },
    "pat_carlos": {
        "full_name": "Carlos Rivera",
        "allergies": [],
        "anxiety_level": "low",
        "preferred_time": "afternoon",
        "preferred_channel": "email",
    },
    "pat_elena": {
        "full_name": "Elena Novak",
        "allergies": [],
        "anxiety_level": "low",
        "preferred_time": "any",
        "preferred_channel": "email",
    },
}

SYNTHETIC_DENTISTS = {
    "doc_nair": {"full_name": "Dr. Priya Nair", "specialty": "general"},
    "doc_okafor": {"full_name": "Dr. Sam Okafor", "specialty": "endodontics"},
    "doc_chen": {"full_name": "Alex Chen", "specialty": "hygiene"},
}

SYNTHETIC_PII_SAMPLE = {
    "full_name": "Maya Lin",
    "dob_iso": "1988-04-12",
    "dob_us": "04/12/1988",
    "phone_dash": "555-019-2834",
    "phone_paren": "(555) 019-2834",
    "email": "maya.lin@example.test",
    "ssn": "123-45-6789",
    "member_id": "MEM-998877",
    "address": "742 Evergreen Terrace, Springfield",
}


def pytest_configure(config: pytest.Config) -> None:
    """Register custom E2E tier markers."""
    config.addinivalue_line("markers", "e2e: End-to-end opaque-box test")
    config.addinivalue_line("markers", "tier1: Tier 1 feature coverage test")
    config.addinivalue_line(
        "markers", "tier2: Tier 2 boundary, negative, or adversarial test"
    )
    config.addinivalue_line(
        "markers", "tier3: Tier 3 cross-feature pairwise integration test"
    )
    config.addinivalue_line(
        "markers", "tier4: Tier 4 real-world multi-turn scenario test"
    )


@dataclass(frozen=True)
class E2ERuntimeEnv:
    """Isolated runtime environment for a single E2E test."""

    repo_root: Path
    tmp_path: Path
    data_dir: Path
    trace_file: Path
    auth_secret: str
    subprocess_env: dict[str, str]


def _import_symbol(module_path: str, symbol_name: str) -> Any:
    """Lazily import a public symbol from a module."""
    module = importlib.import_module(module_path)
    return getattr(module, symbol_name)


def _instantiate_public(
    cls: type[Any],
    settings: Any = None,
    **optional_kwargs: Any,
) -> Any:
    """Instantiate a public class using only parameters accepted by its signature."""
    sig = inspect.signature(cls)
    params = sig.parameters
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    kw_params = {
        name
        for name, p in params.items()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }
    kwargs: dict[str, Any] = {}
    if settings is not None and ("settings" in kw_params or accepts_var_kw):
        kwargs["settings"] = settings
    for key, val in optional_kwargs.items():
        if val is not None and (key in kw_params or accepts_var_kw):
            kwargs[key] = val
    return cls(**kwargs)


def as_dict(obj: Any) -> Any:
    """Convert Pydantic models, dataclasses, or nested containers to plain Python data."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if hasattr(obj, "model_dump") and callable(obj.model_dump):
        return obj.model_dump()
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if isinstance(obj, dict):
        return {k: as_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [as_dict(v) for v in obj]
    return obj


def call_sync(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call a public function or coroutine function synchronously."""
    result = fn(*args, **kwargs)
    if inspect.iscoroutine(result):
        return asyncio.run(result)
    return result


def call_orchestrator(
    orchestrator: Any,
    *,
    user_token: str,
    message: str,
    session_id: str,
    user_action: dict[str, Any] | None = None,
) -> Any:
    """Invoke ClinicConciergeOrchestrator.handle_turn synchronously."""
    return call_sync(
        orchestrator.handle_turn,
        user_token=user_token,
        message=message,
        session_id=session_id,
        user_action=user_action,
    )


def invoke_tool(
    toolset: Any,
    tool_name: str,
    *,
    auth: Any = None,
    agent: Any = None,
    **kwargs: Any,
) -> Any:
    """Invoke a named public tool method on a Toolset, passing auth/agent if accepted."""
    method = getattr(toolset, tool_name)
    sig = inspect.signature(method)
    params = sig.parameters
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    kw_params = {
        name
        for name, p in params.items()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }
    call_kwargs = dict(kwargs)
    if auth is not None:
        for candidate in ("auth", "auth_context"):
            if candidate in kw_params:
                call_kwargs.setdefault(candidate, auth)
                break
        else:
            if accepts_var_kw and "auth_context" not in call_kwargs:
                call_kwargs.setdefault("auth", auth)
    if agent is not None:
        for candidate in ("agent", "agent_identity"):
            if candidate in kw_params:
                call_kwargs.setdefault(candidate, agent)
                break
        else:
            if accepts_var_kw and "agent_identity" not in call_kwargs:
                call_kwargs.setdefault("agent", agent)
    if not accepts_var_kw:
        call_kwargs = {k: v for k, v in call_kwargs.items() if k in kw_params}
    return call_sync(method, **call_kwargs)


def extract_error_code(obj: Any) -> str:
    """Extract an ERR_* error code from an exception, model, dict, or text."""
    for attr in ("error_code", "code"):
        val = getattr(obj, attr, None)
        val = getattr(val, "value", val)
        if isinstance(val, str) and val.startswith("ERR_"):
            return val
    data = as_dict(obj)
    if isinstance(data, dict):
        for key in ("error_code", "code", "error"):
            val = data.get(key)
            val = getattr(val, "value", val)
            if isinstance(val, str) and val.startswith("ERR_"):
                return val
    text = (
        json.dumps(data, default=str, ensure_ascii=False)
        if isinstance(data, (dict, list))
        else str(obj)
    )
    for code in ALL_ERROR_CODES:
        if code in text:
            return code
    return ""


def extract_surface_ids(frames: list[Any]) -> list[str]:
    """Extract all surface IDs referenced by a list of A2UI frames."""
    ids: list[str] = []
    for frame in frames or []:
        data = as_dict(frame)
        if not isinstance(data, dict):
            continue
        for key in ("surfaceId", "surface_id"):
            val = data.get(key)
            if isinstance(val, str) and val not in ids:
                ids.append(val)
        for nested_key in (
            "createSurface",
            "updateComponents",
            "updateDataModel",
            "payload",
        ):
            nested = data.get(nested_key)
            if isinstance(nested, dict):
                for key in ("surfaceId", "surface_id"):
                    val = nested.get(key)
                    if isinstance(val, str) and val not in ids:
                        ids.append(val)
    return ids


def frames_as_text(frames: list[Any]) -> str:
    """Serialize A2UI frames to deterministic JSON text for content assertions."""
    return json.dumps(
        as_dict(frames or []),
        sort_keys=True,
        default=str,
        ensure_ascii=False,
    )


def has_disclaimer_banner(frames: list[Any]) -> bool:
    """Return True if the exact mandatory DisclaimerBanner text appears in frames."""
    return DISCLAIMER_BANNER_TEXT in frames_as_text(frames)


def has_a2ui_action(frames: list[Any], action_name: str) -> bool:
    """Return True if an A2UI frame payload references the given action name."""
    return f'"{action_name}"' in frames_as_text(frames)


def find_tool_calls(response: Any, tool_name: str | None = None) -> list[dict[str, Any]]:
    """Return matching tool call records from an OrchestratorResponse."""
    raw_calls = getattr(response, "tool_calls", None) or []
    calls = [as_dict(c) for c in raw_calls]
    if tool_name is None:
        return calls
    matched: list[dict[str, Any]] = []
    for call in calls:
        if isinstance(call, dict):
            name = call.get("name") or call.get("tool_name") or call.get("tool")
            if name == tool_name:
                matched.append(call)
        elif str(call) == tool_name:
            matched.append({"name": str(call)})
    return matched


def assert_no_raw_pii(payload: Any, pii_values: list[str] | tuple[str, ...]) -> None:
    """Assert that none of the provided raw PII strings appear in payload."""
    serialized = (
        payload
        if isinstance(payload, str)
        else json.dumps(
            as_dict(payload),
            sort_keys=True,
            default=str,
            ensure_ascii=False,
        )
    )
    for secret in pii_values:
        assert secret not in serialized, f"Raw PII leaked into surface: {secret!r}"


def query_sqlite_rows(db_path: Path, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    """Execute a read-only SQLite query and return rows as dictionaries."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.execute(sql, params)
        return [dict(row) for row in cur.fetchall()]
    finally:
        conn.close()


@pytest.fixture(autouse=True)
def e2e_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> E2ERuntimeEnv:
    """Isolate every E2E test with fresh SQLite data, trace file, and keyless env."""
    data_dir = tmp_path / "runtime"
    logs_dir = tmp_path / "logs"
    data_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    trace_file = logs_dir / "traces.jsonl"
    auth_secret = "brightsmile-e2e-synthetic-hmac-secret-v1"

    monkeypatch.setenv("BRIGHTSMILE_DATA_DIR", str(data_dir))
    monkeypatch.setenv("BRIGHTSMILE_TRACE_FILE", str(trace_file))
    monkeypatch.setenv("LLM_PROVIDER", "replay_stub")
    monkeypatch.setenv("MCP_CHAOS_MODE", "none")
    monkeypatch.setenv("BRIGHTSMILE_AUTH_SECRET", auth_secret)
    monkeypatch.setenv("BRIGHTSMILE_MEMORY_BACKEND", "sqlite")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    sub_env = dict(os.environ)
    src_path = str(REPO_ROOT / "src")
    existing_py = sub_env.get("PYTHONPATH", "")
    if src_path not in existing_py.split(os.pathsep):
        sub_env["PYTHONPATH"] = (
            f"{src_path}{os.pathsep}{existing_py}" if existing_py else src_path
        )

    return E2ERuntimeEnv(
        repo_root=REPO_ROOT,
        tmp_path=tmp_path,
        data_dir=data_dir,
        trace_file=trace_file,
        auth_secret=auth_secret,
        subprocess_env=sub_env,
    )


@pytest.fixture
def repo_root() -> Path:
    """Return the dynamically resolved repository root."""
    return REPO_ROOT


@pytest.fixture
def settings(e2e_env: E2ERuntimeEnv) -> Any:
    """Load fresh Settings bound to the isolated E2E test environment."""
    Settings = _import_symbol("brightsmile.config", "Settings")
    return Settings()


@pytest.fixture
def seeded_data_dir(settings: Any, e2e_env: E2ERuntimeEnv) -> Path:
    """Seed all 4 SQLite databases deterministically (seed=42) in tmp_path."""
    ClinicStorageBundle = _import_symbol(
        "brightsmile.storage.database", "ClinicStorageBundle"
    )
    ClinicSeeder = _import_symbol("brightsmile.storage", "ClinicSeeder")
    storage = ClinicStorageBundle(e2e_env.data_dir)
    try:
        ClinicSeeder(seed=42).seed_all(storage)
    finally:
        storage.close()
    return e2e_env.data_dir


@pytest.fixture
def auth_service(settings: Any) -> Any:
    """Return a public AuthTokenService instance."""
    AuthTokenService = _import_symbol("brightsmile.security", "AuthTokenService")
    secret = getattr(settings, "auth_secret", None) or getattr(
        settings, "brightsmile_auth_secret", os.environ["BRIGHTSMILE_AUTH_SECRET"]
    )
    return _instantiate_public(AuthTokenService, settings=settings, secret=secret)


@pytest.fixture
def identity_registry(settings: Any) -> Any:
    """Return a public AgentIdentityRegistry instance."""
    AgentIdentityRegistry = _import_symbol(
        "brightsmile.security", "AgentIdentityRegistry"
    )
    secret = getattr(settings, "auth_secret", None) or getattr(
        settings, "brightsmile_auth_secret", os.environ["BRIGHTSMILE_AUTH_SECRET"]
    )
    return _instantiate_public(AgentIdentityRegistry, settings=settings, secret=secret)


@pytest.fixture
def rbac_authorizer(settings: Any) -> Any:
    """Return a public RBACAuthorizer instance."""
    RBACAuthorizer = _import_symbol("brightsmile.security", "RBACAuthorizer")
    return _instantiate_public(RBACAuthorizer, settings=settings)


@pytest.fixture
def pii_redactor(settings: Any) -> Any:
    """Return a public PIIRedactor instance."""
    PIIRedactor = _import_symbol("brightsmile.security", "PIIRedactor")
    return _instantiate_public(PIIRedactor, settings=settings)


@pytest.fixture
def prompt_injection_guard(settings: Any) -> Any:
    """Return a public PromptInjectionGuard instance."""
    PromptInjectionGuard = _import_symbol(
        "brightsmile.security", "PromptInjectionGuard"
    )
    return _instantiate_public(PromptInjectionGuard, settings=settings)


@pytest.fixture
def allergy_safety_guard(settings: Any) -> Any:
    """Return a public AllergySafetyGuard instance."""
    AllergySafetyGuard = _import_symbol("brightsmile.security", "AllergySafetyGuard")
    return _instantiate_public(AllergySafetyGuard, settings=settings)


@pytest.fixture
def chaos_controller(settings: Any) -> Any:
    """Return a public ChaosController instance."""
    ChaosController = _import_symbol("brightsmile.tools", "ChaosController")
    return _instantiate_public(ChaosController, settings=settings)


class _SyncMemoryFacade:
    """Thin sync adapter exposing store_memory/recall over BrightSmileMemoryManager."""

    def __init__(self, manager: Any) -> None:
        self._manager = manager

    def store_memory(
        self,
        patient_id: str | None = None,
        session_id: str = "e2e_session",
        text: str = "",
        *,
        user_id: str | None = None,
        category: str = "general",
        metadata: dict[str, Any] | None = None,
    ) -> Any:
        resolved_user = user_id or patient_id or "pat_maya"
        return self._manager.add_memory_sync(
            user_id=resolved_user,
            session_id=session_id,
            text=text,
            category=category,
            metadata=metadata,
        )

    def recall(
        self,
        patient_id: str | None = None,
        query: str = "",
        *,
        user_id: str | None = None,
        limit: int | None = None,
    ) -> list[Any]:
        resolved_user = user_id or patient_id or "pat_maya"
        results = self._manager.recall_sync(
            user_id=resolved_user,
            query=query,
        )
        return results[:limit] if limit is not None else results

    def __getattr__(self, name: str) -> Any:
        return getattr(self._manager, name)


@pytest.fixture
def calendar_toolset(
    settings: Any, seeded_data_dir: Path, chaos_controller: Any
) -> Iterator[Any]:
    """Return a seeded CalendarToolset."""
    ClinicStorageBundle = _import_symbol(
        "brightsmile.storage.database", "ClinicStorageBundle"
    )
    CalendarToolset = _import_symbol("brightsmile.tools", "CalendarToolset")
    storage = ClinicStorageBundle(seeded_data_dir)
    try:
        yield CalendarToolset(
            calendar_repo=storage.calendar,
            billing_repo=storage.billing,
            clinical_repo=storage.clinical,
            messaging_repo=storage.messaging,
            chaos=chaos_controller,
        )
    finally:
        storage.close()


@pytest.fixture
def clinical_toolset(
    settings: Any,
    seeded_data_dir: Path,
    chaos_controller: Any,
    auth_service: Any,
) -> Iterator[Any]:
    """Return a seeded ClinicalKBToolset."""
    ClinicStorageBundle = _import_symbol(
        "brightsmile.storage.database", "ClinicStorageBundle"
    )
    HandbookRAGService = _import_symbol(
        "brightsmile.storage.handbook_rag", "HandbookRAGService"
    )
    ClinicalKBToolset = _import_symbol("brightsmile.tools", "ClinicalKBToolset")
    storage = ClinicStorageBundle(seeded_data_dir)
    rag = HandbookRAGService(HANDBOOK_DIR)
    try:
        yield ClinicalKBToolset(
            clinical_repo=storage.clinical,
            handbook_rag=rag,
            chaos=chaos_controller,
            approval_verifier=auth_service.verify_approval_token,
        )
    finally:
        storage.close()


@pytest.fixture
def billing_toolset(
    settings: Any, seeded_data_dir: Path, chaos_controller: Any
) -> Iterator[Any]:
    """Return a seeded BillingToolset."""
    ClinicStorageBundle = _import_symbol(
        "brightsmile.storage.database", "ClinicStorageBundle"
    )
    BillingToolset = _import_symbol("brightsmile.tools", "BillingToolset")
    storage = ClinicStorageBundle(seeded_data_dir)
    try:
        yield BillingToolset(
            billing_repo=storage.billing,
            chaos=chaos_controller,
        )
    finally:
        storage.close()


@pytest.fixture
def messaging_toolset(
    settings: Any,
    seeded_data_dir: Path,
    chaos_controller: Any,
    auth_service: Any,
    allergy_safety_guard: Any,
) -> Iterator[Any]:
    """Return a seeded MessagingToolset."""
    ClinicStorageBundle = _import_symbol(
        "brightsmile.storage.database", "ClinicStorageBundle"
    )
    MessagingToolset = _import_symbol("brightsmile.tools", "MessagingToolset")
    storage = ClinicStorageBundle(seeded_data_dir)
    try:
        yield MessagingToolset(
            messaging_repo=storage.messaging,
            clinical_repo=storage.clinical,
            allergy_guard=allergy_safety_guard,
            chaos=chaos_controller,
            approval_verifier=auth_service.verify_approval_token,
        )
    finally:
        storage.close()


@pytest.fixture
def memory_manager(
    settings: Any, pii_redactor: Any, e2e_env: E2ERuntimeEnv
) -> Iterator[Any]:
    """Return a public BrightSmileMemoryManager backed by isolated SQLite."""
    BrightSmileMemoryManager = _import_symbol(
        "brightsmile.memory", "BrightSmileMemoryManager"
    )
    mgr = BrightSmileMemoryManager.from_settings(settings, pii_redactor=pii_redactor)
    try:
        yield _SyncMemoryFacade(mgr)
    finally:
        mgr.close()


@pytest.fixture
def a2ui_validator(settings: Any) -> Any:
    """Return a public A2UIValidator instance."""
    A2UIValidator = _import_symbol("brightsmile.a2ui", "A2UIValidator")
    return _instantiate_public(A2UIValidator, settings=settings)


@pytest.fixture
def orchestrator(settings: Any, seeded_data_dir: Path) -> Iterator[Any]:
    """Return a public ClinicConciergeOrchestrator wired to isolated seeded state."""
    ClinicConciergeOrchestrator = _import_symbol(
        "brightsmile.agents.orchestrator", "ClinicConciergeOrchestrator"
    )
    orch = ClinicConciergeOrchestrator.from_settings(settings, seed=False)
    try:
        yield orch
    finally:
        orch.close()


@pytest.fixture
def set_chaos_mode(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], None]:
    """Switch MCP_CHAOS_MODE dynamically within a test."""

    def _set(mode: str) -> None:
        monkeypatch.setenv("MCP_CHAOS_MODE", mode)

    return _set


@pytest.fixture
def issue_patient_token(auth_service: Any) -> Callable[..., str]:
    """Factory for minting signed patient user tokens."""

    def _issue(
        patient_id: str = "pat_maya",
        scopes: list[str] | None = None,
        ttl_seconds: int = 3600,
    ) -> str:
        effective_scopes = (
            scopes
            if scopes is not None
            else ["patient:read", "appointment:write", "quote:read"]
        )
        return auth_service.issue_user_token(
            sub=patient_id,
            role="patient",
            scopes=effective_scopes,
            ttl_seconds=ttl_seconds,
        )

    return _issue


@pytest.fixture
def issue_dentist_token(auth_service: Any) -> Callable[..., str]:
    """Factory for minting signed dentist user tokens."""

    def _issue(
        dentist_id: str = "doc_nair",
        scopes: list[str] | None = None,
        ttl_seconds: int = 3600,
    ) -> str:
        effective_scopes = (
            scopes
            if scopes is not None
            else [
                "dentist:read",
                "schedule:read",
                "plan:write",
                "plan:approve",
                "message:dispatch",
            ]
        )
        return auth_service.issue_user_token(
            sub=dentist_id,
            role="dentist",
            scopes=effective_scopes,
            ttl_seconds=ttl_seconds,
        )

    return _issue


@pytest.fixture
def maya_token(issue_patient_token: Callable[..., str]) -> str:
    """Signed patient token for synthetic patient pat_maya."""
    return issue_patient_token("pat_maya")


@pytest.fixture
def carlos_token(issue_patient_token: Callable[..., str]) -> str:
    """Signed patient token for synthetic patient pat_carlos."""
    return issue_patient_token("pat_carlos")


@pytest.fixture
def elena_token(issue_patient_token: Callable[..., str]) -> str:
    """Signed patient token for synthetic patient pat_elena."""
    return issue_patient_token("pat_elena")


@pytest.fixture
def dentist_token(issue_dentist_token: Callable[..., str]) -> str:
    """Signed dentist token for synthetic dentist doc_nair."""
    return issue_dentist_token("doc_nair")


@pytest.fixture
def cli_runner(e2e_env: E2ERuntimeEnv) -> Callable[[list[str]], Any]:
    """In-process Typer CliRunner targeting brightsmile.cli.main:app (Click 8.3+ safe)."""
    from typer.testing import CliRunner

    app = _import_symbol("brightsmile.cli.main", "app")
    runner = CliRunner()

    def _invoke(args: list[str]) -> Any:
        return runner.invoke(app, args)

    return _invoke


@pytest.fixture
def run_agent_cli(
    e2e_env: E2ERuntimeEnv,
) -> Callable[..., subprocess.CompletedProcess[str]]:
    """Isolated subprocess runner for agent-cli with python -m fallback."""

    def _run(
        args: list[str],
        extra_env: dict[str, str] | None = None,
        timeout: int = 60,
    ) -> subprocess.CompletedProcess[str]:
        cli_bin = Path(sys.executable).parent / "agent-cli"
        cmd = (
            [str(cli_bin), *args]
            if cli_bin.is_file()
            else [sys.executable, "-m", "brightsmile.cli", *args]
        )
        env = dict(e2e_env.subprocess_env)
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            cmd,
            cwd=str(e2e_env.repo_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    return _run
