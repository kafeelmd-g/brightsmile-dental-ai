"""Unit tests for Gemini Enterprise deployment validation, packaging, scripts, and CI."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from brightsmile.agents.orchestrator import ClinicConciergeOrchestrator
from brightsmile.config import Settings
from brightsmile.deploy import GeminiEnterprisePackager, GeminiEnterpriseValidator
from brightsmile.models.a2a import AgentCard

REPO_ROOT = Path(__file__).resolve().parents[2]
DEPLOY_DIR = REPO_ROOT / "deploy" / "gemini_enterprise"
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"


def _copy_deploy_dir(tmp_path: Path) -> Path:
    dest = tmp_path / "gemini_enterprise"
    shutil.copytree(DEPLOY_DIR, dest)
    return dest


def test_valid_deploy_manifests_pass_validation() -> None:
    """Repository Gemini Enterprise manifests pass all offline schema & security checks."""
    validator = GeminiEnterpriseValidator(DEPLOY_DIR)
    report = validator.validate_all()

    assert report.valid is True, f"Validation issues: {report.issues}"
    assert report.issues == []
    assert len(report.checked_files) == len(GeminiEnterpriseValidator.REQUIRED_FILES)


def test_a2a_endpoints_match_live_specialist_cards(tmp_path: Path) -> None:
    """a2a_endpoints.json specialist cards match live orchestrator AgentCards verbatim."""
    settings = Settings(
        _env_file=None,
        LLM_PROVIDER="replay_stub",
        BRIGHTSMILE_DATA_DIR=tmp_path / "runtime",
        BRIGHTSMILE_TRACE_FILE=tmp_path / "traces.jsonl",
    )
    orch = ClinicConciergeOrchestrator.from_settings(settings, seed=True, retain_logs=False)
    try:
        live_cards = orch.get_agent_cards()
    finally:
        orch.close()

    endpoints_data = json.loads((DEPLOY_DIR / "a2a_endpoints.json").read_text(encoding="utf-8"))
    declared = {
        entry["agent_id"]: AgentCard.model_validate(entry["agent_card"])
        for entry in endpoints_data["specialists"]
    }

    assert set(declared.keys()) == set(live_cards.keys())
    for agent_id, live_card in live_cards.items():
        assert declared[agent_id].model_dump(mode="json") == live_card.model_dump(mode="json")


def test_packager_generates_deterministic_dry_run_bundle(tmp_path: Path) -> None:
    """GeminiEnterprisePackager produces identical checksums across repeated runs."""
    packager = GeminiEnterprisePackager(DEPLOY_DIR)
    out_file = tmp_path / "bundle_manifest.json"

    bundle_one = packager.prepare_bundle(output_path=out_file)
    bundle_two = packager.prepare_bundle()

    assert bundle_one.dry_run is True
    assert bundle_one.validation_passed is True
    assert bundle_one.model_dump() == bundle_two.model_dump()
    assert len(bundle_one.files) >= len(GeminiEnterpriseValidator.REQUIRED_FILES)
    assert len(bundle_one.agent_inventory) == 5
    assert len(bundle_one.a2a_endpoints) == 4
    assert out_file.is_file()
    parsed = json.loads(out_file.read_text(encoding="utf-8"))
    assert parsed["package_name"] == "brightsmile-dental-ai"


def test_validate_deploy_cli_script_exits_zero() -> None:
    """Standalone validate_deploy.py exits 0 and emits valid JSON when requested."""
    result = subprocess.run(
        [sys.executable, str(DEPLOY_DIR / "validate_deploy.py"), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["valid"] is True
    assert payload["issues"] == []


def test_missing_required_field_fails_json_schema(tmp_path: Path) -> None:
    """Removing a required top-level field from agent_manifest.yaml fails schema check."""
    copied = _copy_deploy_dir(tmp_path)
    manifest_path = copied / "agent_manifest.yaml"
    data = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    del data["runtime"]
    manifest_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    report = GeminiEnterpriseValidator(copied).validate_all()

    assert report.valid is False
    assert any(issue.check == "json_schema" for issue in report.issues)


def test_missing_agent_id_fails_invariant(tmp_path: Path) -> None:
    """Removing a registered agent from agent_manifest.yaml fails validation."""
    copied = _copy_deploy_dir(tmp_path)
    manifest_path = copied / "agent_manifest.yaml"
    data = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    data["agents"] = [a for a in data["agents"] if a["agent_id"] != "followup_care_agent"]
    manifest_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    report = GeminiEnterpriseValidator(copied).validate_all()

    assert report.valid is False
    assert any(issue.check == "agent_inventory" for issue in report.issues)


def test_tampered_memory_pii_redaction_disabled_fails(tmp_path: Path) -> None:
    """Disabling PII redaction in memory_bank_config.yaml fails compliance check."""
    copied = _copy_deploy_dir(tmp_path)
    mem_path = copied / "memory_bank_config.yaml"
    data = yaml.safe_load(mem_path.read_text(encoding="utf-8"))
    data["compliance"]["pii_redaction_enabled"] = False
    mem_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    report = GeminiEnterpriseValidator(copied).validate_all()

    assert report.valid is False
    assert any(issue.check == "memory_compliance" for issue in report.issues)


def test_tampered_telemetry_disabled_fails(tmp_path: Path) -> None:
    """Disabling OpenTelemetry in agent_manifest.yaml fails observability check."""
    copied = _copy_deploy_dir(tmp_path)
    manifest_path = copied / "agent_manifest.yaml"
    data = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    data["observability"]["telemetry_enabled"] = False
    manifest_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    report = GeminiEnterpriseValidator(copied).validate_all()

    assert report.valid is False
    assert any(issue.check == "observability" for issue in report.issues)


def test_overly_broad_iam_role_fails(tmp_path: Path) -> None:
    """Injecting roles/owner into iam_and_auth_policy.yaml fails least-privilege check."""
    copied = _copy_deploy_dir(tmp_path)
    iam_path = copied / "iam_and_auth_policy.yaml"
    data = yaml.safe_load(iam_path.read_text(encoding="utf-8"))
    data["cloud_iam_least_privilege"]["service_accounts"][0]["roles"].append("roles/owner")
    iam_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    report = GeminiEnterpriseValidator(copied).validate_all()

    assert report.valid is False
    assert any(issue.check == "least_privilege_iam" for issue in report.issues)


def test_injected_fake_secret_fails_security_check(tmp_path: Path) -> None:
    """Injecting a hardcoded API key into a manifest fails hygiene check."""
    copied = _copy_deploy_dir(tmp_path)
    manifest_path = copied / "agent_manifest.yaml"
    fake_secret = "AI" + "zaSy" + ("X" * 33)
    manifest_path.write_text(
        manifest_path.read_text(encoding="utf-8") + f"\n# leaked: {fake_secret}\n",
        encoding="utf-8",
    )

    report = GeminiEnterpriseValidator(copied).validate_all()

    assert report.valid is False
    assert any(issue.check == "hygiene:SECRET_API_KEY" for issue in report.issues)


def test_injected_internal_url_fails_hygiene_check(tmp_path: Path) -> None:
    """Injecting an internal domain URL into a manifest fails hygiene check."""
    copied = _copy_deploy_dir(tmp_path)
    manifest_path = copied / "agent_manifest.yaml"
    fake_internal = "https://demo." + "corp." + "google.com/internal"
    manifest_path.write_text(
        manifest_path.read_text(encoding="utf-8") + f"\n# ref: {fake_internal}\n",
        encoding="utf-8",
    )

    report = GeminiEnterpriseValidator(copied).validate_all()

    assert report.valid is False
    assert any(issue.check == "hygiene:GOOGLE_INTERNAL_REF" for issue in report.issues)


def test_invalid_deploy_sh_syntax_fails_bash_n(tmp_path: Path) -> None:
    """Broken bash syntax in deploy.sh fails validation via bash -n."""
    copied = _copy_deploy_dir(tmp_path)
    (copied / "deploy.sh").write_text(
        '#!/usr/bin/env bash\nif [ true; then echo "bad"\n',
        encoding="utf-8",
    )

    report = GeminiEnterpriseValidator(copied).validate_all()

    assert report.valid is False
    assert any(issue.check == "bash_syntax" for issue in report.issues)


def test_packager_raises_on_invalid_deploy_dir(tmp_path: Path) -> None:
    """GeminiEnterprisePackager refuses to build a bundle if validation fails."""
    copied = _copy_deploy_dir(tmp_path)
    (copied / "agent_manifest.yaml").unlink()

    with pytest.raises(ValueError, match="validation failed"):
        GeminiEnterprisePackager(copied).prepare_bundle()


def test_deploy_sh_dry_run_succeeds() -> None:
    """deploy.sh --dry-run (and default no-args) succeeds offline without cloud credentials."""
    result = subprocess.run(
        ["bash", str(DEPLOY_DIR / "deploy.sh"), "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Dry-run complete" in result.stdout


def test_deploy_sh_live_without_env_vars_fails() -> None:
    """deploy.sh --live fails fast when required cloud env vars are missing."""
    clean_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    result = subprocess.run(
        ["bash", str(DEPLOY_DIR / "deploy.sh"), "--live"],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "Missing required environment variables" in result.stderr


def test_ci_workflow_yaml_triggers_keyless_env_and_steps() -> None:
    """GitHub Actions CI workflow defines PR/push triggers, keyless env, and all gates."""
    assert CI_WORKFLOW.is_file()
    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))

    triggers = workflow.get("on") or workflow.get(True)
    assert isinstance(triggers, dict)
    assert "main" in triggers["pull_request"]["branches"]
    assert "main" in triggers["push"]["branches"]

    assert workflow["permissions"]["contents"] == "read"
    assert workflow["env"]["LLM_PROVIDER"] == "replay_stub"
    assert workflow["env"]["BRIGHTSMILE_MEMORY_BACKEND"] == "in_memory"

    all_commands = "\n".join(
        str(step.get("run", ""))
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
    )
    assert "ruff check" in all_commands
    assert "mypy src" in all_commands
    assert "agent-cli lint" in all_commands
    assert "agent-cli scan" in all_commands
    assert "agent-cli deploy validate" in all_commands
    assert "agent-cli test" in all_commands
    assert "agent-cli eval --scenario all --provider replay_stub" in all_commands


def test_tampered_iam_guardrail_booleans_fail_validation(tmp_path: Path) -> None:
    """Disabling IAM guardrail/delegation/HITL booleans fails validation."""
    copied = _copy_deploy_dir(tmp_path)
    iam_path = copied / "iam_and_auth_policy.yaml"
    data = yaml.safe_load(iam_path.read_text(encoding="utf-8"))
    data["guardrails"]["prompt_injection_guard_enabled"] = False
    data["guardrails"]["allergy_safety_guard_enabled"] = False
    data["boundaries"]["orchestrator_to_agent"]["forbid_self_delegation"] = False
    data["boundaries"]["orchestrator_to_agent"]["forbid_cycles"] = False
    data["boundaries"]["user_to_orchestrator"]["hitl_approval"]["single_use"] = False
    iam_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    report = GeminiEnterpriseValidator(copied).validate_all()

    assert report.valid is False
    checks = {issue.check for issue in report.issues}
    assert "guardrails" in checks
    assert "agent_delegation_guard" in checks
    assert "hitl_approval_single_use" in checks


def test_tampered_orchestrator_allowed_targets_fails_validation(tmp_path: Path) -> None:
    """Modifying orchestrator.allowed_targets in agent_manifest.yaml fails validation."""
    copied = _copy_deploy_dir(tmp_path)
    manifest_path = copied / "agent_manifest.yaml"
    data = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    for entry in data["agents"]:
        if entry["agent_id"] == "orchestrator":
            entry["allowed_targets"] = []
    manifest_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    report = GeminiEnterpriseValidator(copied).validate_all()

    assert report.valid is False
    assert any(
        issue.check == "agent_inventory" and "allowed_targets" in issue.message
        for issue in report.issues
    )
