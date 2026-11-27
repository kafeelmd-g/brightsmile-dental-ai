"""Offline validator for Gemini Enterprise deployment manifests and scripts."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, ClassVar, Literal

import jsonschema
import yaml
from pydantic import BaseModel, Field, ValidationError

from brightsmile.hygiene import SyntheticHygieneScanner
from brightsmile.models.a2a import A2A_A2UI_EXTENSION_URI, AgentCard
from brightsmile.security.identity import DEFAULT_AGENT_SPECS, AgentIdentityRegistry
from brightsmile.security.rbac import TOOL_ACL_MATRIX


class ValidationIssue(BaseModel):
    """Single validation finding reported by ``GeminiEnterpriseValidator``."""

    severity: Literal["error", "warning"] = "error"
    file: str
    check: str
    message: str


class DeployValidationReport(BaseModel):
    """Aggregate offline validation report for a Gemini Enterprise deploy directory."""

    valid: bool
    deploy_dir: str
    checked_files: list[str] = Field(default_factory=list)
    issues: list[ValidationIssue] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to a JSON-compatible dictionary."""
        return self.model_dump(mode="json")


class GeminiEnterpriseValidator:
    """Validates Gemini Enterprise YAML/JSON manifests, schemas, RBAC, A2A cards, and scripts."""

    REQUIRED_FILES: tuple[str, ...] = (
        "agent_manifest.yaml",
        "memory_bank_config.yaml",
        "iam_and_auth_policy.yaml",
        "a2a_endpoints.json",
        "schemas/agent_manifest.schema.json",
        "schemas/memory_bank_config.schema.json",
        "schemas/iam_and_auth_policy.schema.json",
        "validate_deploy.py",
        "deploy.sh",
    )

    EXPECTED_SPECIALIST_CARDS: ClassVar[dict[str, str]] = {
        "scheduling_agent": "scheduling-a2a",
        "clinical_planner_agent": "clinical-planner-a2a",
        "insurance_quote_agent": "insurance-quote-a2a",
        "followup_care_agent": "followup-care-a2a",
    }

    UI_SPECIALIST_CARDS: frozenset[str] = frozenset(
        {"scheduling-a2a", "clinical-planner-a2a", "insurance-quote-a2a"}
    )

    FORBIDDEN_IAM_ROLES: frozenset[str] = frozenset(
        {"roles/owner", "roles/editor", "owner", "editor", "*"}
    )

    def __init__(self, deploy_dir: Path | str = Path("deploy/gemini_enterprise")) -> None:
        self._deploy_dir: Path = Path(deploy_dir)
        self._hygiene_scanner = SyntheticHygieneScanner()

    @property
    def deploy_dir(self) -> Path:
        """Return the configured deployment directory path."""
        return self._deploy_dir

    def _load_yaml(self, rel_path: str, issues: list[ValidationIssue]) -> dict[str, Any] | None:
        file_path = self._deploy_dir / rel_path
        if not file_path.is_file():
            return None
        try:
            loaded = yaml.safe_load(file_path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            issues.append(
                ValidationIssue(
                    file=rel_path,
                    check="yaml_parse",
                    message=f"Failed to parse YAML: {exc}",
                )
            )
            return None
        if not isinstance(loaded, dict):
            issues.append(
                ValidationIssue(
                    file=rel_path,
                    check="yaml_parse",
                    message="Top-level YAML document must be a mapping.",
                )
            )
            return None
        return loaded

    def _load_json(self, rel_path: str, issues: list[ValidationIssue]) -> dict[str, Any] | None:
        file_path = self._deploy_dir / rel_path
        if not file_path.is_file():
            return None
        try:
            loaded = json.loads(file_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            issues.append(
                ValidationIssue(
                    file=rel_path,
                    check="json_parse",
                    message=f"Failed to parse JSON: {exc}",
                )
            )
            return None
        if not isinstance(loaded, dict):
            issues.append(
                ValidationIssue(
                    file=rel_path,
                    check="json_parse",
                    message="Top-level JSON document must be an object.",
                )
            )
            return None
        return loaded

    def _validate_against_schema(
        self,
        data: dict[str, Any],
        schema: dict[str, Any],
        rel_path: str,
        issues: list[ValidationIssue],
    ) -> None:
        validator = jsonschema.Draft202012Validator(schema)
        for error in sorted(validator.iter_errors(data), key=lambda err: list(err.path)):
            path_str = ".".join(str(part) for part in error.path) or "<root>"
            issues.append(
                ValidationIssue(
                    file=rel_path,
                    check="json_schema",
                    message=f"Schema violation at '{path_str}': {error.message}",
                )
            )

    def _validate_agent_manifest_invariants(
        self, manifest: dict[str, Any], issues: list[ValidationIssue]
    ) -> None:
        rel_path = "agent_manifest.yaml"
        agents = manifest.get("agents", [])
        if isinstance(agents, list):
            agent_map: dict[str, dict[str, Any]] = {
                str(entry["agent_id"]): entry
                for entry in agents
                if isinstance(entry, dict) and "agent_id" in entry
            }
            for agent_id, spec in DEFAULT_AGENT_SPECS.items():
                entry = agent_map.get(agent_id)
                if entry is None:
                    issues.append(
                        ValidationIssue(
                            file=rel_path,
                            check="agent_inventory",
                            message=f"Missing required agent_id '{agent_id}'.",
                        )
                    )
                    continue
                if entry.get("agent_urn") != spec.agent_urn:
                    issues.append(
                        ValidationIssue(
                            file=rel_path,
                            check="agent_inventory",
                            message=(
                                f"Agent '{agent_id}' URN mismatch: expected '{spec.agent_urn}', "
                                f"got '{entry.get('agent_urn')}'."
                            ),
                        )
                    )
                if set(entry.get("allowed_tools", [])) != set(spec.allowed_tools):
                    issues.append(
                        ValidationIssue(
                            file=rel_path,
                            check="agent_inventory",
                            message=f"Agent '{agent_id}' allowed_tools do not match registry.",
                        )
                    )
                if set(entry.get("allowed_skills", [])) != set(spec.allowed_skills):
                    issues.append(
                        ValidationIssue(
                            file=rel_path,
                            check="agent_inventory",
                            message=f"Agent '{agent_id}' allowed_skills do not match registry.",
                        )
                    )
                if set(entry.get("allowed_targets", [])) != set(spec.allowed_targets):
                    issues.append(
                        ValidationIssue(
                            file=rel_path,
                            check="agent_inventory",
                            message=f"Agent '{agent_id}' allowed_targets do not match registry.",
                        )
                    )

        a2ui = manifest.get("a2ui", {})
        if isinstance(a2ui, dict) and a2ui.get("disclaimer_required") is not True:
            issues.append(
                ValidationIssue(
                    file=rel_path,
                    check="a2ui_disclaimer",
                    message="a2ui.disclaimer_required must be true.",
                )
            )

        obs = manifest.get("observability", {})
        if isinstance(obs, dict):
            if obs.get("telemetry_enabled") is not True:
                issues.append(
                    ValidationIssue(
                        file=rel_path,
                        check="observability",
                        message="observability.telemetry_enabled must be true.",
                    )
                )
            if obs.get("pii_redaction_enabled") is not True:
                issues.append(
                    ValidationIssue(
                        file=rel_path,
                        check="observability",
                        message="observability.pii_redaction_enabled must be true.",
                    )
                )
            logging_cfg = obs.get("structured_logging", {})
            if (
                isinstance(logging_cfg, dict)
                and logging_cfg.get("pii_redaction_enabled") is not True
            ):
                issues.append(
                    ValidationIssue(
                        file=rel_path,
                        check="observability",
                        message=(
                            "observability.structured_logging.pii_redaction_enabled must be true."
                        ),
                    )
                )

    def _validate_memory_config_invariants(
        self, memory_cfg: dict[str, Any], issues: list[ValidationIssue]
    ) -> None:
        rel_path = "memory_bank_config.yaml"
        compliance = memory_cfg.get("compliance", {})
        if not isinstance(compliance, dict):
            return
        if compliance.get("pii_redaction_enabled") is not True:
            issues.append(
                ValidationIssue(
                    file=rel_path,
                    check="memory_compliance",
                    message="compliance.pii_redaction_enabled must be true.",
                )
            )
        if compliance.get("opaque_user_key_only") is not True:
            issues.append(
                ValidationIssue(
                    file=rel_path,
                    check="memory_compliance",
                    message="compliance.opaque_user_key_only must be true.",
                )
            )

    def _validate_iam_policy_invariants(
        self, iam_policy: dict[str, Any], issues: list[ValidationIssue]
    ) -> None:
        rel_path = "iam_and_auth_policy.yaml"
        boundaries = iam_policy.get("boundaries", {})
        if isinstance(boundaries, dict):
            user_to_orch = boundaries.get("user_to_orchestrator", {})
            if isinstance(user_to_orch, dict):
                hitl = user_to_orch.get("hitl_approval", {})
                if isinstance(hitl, dict) and hitl.get("single_use") is not True:
                    issues.append(
                        ValidationIssue(
                            file=rel_path,
                            check="hitl_approval_single_use",
                            message=(
                                "boundaries.user_to_orchestrator.hitl_approval.single_use "
                                "must be true."
                            ),
                        )
                    )

            orch_to_agent = boundaries.get("orchestrator_to_agent", {})
            if isinstance(orch_to_agent, dict):
                if orch_to_agent.get("forbid_self_delegation") is not True:
                    issues.append(
                        ValidationIssue(
                            file=rel_path,
                            check="agent_delegation_guard",
                            message=(
                                "boundaries.orchestrator_to_agent.forbid_self_delegation "
                                "must be true."
                            ),
                        )
                    )
                if orch_to_agent.get("forbid_cycles") is not True:
                    issues.append(
                        ValidationIssue(
                            file=rel_path,
                            check="agent_delegation_guard",
                            message="boundaries.orchestrator_to_agent.forbid_cycles must be true.",
                        )
                    )
                depth = orch_to_agent.get("max_delegation_depth")
                max_depth = AgentIdentityRegistry.MAX_DELEGATION_DEPTH
                if isinstance(depth, int) and depth > max_depth:
                    issues.append(
                        ValidationIssue(
                            file=rel_path,
                            check="delegation_depth",
                            message=(
                                f"max_delegation_depth ({depth}) exceeds maximum "
                                f"allowed ({max_depth})."
                            ),
                        )
                    )
                declared_urns = set(orch_to_agent.get("registered_urns", []))
                expected_urns = {spec.agent_urn for spec in DEFAULT_AGENT_SPECS.values()}
                missing_urns = sorted(expected_urns - declared_urns)
                if missing_urns:
                    issues.append(
                        ValidationIssue(
                            file=rel_path,
                            check="agent_urns",
                            message=f"Missing registered agent URNs: {missing_urns}",
                        )
                    )

            agent_to_tool = boundaries.get("agent_to_tool", {})
            if isinstance(agent_to_tool, dict):
                if agent_to_tool.get("fail_closed") is not True:
                    issues.append(
                        ValidationIssue(
                            file=rel_path,
                            check="rbac_fail_closed",
                            message="boundaries.agent_to_tool.fail_closed must be true.",
                        )
                    )
                if agent_to_tool.get("enforce_patient_ownership") is not True:
                    issues.append(
                        ValidationIssue(
                            file=rel_path,
                            check="rbac_ownership",
                            message=(
                                "boundaries.agent_to_tool.enforce_patient_ownership must be true."
                            ),
                        )
                    )
                matrix_entries = agent_to_tool.get("tool_acl_matrix", [])
                declared_tools: dict[str, dict[str, Any]] = {
                    str(item["tool_name"]): item
                    for item in matrix_entries
                    if isinstance(item, dict) and "tool_name" in item
                }
                for tool_name, rule in TOOL_ACL_MATRIX.items():
                    declared = declared_tools.get(tool_name)
                    if declared is None:
                        issues.append(
                            ValidationIssue(
                                file=rel_path,
                                check="rbac_tool_matrix",
                                message=f"Missing tool '{tool_name}' in tool_acl_matrix.",
                            )
                        )
                        continue
                    if set(declared.get("allowed_agents", [])) != set(rule.allowed_agents):
                        issues.append(
                            ValidationIssue(
                                file=rel_path,
                                check="rbac_tool_matrix",
                                message=f"allowed_agents mismatch for tool '{tool_name}'.",
                            )
                        )
                    if set(declared.get("allowed_roles", [])) != set(rule.allowed_roles):
                        issues.append(
                            ValidationIssue(
                                file=rel_path,
                                check="rbac_tool_matrix",
                                message=f"allowed_roles mismatch for tool '{tool_name}'.",
                            )
                        )
                    if declared.get("require_patient_ownership") != rule.require_patient_ownership:
                        issues.append(
                            ValidationIssue(
                                file=rel_path,
                                check="rbac_tool_matrix",
                                message=(
                                    f"require_patient_ownership mismatch for tool '{tool_name}'."
                                ),
                            )
                        )

        cloud_iam = iam_policy.get("cloud_iam_least_privilege", {})
        if isinstance(cloud_iam, dict):
            for sa in cloud_iam.get("service_accounts", []):
                if not isinstance(sa, dict):
                    continue
                for role in sa.get("roles", []):
                    role_str = str(role).strip()
                    if role_str.lower() in self.FORBIDDEN_IAM_ROLES or "*" in role_str:
                        issues.append(
                            ValidationIssue(
                                file=rel_path,
                                check="least_privilege_iam",
                                message=(
                                    f"Overly broad IAM role '{role_str}' is forbidden "
                                    f"on service account '{sa.get('name')}'."
                                ),
                            )
                        )

        guardrails = iam_policy.get("guardrails", {})
        if isinstance(guardrails, dict):
            if guardrails.get("prompt_injection_guard_enabled") is not True:
                issues.append(
                    ValidationIssue(
                        file=rel_path,
                        check="guardrails",
                        message="guardrails.prompt_injection_guard_enabled must be true.",
                    )
                )
            if guardrails.get("allergy_safety_guard_enabled") is not True:
                issues.append(
                    ValidationIssue(
                        file=rel_path,
                        check="guardrails",
                        message="guardrails.allergy_safety_guard_enabled must be true.",
                    )
                )

    def _validate_a2a_endpoints(
        self, endpoints: dict[str, Any], issues: list[ValidationIssue]
    ) -> None:
        rel_path = "a2a_endpoints.json"
        specialists = endpoints.get("specialists")
        if not isinstance(specialists, list):
            issues.append(
                ValidationIssue(
                    file=rel_path,
                    check="a2a_structure",
                    message="'specialists' must be a list of specialist endpoint definitions.",
                )
            )
            return

        seen_agents: dict[str, AgentCard] = {}
        for item in specialists:
            if not isinstance(item, dict):
                issues.append(
                    ValidationIssue(
                        file=rel_path,
                        check="a2a_structure",
                        message="Each specialist entry must be a JSON object.",
                    )
                )
                continue
            agent_id = str(item.get("agent_id", ""))
            raw_card = item.get("agent_card")
            try:
                card = AgentCard.model_validate(raw_card)
            except ValidationError as exc:
                issues.append(
                    ValidationIssue(
                        file=rel_path,
                        check="a2a_card_model",
                        message=f"Invalid AgentCard for '{agent_id}': {exc}",
                    )
                )
                continue
            seen_agents[agent_id] = card

            spec = DEFAULT_AGENT_SPECS.get(agent_id)
            if spec is None:
                issues.append(
                    ValidationIssue(
                        file=rel_path,
                        check="a2a_agent_id",
                        message=f"Unknown specialist agent_id '{agent_id}'.",
                    )
                )
                continue

            if item.get("agent_urn") != spec.agent_urn:
                issues.append(
                    ValidationIssue(
                        file=rel_path,
                        check="a2a_agent_urn",
                        message=f"Specialist '{agent_id}' URN mismatch.",
                    )
                )

            card_skills = {skill.id for skill in card.skills}
            if card_skills != set(spec.allowed_skills):
                issues.append(
                    ValidationIssue(
                        file=rel_path,
                        check="a2a_skills",
                        message=(
                            f"Specialist '{agent_id}' skill IDs {sorted(card_skills)} do not "
                            f"match registry {sorted(spec.allowed_skills)}."
                        ),
                    )
                )

            extension_uris = {ext.uri for ext in card.capabilities.extensions}
            if card.name in self.UI_SPECIALIST_CARDS:
                if A2A_A2UI_EXTENSION_URI not in extension_uris:
                    issues.append(
                        ValidationIssue(
                            file=rel_path,
                            check="a2a_a2ui_extension",
                            message=(
                                f"UI specialist '{card.name}' must declare A2UI v1.0 extension."
                            ),
                        )
                    )
            elif A2A_A2UI_EXTENSION_URI in extension_uris:
                issues.append(
                    ValidationIssue(
                        file=rel_path,
                        check="a2a_a2ui_extension",
                        message=f"Non-UI specialist '{card.name}' must not declare A2UI extension.",
                    )
                )

        for expected_agent_id, expected_card_name in self.EXPECTED_SPECIALIST_CARDS.items():
            expected_card = seen_agents.get(expected_agent_id)
            if expected_card is None:
                issues.append(
                    ValidationIssue(
                        file=rel_path,
                        check="a2a_completeness",
                        message=f"Missing specialist '{expected_agent_id}' in a2a_endpoints.json.",
                    )
                )
            elif expected_card.name != expected_card_name:
                issues.append(
                    ValidationIssue(
                        file=rel_path,
                        check="a2a_card_name",
                        message=(
                            f"Specialist '{expected_agent_id}' card name mismatch: "
                            f"expected '{expected_card_name}', got '{expected_card.name}'."
                        ),
                    )
                )

    def _validate_shell_script(self, issues: list[ValidationIssue]) -> None:
        script_path = self._deploy_dir / "deploy.sh"
        if not script_path.is_file():
            return
        result = subprocess.run(
            ["bash", "-n", str(script_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            err_msg = (result.stderr or result.stdout).strip() or "bash -n syntax error"
            issues.append(
                ValidationIssue(
                    file="deploy.sh",
                    check="bash_syntax",
                    message=err_msg,
                )
            )

    def _validate_hygiene(self, issues: list[ValidationIssue]) -> None:
        hygiene_report = self._hygiene_scanner.scan_directory(self._deploy_dir)
        for finding in hygiene_report.findings:
            issues.append(
                ValidationIssue(
                    severity=finding.severity,
                    file=finding.file_path,
                    check=f"hygiene:{finding.rule_id}",
                    message=f"Line {finding.line_number}: {finding.message}",
                )
            )

    def validate_all(self) -> DeployValidationReport:
        """Run all offline validation checks across ``deploy_dir``."""
        issues: list[ValidationIssue] = []
        checked_files: list[str] = []

        if not self._deploy_dir.is_dir():
            issues.append(
                ValidationIssue(
                    file=str(self._deploy_dir),
                    check="deploy_dir_exists",
                    message="Deployment directory does not exist.",
                )
            )
            return DeployValidationReport(
                valid=False,
                deploy_dir=str(self._deploy_dir),
                checked_files=[],
                issues=issues,
            )

        for rel_path in self.REQUIRED_FILES:
            full_path = self._deploy_dir / rel_path
            if full_path.is_file():
                checked_files.append(rel_path)
            else:
                issues.append(
                    ValidationIssue(
                        file=rel_path,
                        check="required_file",
                        message=f"Required deployment file '{rel_path}' is missing.",
                    )
                )

        manifest_pairs: tuple[tuple[str, str], ...] = (
            ("agent_manifest.yaml", "schemas/agent_manifest.schema.json"),
            ("memory_bank_config.yaml", "schemas/memory_bank_config.schema.json"),
            ("iam_and_auth_policy.yaml", "schemas/iam_and_auth_policy.schema.json"),
        )
        loaded_manifests: dict[str, dict[str, Any]] = {}
        for yaml_rel, schema_rel in manifest_pairs:
            data = self._load_yaml(yaml_rel, issues)
            schema = self._load_json(schema_rel, issues)
            if data is not None:
                loaded_manifests[yaml_rel] = data
            if data is not None and schema is not None:
                self._validate_against_schema(data, schema, yaml_rel, issues)

        if "agent_manifest.yaml" in loaded_manifests:
            self._validate_agent_manifest_invariants(
                loaded_manifests["agent_manifest.yaml"], issues
            )
        if "memory_bank_config.yaml" in loaded_manifests:
            self._validate_memory_config_invariants(
                loaded_manifests["memory_bank_config.yaml"], issues
            )
        if "iam_and_auth_policy.yaml" in loaded_manifests:
            self._validate_iam_policy_invariants(
                loaded_manifests["iam_and_auth_policy.yaml"], issues
            )

        endpoints = self._load_json("a2a_endpoints.json", issues)
        if endpoints is not None:
            self._validate_a2a_endpoints(endpoints, issues)

        self._validate_shell_script(issues)
        self._validate_hygiene(issues)

        has_errors = any(issue.severity == "error" for issue in issues)
        return DeployValidationReport(
            valid=not has_errors,
            deploy_dir=str(self._deploy_dir),
            checked_files=checked_files,
            issues=issues,
        )
