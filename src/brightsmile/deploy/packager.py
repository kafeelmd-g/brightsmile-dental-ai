"""Deterministic offline deployment bundle packager for Gemini Enterprise."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from brightsmile.deploy.validator import GeminiEnterpriseValidator


class BundleFileEntry(BaseModel):
    """Single file entry with deterministic SHA-256 digest in a deployment bundle."""

    relative_path: str
    sha256: str
    size_bytes: int = Field(ge=0)


class DeploymentBundleManifest(BaseModel):
    """Deterministic offline bundle manifest prepared for Gemini Enterprise."""

    package_name: str
    version: str
    dry_run: bool = True
    deploy_dir: str
    validation_passed: bool
    files: list[BundleFileEntry] = Field(default_factory=list)
    agent_inventory: list[dict[str, Any]] = Field(default_factory=list)
    memory_backend: str
    a2a_endpoints: list[str] = Field(default_factory=list)
    commands_preview: list[str] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize bundle manifest to a JSON-compatible dictionary."""
        return self.model_dump(mode="json")


class GeminiEnterprisePackager:
    """Validates and packages Gemini Enterprise artifacts deterministically offline."""

    _IGNORED_PARTS: frozenset[str] = frozenset({"__pycache__", ".pytest_cache"})

    def __init__(
        self,
        deploy_dir: Path | str = Path("deploy/gemini_enterprise"),
        validator: GeminiEnterpriseValidator | None = None,
    ) -> None:
        self._deploy_dir: Path = Path(deploy_dir)
        self._validator: GeminiEnterpriseValidator = (
            validator if validator is not None else GeminiEnterpriseValidator(self._deploy_dir)
        )

    def _collect_files(self) -> list[BundleFileEntry]:
        entries: list[BundleFileEntry] = []
        all_files = sorted(
            (
                path
                for path in self._deploy_dir.rglob("*")
                if path.is_file()
                and not any(part in self._IGNORED_PARTS for part in path.parts)
                and path.suffix != ".pyc"
            ),
            key=lambda p: p.relative_to(self._deploy_dir).as_posix(),
        )
        for file_path in all_files:
            raw = file_path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            entries.append(
                BundleFileEntry(
                    relative_path=file_path.relative_to(self._deploy_dir).as_posix(),
                    sha256=digest,
                    size_bytes=len(raw),
                )
            )
        return entries

    def prepare_bundle(self, output_path: Path | None = None) -> DeploymentBundleManifest:
        """Validate manifests and produce a deterministic offline dry-run bundle manifest."""
        report = self._validator.validate_all()
        if not report.valid:
            issue_summary = "; ".join(
                f"{issue.file} [{issue.check}]: {issue.message}" for issue in report.issues
            )
            raise ValueError(f"Gemini Enterprise validation failed: {issue_summary}")

        agent_manifest = yaml.safe_load(
            (self._deploy_dir / "agent_manifest.yaml").read_text(encoding="utf-8")
        )
        memory_config = yaml.safe_load(
            (self._deploy_dir / "memory_bank_config.yaml").read_text(encoding="utf-8")
        )
        a2a_config = json.loads(
            (self._deploy_dir / "a2a_endpoints.json").read_text(encoding="utf-8")
        )

        metadata = agent_manifest["metadata"]
        agent_inventory: list[dict[str, Any]] = [
            {
                "agent_id": agent["agent_id"],
                "agent_urn": agent["agent_urn"],
                "a2a_card_name": agent["a2a_card_name"],
            }
            for agent in agent_manifest["agents"]
        ]
        a2a_endpoints: list[str] = [
            str(iface["url"])
            for specialist in a2a_config["specialists"]
            for iface in specialist["agent_card"]["supportedInterfaces"]
        ]

        commands_preview = [
            f"agent-cli deploy validate --dir {self._deploy_dir.as_posix()}",
            f"bash {self._deploy_dir.as_posix()}/deploy.sh --dry-run",
            (
                "adk deploy agent_engine "
                "--project=${VERTEX_AI_PROJECT} "
                "--region=${VERTEX_AI_LOCATION} "
                "--display_name=brightsmile-dental-ai "
                "src/brightsmile"
            ),
        ]

        bundle = DeploymentBundleManifest(
            package_name=str(metadata["name"]),
            version=str(metadata["version"]),
            dry_run=True,
            deploy_dir=self._deploy_dir.as_posix(),
            validation_passed=True,
            files=self._collect_files(),
            agent_inventory=agent_inventory,
            memory_backend=str(memory_config["production_backend"]),
            a2a_endpoints=a2a_endpoints,
            commands_preview=commands_preview,
        )

        if output_path is not None:
            resolved_out = Path(output_path)
            resolved_out.parent.mkdir(parents=True, exist_ok=True)
            resolved_out.write_text(
                json.dumps(bundle.to_dict(), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

        return bundle
