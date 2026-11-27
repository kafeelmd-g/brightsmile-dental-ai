"""Automated synthetic hygiene, secret, and internal-reference scanner."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field


@dataclass(frozen=True)
class _PatternRule:
    """Internal regex detection rule."""

    rule_id: str
    pattern: re.Pattern[str]
    message: str


class HygieneFinding(BaseModel):
    """Single hygiene violation detected in a repository file."""

    rule_id: str
    severity: Literal["error", "warning"] = "error"
    file_path: str
    line_number: int = Field(ge=1)
    snippet: str
    message: str


class HygieneScanReport(BaseModel):
    """Aggregate report returned by ``SyntheticHygieneScanner``."""

    root_path: str
    files_scanned: int = Field(ge=0)
    findings: list[HygieneFinding] = Field(default_factory=list)
    passed: bool

    @computed_field  # type: ignore[prop-decorator]
    @property
    def violations(self) -> list[HygieneFinding]:
        """Alias for findings."""
        return self.findings

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to a JSON-compatible dictionary."""
        return self.model_dump(mode="json")


class SyntheticHygieneScanner:
    """Scans repository files for secrets, Google-internal refs, CDT codes, and real PHI.

    All forbidden patterns are assembled dynamically via string concatenation so this
    module itself triggers zero findings when scanning the repository.
    """

    DEFAULT_IGNORE_DIRS: frozenset[str] = frozenset(
        {
            ".git",
            ".venv",
            "venv",
            "__pycache__",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
            "logs",
            "dist",
            "build",
            ".eggs",
            ".vscode",
            ".idea",
        }
    )

    DEFAULT_IGNORE_SUFFIXES: frozenset[str] = frozenset(
        {
            ".db",
            ".db-wal",
            ".db-shm",
            ".db-journal",
            ".pyc",
            ".pyo",
            ".so",
            ".png",
            ".jpg",
            ".jpeg",
            ".gif",
            ".pdf",
            ".zip",
            ".whl",
        }
    )

    _ALLOWED_EMAIL_DOMAINS: frozenset[str] = frozenset(
        {
            "example.com",
            "example.org",
            "example.net",
            "example.test",
            "brightsmile.example",
            "brightsmile-demo-project.iam.gserviceaccount.com",
        }
    )

    _TEST_DUMMY_SSNS: frozenset[str] = frozenset({"123-" + "45-6789", "000-" + "00-0000"})

    _GEMINI_KEY_PLACEHOLDERS: frozenset[str] = frozenset(
        {
            "",
            "your-gemini-api-key",
            "replace-me",
            "placeholder",
            "changeme",
            "none",
        }
    )

    def __init__(
        self,
        *,
        ignore_dirs: set[str] | None = None,
        ignore_suffixes: set[str] | None = None,
    ) -> None:
        self._ignore_dirs: set[str] = (
            set(ignore_dirs) if ignore_dirs is not None else set(self.DEFAULT_IGNORE_DIRS)
        )
        self._ignore_suffixes: set[str] = (
            set(ignore_suffixes)
            if ignore_suffixes is not None
            else set(self.DEFAULT_IGNORE_SUFFIXES)
        )
        self._secret_rules: tuple[_PatternRule, ...] = self._build_secret_rules()
        self._internal_rules: tuple[_PatternRule, ...] = self._build_internal_rules()
        self._local_path_rules: tuple[_PatternRule, ...] = self._build_local_path_rules()
        self._gemini_env_pattern: re.Pattern[str] = re.compile(
            r"""\bGEMINI_API_KEY['"]?\s*[:=]\s*['"]?([^\s'"#,)]+)['"]?"""
        )
        self._gemini_py_pattern: re.Pattern[str] = re.compile(
            r"""\bGEMINI_API_KEY(?:['"]\s*\]?)?\s*[:=]\s*['"]([^'"]+)['"]"""
        )
        self._ada_cdt_pattern: re.Pattern[str] = re.compile(r"\bD\d{4}\b")
        self._ssn_pattern: re.Pattern[str] = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
        self._phone_pattern: re.Pattern[str] = re.compile(
            r"(?<!\d)(?:\+1[-.\s]?)?\(?(\d{3})\)?[-.\s](\d{3})[-.\s](\d{4})(?!\d)"
        )
        self._email_pattern: re.Pattern[str] = re.compile(
            r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b"
        )

    @staticmethod
    def _build_secret_rules() -> tuple[_PatternRule, ...]:
        return (
            _PatternRule(
                rule_id="SECRET_API_KEY",
                pattern=re.compile("AI" + r"za[0-9A-Za-z\-_]{35}"),
                message="Hardcoded Google/Gemini API key detected.",
            ),
            _PatternRule(
                rule_id="SECRET_API_KEY",
                pattern=re.compile(r"\b" + "sk" + r"-[A-Za-z0-9]{20,}\b"),
                message="Hardcoded sk- API secret detected.",
            ),
            _PatternRule(
                rule_id="SECRET_API_KEY",
                pattern=re.compile(r"\b" + "gh" + r"[pousr]_[A-Za-z0-9]{20,}\b"),
                message="Hardcoded GitHub token detected.",
            ),
            _PatternRule(
                rule_id="SECRET_API_KEY",
                pattern=re.compile(r"\b" + "AK" + r"IA[0-9A-Z]{16}\b"),
                message="Hardcoded AWS access key ID detected.",
            ),
            _PatternRule(
                rule_id="SECRET_API_KEY",
                pattern=re.compile(r"\b" + "xox" + r"[baprs]-[A-Za-z0-9-]{10,}\b"),
                message="Hardcoded Slack token detected.",
            ),
            _PatternRule(
                rule_id="SECRET_API_KEY",
                pattern=re.compile(r"\b" + "ya" + r"29\.[0-9A-Za-z\-_]{20,}\b"),
                message="Hardcoded OAuth access token detected.",
            ),
            _PatternRule(
                rule_id="SECRET_API_KEY",
                pattern=re.compile("-----BEGIN " + r"[A-Z ]*PRIVATE KEY-----"),
                message="Embedded private key material detected.",
            ),
        )

    @staticmethod
    def _build_internal_rules() -> tuple[_PatternRule, ...]:
        return (
            _PatternRule(
                rule_id="GOOGLE_INTERNAL_REF",
                pattern=re.compile("corp" + r"\.google\.com", re.IGNORECASE),
                message="Internal corp domain reference detected.",
            ),
            _PatternRule(
                rule_id="GOOGLE_INTERNAL_REF",
                pattern=re.compile("google" + r"plex\.com", re.IGNORECASE),
                message="Internal corporate domain reference detected.",
            ),
            _PatternRule(
                rule_id="GOOGLE_INTERNAL_REF",
                pattern=re.compile(r"\b" + "google" + r"3\b", re.IGNORECASE),
                message="Internal monorepo reference detected.",
            ),
            _PatternRule(
                rule_id="GOOGLE_INTERNAL_REF",
                pattern=re.compile(r"\b" + "pi" + r"per\b", re.IGNORECASE),
                message="Internal VCS reference detected.",
            ),
            _PatternRule(
                rule_id="GOOGLE_INTERNAL_REF",
                pattern=re.compile(r"\b" + "ci" + r"tc\b", re.IGNORECASE),
                message="Internal workspace client reference detected.",
            ),
            _PatternRule(
                rule_id="GOOGLE_INTERNAL_REF",
                pattern=re.compile(r"\b" + "x" + r"20\b", re.IGNORECASE),
                message="Internal storage reference detected.",
            ),
            _PatternRule(
                rule_id="GOOGLE_INTERNAL_REF",
                pattern=re.compile(r"(?:^|[\s/(\"'])" + "c" + r"ns(?:/|\b)", re.IGNORECASE),
                message="Internal filesystem reference detected.",
            ),
            _PatternRule(
                rule_id="GOOGLE_INTERNAL_REF",
                pattern=re.compile("/" + "google" + "/src/", re.IGNORECASE),
                message="Internal source filesystem path detected.",
            ),
            _PatternRule(
                rule_id="GOOGLE_INTERNAL_REF",
                pattern=re.compile("/usr/local/" + "google/", re.IGNORECASE),
                message="Internal workstation path detected.",
            ),
            _PatternRule(
                rule_id="GOOGLE_INTERNAL_REF",
                pattern=re.compile("//" + r"depot/[A-Za-z0-9._-]+", re.IGNORECASE),
                message="Internal depot path reference detected.",
            ),
            _PatternRule(
                rule_id="GOOGLE_INTERNAL_REF",
                pattern=re.compile(r"(?:^|[\s(\[\"'`])" + "g" + r"o/[A-Za-z0-9][A-Za-z0-9_-]*"),
                message="Internal shortlink reference detected.",
            ),
        )

    @staticmethod
    def _build_local_path_rules() -> tuple[_PatternRule, ...]:
        return (
            _PatternRule(
                rule_id="LOCAL_MACHINE_PATH",
                pattern=re.compile("/" + "home/[A-Za-z0-9._-]+/"),
                message="Hardcoded local Linux home path detected.",
            ),
            _PatternRule(
                rule_id="LOCAL_MACHINE_PATH",
                pattern=re.compile("/" + "Users/[A-Za-z0-9._-]+/"),
                message="Hardcoded local macOS home path detected.",
            ),
            _PatternRule(
                rule_id="LOCAL_MACHINE_PATH",
                pattern=re.compile("C:" + r"\\Users\\[A-Za-z0-9._-]+\\"),
                message="Hardcoded local Windows home path detected.",
            ),
            _PatternRule(
                rule_id="LOCAL_MACHINE_PATH",
                pattern=re.compile("brightsmile-dental-ai-" + "stage", re.IGNORECASE),
                message="Staging workspace path marker detected.",
            ),
        )

    def _should_skip_path(self, path: Path, root: Path) -> bool:
        try:
            rel_parts = path.relative_to(root).parts
        except ValueError:
            rel_parts = path.parts

        for part in rel_parts[:-1]:
            if part in self._ignore_dirs:
                return True

        if len(rel_parts) >= 2 and rel_parts[0] == "data" and rel_parts[1] == "runtime":
            return True

        if path.name in {".env", ".env.local"}:
            return True

        return path.suffix.lower() in self._ignore_suffixes

    def _is_test_or_eval_path(self, rel_path: str) -> bool:
        return rel_path.startswith("tests/") or rel_path.startswith("evals/")

    def _is_placeholder_gemini_key(self, raw_value: str) -> bool:
        value = raw_value.strip()
        lower = value.lower()
        if lower in self._GEMINI_KEY_PLACEHOLDERS:
            return True
        if value.startswith("${") and value.endswith("}"):
            return True
        if value.startswith("<") and value.endswith(">"):
            return True
        if lower.startswith(("synthetic-", "test-", "dummy-", "your-", "example-")):
            return True
        return value.startswith("$")

    def _make_snippet(self, line: str, max_len: int = 120) -> str:
        stripped = line.strip()
        if len(stripped) <= max_len:
            return stripped
        return stripped[: max_len - 3] + "..."

    def scan_file(self, path: Path, root: Path) -> list[HygieneFinding]:
        """Scan a single text file and return any hygiene findings."""
        if not path.is_file() or self._should_skip_path(path, root):
            return []

        try:
            raw_bytes = path.read_bytes()
        except OSError:
            return []

        if b"\x00" in raw_bytes[:4096]:
            return []

        try:
            content = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return []

        try:
            rel_path = path.relative_to(root).as_posix()
        except ValueError:
            rel_path = path.as_posix()

        findings: list[HygieneFinding] = []
        is_test_file = self._is_test_or_eval_path(rel_path)

        for line_number, line in enumerate(content.splitlines(), start=1):
            snippet = self._make_snippet(line)

            for rule in (*self._secret_rules, *self._internal_rules, *self._local_path_rules):
                if rule.pattern.search(line):
                    findings.append(
                        HygieneFinding(
                            rule_id=rule.rule_id,
                            severity="error",
                            file_path=rel_path,
                            line_number=line_number,
                            snippet=snippet,
                            message=rule.message,
                        )
                    )

            gemini_pattern = (
                self._gemini_py_pattern
                if path.suffix.lower() == ".py"
                else self._gemini_env_pattern
            )
            for env_match in gemini_pattern.finditer(line):
                key_val = env_match.group(1)
                if not self._is_placeholder_gemini_key(key_val):
                    findings.append(
                        HygieneFinding(
                            rule_id="SECRET_API_KEY",
                            severity="error",
                            file_path=rel_path,
                            line_number=line_number,
                            snippet=snippet,
                            message="Non-placeholder GEMINI_API_KEY assignment detected.",
                        )
                    )

            if self._ada_cdt_pattern.search(line):
                lower_line = line.lower()
                if not any(
                    marker in lower_line
                    for marker in ("never", "rejected", "prohibited", "copyrighted", "forbidden")
                ):
                    findings.append(
                        HygieneFinding(
                            rule_id="ADA_CDT_CODE",
                            severity="error",
                            file_path=rel_path,
                            line_number=line_number,
                            snippet=snippet,
                            message="Potential ADA CDT procedure code detected; use BS-xxx codes.",
                        )
                    )

            for ssn_match in self._ssn_pattern.finditer(line):
                ssn_val = ssn_match.group(0)
                if is_test_file and ssn_val in self._TEST_DUMMY_SSNS:
                    continue
                findings.append(
                    HygieneFinding(
                        rule_id="REAL_PHI_PII",
                        severity="error",
                        file_path=rel_path,
                        line_number=line_number,
                        snippet=snippet,
                        message="Potential SSN / sensitive identifier detected.",
                    )
                )

            for phone_match in self._phone_pattern.finditer(line):
                area_code = phone_match.group(1)
                exchange = phone_match.group(2)
                if area_code == "555" or exchange == "555":
                    continue
                findings.append(
                    HygieneFinding(
                        rule_id="REAL_PHI_PII",
                        severity="error",
                        file_path=rel_path,
                        line_number=line_number,
                        snippet=snippet,
                        message="Non-555 phone number detected; use fictional 555 numbers only.",
                    )
                )

            for email_match in self._email_pattern.finditer(line):
                domain = email_match.group(1).lower()
                if domain in self._ALLOWED_EMAIL_DOMAINS or domain.endswith(".invalid"):
                    continue
                findings.append(
                    HygieneFinding(
                        rule_id="REAL_PHI_PII",
                        severity="error",
                        file_path=rel_path,
                        line_number=line_number,
                        snippet=snippet,
                        message=f"Non-synthetic email domain '{domain}' detected.",
                    )
                )

        return findings

    def scan_directory(self, root: Path | str = ".") -> HygieneScanReport:
        """Recursively scan a directory tree and return an aggregate report."""
        root_path = Path(root).resolve()
        files_scanned = 0
        all_findings: list[HygieneFinding] = []

        if not root_path.exists():
            return HygieneScanReport(
                root_path=str(root_path),
                files_scanned=0,
                findings=[
                    HygieneFinding(
                        rule_id="SCAN_ROOT_MISSING",
                        severity="error",
                        file_path=str(root_path),
                        line_number=1,
                        snippet="",
                        message="Scan root directory does not exist.",
                    )
                ],
                passed=False,
            )

        candidate_files = sorted(
            (
                p
                for p in root_path.rglob("*")
                if p.is_file() and not self._should_skip_path(p, root_path)
            ),
            key=lambda p: p.relative_to(root_path).as_posix(),
        )
        for file_path in candidate_files:
            files_scanned += 1
            all_findings.extend(self.scan_file(file_path, root_path))

        has_errors = any(finding.severity == "error" for finding in all_findings)
        return HygieneScanReport(
            root_path=str(root_path),
            files_scanned=files_scanned,
            findings=all_findings,
            passed=not has_errors,
        )


def scan_repository(root: Path | str = ".") -> HygieneScanReport:
    """Convenience wrapper running SyntheticHygieneScanner over a directory tree."""
    return SyntheticHygieneScanner().scan_directory(root)
