"""Synthetic hygiene scanner unit and repository compliance tests."""

from __future__ import annotations

from pathlib import Path

from brightsmile.hygiene import SyntheticHygieneScanner


def test_repository_passes_synthetic_hygiene_scan() -> None:
    """The live BrightSmile repository must contain zero hygiene violations."""
    repo_root = Path(__file__).resolve().parents[1]
    scanner = SyntheticHygieneScanner()

    report = scanner.scan_directory(repo_root)

    assert report.files_scanned > 0
    assert report.findings == [], f"Unexpected hygiene findings: {report.findings}"
    assert report.passed is True


def test_scanner_detects_hardcoded_secrets(tmp_path: Path) -> None:
    """Hardcoded API keys, private keys, and non-placeholder GEMINI_API_KEY fail scan."""
    secret_file = tmp_path / "leaked.env"
    secret_lines = [
        "GOOGLE_KEY=" + "AI" + "zaSy" + ("A" * 33),
        "OPENAI_KEY=" + "sk" + "-" + ("B" * 24),
        "GH_TOKEN=" + "gh" + "p_" + ("C" * 24),
        "AWS_KEY=" + "AK" + "IA" + ("D" * 16),
        "-----BEGIN " + "RSA PRIVATE KEY-----",
        "GEMINI_API_" + "KEY=real_live_key_987654321",
    ]
    secret_file.write_text("\n".join(secret_lines) + "\n", encoding="utf-8")

    report = SyntheticHygieneScanner().scan_directory(tmp_path)

    assert report.passed is False
    rule_ids = [finding.rule_id for finding in report.findings]
    assert rule_ids.count("SECRET_API_KEY") == len(secret_lines)


def test_scanner_detects_google_internal_references_and_local_paths(tmp_path: Path) -> None:
    """Google-internal URLs/tools and local workstation paths are flagged."""
    leaked = tmp_path / "notes.md"
    lines = [
        "See https://internal." + "corp." + "google.com/docs",
        "Check " + "g" + "o/brightsmile-internal",
        "Source in " + "google" + "3/experimental/",
        "Workspace path /" + "home/alice/projects/app.py",
        "Stage path brightsmile-dental-ai-" + "stage/foo",
    ]
    leaked.write_text("\n".join(lines) + "\n", encoding="utf-8")

    report = SyntheticHygieneScanner().scan_directory(tmp_path)

    assert report.passed is False
    found_rules = {finding.rule_id for finding in report.findings}
    assert "GOOGLE_INTERNAL_REF" in found_rules
    assert "LOCAL_MACHINE_PATH" in found_rules


def test_scanner_detects_ada_cdt_codes(tmp_path: Path) -> None:
    """Copyrighted ADA CDT codes (Dxxxx) are flagged; BS-xxx codes pass."""
    bad_file = tmp_path / "codes.txt"
    bad_file.write_text("Procedure " + "D" + "0120 exam\n", encoding="utf-8")
    good_file = tmp_path / "synthetic_codes.txt"
    good_file.write_text("Procedure BS-101 exam and BS-310 endodontic\n", encoding="utf-8")

    report = SyntheticHygieneScanner().scan_directory(tmp_path)

    assert report.passed is False
    assert len(report.findings) == 1
    assert report.findings[0].rule_id == "ADA_CDT_CODE"
    assert report.findings[0].file_path == "codes.txt"


def test_scanner_detects_real_phi_while_allowing_synthetic_fixtures(tmp_path: Path) -> None:
    """Real-looking SSNs/phones/emails are flagged while synthetic fixtures pass."""
    # Allowed synthetic fixtures
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_sample.py").write_text(
        'HOTLINE = "(555) 010-9111"\n'
        'EMAIL = "maya.lin@example.org"\n'
        'DUMMY_SSN = "123-45-6789"\n',
        encoding="utf-8",
    )
    (tmp_path / "deploy.yaml").write_text(
        "sa: brightsmile-sa@brightsmile-demo-project.iam.gserviceaccount.com\n"
        "GEMINI_API_KEY: ${SECRET_MANAGER:brightsmile-gemini-api-key}\n",
        encoding="utf-8",
    )

    clean_report = SyntheticHygieneScanner().scan_directory(tmp_path)
    assert clean_report.passed is True
    assert clean_report.findings == []

    # Disallowed real-looking PHI (assembled dynamically to keep test file hygiene-clean)
    fake_ssn = "412-" + "88-9012"
    fake_phone = "(415) " + "821-9000"
    fake_email = "patient.real@" + "gmail.com"
    (tmp_path / "src_leak.py").write_text(
        f'SSN = "{fake_ssn}"\nPHONE = "{fake_phone}"\nEMAIL = "{fake_email}"\n',
        encoding="utf-8",
    )

    dirty_report = SyntheticHygieneScanner().scan_directory(tmp_path)
    assert dirty_report.passed is False
    phi_findings = [f for f in dirty_report.findings if f.rule_id == "REAL_PHI_PII"]
    assert len(phi_findings) == 3


def test_scanner_ignores_runtime_and_cache_directories(tmp_path: Path) -> None:
    """Ignored directories (.venv, data/runtime, logs) and binary suffixes are skipped."""
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "ignored.py").write_text(
        "KEY=" + "AI" + "zaSy" + ("Z" * 33), encoding="utf-8"
    )
    (tmp_path / "data" / "runtime").mkdir(parents=True)
    (tmp_path / "data" / "runtime" / "clinic.db").write_bytes(b"\x00sqlite")
    (tmp_path / "logs").mkdir()
    ignored_ssn = "412-" + "88-9012"
    (tmp_path / "logs" / "traces.jsonl").write_text(
        f'{{"note": "{ignored_ssn}"}}\n', encoding="utf-8"
    )
    (tmp_path / "clean.py").write_text('"""Clean module."""\n', encoding="utf-8")

    report = SyntheticHygieneScanner().scan_directory(tmp_path)

    assert report.passed is True
    assert report.files_scanned == 1
    assert report.findings == []


def test_scanner_detects_json_and_python_subscript_gemini_keys_and_depot_paths(
    tmp_path: Path,
) -> None:
    """JSON/Python subscript GEMINI_API_KEY leaks and internal depot paths are flagged."""
    key_name = "GEMINI_API_" + "KEY"
    (tmp_path / "cfg.json").write_text(
        f'{{"{key_name}": "real_secret_value_123"}}\n',
        encoding="utf-8",
    )
    (tmp_path / "env_leak.py").write_text(
        f'import os\nos.environ["{key_name}"] = "live_unprefixed_secret_12345"\n',
        encoding="utf-8",
    )
    (tmp_path / "doc.md").write_text(
        "see //" + "depot/team/foo.py\n",
        encoding="utf-8",
    )

    report = SyntheticHygieneScanner().scan_directory(tmp_path)

    assert report.passed is False
    by_file = {(f.file_path, f.rule_id) for f in report.findings}
    assert ("cfg.json", "SECRET_API_KEY") in by_file
    assert ("env_leak.py", "SECRET_API_KEY") in by_file
    assert ("doc.md", "GOOGLE_INTERNAL_REF") in by_file
