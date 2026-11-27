#!/usr/bin/env python3
"""Standalone offline validator for BrightSmile Gemini Enterprise manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def _ensure_src_on_path() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    src_dir = repo_root / "src"
    if src_dir.is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


def main(argv: list[str] | None = None) -> int:
    """Validate Gemini Enterprise deployment files and return process exit code."""
    _ensure_src_on_path()
    from brightsmile.deploy.validator import GeminiEnterpriseValidator

    parser = argparse.ArgumentParser(
        description="Validate BrightSmile Gemini Enterprise deployment manifests offline."
    )
    parser.add_argument(
        "--dir",
        dest="deploy_dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Path to the Gemini Enterprise deployment directory.",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Emit validation report as JSON.",
    )
    args = parser.parse_args(argv)

    validator = GeminiEnterpriseValidator(deploy_dir=args.deploy_dir)
    report = validator.validate_all()

    if args.json_output:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        status = "PASS" if report.valid else "FAIL"
        print(
            f"Gemini Enterprise Validation: {status} "
            f"({len(report.checked_files)} files checked, {len(report.issues)} issues)"
        )
        for issue in report.issues:
            print(f"  - [{issue.severity.upper()}] {issue.file} ({issue.check}): {issue.message}")

    return 0 if report.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
