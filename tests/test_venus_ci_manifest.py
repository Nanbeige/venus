"""Contract tests for the Venus CI manifest and GPU smoke dry-runs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit
REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "tests" / "ci" / "venus_ci_manifest.json"


def test_venus_ci_manifest_schema_and_file_references() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    cases = manifest["cases"]
    assert len(cases) == 10
    ids = [c["id"] for c in cases]
    names = [c["name"] for c in cases]
    assert len(ids) == len(set(ids))
    assert len(names) == len(set(names))
    for case in cases:
        for arg in case["command"]:
            if arg.startswith("tests/") and arg.endswith(".py"):
                assert (REPO_ROOT / arg).is_file(), f"{case['name']} references missing file {arg}"
        for target in case.get("lint_targets", []):
            assert (REPO_ROOT / target).exists(), f"{case['name']} lint target missing: {target}"


def test_venus_gpu_smoke_all_cases_dry_run_cleanly(tmp_path: Path) -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for case in manifest["cases"]:
        if case["tier"] not in ("gpu", "live"):
            continue
        r = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "tests/ci/venus_gpu_smoke.py"),
                "--case",
                case["name"],
                "--output-dir",
                str(tmp_path),
                "--dry-run",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert r.returncode == 0, f"dry-run failed for {case['name']}: {r.stdout}\n{r.stderr}"
        receipt = json.loads((tmp_path / case["name"] / "receipt.json").read_text(encoding="utf-8"))
        assert receipt["status"] == "passed" and receipt["dry_run"] is True
