#!/usr/bin/env python3
"""Unified local / container runner for the Venus CI manifest."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = Path(__file__).resolve().parent / "venus_ci_manifest.json"


def load_manifest() -> dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def select_cases(manifest: dict[str, Any], tier: str | None, cases: list[str] | None) -> list[dict[str, Any]]:
    all_cases = manifest["cases"]
    if cases:
        wanted = set(cases)
        selected = [c for c in all_cases if c["name"] in wanted or c["id"] in wanted]
        missing = wanted - ({c["name"] for c in selected} | {c["id"] for c in selected})
        if missing:
            raise ValueError(f"unknown CI case(s): {sorted(missing)}")
        return selected
    if tier in (None, "all"):
        return [c for c in all_cases if c["tier"] != "live"]
    return [c for c in all_cases if c["tier"] == tier]


def _resolve_ruff() -> str | None:
    cand = Path(sys.executable).parent / "ruff"
    if cand.is_file():
        return str(cand)
    return shutil.which("ruff")


def run_case(case: dict[str, Any], *, dry_run: bool, output_dir: Path | None) -> dict[str, Any]:
    t0 = time.monotonic()
    cmd = [sys.executable if case["command"][0] == "python" else case["command"][0], *case["command"][1:]]
    if dry_run and case["tier"] in ("gpu", "live"):
        cmd.append("--dry-run")
    if output_dir is not None and case["tier"] in ("gpu", "live"):
        cmd.extend(["--output-dir", str(output_dir)])

    lint_cmd: list[str] | None = None
    if case.get("lint_targets"):
        ruff = _resolve_ruff()
        if ruff:
            lint_cmd = [ruff, "check", "--target-version", "py310", *case["lint_targets"]]

    if dry_run and case["tier"] not in ("gpu", "live"):
        return {"id": case["id"], "name": case["name"], "status": "dry_run", "cmd": cmd, "lint_cmd": lint_cmd}

    if lint_cmd is not None and not dry_run:
        lr = subprocess.run(lint_cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=120)
        if lr.returncode != 0:
            return {
                "id": case["id"],
                "name": case["name"],
                "status": "failed",
                "stage": "ruff",
                "returncode": lr.returncode,
                "duration_sec": round(time.monotonic() - t0, 2),
                "output": (lr.stdout + "\n" + lr.stderr)[-2000:],
            }

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")
    r = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=case["timeout_seconds"])
    return {
        "id": case["id"],
        "name": case["name"],
        "tier": case["tier"],
        "status": "passed" if r.returncode == 0 else "failed",
        "returncode": r.returncode,
        "duration_sec": round(time.monotonic() - t0, 2),
        "tail": (r.stdout + "\n" + r.stderr).splitlines()[-10:],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Venus CI manifest.")
    parser.add_argument("--list", action="store_true", help="List manifest cases and exit.")
    parser.add_argument("--tier", choices=["cpu-host", "cpu-torch", "gpu", "live", "all"], default=None)
    parser.add_argument("--case", action="append", default=None, help="Case id (C1/G0) or name; repeatable.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    manifest = load_manifest()
    if args.list:
        for c in manifest["cases"]:
            print(f"{c['id']:3s} | {c['tier']:9s} | gpu={c['gpus']} | {c['name']}")
        return 0

    selected = select_cases(manifest, args.tier, args.case)
    results = [run_case(c, dry_run=args.dry_run, output_dir=args.output_dir) for c in selected]
    failed = [r for r in results if r["status"] == "failed"]
    summary = {"total": len(results), "failed": len(failed), "results": results}
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    for r in results:
        print(f"[{r['status'].upper():7s}] {r['id']:3s} {r['name']} ({r.get('duration_sec', 0)}s)")
        if r["status"] == "failed":
            for line in r.get("tail", []):
                print("   ", line)
            if r.get("output"):
                print(r["output"])
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
