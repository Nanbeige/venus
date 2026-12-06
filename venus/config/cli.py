"""Minimal CLI for six-dimension Venus Config: validate (print command) and launch."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from venus.config.compiler import format_command, launch, validate
from venus.config.validate import ConfigError


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m venus.config",
        description="Venus six-dimension YAML config compiler & parameter gate",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate YAML config and print the compiled Slime launch command")
    p_val.add_argument("config", help="Path to YAML config file")
    p_val.add_argument(
        "--json", action="store_true", dest="as_json", help="Print compiled entrypoint/argv/env as JSON"
    )

    p_launch = sub.add_parser("launch", aliases=["run"], help="Validate YAML config and directly launch Slime")
    p_launch.add_argument("config", help="Path to YAML config file")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "validate":
            compiled = validate(args.config)
            if args.as_json:
                print(
                    json.dumps(
                        {
                            "entrypoint": compiled.entrypoint,
                            "argv": list(compiled.argv),
                            "env": compiled.env,
                            "working_dir": compiled.working_dir,
                        },
                        indent=2,
                    )
                )
            else:
                print(format_command(compiled))
            return 0
        if args.command in ("launch", "run"):
            return launch(args.config)
    except ConfigError as exc:
        print(f"ConfigError: {exc}", file=sys.stderr)
        return 2
    return 1
