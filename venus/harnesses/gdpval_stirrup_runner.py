"""Sandbox-side GDPval Stirrup driver with explicit file submissions."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import hashlib
import json
import os
import shutil
import signal
import subprocess
from pathlib import Path
from typing import Annotated, Any

import anyio
from pydantic import BaseModel, Field
from stirrup import Agent, aggregate_metadata
from stirrup.clients.chat_completions_client import ChatCompletionsClient
from stirrup.core.models import AssistantMessage, ImageContentBlock, Tool, ToolResult, ToolUseCountMetadata
from stirrup.tools.code_backends.base import CodeExecToolProvider, CommandResult
from stirrup.tools.view_image import ViewImageToolProvider
from stirrup.tools.web import WebToolProvider


def _safe_aggregate_metadata(metadata: Any) -> Any:
    """Serialize metadata without triggering Stirrup 0.2.0's Python 3.12 bug.

    The vendored wheel annotates a helper with an undefined ``T`` and raises
    NameError when aggregation is called.  Metadata is audit-only, so keeping
    the JSON-safe raw values is preferable to losing the entire trajectory.
    """
    try:
        return aggregate_metadata(metadata, return_json_serializable=True)
    except NameError as exc:
        if "T" not in str(exc):
            raise
        return _jsonable(metadata)


def _jsonable(value):
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if dataclasses.is_dataclass(value):
        return _jsonable(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return str(value) if isinstance(value, Path) else value


def _load_mcp_provider(path: Path):
    raw_servers = json.loads(path.read_text())
    if not raw_servers:
        return None
    from stirrup.tools.mcp import (
        MCPConfig,
        MCPToolProvider,
        SseServerConfig,
        StdioServerConfig,
        StreamableHttpServerConfig,
    )

    servers = {}
    for raw in raw_servers:
        if raw["transport"] == "stdio":
            server = StdioServerConfig(
                command=raw["command"], args=list(raw.get("args") or []), env=dict(raw.get("env") or {}) or None
            )
        else:
            config = SseServerConfig if raw["transport"] == "sse" else StreamableHttpServerConfig
            server = config(
                url=raw["url"],
                headers=dict(raw.get("headers") or {}) or None,
                timeout=float(raw.get("timeout_sec") or 120),
            )
        servers[raw["name"]] = server
    return MCPToolProvider(config=MCPConfig.model_validate({"mcpServers": servers}))


class PrunedImageClient(ChatCompletionsClient):
    """Bound accumulated images while preserving tool-message structure."""

    def __init__(self, *args: Any, image_keep: int = 0, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._image_keep = image_keep

    async def generate(self, messages, tools):  # type: ignore[override]
        if self._image_keep > 0:
            blocks = [
                (message, index, block)
                for message in messages
                for index, block in enumerate(getattr(message, "content", None) or [])
                if isinstance(block, ImageContentBlock)
            ]
            for message, index, _ in blocks[: max(0, len(blocks) - self._image_keep)]:
                message.content[index] = (
                    "[earlier image omitted to stay within the provider's per-conversation image limit]"
                )
        return await super().generate(messages, tools)


class SandboxCodeExecToolProvider(CodeExecToolProvider):
    """Whole-sandbox code execution rooted at the task working directory."""

    def __init__(self, workdir: str, *, shell_timeout: int, env=None) -> None:
        super().__init__(allowed_commands=None, shell_timeout=shell_timeout)
        self._workdir = Path(workdir)
        self._env = dict(env) if env is not None else None

    @property
    def temp_dir(self):
        return self._workdir

    async def __aenter__(self):
        self._workdir.mkdir(parents=True, exist_ok=True)
        return self.get_code_exec_tool()

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return None

    def _resolve(self, path):
        candidate = Path(path)
        return candidate if candidate.is_absolute() else self._workdir / candidate

    async def run_command(self, cmd, *, timeout=None):
        timeout = self._shell_timeout if timeout is None else timeout
        process = None
        try:
            with anyio.fail_after(timeout):
                process = await anyio.open_process(
                    ["bash", "-c", cmd],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    cwd=str(self._workdir),
                    env=self._env,
                    start_new_session=True,
                )
                stdout_chunks = []
                stderr_chunks = []

                async def read_stdout():
                    if process.stdout:
                        stdout_chunks.extend([chunk async for chunk in process.stdout])

                async def read_stderr():
                    if process.stderr:
                        stderr_chunks.extend([chunk async for chunk in process.stderr])

                async with anyio.create_task_group() as task_group:
                    task_group.start_soon(read_stdout)
                    task_group.start_soon(read_stderr)
                await process.wait()
                return CommandResult(
                    exit_code=process.returncode or 0,
                    stdout=b"".join(stdout_chunks).decode("utf-8", errors="replace"),
                    stderr=b"".join(stderr_chunks).decode("utf-8", errors="replace"),
                )
        except TimeoutError:
            if process:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                with anyio.move_on_after(5):
                    await process.wait()
            return CommandResult(
                exit_code=1,
                stdout="",
                stderr=f"Command timed out after {timeout} seconds",
                error_kind="timeout",
            )
        except Exception as exc:
            return CommandResult(exit_code=1, stdout="", stderr=str(exc), error_kind="execution_error")

    async def read_file_bytes(self, path):
        resolved = self._resolve(path)
        if not resolved.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        return resolved.read_bytes()

    async def write_file_bytes(self, path, content):
        resolved = self._resolve(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_bytes(content)

    async def file_exists(self, path):
        return self._resolve(path).is_file()

    async def is_directory(self, path):
        return self._resolve(path).is_dir()

    async def list_files(self, path):
        resolved = self._resolve(path)
        if not resolved.is_dir():
            return []
        return [str(child.relative_to(resolved)) for child in sorted(resolved.rglob("*")) if child.is_file()]

    async def view_image(self, path):
        resolved = self._resolve(path)
        if not resolved.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        if resolved.is_dir():
            raise ValueError(f"Path is a directory, not an image: {path}")
        return ImageContentBlock(data=resolved.read_bytes())


class FinishParams(BaseModel):
    """Completed work, submitted as absolute file paths."""

    summary: Annotated[str, Field(description="A brief summary of what you accomplished.")]
    paths: Annotated[
        list[str],
        Field(
            description="A list of ABSOLUTE file paths for the required output files. Do not submit folders, only files."
        ),
    ]


class AbandonParams(BaseModel):
    """Explanation for why the task cannot be completed."""

    reason: Annotated[str, Field(description="A brief reason why the task cannot be completed.")]


def path_problem(raw: Any, roots: list[Path]) -> str | None:
    if not isinstance(raw, str) or not raw:
        return "is empty"
    if not raw.startswith("/"):
        return "is not an absolute path"
    if Path(raw).is_symlink():
        return "is a symbolic link"
    try:
        resolved = Path(raw).resolve()
    except OSError as exc:
        return f"could not be resolved ({exc})"
    if not any(resolved == root or root in resolved.parents for root in roots):
        allowed = ", ".join(str(root) for root in roots)
        return f"resolves outside the writable roots ({allowed})"
    if not resolved.exists():
        return "does not exist"
    if resolved.is_dir():
        return "is a directory, not a file"
    if not resolved.is_file():
        return "is not a regular file"
    if resolved.stat().st_size == 0:
        return "is empty"
    return None


def partition_paths(paths: list[str], roots: list[Path]):
    accepted, rejected = [], []
    for raw in paths:
        problem = path_problem(raw, roots)
        if problem is None and any(Path(raw).resolve() == Path(prior).resolve() for prior in accepted):
            problem = "duplicates another submitted file"
        if problem is None:
            accepted.append(raw)
        else:
            rejected.append({"path": raw, "reason": problem})
    return accepted, rejected


def finish_tools(roots: list[Path]):
    async def finish_executor(params):
        if not params.summary.strip():
            return ToolResult(
                content="ERROR: finish requires a summary", metadata=ToolUseCountMetadata(), success=False
            )
        _, rejected = partition_paths(params.paths, roots)
        if rejected:
            details = "; ".join(f"{entry['path']} {entry['reason']}" for entry in rejected)
            return ToolResult(
                content=f"ERROR: these submitted paths are not valid deliverables: {details}. Submit absolute paths to existing files.",
                metadata=ToolUseCountMetadata(),
                success=False,
            )
        if not params.paths:
            return ToolResult(
                content="ERROR: no files submitted. Provide absolute paths to every deliverable, or use abandon_task_finish.",
                metadata=ToolUseCountMetadata(),
                success=False,
            )
        return ToolResult(content=params.summary, metadata=ToolUseCountMetadata(), success=True)

    async def abandon_executor(params):
        if not params.reason.strip():
            return ToolResult(
                content="ERROR: abandon_task_finish requires a reason", metadata=ToolUseCountMetadata(), success=False
            )
        return ToolResult(content=params.reason, metadata=ToolUseCountMetadata(), success=True)

    return [
        Tool[FinishParams, ToolUseCountMetadata](
            name="finish",
            description=(
                "Signal task completion and submit your work. Provide a brief summary and the absolute path of every "
                "deliverable file. Note that you will need a separate turn to finish."
            ),
            parameters=FinishParams,
            executor=finish_executor,
        ),
        Tool[AbandonParams, ToolUseCountMetadata](
            name="abandon_task_finish",
            description=(
                "Signal that you cannot complete the task, with a brief reason, instead of submitting files. "
                "Use only when required inputs are missing, a hard dependency is unavailable, or the request is incoherent."
            ),
            parameters=AbandonParams,
            executor=abandon_executor,
        ),
    ]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_submission(paths, roots, submission_dir):
    (submission_dir / "files").mkdir(parents=True, exist_ok=True)
    accepted, rejected = partition_paths(paths, roots)
    artifacts = []
    for raw in accepted:
        source = Path(raw).resolve()
        bundle_relative = Path("files") / source.relative_to("/")
        destination = submission_dir / bundle_relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(source, destination)
        except OSError as exc:
            rejected.append({"path": raw, "reason": f"could not be copied ({exc})"})
            continue
        artifacts.append(
            {
                "submitted_path": raw,
                "bundle_path": str(bundle_relative),
                "sha256": sha256_file(destination),
                "size_bytes": destination.stat().st_size,
            }
        )
    return artifacts, rejected


def count_turns(history):
    return sum(1 for messages in history for message in messages if isinstance(message, AssistantMessage))


async def run(args: argparse.Namespace) -> int:
    submission_dir = Path(args.submission_dir)
    metadata_path = Path(args.run_metadata_file)
    roots = [Path(path).resolve() for path in json.loads(args.submittable_roots)]
    submission_dir.mkdir(parents=True, exist_ok=True)
    finish_params, history, metadata, error = None, [], {}, None
    try:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
        system_prompt = Path(args.system_prompt_file).read_text(encoding="utf-8")
        if not system_prompt.strip():
            raise ValueError("Stirrup system prompt must not be empty")
        client = PrunedImageClient(
            model=args.model,
            base_url=os.environ["OPENAI_BASE_URL"],
            api_key=os.environ.get("OPENAI_API_KEY", "sk-rllm-gateway"),
            max_tokens=args.max_tokens,
            context_window_tokens=args.context_window_tokens,
            reasoning_effort=args.reasoning_effort,
            image_keep=args.max_history_images,
        )
        exec_env = SandboxCodeExecToolProvider(
            args.workdir,
            shell_timeout=args.shell_timeout,
            env={**os.environ, "HOME": args.workdir, "PWD": args.workdir},
        )
        tools = [exec_env]
        if args.enable_web:
            tools.append(WebToolProvider())
        if args.enable_vision:
            tools.append(ViewImageToolProvider(exec_env))
        if args.mcp_config:
            provider = _load_mcp_provider(Path(args.mcp_config))
            if provider is not None:
                tools.append(provider)
        agent = Agent(
            client=client,
            name=args.agent_name,
            max_turns=args.max_turns,
            system_prompt=system_prompt,
            tools=tools,
            finish_tool=finish_tools(roots),
            context_summarization_cutoff=args.context_summarization_cutoff,
        )
        async with agent.session(
            cache_on_interrupt=False, skills_dir=Path(args.skills_dir) if args.skills_dir else None
        ) as session:
            finish_params, history, metadata = await session.run(prompt)
    except Exception as exc:
        error = exc

    artifacts, rejected = [], []
    if error is not None:
        termination = {"type": "error", "reason": f"{type(error).__name__}: {error}"}
    elif isinstance(finish_params, FinishParams):
        termination = {
            "type": "finish",
            "summary": finish_params.summary,
            "submitted_paths": list(finish_params.paths),
        }
        try:
            artifacts, rejected = stage_submission(finish_params.paths, roots, submission_dir)
            if rejected or not artifacts or not finish_params.summary.strip():
                termination["type"] = "invalid_finish"
        except OSError as exc:
            termination.update(type="error", reason=f"{type(exc).__name__}: {exc}")
    elif isinstance(finish_params, AbandonParams):
        termination = {
            "type": "abandon_task_finish" if finish_params.reason.strip() else "invalid_finish",
            "reason": finish_params.reason,
        }
    else:
        termination = {"type": "max_turns_exhausted"}
    manifest = {
        "schema_version": 1,
        "termination": termination,
        "artifacts": artifacts,
        "rejected_paths": rejected,
    }
    (submission_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(
            {
                "termination": termination,
                "turns": count_turns(history),
                "metadata": _safe_aggregate_metadata(metadata),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    if args.trace_file:
        Path(args.trace_file).parent.mkdir(parents=True, exist_ok=True)
        Path(args.trace_file).write_text(
            json.dumps(
                {
                    "history": _jsonable(history),
                    "metadata": _jsonable(metadata),
                    "finish": _jsonable(finish_params),
                    "termination": termination,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    if args.final_file:
        Path(args.final_file).write_text(json.dumps(_jsonable(finish_params), ensure_ascii=False) + "\n")
    return 0 if termination["type"] in {"finish", "abandon_task_finish"} else 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-file", required=True)
    parser.add_argument("--system-prompt-file", required=True)
    parser.add_argument("--submission-dir", required=True)
    parser.add_argument("--run-metadata-file", required=True)
    parser.add_argument("--submittable-roots", required=True)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--agent-name", default="stirrup-solver")
    parser.add_argument("--max-turns", type=int, default=250)
    parser.add_argument("--shell-timeout", type=int, default=600)
    parser.add_argument("--max-tokens", type=int, default=64000)
    parser.add_argument("--context-window-tokens", type=int, default=200000)
    parser.add_argument("--context-summarization-cutoff", type=float, default=0.7)
    parser.add_argument("--reasoning-effort")
    parser.add_argument("--max-history-images", type=int, default=0)
    parser.add_argument("--enable-web", action="store_true")
    parser.add_argument("--enable-vision", action="store_true")
    parser.add_argument("--mcp-config")
    parser.add_argument("--skills-dir")
    parser.add_argument("--trace-file")
    parser.add_argument("--final-file")
    raise SystemExit(asyncio.run(run(parser.parse_args())))


if __name__ == "__main__":
    main()
