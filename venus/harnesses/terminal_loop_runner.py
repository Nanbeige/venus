"""Sandbox-side OpenAI tool loop used by terminal-loop."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import subprocess
import urllib.request
from pathlib import Path

from venus.harness.tool_runtime import (
    JsonlEventSink,
    NativeToolContext,
    ToolExecutor,
    ToolInvocation,
    ToolState,
    create_builtin_native_registry,
)

NATIVE_TOOLS = create_builtin_native_registry()
TOOLS = [definition.to_openai_tool() for definition in NATIVE_TOOLS.definitions().values()]


class StdioMcpClient:
    """Small MCP stdio client used by the Venus-owned compatibility loop."""

    def __init__(self, name: str, config: dict) -> None:
        self.name = name
        self.config = config
        self.process: subprocess.Popen[str] | None = None
        self.next_id = 0

    def _request(self, method: str, params: dict | None = None) -> dict:
        if self.process is None or self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError(f"MCP server {self.name!r} is not running")
        self.next_id += 1
        request_id = self.next_id
        payload = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            payload["params"] = params
        self.process.stdin.write(json.dumps(payload) + "\n")
        self.process.stdin.flush()
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError(f"MCP server {self.name!r} closed stdout")
            message = json.loads(line)
            if message.get("id") != request_id:
                continue
            if message.get("error") is not None:
                raise RuntimeError(f"MCP {method} failed: {message['error']}")
            return dict(message.get("result") or {})

    def start(self) -> list[dict]:
        command = [
            str(self.config["command"]),
            *map(str, self.config.get("args") or []),
        ]
        env = {
            **os.environ,
            **{str(key): str(value) for key, value in (self.config.get("env") or {}).items()},
        }
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=env,
        )
        self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "venus-terminal-loop", "version": "1"},
            },
        )
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        self.process.stdin.flush()
        return list(self._request("tools/list").get("tools") or [])

    def call(self, name: str, arguments: dict) -> str:
        result = self._request("tools/call", {"name": name, "arguments": arguments})
        content = result.get("content") or []
        return "\n".join(
            str(item.get("text") or item.get("data") or item) for item in content if isinstance(item, dict)
        )

    def close(self) -> None:
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()


def _load_mcp_tools(path: str | None) -> tuple[list[dict], dict[str, StdioMcpClient]]:
    if not path:
        return [], {}
    raw = json.loads(Path(path).read_text())
    tools: list[dict] = []
    clients: dict[str, StdioMcpClient] = {}
    try:
        for server_name, config in raw.items():
            transport = config.get("transport", "stdio")
            if transport != "stdio":
                raise ValueError(f"terminal-loop compatibility adapter does not support {transport!r} MCP")
            client = StdioMcpClient(str(server_name), dict(config))
            clients[str(server_name)] = client
            for definition in client.start():
                native_name = str(definition["name"])
                exposed_name = f"mcp__{server_name}__{native_name}"
                tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": exposed_name,
                            "description": str(definition.get("description") or ""),
                            "parameters": definition.get("inputSchema") or {"type": "object"},
                        },
                    }
                )
    except Exception:
        for client in clients.values():
            client.close()
        raise
    return tools, clients


def _chat_request(body: dict) -> dict:
    request = urllib.request.Request(
        os.environ["OPENAI_BASE_URL"].rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read())


async def run(args: argparse.Namespace) -> int:
    messages = [
        {"role": "user", "content": Path(args.prompt_file).read_text()},
    ]
    trace = Path(args.trace_file)
    trace.parent.mkdir(parents=True, exist_ok=True)
    final = ""
    executor = ToolExecutor(JsonlEventSink(args.tool_events_file))
    native_context = NativeToolContext(
        session_id=args.session_id,
        harness="terminal-loop",
        sandbox_id=args.sandbox_id,
        workdir=args.workdir,
    )
    mcp_tools, mcp_clients = await asyncio.to_thread(_load_mcp_tools, args.mcp_config)
    try:
        with trace.open("w") as stream:
            return_code = await _run_loop(
                args,
                messages,
                trace_stream=stream,
                mcp_tools=mcp_tools,
                mcp_clients=mcp_clients,
                executor=executor,
                native_context=native_context,
            )
            final = return_code
    finally:
        for client in mcp_clients.values():
            await asyncio.to_thread(client.close)
    Path(args.final_file).write_text(final + "\n")
    return 0 if final else 2


async def _run_loop(
    args: argparse.Namespace,
    messages: list[dict],
    *,
    trace_stream,
    mcp_tools: list[dict],
    mcp_clients: dict[str, StdioMcpClient],
    executor: ToolExecutor,
    native_context: NativeToolContext,
) -> str:
    final = ""
    for step in range(args.max_steps):
        response = await asyncio.to_thread(
            _chat_request,
            {
                "model": args.model,
                "messages": messages,
                "tools": [*TOOLS, *mcp_tools],
                "tool_choice": "auto",
                "temperature": 0,
                "max_tokens": args.max_tokens,
            },
        )
        assistant = dict(response["choices"][0]["message"])
        messages.append(assistant)
        event = {"step": step, "message": assistant, "tool_results": []}
        calls = list(assistant.get("tool_calls") or [])
        if not calls:
            final = str(assistant.get("content") or "")
            trace_stream.write(json.dumps(event, ensure_ascii=False) + "\n")
            break
        for call in calls:
            function = dict(call.get("function") or {})
            tool_name = str(function.get("name") or "")
            if tool_name.startswith("mcp__"):
                try:
                    _, server_name, native_name = tool_name.split("__", maxsplit=2)
                    arguments = json.loads(function.get("arguments") or "{}")
                    if not isinstance(arguments, dict):
                        raise ValueError("MCP tool arguments must be a JSON object")
                    result = await asyncio.to_thread(mcp_clients[server_name].call, native_name, arguments)
                except (KeyError, ValueError, RuntimeError) as exc:
                    result = f"[error] {exc}"
                messages.append({"role": "tool", "tool_call_id": call.get("id"), "content": result})
                event["tool_results"].append({"tool_call_id": call.get("id"), "output": result})
                continue
            try:
                definition = NATIVE_TOOLS.resolve(tool_name)
            except ValueError:
                result = f"unsupported tool: {tool_name!r}"
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id"),
                        "content": result,
                    }
                )
                event["tool_results"].append({"tool_call_id": call.get("id"), "output": result})
                continue
            try:
                parsed_args = json.loads(function.get("arguments") or "{}")
                arguments = parsed_args if isinstance(parsed_args, dict) else {}
            except json.JSONDecodeError:
                arguments = {}
            invocation = ToolInvocation(
                tool_name=tool_name,
                arguments=arguments,
                policy=dataclasses.replace(definition.policy, timeout_sec=args.command_timeout),
                tool_call_id=(None if call.get("id") is None else str(call.get("id"))),
                session_id=args.session_id,
                harness="terminal-loop",
                sandbox_id=args.sandbox_id,
            )
            outcome = await executor.execute(invocation, definition.handler, native_context, arguments)
            if outcome.state is ToolState.SUCCEEDED:
                result = str(outcome.output or "")
            elif outcome.state is ToolState.TIMED_OUT:
                result = f"command timed out after {args.command_timeout}s"
            else:
                result = f"[error] {outcome.error_message or outcome.state.value}"
            messages.append({"role": "tool", "tool_call_id": call.get("id"), "content": result})
            event["tool_results"].append({"tool_call_id": call.get("id"), "output": result})
        trace_stream.write(json.dumps(event, ensure_ascii=False) + "\n")
        trace_stream.flush()
    return final


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-file", required=True)
    parser.add_argument("--trace-file", required=True)
    parser.add_argument("--final-file", required=True)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--mcp-config")
    parser.add_argument("--model", default="slime-actor")
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--command-timeout", type=int, default=120)
    parser.add_argument(
        "--tool-events-file",
        default="/logs/agent/tool-runtime/events.jsonl",
    )
    parser.add_argument("--session-id", default=os.environ.get("SESSION_ID"))
    parser.add_argument("--sandbox-id", default=os.environ.get("SANDBOX_ID"))
    raise SystemExit(asyncio.run(run(parser.parse_args())))


if __name__ == "__main__":
    main()
