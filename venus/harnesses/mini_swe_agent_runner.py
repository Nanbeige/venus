"""Venus-owned MCP and Skill prompt adapter for the SWE Harness family."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import urllib.request
from pathlib import Path
from typing import Any


class StdioMcpClient:
    """Small lifecycle-complete client for sandbox-local stdio MCP servers."""

    def __init__(self, name: str, config: dict[str, Any]) -> None:
        self.name = name
        self.config = config
        self.process: subprocess.Popen[str] | None = None
        self._next_id = 0

    def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if self.process is None or self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError(f"MCP server {self.name!r} is not running")
        self._next_id += 1
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": self._next_id,
            "method": method,
        }
        if params is not None:
            payload["params"] = params
        self.process.stdin.write(json.dumps(payload) + "\n")
        self.process.stdin.flush()
        while line := self.process.stdout.readline():
            message = json.loads(line)
            if message.get("id") != self._next_id:
                continue
            if message.get("error") is not None:
                raise RuntimeError(f"MCP {method} failed: {message['error']}")
            return dict(message.get("result") or {})
        raise RuntimeError(f"MCP server {self.name!r} closed stdout")

    def start(self) -> list[dict[str, Any]]:
        transport = self.config.get("transport", "stdio")
        if transport != "stdio":
            raise ValueError(f"SWE-family compatibility adapter does not support {transport!r} MCP")
        env = {
            **os.environ,
            **{str(key): str(value) for key, value in (self.config.get("env") or {}).items()},
        }
        self.process = subprocess.Popen(
            [str(self.config["command"]), *map(str, self.config.get("args") or [])],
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
                "clientInfo": {"name": "venus-swe-compat", "version": "1"},
            },
        )
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        self.process.stdin.flush()
        return list(self._request("tools/list").get("tools") or [])

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        result = self._request("tools/call", {"name": name, "arguments": arguments})
        return "\n".join(
            str(item.get("text") or item.get("data") or item)
            for item in result.get("content") or []
            if isinstance(item, dict)
        )

    def close(self) -> None:
        if self.process is None:
            return
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=5)


def load_skills(root: Path) -> str:
    sections = []
    if root.is_dir():
        for skill_file in sorted(root.glob("*/SKILL.md")):
            sections.append(f"## Skill: {skill_file.parent.name}\n\n{skill_file.read_text()}")
    return "\n\n".join(sections)


def _model_request(endpoint: str, body: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        os.environ["OPENAI_BASE_URL"].rstrip("/") + endpoint,
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read())


def _exposed_tools(
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, StdioMcpClient]]:
    tools: list[dict[str, Any]] = []
    clients: dict[str, StdioMcpClient] = {}
    try:
        for server_name, server in config.items():
            client = StdioMcpClient(str(server_name), dict(server))
            clients[str(server_name)] = client
            for definition in client.start():
                tools.append(
                    {
                        "name": f"mcp__{server_name}__{definition['name']}",
                        "description": str(definition.get("description") or ""),
                        "parameters": definition.get("inputSchema") or {"type": "object"},
                    }
                )
    except Exception:
        for client in clients.values():
            client.close()
        raise
    return tools, clients


def _call(clients: dict[str, StdioMcpClient], name: str, arguments: str) -> str:
    try:
        prefix, server, tool = name.split("__", maxsplit=2)
        if prefix != "mcp" or not server or not tool:
            raise ValueError(f"malformed MCP tool name: {name!r}")
        parsed = json.loads(arguments or "{}")
        if not isinstance(parsed, dict):
            raise ValueError("MCP tool arguments must be a JSON object")
        return clients[server].call(tool, parsed)
    except (KeyError, ValueError, RuntimeError) as exc:
        return f"[error] {exc}"


def run_tool_turn(prompt: str, model: str, protocol: str, config: dict[str, Any]) -> str:
    tools, clients = _exposed_tools(config)
    results: list[str] = []
    try:
        if protocol == "responses":
            body: dict[str, Any] = {
                "model": model,
                "input": prompt,
                "tools": [{"type": "function", **tool} for tool in tools],
                "tool_choice": "auto",
                "stream": False,
            }
            for _ in range(8):
                response = _model_request("/responses", body)
                calls = [item for item in response.get("output") or [] if item.get("type") == "function_call"]
                if not calls:
                    break
                outputs = []
                for call in calls:
                    output = _call(
                        clients,
                        str(call["name"]),
                        str(call.get("arguments") or "{}"),
                    )
                    results.append(f"{call['name']}: {output}")
                    outputs.append(
                        {
                            "type": "function_call_output",
                            "call_id": call["call_id"],
                            "output": output,
                        }
                    )
                body = {
                    "model": model,
                    "previous_response_id": response["id"],
                    "input": outputs,
                    "tools": body["tools"],
                    "stream": False,
                }
        else:
            messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
            chat_tools = [{"type": "function", "function": tool} for tool in tools]
            for _ in range(8):
                response = _model_request(
                    "/chat/completions",
                    {
                        "model": model,
                        "messages": messages,
                        "tools": chat_tools,
                        "tool_choice": "auto",
                        "stream": False,
                    },
                )
                assistant = dict(response["choices"][0]["message"])
                messages.append(assistant)
                calls = assistant.get("tool_calls") or []
                if not calls:
                    break
                for call in calls:
                    function = call["function"]
                    output = _call(
                        clients,
                        str(function["name"]),
                        str(function.get("arguments") or "{}"),
                    )
                    results.append(f"{function['name']}: {output}")
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "content": output,
                        }
                    )
    finally:
        for client in clients.values():
            client.close()
    return "\n".join(results)


def prepare_prompt(
    *,
    prompt: str,
    model: str,
    protocol: str,
    mcp: dict[str, Any],
    skills_root: Path,
) -> str:
    skills = load_skills(skills_root)
    enriched = prompt
    if skills:
        enriched = f"Follow these Skills while solving the task.\n\n{skills}\n\n# Task\n\n{prompt}"
    tool_results = run_tool_turn(enriched, model, protocol, mcp) if mcp else ""
    if tool_results:
        enriched += f"\n\n# MCP tool results\n\n{tool_results}"
    return enriched


def main(default_protocol: str = "responses") -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-file", required=True)
    parser.add_argument("--output-file", required=True)
    parser.add_argument("--mcp-config", required=True)
    parser.add_argument("--skills-root", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--protocol", choices=("chat", "responses"), default=default_protocol)
    args = parser.parse_args()
    result = prepare_prompt(
        prompt=Path(args.prompt_file).read_text(),
        model=args.model,
        protocol=args.protocol,
        mcp=json.loads(Path(args.mcp_config).read_text()),
        skills_root=Path(args.skills_root),
    )
    Path(args.output_file).write_text(result)


if __name__ == "__main__":
    main()
