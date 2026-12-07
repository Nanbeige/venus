"""Shared idempotent installation and MCP runtime helpers for Venus CLI harnesses.

Each installer follows the same contract:
1. Precheck whether the target CLI/venv is already baked into the sandbox image.
2. Install required OS packages and build tools across Debian/Alpine/RHEL images.
3. Provision an isolated `uv` venv or npm/binary toolchain with bounded retry loops.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import os
import re
import shlex
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from venus.config.tool_config import HarnessExtensions, McpTransport
from venus.harness.tool_runtime.installer import install_tool_runtime
from venus.sandbox.platform import platform_for
from venus.sandbox.protocol import EXIT_TIME_BUDGET_EXCEEDED, exec_and_wait
from venus.sandbox.system_packages import INSTALL_ATTEMPTS, install_system_packages, retry_shell_function

_EXECUTION_KWARGS: contextvars.ContextVar[Mapping[str, Any] | None] = contextvars.ContextVar(
    "venus_harness_execution_kwargs", default=None
)
_EXECUTION_EXTENSIONS: contextvars.ContextVar[HarnessExtensions | None] = contextvars.ContextVar(
    "venus_harness_execution_extensions", default=None
)
_RESOLVED_MCP_COMMANDS: contextvars.ContextVar[Mapping[str, str] | None] = contextvars.ContextVar(
    "venus_resolved_mcp_commands", default=None
)
_NODE_MAJOR = "22"
_NODE_DIR = "/opt/node"
# nodejs.org is reachable from a TCloud sandbox; nvm's own installer host is not.
_NODE_DIST_BASE = "https://nodejs.org/dist"
_NODE_RELEASE_INDEX = f"{_NODE_DIST_BASE}/index.json"
# Used only when the release index cannot be parsed, so the install still proceeds.
_NODE_FALLBACK_VERSION = "v22.23.3"

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def harness_execution_scope(kwargs: Mapping[str, Any]) -> Generator[None, None, None]:
    token = _EXECUTION_KWARGS.set(dict(kwargs))
    try:
        yield
    finally:
        _EXECUTION_KWARGS.reset(token)


@contextlib.contextmanager
def harness_extensions_scope(
    extensions: HarnessExtensions,
) -> Generator[None, None, None]:
    token = _EXECUTION_EXTENSIONS.set(extensions)
    command_token = _RESOLVED_MCP_COMMANDS.set({})
    try:
        yield
    finally:
        _RESOLVED_MCP_COMMANDS.reset(command_token)
        _EXECUTION_EXTENSIONS.reset(token)


def execution_kwargs() -> Mapping[str, Any]:
    return _EXECUTION_KWARGS.get() or {}


def execution_extensions() -> HarnessExtensions:
    return _EXECUTION_EXTENSIONS.get() or HarnessExtensions()


async def prepare_execution_extensions(sb: Any, *, session_id: str, harness: str, sandbox_id: str | None) -> None:
    del session_id, sandbox_id
    if harness == "terminal-loop":
        await install_tool_runtime(sb)


async def provision_direct_mcp_servers(sb: Any) -> None:
    """Provision direct stdio servers and resolve their executable paths."""

    tools = execution_extensions().tools
    resolved = _RESOLVED_MCP_COMMANDS.get()
    if resolved is None:
        raise RuntimeError("direct MCP provisioning requires an extension scope")
    resolved_commands = dict(resolved)
    for server in tools.mcp_servers:
        if server.transport is not McpTransport.STDIO:
            continue
        if server.install is not None:
            await sb.exec(
                f"bash -lc {shlex.quote(server.install.shell)}",
                user=server.install.user or "root",
                env=dict(server.install.env),
                # Tool configuration normalizes durations to floats, while the
                # TCloud execute API requires its timeout JSON field to be an
                # integer. Keep the provider boundary strict for integral
                # second durations such as GDPval's 120-second installer.
                timeout=int(server.install.timeout_sec),
                check=True,
                idempotent=False,
            )
        result = await sb.exec(
            f"command -v {shlex.quote(str(server.command))}",
            user="agent",
            timeout=30,
            idempotent=True,
        )
        if not isinstance(result, tuple) or len(result) < 3:
            raise RuntimeError(
                f"could not resolve direct stdio MCP command {server.command!r} for server {server.name!r}"
            )
        code, stdout, stderr = result[:3]
        executable = str(stdout).strip().splitlines()[0] if str(stdout).strip() else ""
        if code != 0 or not executable:
            detail = str(stderr or stdout).strip()[-500:]
            raise RuntimeError(
                f"direct stdio MCP command {server.command!r} for server "
                f"{server.name!r} is not available" + (f": {detail}" if detail else "")
            )
        resolved_commands[server.name] = executable
    _RESOLVED_MCP_COMMANDS.set(resolved_commands)


def configured_mcp_servers() -> dict[str, dict[str, Any]]:
    tools = execution_extensions().tools
    if not tools.mcp_servers:
        return {}
    result: dict[str, dict[str, Any]] = {}
    resolved_commands = _RESOLVED_MCP_COMMANDS.get() or {}
    for server in tools.mcp_servers:
        if server.transport is McpTransport.STDIO:
            payload: dict[str, Any] = {
                "transport": server.transport.value,
                "command": resolved_commands.get(server.name, server.command),
                "args": list(server.args),
                "timeout_sec": server.timeout_sec,
            }
            if server.env:
                payload["env"] = _resolved_values(server.env)
        else:
            payload = {
                "url": server.url,
                "transport": server.transport.value,
                "timeout_sec": server.timeout_sec,
            }
            if server.headers:
                payload["headers"] = _resolved_values(server.headers)
        result[server.name] = payload
    return result


def timeout_seconds_to_milliseconds(value: Any) -> int:
    """Convert a target-normalized timeout from seconds to milliseconds."""

    return int(float(value) * 1000)


async def upload_skill_sources(sb: Any, destination: str, *, user: str = "agent") -> None:
    for source in execution_extensions().skills.sources:
        await sb.upload_dir(str(source.path), destination, user=user)


def _resolved_values(values: Mapping[str, Any]) -> dict[str, str]:
    return {str(key): str(value) for key, value in values.items()}


async def prepare_control_dir(sb, session_id: str, *, owner: str = "agent") -> str:
    """Create an ephemeral per-session control directory outside the workspace."""

    component = re.sub(r"[^a-zA-Z0-9._-]+", "-", str(session_id)).strip(".-")
    path = f"/tmp/venus-harness/{component or 'session'}"
    await sb.exec(
        f"mkdir -p {shlex.quote(path)} && chown -R {shlex.quote(owner)}:{shlex.quote(owner)} {shlex.quote(path)}",
        user="root",
        check=True,
        timeout=30,
        idempotent=True,
    )
    return path


def extra_arguments(ctx_kwargs: Mapping[str, Any], key: str = "extra_args") -> str:
    return " ".join(shlex.quote(item) for item in ctx_kwargs.get(key, []))


def harness_environment(required: Mapping[str, str], configured: Mapping[str, Any] | None) -> dict[str, str]:
    return {
        **dict(required),
        **{str(key): str(value) for key, value in dict(configured or {}).items()},
    }


def _node_setup_command(minimum_version: str = "22.23.3") -> str:
    """Reuse a qualifying runtime in the requested major, or install its latest release.

    Check both PATH and the cached official build: a cached Node 22 must not
    satisfy a CLI requiring Node 24. The minimum also serves as the fallback
    when the release index is unavailable.
    """

    major = minimum_version.split(".")[0]
    version_check = shlex.quote(
        "const v=process.versions.node.split('.').map(Number);"
        f"const m={minimum_version!r}.split('.').map(Number);"
        "process.exit(v[0]===m[0] && (v[1]>m[1] || "
        "(v[1]===m[1] && v[2]>=m[2])) ? 0 : 1)"
    )

    return (
        retry_shell_function() + "node_ok() { command -v node >/dev/null 2>&1 && command -v npm >/dev/null 2>&1 && "
        f"node -e {version_check}; }}; "
        "if node_ok; then "
        'node_bin=$(dirname "$(command -v node)"); '
        "elif command -v apk >/dev/null 2>&1; then "
        f'echo "Alpine Node.js is older than required major {major}" >&2; exit 1; '
        "else "
        # An official tarball is self-contained, so this works the same whether or not
        # the image already carries an older apt-installed Node.
        f'node_dist=$(uname -m | sed "s/^x86_64$/x64/; s/^aarch64$/arm64/"); '
        f'node_home={shlex.quote(_NODE_DIR)}; mkdir -p "$node_home"; '
        f'if ! "$node_home/bin/node" -e {version_check} 2>/dev/null; then '
        f"node_version=$( (curl -fsSL --retry 3 {shlex.quote(_NODE_RELEASE_INDEX)} | "
        "tr '{' '\\n' | "
        f"""awk -F'"' '/"version":"v{major}\\.[0-9.]*"/ && !found {{ for (i=1; i<=NF; i++) if ($i == "version") {{ print $(i+2); found=1; break }} }}') || true ); """
        f'[ -n "$node_version" ] || node_version={shlex.quote("v" + minimum_version)}; '
        "retry node-download 3 curl -fsSL --retry 3 -o /tmp/node.tar.xz "
        f'"{_NODE_DIST_BASE}/$node_version/node-$node_version-linux-$node_dist.tar.xz"; '
        'tar -xJf /tmp/node.tar.xz -C "$node_home" --strip-components=1; fi; '
        'node_bin="$node_home/bin"; export PATH="$node_bin:$PATH"; '
        "fi; "
        'node_bin=$(dirname "$(command -v node)"); '
    )


# ``astral.sh/uv/install.sh`` only redirects to a github.com release asset, which a
# TCloud sandbox cannot reach: the download hangs and the install dies with curl
# (18)/(128) before the Harness starts.  pip over the configured index is reachable,
# so try that first and keep the official installer as the fallback for hosts that
# have no usable pip but do have github.
_ENSURE_UV_COMMAND = (
    "if ! command -v uv >/dev/null 2>&1; then "
    "uv_pip=$(command -v pip3 || command -v pip || true); "
    'if [ -n "$uv_pip" ] && retry uv-pip 3 "$uv_pip" install --user --upgrade uv; then :; else '
    "retry uv-download 3 curl -LsSf --retry 3 "
    "-o /tmp/install-uv.sh https://astral.sh/uv/install.sh; "
    "sh /tmp/install-uv.sh; fi; fi; "
    'command -v uv >/dev/null 2>&1 || { echo "uv unavailable after install" >&2; exit 1; }; '
)


# npm's global bin is the Node prefix, which is not on the agent's PATH when Node
# came from nvm.  Link every installed executable into /usr/local/bin so the CLI is
# reachable by the user the Harness runs as, whichever install path produced it.
_LINK_NODE_BIN_COMMAND = (
    'find "$node_bin" -maxdepth 1 \\( -type f -o -type l \\) -print | '
    'while read -r executable; do name=$(basename "$executable"); '
    '[ "$executable" = "/usr/local/bin/$name" ] || ln -sfn "$executable" "/usr/local/bin/$name"; done; '
)

# registry package -> (version, tarball file name) shipped in the offline npm cache.
_NPM_CACHE_TARBALLS = {
    "pnpm": ("11.7.0", "pnpm-11.7.0.tgz"),
}


def _npm_cache_root() -> Path:
    """Offline npm cache: ``$VENUS_NPM_CACHE_DIR`` or ``<checkout parent>/.deps/npm-cache``."""

    configured = os.environ.get("VENUS_NPM_CACHE_DIR", "").strip()
    return Path(configured) if configured else Path(__file__).resolve().parents[3] / ".deps/npm-cache"


def _cached_npm_tarball(registry_package: str, version: str | None) -> Path | None:
    entry = _NPM_CACHE_TARBALLS.get(registry_package)
    if entry is None or (version and str(version) != entry[0]):
        return None
    path = _npm_cache_root() / entry[1]
    return path if path.is_file() else None


async def _install_node_prerequisites(sb: Any) -> None:
    # The official Node build supplies npm on Debian/RHEL. Installing Debian's
    # older nodejs/npm first adds a large dependency tree that is never used.
    # Alpine needs its own musl-compatible runtime instead of the glibc build.
    await install_system_packages(
        sb,
        debian=("bash", "ca-certificates", "curl", "git", "xz-utils"),
        alpine=("bash", "ca-certificates", "curl", "git", "xz", "nodejs", "npm"),
        rhel=("bash", "ca-certificates", "curl", "git", "xz"),
        timeout=3600,
    )


def python_index_url() -> str:
    """Return the optional Python package index URL configured via ``VENUS_PYTHON_INDEX_URL``."""
    return os.environ.get("VENUS_PYTHON_INDEX_URL", "").strip()


def _python_index_environment() -> dict[str, str]:
    env = {"PIP_BREAK_SYSTEM_PACKAGES": "1"}
    index = python_index_url()
    if not index:
        return env
    host = urlsplit(index).hostname or ""
    env.update(
        {
            "UV_DEFAULT_INDEX": index,
            "PIP_INDEX_URL": index,
            **({"PIP_TRUSTED_HOST": host} if host else {}),
        }
    )
    return env


def _install_failure(code: int, output: str, what: str) -> RuntimeError:
    """Report an installer failure without misreading truncated progress as the cause.

    ``EXIT_TIME_BUDGET_EXCEEDED`` means the command was still working when its budget
    ran out -- the tail of ``output`` is then progress ("Downloading ..."), not the
    reason it failed.  Passing that tail off as the error sent triage after uv and the
    registry when the real problem was the 30 minute install budget.
    """

    if code == EXIT_TIME_BUDGET_EXCEEDED:
        return RuntimeError(f"{what} exceeded its install time budget and was stopped; last progress: {output[-500:]}")
    return RuntimeError(f"{what} failed ({code}): {output[-2000:]}")


async def install_npm_package(
    sb,
    *,
    check_cmd: str,
    registry_package: str,
    version: str | None = None,
    precheck_cmd: str | None = None,
    precheck_user: str = "agent",
    node_minimum_version: str = "22.23.3",
) -> None:
    """Install Node and fetch a CLI from the npm registry."""

    if precheck_cmd is None:
        # A pin demands that exact build: compare whole version tokens so a
        # requested 1.2 is not satisfied by an installed 1.2.30.
        precheck_cmd = (
            f"{{ {check_cmd}; }} 2>&1 | grep -oE '[0-9]+(\\.[0-9A-Za-z+-]+)+' "
            f"| grep -Fx -- {shlex.quote(str(version))}"
            if version
            else check_cmd
        )

    if await _preinstalled_cli_matches(sb, precheck_cmd, precheck_user):
        logger.info("Reused preinstalled npm package %s; skipped install", registry_package)
        return

    # Prefer the checked-in/cacheable tarballs so CI does not depend on an
    # external npm registry from inside TCloud sandboxes.  A tarball is one
    # exact version, so it only satisfies a request for that version (or an
    # unpinned one); any other pin must come from the registry.
    cached = _cached_npm_tarball(registry_package, version)
    if cached is not None:
        remote = f"/tmp/{cached.name}"
        await sb.upload_file(cached, remote)
        code, output = await exec_and_wait(
            sb,
            cmd=(
                "set -euo pipefail; "
                + _node_setup_command(node_minimum_version)
                + f"npm install --global --no-audit --no-fund {shlex.quote(remote)}; "
                + _LINK_NODE_BIN_COMMAND
                + check_cmd
            ),
            user="root",
            time_budget_sec=1800,
            tag=f"install-offline-{re.sub(r'[^a-zA-Z0-9]+', '-', registry_package).strip('-')}",
            want_output=True,
        )
        if code != 0:
            raise _install_failure(code, output, "offline npm install")
        return
    await _install_node_prerequisites(sb)
    package_spec = registry_package + (f"@{version}" if version else "@latest")
    custom_registry = (os.environ.get("VENUS_NPM_REGISTRY") or os.environ.get("NPM_CONFIG_REGISTRY") or "").strip()
    registry_cmd = f"npm config set registry {shlex.quote(custom_registry)}; " if custom_registry else ""
    cmd = (
        "set -euo pipefail; "
        + _node_setup_command(node_minimum_version)
        + registry_cmd
        + f"retry npm-install {INSTALL_ATTEMPTS} npm install --global "
        + f"--no-audit --no-fund {shlex.quote(package_spec)}; "
        + _LINK_NODE_BIN_COMMAND
        + check_cmd
    )
    code, output = await exec_and_wait(
        sb,
        cmd=cmd,
        user="root",
        time_budget_sec=1800,
        tag=f"install-npm-{re.sub(r'[^a-zA-Z0-9]+', '-', registry_package).strip('-')}",
        want_output=True,
    )
    if code != 0:
        raise _install_failure(code, output, "online npm install")
    logger.info("Installed npm package %s", package_spec)


async def _preinstalled_cli_matches(sb: Any, command: str, user: str = "agent") -> bool:
    """Return whether an offline exact-version probe succeeds in the sandbox.

    The probe runs as ``agent`` by default so it sees the same PATH the agent
    will.  Harnesses whose lifecycle skips ``ensure_agent_user`` (the minimal
    structured-JSON-RPC images may carry no such account) must ask for a user
    that exists, or the probe would fail for the wrong reason and trigger a
    pointless install.
    """

    try:
        result = await sb.exec(
            f"bash -lc {shlex.quote(command)}",
            user=user,
            timeout=30,
            check=False,
            idempotent=True,
        )
    except Exception:  # A probe must never replace the installer's error contract.
        logger.info("Preinstalled CLI probe failed; continuing with install")
        return False
    matched = isinstance(result, tuple) and bool(result) and result[0] == 0
    if not matched:
        logger.info("Preinstalled CLI did not match; continuing with install")
    return matched


_SIMPLE_REQUIREMENT = re.compile(
    r"^([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[([A-Za-z0-9._,\s-]*)\])?(?:==([A-Za-z0-9._+!-]+))?$"
)
_PYTHON_REQUIREMENTS_PROBE = """
import importlib.metadata as m, re, sys
for name, extras, pin in REQUIREMENTS:
    try:
        if pin and m.version(name) != pin:
            sys.exit(1)
        for requirement in m.requires(name) or []:
            if any(re.search(r"extra\\s*==\\s*['\\"]%s['\\"]" % re.escape(extra), requirement) for extra in extras):
                m.version(re.match(r"[A-Za-z0-9._-]+", requirement).group())
    except m.PackageNotFoundError:
        sys.exit(1)
"""


def _python_precheck_command(venv: str, targets: Sequence[str], system_packages: Sequence[str], check_cmd: str) -> str:
    """Probe whether an image-provided venv already satisfies the install request.

    ``check_cmd`` alone proves only that one entry point runs.  Also require every
    requested distribution, its pinned version and the dependencies of its requested
    extras, plus the requested system packages.  Paths, VCS URLs and version ranges
    cannot be verified offline and are left to ``check_cmd``.  Any doubt fails the
    probe, which costs only the install this probe tried to skip.
    """

    requirements = []
    for target in targets:
        match = _SIMPLE_REQUIREMENT.match(target.strip())
        if match is None:
            continue
        name, extras, pin = match.groups()
        normalized = [re.sub(r"[-_.]+", "-", extra).lower() for extra in (extras or "").split(",") if extra.strip()]
        requirements.append((name, [extra.strip() for extra in normalized], pin))
    checks = [f"command -v {shlex.quote(name)} >/dev/null" for name in system_packages]
    if requirements:
        script = f"REQUIREMENTS = {requirements!r}" + _PYTHON_REQUIREMENTS_PROBE
        checks.append(f"{shlex.quote(venv)}/bin/python -c {shlex.quote(script)}")
    return " && ".join([*checks, f"{{ {check_cmd}; }}"])


@dataclass(frozen=True, slots=True)
class PythonPackageSpec:
    """Declarative specification for installing Python CLI packages into an isolated `uv` venv."""

    venv: str
    package: str | Sequence[str]
    check_cmd: str
    tag: str
    python_version: str = "3.12"
    allow_prereleases: bool = False
    system_packages: Sequence[str] = ()
    install_build_tools: bool = True
    time_budget_sec: int = 1800
    precheck_cmd: str | None = None
    precheck_user: str = "agent"
    index_url: str | None = None


async def install_python_package(
    sb,
    spec: PythonPackageSpec | None = None,
    **kwargs: Any,
) -> None:
    """Install packages from online indexes or VCS into an isolated `uv` venv.

    Accepts either a `PythonPackageSpec` instance or matching keyword arguments.
    Passing `index_url` overrides the default package index for deterministic installs.
    """
    cfg = spec if spec is not None else PythonPackageSpec(**kwargs)
    install_targets = [cfg.package] if isinstance(cfg.package, str) else list(cfg.package)
    precheck_cmd = cfg.precheck_cmd or _python_precheck_command(
        cfg.venv, install_targets, cfg.system_packages, cfg.check_cmd
    )
    if await _preinstalled_cli_matches(sb, precheck_cmd, cfg.precheck_user):
        logger.info("Reused preinstalled Python package %s; skipped install", cfg.package)
        return

    quoted_targets = " ".join(shlex.quote(item) for item in install_targets)
    if cfg.install_build_tools:
        await install_system_packages(
            sb,
            debian=("bash", "curl", "git", "build-essential", *cfg.system_packages),
            alpine=("bash", "curl", "git", "build-base", *cfg.system_packages),
            rhel=("bash", "curl", "git", "gcc", "gcc-c++", "make", *cfg.system_packages),
        )
    elif cfg.system_packages:
        await install_system_packages(
            sb,
            debian=tuple(cfg.system_packages),
            alpine=tuple(cfg.system_packages),
            rhel=tuple(cfg.system_packages),
        )
    await sb.exec(
        f"rm -rf {shlex.quote(cfg.venv)} && mkdir -p {shlex.quote(cfg.venv)} "
        f"&& chown -R agent:agent {shlex.quote(cfg.venv)}",
        user="root",
        check=True,
        timeout=60,
        idempotent=True,
    )
    prerelease_flag = "--prerelease=allow " if cfg.allow_prereleases else ""
    index_flag = f"--index-url {shlex.quote(cfg.index_url)} " if cfg.index_url else ""
    code, output = await exec_and_wait(
        sb,
        cmd=(
            "set -euo pipefail; "
            + retry_shell_function()
            + 'export PATH="$HOME/.local/bin:$PATH"; '
            + _ENSURE_UV_COMMAND
            + f"retry uv-python-install {INSTALL_ATTEMPTS} uv python install "
            f"{shlex.quote(cfg.python_version)}; "
            f"uv venv --clear --python {shlex.quote(cfg.python_version)} {shlex.quote(cfg.venv)}; "
            f"retry uv-pip-install {INSTALL_ATTEMPTS} uv pip install "
            f"{prerelease_flag}{index_flag}--python "
            f"{shlex.quote(cfg.venv)}/bin/python {quoted_targets}; "
            f"{cfg.check_cmd}"
        ),
        user="agent",
        env={"HOME": "/home/agent", **_python_index_environment()},
        time_budget_sec=cfg.time_budget_sec,
        tag=cfg.tag,
        want_output=True,
    )
    if code != 0:
        raise _install_failure(code, output, "online Python install")
    logger.info("Installed Python package %s", cfg.package)


async def install_online_executable(
    sb,
    *,
    check_cmd: str,
    online_install_cmd: str,
    precheck_cmd: str | None = None,
) -> None:
    """Install a CLI using its official network installer inside the sandbox."""

    if await _preinstalled_cli_matches(sb, precheck_cmd or check_cmd, user="root"):
        logger.info("Reused preinstalled executable; skipped online install")
        return

    command = f"set -euo pipefail; {online_install_cmd}; {check_cmd}"
    await sb.exec(
        f"bash -lc {shlex.quote(command)}",
        user="root",
        check=True,
        timeout=1800,
        idempotent=True,
    )


async def install_runner(sb, source: Path, destination: str) -> None:
    """Upload a Venus-owned runner, the allowed exception to online installs."""

    await sb.write_file(destination, source.read_text(), user="root")
    await sb.exec(
        f"python3 -m py_compile {shlex.quote(destination)}",
        user="root",
        check=True,
        timeout=60,
        idempotent=True,
    )


async def install_node_runtime(sb, *, precheck_cmd: str | None = None) -> None:
    """Install Node.js from apk on Alpine or official nvm on glibc systems."""

    if precheck_cmd is None:
        # Probe as the agent: Node under root's login PATH (e.g. /root/.nvm) is
        # not usable by the Harness, which runs as ``agent``.
        precheck_cmd = (
            f'command -v npm >/dev/null && [ "$(node -p "process.versions.node.split(\'.\')[0]")" -ge {_NODE_MAJOR} ]'
        )
    if await _preinstalled_cli_matches(sb, precheck_cmd):
        logger.info("Reused preinstalled Node.js runtime; skipped install")
        return

    await _install_node_prerequisites(sb)
    cmd = (
        "set -euo pipefail; "
        + _node_setup_command()
        + 'for name in node npm npx corepack; do test ! -e "$node_bin/$name" || '
        + 'ln -sfn "$node_bin/$name" "/usr/local/bin/$name"; done; node --version'
    )
    code, output = await exec_and_wait(
        sb,
        cmd=cmd,
        user="root",
        time_budget_sec=1800,
        tag=f"install-node-{_NODE_MAJOR}",
        want_output=True,
    )
    if code != 0:
        raise _install_failure(code, output, "online Node.js install")


async def write_json(sb, path: str, value: Any, *, user: str = "agent") -> None:
    await sb.write_file(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n", user=user)


async def run_agent(
    sb,
    *,
    workdir: str,
    start_cmd: str,
    env: dict[str, str],
    time_budget_sec: int,
    user: str = "agent",
) -> int:
    # Needed only on launch; keeping this local avoids importing torch in
    # configuration and lifecycle-only consumers.
    from venus.harness.base import run_agent as _run_agent

    platform = platform_for(sb)
    return await _run_agent(
        sb,
        workdir=workdir,
        start_cmd=start_cmd if platform.windows else f"set -o pipefail; {start_cmd}",
        env=env,
        time_budget_sec=time_budget_sec,
        runtime_dir=platform.join(platform.logs, "harness-runtime"),
        user=user,
    )


def deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base`` in place and return ``base``."""
    for key, value in override.items():
        if isinstance(base.get(key), dict) and isinstance(value, Mapping):
            deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def format_local_remote_mcp_servers(servers: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Format MCP servers into the ``local``/``remote`` schema used by OpenCode and MiMo."""
    result: dict[str, dict[str, Any]] = {}
    for name, server in servers.items():
        if server.get("command"):
            entry: dict[str, Any] = {
                "type": "local",
                "command": [server["command"], *list(server.get("args") or [])],
                "environment": dict(server.get("env") or {}),
            }
        else:
            entry = {
                "type": "remote",
                "url": server.get("url"),
                "headers": dict(server.get("headers") or {}),
            }
        if server.get("timeout_sec") is not None:
            entry["timeout"] = timeout_seconds_to_milliseconds(server["timeout_sec"])
        result[name] = entry
    return result


_VALID_MCP_TRANSPORTS = frozenset({"stdio", "streamable-http", "sse"})


@dataclass(frozen=True)
class McpDialect:
    """Declarative wire dialect for JSON-based CLI MCP server configurations."""

    stdio_type_field: str | None = None
    remote_type_field: str | None = None
    http_type: str = "http"
    sse_type: str = "sse"
    http_url_key: str = "url"
    include_sse_type_only: bool = False
    timeout_key: str | None = None
    timeout_unit: Literal["ms", "sec"] = "ms"
    default_timeout_sec: float | None = None
    include_disabled: bool = False


def _format_mcp_timeout(server: Mapping[str, Any], name: str, dialect: McpDialect) -> int | float | None:
    if dialect.timeout_key is None:
        return None
    if "timeout_sec" in server:
        raw_t = server["timeout_sec"]
        if raw_t is None:
            raise ValueError(f"MCP server {name!r} has explicit timeout_sec=None; provide a positive number")
    else:
        raw_t = dialect.default_timeout_sec
    if raw_t is None:
        return None
    return timeout_seconds_to_milliseconds(raw_t) if dialect.timeout_unit == "ms" else float(raw_t)


def format_mcp_servers(servers: Mapping[str, Mapping[str, Any]], dialect: McpDialect) -> dict[str, dict[str, Any]]:
    """Serialize normalized MCP servers according to a declarative ``McpDialect``."""
    result: dict[str, dict[str, Any]] = {}
    for name, server in servers.items():
        transport = server.get("transport")
        if transport not in _VALID_MCP_TRANSPORTS:
            raise ValueError(
                f"MCP server {name!r} has invalid transport {transport!r}; expected one of {sorted(_VALID_MCP_TRANSPORTS)}"
            )
        if transport == "stdio":
            entry: dict[str, Any] = {"command": server["command"], "args": list(server.get("args") or [])}
            if dialect.stdio_type_field:
                entry[dialect.stdio_type_field] = "stdio"
            if server.get("env"):
                entry["env"] = dict(server["env"])
        else:
            is_http = transport == "streamable-http"
            entry = {dialect.http_url_key if is_http else "url": server.get("url")}
            if dialect.remote_type_field and (not dialect.include_sse_type_only or not is_http):
                entry[dialect.remote_type_field] = dialect.http_type if is_http else dialect.sse_type
            if server.get("headers"):
                entry["headers"] = dict(server["headers"])
        if dialect.include_disabled:
            entry["disabled"] = False
        timeout_val = _format_mcp_timeout(server, name, dialect)
        if timeout_val is not None and dialect.timeout_key is not None:
            entry[dialect.timeout_key] = timeout_val
        result[name] = entry
    return result


__all__ = [
    "McpDialect",
    "configured_mcp_servers",
    "deep_merge",
    "format_local_remote_mcp_servers",
    "format_mcp_servers",
    "python_index_url",
    "execution_extensions",
    "execution_kwargs",
    "extra_arguments",
    "harness_environment",
    "harness_execution_scope",
    "harness_extensions_scope",
    "install_node_runtime",
    "install_npm_package",
    "install_online_executable",
    "install_python_package",
    "install_runner",
    "prepare_control_dir",
    "prepare_execution_extensions",
    "provision_direct_mcp_servers",
    "run_agent",
    "timeout_seconds_to_milliseconds",
    "upload_skill_sources",
    "write_json",
]
