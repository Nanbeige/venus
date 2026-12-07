"""Claude Code Harness installed from a sandbox-local binary package."""

from __future__ import annotations

import shlex

from venus.sandbox.protocol import Sandbox

from .base_assets import execution_kwargs
from .claude_code import ClaudeCodeHarness


class ClaudeCodeInstallFromBinaryHarness(ClaudeCodeHarness):
    """Install Claude Code from a raw executable or the legacy package archive."""

    name = "claude-code-install-from-binary"

    async def install_cli(self, sb: Sandbox) -> None:
        kwargs = execution_kwargs()
        shared_runtime = kwargs.get("shared_runtime")
        if isinstance(shared_runtime, dict) and shared_runtime.get("glibc_path"):
            # Reuse a pre-mounted read-only shared runtime binary when provided
            # by the host sandbox image, skipping redundant binary installation.
            path = shlex.quote(str(shared_runtime["glibc_path"]))
            await sb.exec(
                f"test -x {path} && ln -sfn {path} /usr/local/bin/claude && test -x /usr/local/bin/claude",
                user="root",
                check=True,
                timeout=60,
                idempotent=True,
            )
            return
        install_files = kwargs.get("install_files")
        if install_files is None:
            select_file = f"install_file={shlex.quote(str(kwargs['install_file']))}; "
        else:
            x86_64_file = shlex.quote(str(install_files["x86_64"]))
            aarch64_file = shlex.quote(str(install_files["aarch64"]))
            select_file = (
                'case "$(uname -m)" in '
                f"x86_64|amd64) install_file={x86_64_file} ;; "
                f"aarch64|arm64) install_file={aarch64_file} ;; "
                '*) echo "unsupported architecture: $(uname -m)" >&2; exit 1 ;; '
                "esac; "
            )
        command = (
            "set -eu; "
            f"{select_file}"
            'test -f "$install_file"; '
            'if tar -tzf "$install_file" package/claude >/dev/null 2>&1; then '
            "install_dir=$(mktemp -d /tmp/claude-code-install.XXXXXX); "
            "trap 'rm -rf -- \"$install_dir\"' EXIT; "
            'tar -xzf "$install_file" -C "$install_dir" package/claude; '
            'test -f "$install_dir/package/claude"; '
            "python3 -c 'import shutil, sys; shutil.copyfile(sys.argv[1], sys.argv[2])' \"$install_dir/package/claude\" /usr/local/bin/claude; chmod 0755 /usr/local/bin/claude; "
            "else "
            "python3 -c 'import shutil, sys; shutil.copyfile(sys.argv[1], sys.argv[2])' \"$install_file\" /usr/local/bin/claude; chmod 0755 /usr/local/bin/claude; "
            "fi; "
            # Some vendored Claude binaries return status 2 for --version when
            # their runtime endpoint is not configured yet.  Installation is
            # complete once the executable is present; the launch phase wires
            # the endpoint and performs the real health check.
            "test -x /usr/local/bin/claude"
        )
        # Run synchronously so failures include the actual sandbox stderr.
        code, stdout, stderr = await sb.exec(command, user="root", check=False, timeout=300, idempotent=True)
        if code != 0:
            raise RuntimeError(
                "sandbox-local Claude Code install failed "
                f"({code}); stdout={stdout[-2000:]!r}; stderr={stderr[-2000:]!r}"
            )


__all__ = ["ClaudeCodeInstallFromBinaryHarness"]
