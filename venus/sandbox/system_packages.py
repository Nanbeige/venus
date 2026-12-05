"""Cross-distribution package installation helpers for sandbox bootstrap."""

from __future__ import annotations

import shlex
from collections.abc import Sequence
from typing import Any

INSTALL_ATTEMPTS = 3
SYSTEM_PACKAGE_INSTALL_ATTEMPTS = 10
APT_LOCK_WAIT_SECONDS = 600


def retry_shell_function() -> str:
    """Return a POSIX-shell retry helper with short linear backoff."""

    return (
        "retry() { label=$1; max=$2; shift 2; attempt=1; "
        'until "$@"; do status=$?; '
        'if [ "$attempt" -ge "$max" ]; then '
        'echo "$label failed after $attempt attempts" >&2; return "$status"; fi; '
        'delay=$((attempt * 5)); [ "$delay" -le 30 ] || delay=30; '
        'echo "$label failed (attempt $attempt/$max), retrying in ${delay}s" >&2; '
        'sleep "$delay"; attempt=$((attempt + 1)); done; }; '
    )


def system_package_install_command(
    *,
    debian: Sequence[str],
    alpine: Sequence[str],
    rhel: Sequence[str],
) -> str:
    """Build a package install command for the three supported distro families."""

    apt_packages = " ".join(shlex.quote(item) for item in debian)
    apk_packages = " ".join(shlex.quote(item) for item in alpine)
    rpm_packages = " ".join(shlex.quote(item) for item in rhel)
    retry = retry_shell_function()
    return (
        "set -eu; " + retry + "if command -v apt-get >/dev/null 2>&1; then "
        "all_installed=1; "
        f"for package in {apt_packages}; do "
        "dpkg-query -W -f='${Status}' \"$package\" 2>/dev/null | "
        "grep -Fqx 'install ok installed' || { all_installed=0; break; }; done; "
        'if [ "$all_installed" -eq 1 ]; then exit 0; fi; '
        f'waited=0; while [ "$waited" -lt {APT_LOCK_WAIT_SECONDS} ]; do '
        "apt_busy=0; for comm_file in /proc/[0-9]*/comm; do "
        '[ -r "$comm_file" ] || continue; IFS= read -r process_name < "$comm_file" || continue; '
        'case "$process_name" in apt|apt-get|dpkg|dpkg-preconfigu|unattended-upgr) apt_busy=1; break;; esac; '
        'done; [ "$apt_busy" -eq 0 ] && break; sleep 2; waited=$((waited + 2)); done; '
        # Waiting this out used to abort the install with "apt/dpkg remained busy",
        # which reported a sandbox that was merely slow as a hard provisioning
        # failure. ``apt-get`` already blocks on the real lock for the same budget
        # via DPkg::Lock::Timeout, so hand the decision to apt and let it either
        # acquire the lock or fail with the actual dpkg diagnostic.
        f'if [ "$waited" -ge {APT_LOCK_WAIT_SECONDS} ]; then '
        f"echo 'apt/dpkg still busy after {APT_LOCK_WAIT_SECONDS}s; "
        "continuing and letting apt wait on the lock' >&2; fi; "
        "export DEBIAN_FRONTEND=noninteractive; "
        f"retry apt-update {SYSTEM_PACKAGE_INSTALL_ATTEMPTS} apt-get -o DPkg::Lock::Timeout={APT_LOCK_WAIT_SECONDS} update -qq; "
        f"retry apt-install {SYSTEM_PACKAGE_INSTALL_ATTEMPTS} apt-get -o DPkg::Lock::Timeout={APT_LOCK_WAIT_SECONDS} install -y -qq {apt_packages}; "
        "elif command -v apk >/dev/null 2>&1; then "
        "all_installed=1; "
        f'for package in {apk_packages}; do apk info -e "$package" >/dev/null 2>&1 || {{ all_installed=0; break; }}; done; '
        'if [ "$all_installed" -eq 1 ]; then exit 0; fi; '
        f"retry apk-install {SYSTEM_PACKAGE_INSTALL_ATTEMPTS} apk add --no-cache {apk_packages}; "
        "elif command -v dnf >/dev/null 2>&1; then "
        "all_installed=1; "
        f'for package in {rpm_packages}; do rpm -q "$package" >/dev/null 2>&1 || {{ all_installed=0; break; }}; done; '
        'if [ "$all_installed" -eq 1 ]; then exit 0; fi; '
        f"retry dnf-install {INSTALL_ATTEMPTS} dnf install -y {rpm_packages}; "
        "elif command -v yum >/dev/null 2>&1; then "
        "all_installed=1; "
        f'for package in {rpm_packages}; do rpm -q "$package" >/dev/null 2>&1 || {{ all_installed=0; break; }}; done; '
        'if [ "$all_installed" -eq 1 ]; then exit 0; fi; '
        f"retry yum-install {INSTALL_ATTEMPTS} yum install -y {rpm_packages}; "
        "else echo 'unsupported sandbox: expected apt-get, apk, dnf, or yum' >&2; "
        "exit 1; fi"
    )


async def install_system_packages(
    sb: Any,
    *,
    debian: Sequence[str],
    alpine: Sequence[str],
    rhel: Sequence[str],
    timeout: int = 2700,
) -> None:
    """Install the requested packages, detaching the command from the RPC stream.

    A plain ``sb.exec`` holds one provider request open for the whole install, and a
    cold ``apt-get install nodejs npm`` on Debian 12 pulls in webpack/babel/jest and
    measured well over 1800s end to end -- long enough for TCloud to end the call with
    "context deadline exceeded" and for the installer to be retried from scratch.
    ``exec_and_wait`` runs it under ``setsid`` and polls a completion marker instead,
    so the install is bounded by ``timeout`` (default 2700s) rather than by the
    provider's RPC window.  Callers installing a very large dependency tree (e.g. the
    distro ``nodejs npm`` pair) should pass a larger ``timeout`` explicitly.
    """

    from venus.sandbox.protocol import exec_and_wait

    code, output = await exec_and_wait(
        sb,
        cmd=system_package_install_command(debian=debian, alpine=alpine, rhel=rhel),
        user="root",
        time_budget_sec=timeout,
        tag="install-system-packages",
        want_output=True,
    )
    if code != 0:
        raise RuntimeError(f"system package install failed ({code}): {output[-2000:]}")


__all__ = [
    "APT_LOCK_WAIT_SECONDS",
    "INSTALL_ATTEMPTS",
    "SYSTEM_PACKAGE_INSTALL_ATTEMPTS",
    "install_system_packages",
    "retry_shell_function",
    "system_package_install_command",
]
