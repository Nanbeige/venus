"""Unit tests for SandboxPool permit retention, undelivered resend, nameZh, and dir transfers."""

from __future__ import annotations

import asyncio
import io
import json
import tarfile
from pathlib import Path

import httpx
import pytest

from venus.sandbox import SandboxPool, TCloudSandbox, TCloudSandboxConfig, TCloudUnknownOutcomeError, safe_extract_tar
from venus.sandbox.tcloud import _CLEANUP_TASKS, _format_display_name

pytestmark = pytest.mark.unit


async def _no_sleep(_: float) -> None:
    return None


def test_format_display_name_preserves_distinguishing_tail() -> None:
    long_name = "Synthetic task eval · synthetic-task-prefix-0000000000-0000000000-artifact-00e4ddb5465b56e3cc20"
    formatted = _format_display_name(long_name, fallback="Sandbox x")
    assert len(formatted.encode("utf-8")) <= 80
    assert formatted.startswith("Synthetic task eval · ...")
    assert formatted.endswith("00e4ddb5465b56e3cc20")


@pytest.mark.asyncio
async def test_non_idempotent_exec_resends_only_when_gateway_proves_undelivered() -> None:
    exec_calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal exec_calls
        path = req.url.path
        if path.endswith("/create/"):
            return httpx.Response(200, json={"code": 0, "result": ""})
        if path.endswith("/get/"):
            return httpx.Response(200, json={"code": 0, "result": {"status": "running"}})
        if path.endswith("/exec/sync/"):
            body = json.loads(req.content)
            if body["input"] == "true":
                return httpx.Response(200, json={"code": 0, "result": {"exitCode": 0, "stdout": "", "stderr": ""}})
            exec_calls += 1
            if exec_calls == 1:
                return httpx.Response(200, json={"code": 3003, "message": "sandbox podIP\u4e3a\u7a7a"})
            if exec_calls == 2:
                return httpx.Response(
                    200, json={"code": 3003, "message": "dial tcp 10.0.0.5:8080: connect: connection refused"}
                )
            if body["input"] == "ambiguous":
                return httpx.Response(502, text="bad gateway mid-flight")
            return httpx.Response(200, json={"code": 0, "result": {"exitCode": 0, "stdout": "ran-once", "stderr": ""}})
        if path.endswith("/destroy/"):
            return httpx.Response(200, json={"code": 0, "result": ""})
        return httpx.Response(404)

    sb = TCloudSandbox(
        base_url="https://tcloud.internal",
        api_token="tok",
        owner_list=["alice"],
        config=TCloudSandboxConfig(image="img:v1", display_name="Eval · tail-1234"),
        transport=httpx.MockTransport(handler),
        _sleep=_no_sleep,
        _random=lambda: 0.1,
    )
    async with sb:
        code, out, _ = await sb.exec("echo hi", idempotent=False)
        assert code == 0 and out == "ran-once"
        assert exec_calls == 3

        with pytest.raises(TCloudUnknownOutcomeError):
            await sb.exec("ambiguous", idempotent=False)


@pytest.mark.asyncio
async def test_pool_retains_permit_until_background_cleanup_confirms_destroy() -> None:
    destroy_calls = 0
    release_bg = asyncio.Event()

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal destroy_calls
        path = req.url.path
        if path.endswith("/create/"):
            return httpx.Response(200, json={"code": 0, "result": ""})
        if path.endswith("/get/"):
            return httpx.Response(200, json={"code": 0, "result": {"status": "running"}})
        if path.endswith("/exec/sync/"):
            return httpx.Response(200, json={"code": 0, "result": {"exitCode": 0, "stdout": "", "stderr": ""}})
        if path.endswith("/destroy/"):
            destroy_calls += 1
            if destroy_calls <= 5:
                return httpx.Response(503, text="temporary destroy outage")
            return httpx.Response(200, json={"code": 0, "result": ""})
        return httpx.Response(404)

    async def _gated_sleep(_: float) -> None:
        if destroy_calls >= 5:
            await release_bg.wait()

    pool = SandboxPool(max_concurrency=1)
    sb = TCloudSandbox(
        base_url="https://tcloud.internal",
        api_token="tok",
        owner_list=["alice"],
        config=TCloudSandboxConfig(image="img:v1", rpc_retries=5),
        pool=pool,
        transport=httpx.MockTransport(handler),
        _sleep=_gated_sleep,
    )
    async with sb:
        assert pool.semaphore().locked()

    assert pool.held_by_cleanup() == 1
    assert pool.semaphore().locked()

    release_bg.set()
    if _CLEANUP_TASKS:
        await asyncio.gather(*list(_CLEANUP_TASKS))
    assert pool.held_by_cleanup() == 0
    assert not pool.semaphore().locked()


@pytest.mark.asyncio
async def test_upload_and_download_dir_preserve_workspace_and_reject_unsafe_tar(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "hello.txt").write_text("world", encoding="utf-8")

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as bundle:
        data = b"downloaded-content"
        info = tarfile.TarInfo("out.txt")
        info.size = len(data)
        bundle.addfile(info, io.BytesIO(data))
    download_tar = buf.getvalue()

    commands: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if path.endswith("/create/"):
            return httpx.Response(200, json={"code": 0, "result": ""})
        if path.endswith("/get/"):
            return httpx.Response(200, json={"code": 0, "result": {"status": "running"}})
        if path.endswith("/exec/sync/"):
            cmd = json.loads(req.content)["input"]
            commands.append(cmd)
            return httpx.Response(200, json={"code": 0, "result": {"exitCode": 0, "stdout": "", "stderr": ""}})
        if path.endswith("/file/upload/"):
            return httpx.Response(200, json={"code": 0, "result": ""})
        if path.endswith("/file/download/"):
            return httpx.Response(200, content=download_tar, headers={"content-type": "application/gzip"})
        if path.endswith("/destroy/"):
            return httpx.Response(200, json={"code": 0, "result": ""})
        return httpx.Response(404)

    sb = TCloudSandbox(
        base_url="https://tcloud.internal",
        api_token="tok",
        owner_list=["alice"],
        config=TCloudSandboxConfig(image="img:v1"),
        transport=httpx.MockTransport(handler),
        _sleep=_no_sleep,
    )
    async with sb:
        await sb.upload_dir(src_dir, "/workspace", preserve_existing=True)
        assert any("--no-same-owner" in c and "rm -rf /workspace" not in c for c in commands)

        dst_dir = tmp_path / "dst"
        await sb.download_dir("/workspace", dst_dir)
        assert any("--hard-dereference" in c for c in commands)
        assert (dst_dir / "out.txt").read_text(encoding="utf-8") == "downloaded-content"

    evil_tar = tmp_path / "evil.tar.gz"
    with tarfile.open(evil_tar, "w:gz") as bundle:
        info = tarfile.TarInfo("../escape.txt")
        info.size = 1
        bundle.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="unsafe archive path"):
        safe_extract_tar(evil_tar, tmp_path / "extract_dst")


def test_safe_extract_tar_strips_setuid_bits(tmp_path: Path) -> None:
    archive = tmp_path / "suid.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        data = b"hello"
        info = tarfile.TarInfo("bin/tool")
        info.size = len(data)
        info.mode = 0o4755
        tf.addfile(info, io.BytesIO(data))
    out = tmp_path / "out"
    safe_extract_tar(archive, out)
    mode = (out / "bin/tool").stat().st_mode
    assert (mode & 0o4000) == 0


@pytest.mark.asyncio
async def test_exec_and_wait_detached_setsid_env_quoting_and_timeout(tmp_path: Path) -> None:
    from venus.sandbox.local import LocalSandbox, LocalSandboxConfig
    from venus.sandbox.protocol import EXIT_TIME_BUDGET_EXCEEDED, Sandbox, exec_and_wait

    async with LocalSandbox(LocalSandboxConfig(root_dir=str(tmp_path / "sb"))) as sb:
        assert isinstance(sb, Sandbox)
        src_file = tmp_path / "sample.txt"
        src_file.write_text("uploaded-via-upload-file", encoding="utf-8")
        await sb.upload_file(src_file, "uploaded.txt")
        assert await sb.read_file("uploaded.txt") == "uploaded-via-upload-file"

        code, out = await exec_and_wait(
            sb,
            cmd='set -euo pipefail; echo "val=$MY_VAR"',
            env={"MY_VAR": "hello world; #safe"},
            workdir="/workspace",
            time_budget_sec=15,
            tag="smoke-ok",
            want_output=True,
            poll_interval_sec=0.1,
        )
        assert code == 0
        assert "val=hello world; #safe" in out

        code_fail, _ = await exec_and_wait(
            sb,
            cmd="set -euo pipefail; false",
            time_budget_sec=15,
            tag="smoke-fail",
            want_output=True,
            poll_interval_sec=0.1,
        )
        assert code_fail != 0

        code_to, _ = await exec_and_wait(
            sb,
            cmd="sleep 30",
            time_budget_sec=1,
            tag="smoke-timeout",
            poll_interval_sec=0.1,
        )
        assert code_to == EXIT_TIME_BUDGET_EXCEEDED

        with pytest.raises(ValueError, match="Invalid environment variable name"):
            await exec_and_wait(sb, cmd="true", env={"BAD;KEY": "1"}, time_budget_sec=5, tag="bad-env")


@pytest.mark.asyncio
async def test_undelivered_resends_real_httpx_connect_error_and_timeout() -> None:
    exec_calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal exec_calls
        path = req.url.path
        if path.endswith("/create/"):
            return httpx.Response(200, json={"code": 0, "result": ""})
        if path.endswith("/get/"):
            return httpx.Response(200, json={"code": 0, "result": {"status": "running"}})
        if path.endswith("/exec/sync/"):
            body = json.loads(req.content)
            if body["input"] == "true":
                return httpx.Response(200, json={"code": 0, "result": {"exitCode": 0, "stdout": "", "stderr": ""}})
            exec_calls += 1
            if exec_calls == 1:
                raise httpx.ConnectError("connection refused", request=req)
            if exec_calls == 2:
                raise httpx.ConnectTimeout("connect timed out", request=req)
            if body["input"] == "read-timeout":
                raise httpx.ReadTimeout("server stalled after receiving", request=req)
            return httpx.Response(
                200, json={"code": 0, "result": {"exitCode": 0, "stdout": "delivered", "stderr": ""}}
            )
        if path.endswith("/destroy/"):
            return httpx.Response(200, json={"code": 0, "result": ""})
        return httpx.Response(404)

    sb = TCloudSandbox(
        base_url="https://tcloud.internal",
        api_token="tok",
        owner_list=["alice"],
        config=TCloudSandboxConfig(image="img:v1"),
        transport=httpx.MockTransport(handler),
        _sleep=_no_sleep,
        _random=lambda: 0.1,
    )
    async with sb:
        code, out, _ = await sb.exec("echo hi", idempotent=False)
        assert code == 0 and out == "delivered"
        assert exec_calls == 3

        with pytest.raises(TCloudUnknownOutcomeError):
            await sb.exec("read-timeout", idempotent=False)


@pytest.mark.asyncio
async def test_tcloud_read_file_download_dir_retry_and_write_file_chown(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as bundle:
        data = b"ok-data"
        info = tarfile.TarInfo("f.txt")
        info.size = len(data)
        bundle.addfile(info, io.BytesIO(data))
    good_tar = buf.getvalue()

    dl_calls = 0
    probe_calls = 0
    chown_seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal dl_calls, probe_calls
        path = req.url.path
        if path.endswith("/create/"):
            return httpx.Response(200, json={"code": 0, "result": ""})
        if path.endswith("/get/"):
            return httpx.Response(200, json={"code": 0, "result": {"status": "running"}})
        if path.endswith("/exec/sync/"):
            cmd = json.loads(req.content)["input"]
            if cmd == "true":
                probe_calls += 1
                if probe_calls == 1:
                    return httpx.Response(404, text="pod not wired yet")
                return httpx.Response(200, json={"code": 0, "result": {"exitCode": 0, "stdout": "", "stderr": ""}})
            if "chown" in cmd:
                chown_seen.append(cmd)
            if "rm -f" in cmd:
                return httpx.Response(500, text="cleanup rpc down")
            return httpx.Response(200, json={"code": 0, "result": {"exitCode": 0, "stdout": "", "stderr": ""}})
        if path.endswith("/file/upload/"):
            return httpx.Response(200, json={"code": 0, "result": ""})
        if path.endswith("/file/download/"):
            dl_calls += 1
            body = json.loads(req.content)
            if body["filePath"] == "/tmp/transient.txt":
                if dl_calls == 1:
                    return httpx.Response(200, json={"code": 3001, "message": "temporary busy"})
                return httpx.Response(200, content=b"real-file-body", headers={"content-type": "text/plain"})
            if body["filePath"] == "/tmp/too-big.txt":
                return httpx.Response(200, content=b"x" * 2048, headers={"content-type": "text/plain"})
            if body["filePath"] == "/tmp/missing-envelope.txt":
                return httpx.Response(200, json={"code": 4004, "message": "file not found"})
            if dl_calls == 3:
                return httpx.Response(503, text="retry download_dir")
            return httpx.Response(200, content=good_tar, headers={"content-type": "application/gzip"})
        if path.endswith("/destroy/"):
            return httpx.Response(200, json={"code": 0, "result": ""})
        return httpx.Response(404)

    sb = TCloudSandbox(
        base_url="https://tcloud.internal",
        api_token="tok",
        owner_list=["alice"],
        config=TCloudSandboxConfig(image="img:v1", max_artifact_bytes=1024),
        transport=httpx.MockTransport(handler),
        _sleep=_no_sleep,
    )
    async with sb:
        assert probe_calls == 2
        assert await sb.read_file("/tmp/transient.txt") == "real-file-body"
        assert await sb.read_file("/tmp/missing-envelope.txt") == ""
        with pytest.raises(ValueError, match="max_artifact_bytes"):
            await sb.read_file("/tmp/too-big.txt")

        local_src = tmp_path / "f.txt"
        local_src.write_text("hi", encoding="utf-8")
        await sb.upload_file(local_src, "/home/agent/.cfg/sub/f.txt", user="agent")
        assert any("id -u agent" in cmd for cmd in chown_seen)

        # download_dir retries 503 and survives rm -f cleanup failure in finally
        dst = tmp_path / "out_dir"
        await sb.download_dir("/workspace", dst)
        assert (dst / "f.txt").read_text(encoding="utf-8") == "ok-data"


@pytest.mark.asyncio
async def test_local_sandbox_dir_transfers_and_transfer_symlink_exdev(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import errno
    import os

    from venus.sandbox.local import LocalSandbox
    from venus.sandbox.platform import ps_quote
    from venus.sandbox.transfer import merge_extracted_dir

    # ps_quote escapes all 5 PowerShell single-quote delimiters
    for ch in ("'", "\u2018", "\u2019", "\u201a", "\u201b"):
        quoted = ps_quote(f"a{ch}b")
        assert quoted == f"'a{ch}{ch}b'"

    # merge_extracted_dir rejects symlink destinations and handles EXDEV
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    sym_dest = tmp_path / "sym_dest"
    sym_dest.symlink_to(real_dir)
    temp_src = tmp_path / "tmp_src"
    temp_src.mkdir()
    (temp_src / "a.txt").write_text("ok", encoding="utf-8")
    with pytest.raises(ValueError, match="symbolic link"):
        merge_extracted_dir(temp_src, sym_dest)

    exdev_dest = tmp_path / "exdev_dest"

    def _raise_exdev(src, dst):
        raise OSError(errno.EXDEV, "Cross-device link", src, dst)

    monkeypatch.setattr(os, "replace", _raise_exdev)
    merge_extracted_dir(temp_src, exdev_dest)
    assert (exdev_dest / "a.txt").read_text(encoding="utf-8") == "ok"
    assert not temp_src.exists()

    # LocalSandbox upload_dir & download_dir
    src_tree = tmp_path / "upload_src"
    src_tree.mkdir()
    (src_tree / "nested.txt").write_text("from-host", encoding="utf-8")
    async with LocalSandbox() as sb:
        await sb.upload_dir(src_tree, "/workspace/sub")
        assert await sb.read_file("sub/nested.txt") == "from-host"
        dl_dst = tmp_path / "dl_out"
        await sb.download_dir("/workspace/sub", dl_dst)
        assert (dl_dst / "nested.txt").read_text(encoding="utf-8") == "from-host"
