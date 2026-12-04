"""Venus session-recording, media-store, strict-session, and ModelBackend mixin for Slime adapters."""

from __future__ import annotations

import copy
import threading
import time
from collections import OrderedDict
from typing import Any

from venus.agent.backend import ModelBackend
from venus.agent.media_store import SessionMediaStore
from venus.agent.session import (
    RecordedSession,
    RecordedTurn,
    SessionMaterialization,
    slices_from_branch_chains,
    slices_from_recorded_turns,
)


class VenusSessionMixin:
    """Mixin layering Venus recording, media deduplication, strict sessions, and ModelBackend onto BaseAdapter.

    Keeps upstream ``slime.agent.adapters.common.BaseAdapter`` free of any ``venus.*`` dependency.
    """

    max_closed_sessions: int = 100_000

    # 128 MiB accommodates multi-image base64 screenshots in multimodal agent turns.
    default_client_max_size: int = 128 * 1024 * 1024

    def __init__(
        self,
        *,
        tokenizer: Any = None,
        sglang_url: Any = "",
        backend: ModelBackend | None = None,
        media_store: SessionMediaStore | None = None,
        strict_sessions: bool = False,
        client_max_size: int | None = None,
        **kwargs: Any,
    ) -> None:
        if backend is None and (tokenizer is None or not sglang_url):
            raise TypeError("tokenizer and sglang_url are required unless backend is provided")
        self._session_lock = threading.RLock()
        self.backend = backend
        self.strict_sessions = bool(strict_sessions)
        self.sessions: dict[str, RecordedSession] = {}
        shared = [
            media_store,
            getattr(getattr(backend, "bridge", None), "media_store", None),
            getattr(sglang_url, "media_store", None),
        ]
        self.media_store: SessionMediaStore = (
            next((store for store in shared if isinstance(store, SessionMediaStore)), None) or SessionMediaStore()
        )
        super().__init__(
            tokenizer=tokenizer,
            sglang_url=sglang_url,
            client_max_size=self.default_client_max_size if client_max_size is None else client_max_size,
            **kwargs,
        )
        self.closed: OrderedDict[str, float] = OrderedDict()

    def _pre_auth_session_id(self, request: Any) -> str | None:
        """Inspect header credentials (Authorization Bearer / x-api-key) before JSON body parsing."""
        headers = getattr(request, "headers", None)
        if headers is None:
            return None
        auth = headers.get("Authorization") or headers.get("authorization") or ""
        if isinstance(auth, str) and auth.lower().startswith("bearer "):
            token = auth[7:].strip()
            if token:
                return token
        api_key = headers.get("x-api-key") or headers.get("X-Api-Key") or ""
        if isinstance(api_key, str):
            token = api_key.strip()
            if token:
                return token
        return None

    def _session_error(self, status: int, message: str) -> Any:
        parent = getattr(super(), "_session_error", None)
        if parent is not None:
            return parent(status, message)
        from aiohttp import web

        code = "invalid_api_key" if status == 401 else "session_closed"
        return web.json_response(
            {"error": {"message": message, "type": "invalid_request_error", "param": None, "code": code}},
            status=status,
        )

    def _refuse_session(self, sid: str) -> Any:
        from aiohttp import web

        with self._session_lock:
            is_closed = sid in self.closed
            is_open = sid in self.store
        if is_closed:
            if not self.strict_sessions:
                self.logger.debug("[%s] sid=%s request after session closed", self.log_prefix, sid)
                return web.Response(status=503, text="session closed")
            self.logger.warning("[%s] sid=%s request after session closed; refused", self.log_prefix, sid)
            return self._session_error(410, f"session {sid!r} is closed")
        if self.strict_sessions and not is_open:
            self.logger.warning("[%s] request for a session that is not open; refused", self.log_prefix)
            return self._session_error(401, "unknown session credential")
        return None

    def _check_turn_cap(self, sid: str) -> Any:
        with self._session_lock:
            return super()._check_turn_cap(sid)

    def _resolve_session(self, sid: str) -> Any:
        with self._session_lock:
            if sid in self.closed:
                closed = True
                session = None
            else:
                closed = False
                session = self.store.get(sid) if self.strict_sessions else super()._resolve_session(sid)
        if closed:
            if self.strict_sessions:
                return self._session_error(410, f"session {sid!r} is closed")
            from aiohttp import web

            return web.Response(status=503, text="session closed")
        if self.strict_sessions and session is None:
            return self._session_error(410, f"session {sid!r} is closed")
        return session

    def open_session(self, sid: str, **kwargs: Any) -> None:
        with self._session_lock:
            super().open_session(sid, **kwargs)
            self.sessions[sid] = RecordedSession(session_id=sid)
            self.media_store.drop(sid)
            self.closed.pop(sid, None)
            self._sid_turn_count.pop(sid, None)

    def last_assistant_text(self, sid: str) -> str | None:
        """Assistant text of the newest recorded turn of an open session, or ``None``."""
        with self._session_lock:
            recorded = self.sessions.get(sid)
            if recorded is None or not recorded.turns:
                return None
            return str(recorded.turns[-1].response_message.get("content") or "")

    def _tombstone_session(self, sid: str) -> None:
        with self._session_lock:
            self.closed[sid] = time.time()
            self.closed.move_to_end(sid)
            while len(self.closed) > self.max_closed_sessions:
                self.closed.popitem(last=False)

    def _decode_sample_responses(self, samples: list[Any] | None) -> None:
        if samples is None or self.tokenizer is None:
            return
        for sample in samples:
            rlen = int(sample.response_length or 0)
            sample.response = (
                self.tokenizer.decode(sample.tokens[-rlen:], skip_special_tokens=False)
                if rlen and sample.tokens
                else ""
            )

    async def materialize_session(
        self,
        sid: str,
        *,
        base_sample=None,
        reward: float = 0.0,
        extra_metadata: dict | None = None,
        wait_timeout: float = 5.0,
        release_media: bool = True,
    ) -> SessionMaterialization:
        """Finalize ``sid`` and return recorded session, text slices, and optional Samples."""
        await self.shutdown_session(sid, wait_timeout=wait_timeout)
        with self._session_lock:
            session = self.store.pop(sid, None)
            chains = self.manager.iter_branch_chains(sid) if hasattr(self.manager, "iter_branch_chains") else []
            recorded = self.sessions.pop(sid, RecordedSession(session_id=sid))
            media_blobs = self.media_store.pop(sid) if release_media else self.media_store.blobs(sid)
            self._sid_turn_count.pop(sid, None)
            samples = None
            if base_sample is None:
                self.manager.drop_session(sid)
            else:
                max_sample_tokens = int(getattr(session, "max_context_tokens", 0) or 0) if session is not None else 0
                samples = self.manager.get_trajectory(
                    sid,
                    base_sample=base_sample,
                    reward=reward,
                    extra_metadata=extra_metadata,
                    max_sample_tokens=max_sample_tokens,
                )
        recorded.media.update(media_blobs)
        slices = (
            slices_from_branch_chains(sid, chains, recorded.turns)
            if chains
            else slices_from_recorded_turns(sid, recorded.turns)
        )
        self._decode_sample_responses(samples)
        return SessionMaterialization(
            recorded_session=recorded,
            trajectory_slices=slices,
            trainable_samples=samples,
        )

    async def finish_session(
        self,
        sid: str,
        *,
        base_sample,
        reward: float = 0.0,
        extra_metadata: dict | None = None,
        wait_timeout: float = 5.0,
    ) -> list:
        materialized = await self.materialize_session(
            sid,
            base_sample=base_sample,
            reward=reward,
            extra_metadata=extra_metadata,
            wait_timeout=wait_timeout,
        )
        return materialized.trainable_samples or []

    async def drop_session(self, sid: str, *, wait_timeout: float = 5.0) -> None:
        await self.shutdown_session(sid, wait_timeout=wait_timeout)
        with self._session_lock:
            self.store.pop(sid, None)
            self.manager.drop_session(sid)
            self.sessions.pop(sid, None)
            self.media_store.drop(sid)
            self._sid_turn_count.pop(sid, None)

    async def _generate(
        self,
        *,
        request_id: str,
        sid: str,
        translated: list[dict],
        tools_schema: list[dict] | None,
        body: dict,
        session: Any,
        trace_target: Any,
    ) -> tuple[Any, str, Any, int, int, dict[str, Any]]:
        if self.backend is None:
            return await super()._generate(
                request_id=request_id,
                sid=sid,
                translated=translated,
                tools_schema=tools_schema,
                body=body,
                session=session,
                trace_target=trace_target,
            )
        result = await self.backend.generate(
            request_id=request_id,
            session_id=sid,
            messages=translated,
            tools=tools_schema,
            body=body,
            session=session,
        )
        turn = result.token_evidence
        in_tok = int(result.input_tokens or (len(turn.prompt_ids) if turn is not None else 0))
        out_tok = int(result.output_tokens or (len(turn.output_ids) if turn is not None else 0))
        return result.parsed, result.finish_reason, turn, in_tok, out_tok, dict(result.usage or {})

    def _session_still_open(self, sid: str, session: Any) -> bool:
        with self._session_lock:
            if sid in self.closed:
                return False
            if self.strict_sessions:
                return self.store.get(sid) is session
            return sid not in self.store or self.store.get(sid) is session

    def _on_turn_recorded(
        self,
        *,
        sid: str,
        request_id: str,
        translated: list[dict],
        tools_schema: list[dict] | None,
        reply: Any,
        finish_reason: str,
        usage: dict[str, Any],
        turn: Any,
        session: Any,
    ) -> list[dict] | None:
        translated_copy = copy.deepcopy(translated)
        tools_copy = copy.deepcopy(tools_schema or [])
        response_copy = copy.deepcopy(reply.manager_message)
        with self._session_lock:
            if sid in self.closed:
                self.logger.warning(
                    "[%s] sid=%s closed during turn %s; turn not recorded", self.log_prefix, sid, request_id
                )
                return None
            if self.strict_sessions:
                recorded = self.sessions.get(sid)
                if recorded is None or self.store.get(sid) is not session:
                    self.logger.warning(
                        "[%s] sid=%s closed during turn %s; turn not recorded", self.log_prefix, sid, request_id
                    )
                    return None
            else:
                if sid in self.store and self.store.get(sid) is not session:
                    self.logger.warning(
                        "[%s] sid=%s replaced during turn %s; turn not recorded", self.log_prefix, sid, request_id
                    )
                    return None
                recorded = self.sessions.setdefault(sid, RecordedSession(session_id=sid))
            recorded_messages = self.media_store.intern(translated_copy, sid)
            recorded_response = self.media_store.intern(response_copy, sid)
            recorded.turns.append(
                RecordedTurn(
                    turn_id=request_id,
                    request_messages=recorded_messages,
                    tools=tools_copy,
                    response_message=recorded_response,
                    finish_reason=finish_reason,
                    usage=usage,
                    token_evidence=turn,
                )
            )
            return recorded_messages


__all__ = ["VenusSessionMixin"]
