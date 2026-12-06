"""Pooled async client for SGLang teacher/reference scoring.

OPD signals score the student trajectory with a prefill-only request
(``max_new_tokens=0``, ``logprob_start_len=0``) and align the returned
``input_token_logprobs`` to the response tokens with
``extract_sglang_teacher_log_probs``. TrOPD also uses the same pool to let the
teacher generate a short prefix.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from venus.opd.vanilla import extract_sglang_teacher_log_probs


@dataclass(frozen=True)
class TeacherScore:
    response: dict[str, Any]
    log_probs: list[float]
    topk_ids: list[list[int]] | None = None
    topk_log_probs: list[list[float]] | None = None


class TeacherClient:
    def __init__(self, endpoint: str, *, timeout_seconds: float, max_connections: int, retries: int):
        if not endpoint:
            raise ValueError("OPD teacher endpoint is empty; set --rm-url or the strategy teacher url.")
        if max_connections < 1:
            raise ValueError(f"max_connections must be >= 1, got {max_connections}.")
        if retries < 0:
            raise ValueError(f"retries must be >= 0, got {retries}.")
        self.endpoint = endpoint
        self.retries = retries
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds),
            limits=httpx.Limits(max_connections=max_connections, max_keepalive_connections=max_connections),
        )

    async def generate(self, payload: dict[str, Any]) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                response = await self._client.post(self.endpoint, json=payload)
                response.raise_for_status()
                output = response.json()
                if isinstance(output, list):
                    if len(output) != 1:
                        raise ValueError(f"expected one SGLang output, got {len(output)}")
                    output = output[0]
                if not isinstance(output, dict):
                    raise ValueError(f"unexpected SGLang response type {type(output).__name__}")
                return output
            except (httpx.HTTPError, ValueError) as error:
                last_error = error
                if attempt < self.retries:
                    await asyncio.sleep(min(2.0**attempt, 30.0))
        raise RuntimeError(
            f"teacher request to {self.endpoint} failed after {self.retries + 1} attempts"
        ) from last_error

    async def score_tokens(
        self,
        input_ids: Sequence[int],
        *,
        response_length: int,
        topk: int = 0,
        image_data: list[Any] | None = None,
    ) -> TeacherScore:
        tokens = [int(token) for token in input_ids]
        payload: dict[str, Any] = {
            "input_ids": tokens,
            "sampling_params": {"temperature": 1.0, "max_new_tokens": 0, "skip_special_tokens": False},
            "return_logprob": True,
            "logprob_start_len": 0,
        }
        if topk > 0:
            payload["top_logprobs_num"] = int(topk)
        if image_data:
            payload["image_data"] = image_data
        output = await self.generate(payload)
        log_probs = extract_sglang_teacher_log_probs(output, student_tokens=tokens, response_length=response_length)
        topk_ids = topk_log_probs = None
        if topk > 0:
            entries = output["meta_info"].get("input_top_logprobs")
            if not isinstance(entries, list) or len(entries) != len(tokens):
                raise ValueError("SGLang teacher response lacks input_top_logprobs aligned with the input tokens.")
            rows = entries[len(tokens) - response_length :] if response_length else []
            topk_ids = [[int(item[1]) for item in row[:topk]] for row in rows]
            topk_log_probs = [[float(item[0]) for item in row[:topk]] for row in rows]
            if any(len(row) != topk for row in topk_ids):
                raise ValueError(f"SGLang teacher returned fewer than {topk} top logprobs for a response position.")
        return TeacherScore(output, log_probs.tolist(), topk_ids, topk_log_probs)


_CLIENTS: dict[tuple[str, float, int, int], TeacherClient] = {}


def get_teacher_client(
    endpoint: str, *, timeout_seconds: float = 3600.0, max_connections: int = 64, retries: int = 3
) -> TeacherClient:
    key = (endpoint, float(timeout_seconds), int(max_connections), int(retries))
    client = _CLIENTS.get(key)
    if client is None:
        client = _CLIENTS[key] = TeacherClient(
            endpoint, timeout_seconds=timeout_seconds, max_connections=max_connections, retries=retries
        )
    return client
