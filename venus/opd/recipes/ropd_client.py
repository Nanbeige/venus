from __future__ import annotations

import asyncio
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import aiohttp

from ..signals.common import config_mapping
from .ropd_core import (
    RUBRIC_SCHEMA_VERSION,
    VERIFIER_SCHEMA_VERSION,
    BlindPoolEntry,
    ROPDValidationError,
    Rubric,
    VerificationResult,
    build_blind_pool,
    extract_json_object,
    extract_json_objects,
    rubric_specificity_report,
    salvage_rubric_object,
    validate_rubric_specificity,
)
from .ropd_logging import artifact_dir_from_env, write_generation_record
from .ropd_prompts import (
    RUBRIC_ITEM_JSON_PREFILL,
    RUBRIC_JSON_PREFILL,
    VERIFIER_JSON_PREFILL,
    build_json_repair_prompt,
    build_rubricator_prompt,
    build_teacher_answer_prompt,
    build_verifier_prompt,
)


@dataclass(frozen=True)
class ROPDClientConfig:
    url: str
    artifact_dir: str | None = None
    timeout_seconds: float = 600.0
    retries: int = 2
    teacher_temperature: float = 0.0
    rubricator_temperature: float = 0.7
    verifier_temperature: float = 0.0
    top_p: float = 0.95
    teacher_max_tokens: int = 8192
    rubricator_max_tokens: int = 4096
    verifier_max_tokens: int = 2048
    min_rubric_items: int = 4
    max_rubric_items: int = 12
    json_repair_retries: int = 4
    json_prefill: bool = True


class SGLangTextClient:
    """Small black-box text-generation client for SGLang /generate endpoints."""

    def __init__(self, config: ROPDClientConfig):
        self.config = config
        self._session: aiohttp.ClientSession | None = None
        self._session_loop: asyncio.AbstractEventLoop | None = None

    def _get_session(self) -> aiohttp.ClientSession:
        loop = asyncio.get_running_loop()
        if self._session is None or self._session.closed or self._session_loop is not loop:
            timeout = aiohttp.ClientTimeout(total=self.config.timeout_seconds)
            self._session = aiohttp.ClientSession(timeout=timeout)
            self._session_loop = loop
        return self._session

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None
        self._session_loop = None

    async def generate_text(
        self,
        prompt: str,
        *,
        temperature: float,
        max_new_tokens: int,
        top_p: float | None = None,
    ) -> str:
        payload = {
            "text": prompt,
            "sampling_params": {
                "temperature": temperature,
                "top_p": self.config.top_p if top_p is None else top_p,
                "max_new_tokens": max_new_tokens,
                "skip_special_tokens": True,
            },
        }
        last_error: Exception | None = None
        for attempt in range(self.config.retries + 1):
            try:
                session = self._get_session()
                async with session.post(self.config.url, json=payload) as resp:
                    if resp.status >= 400:
                        detail = await resp.text()
                        raise RuntimeError(f"SGLang HTTP {resp.status} from {self.config.url}: {detail[:1200]}")
                    data = await resp.json()
                if not isinstance(data, dict):
                    raise RuntimeError(f"SGLang response must be a JSON object, got {type(data).__name__}")
                text = data.get("text")
                if isinstance(text, list):
                    return "".join(str(item) for item in text)
                if text is None:
                    raise RuntimeError(f"SGLang response missing text: {list(data.keys())}")
                return str(text)
            except Exception as exc:  # pragma: no cover - network retry path
                last_error = exc
                if attempt >= self.config.retries:
                    break
                await asyncio.sleep(min(2**attempt, 8))
        raise RuntimeError(f"SGLang text generation failed after retries: {last_error}") from last_error


class BlackBoxROPDGenerator:
    """Generate teacher responses, shared rubrics, and verifier scores without logits."""

    def __init__(self, client: SGLangTextClient):
        self.client = client

    async def generate_teacher_responses(self, question: str, count: int) -> list[str]:
        prompt = build_teacher_answer_prompt(question)
        tasks = [
            self.client.generate_text(
                prompt,
                temperature=self.client.config.teacher_temperature,
                top_p=self.client.config.top_p,
                max_new_tokens=self.client.config.teacher_max_tokens,
            )
            for _ in range(count)
        ]
        return [str(item).strip() for item in await asyncio.gather(*tasks)]

    async def induce_rubric(
        self,
        question: str,
        teacher_responses: Sequence[str],
        student_responses: Sequence[str],
    ) -> Rubric:
        base_prompt = build_rubricator_prompt(
            question,
            teacher_responses,
            student_responses,
            min_items=self.client.config.min_rubric_items,
            max_items=self.client.config.max_rubric_items,
        )
        rubric_prefix = self._rubric_json_prefix()
        prompt = self._json_prompt(base_prompt, rubric_prefix)
        last_error: Exception | None = None
        for _ in range(self.client.config.retries + 1):
            generated = await self.client.generate_text(
                prompt,
                temperature=self.client.config.rubricator_temperature,
                top_p=self.client.config.top_p,
                max_new_tokens=self.client.config.rubricator_max_tokens,
            )
            text = self._json_response(generated, rubric_prefix)
            try:
                rubric = self._parse_rubric(text, question, teacher_responses, student_responses)
                self._write_raw_generation(
                    component="rubricator",
                    phase="accepted",
                    prompt=prompt,
                    raw_response=text,
                    error=None,
                    extra={
                        "specificity": rubric_specificity_report(
                            rubric, question, teacher_responses, student_responses
                        )
                    },
                )
                return rubric
            except Exception as exc:
                last_error = exc
                self._write_raw_generation(
                    component="rubricator",
                    phase="initial",
                    prompt=prompt,
                    raw_response=text,
                    error=exc,
                )
                repaired = await self._repair_rubric(
                    base_prompt, text, question, teacher_responses, student_responses, exc
                )
                if repaired is not None:
                    return repaired
        raise ROPDValidationError(f"Rubricator failed to produce a valid rubric: {last_error}") from last_error

    async def verify_response(self, question: str, response: str, rubric: Rubric) -> VerificationResult:
        base_prompt = build_verifier_prompt(question, response, rubric)
        prompt = self._json_prompt(base_prompt, VERIFIER_JSON_PREFILL)
        last_error: Exception | None = None
        for _ in range(self.client.config.retries + 1):
            generated = await self.client.generate_text(
                prompt,
                temperature=self.client.config.verifier_temperature,
                top_p=self.client.config.top_p,
                max_new_tokens=self.client.config.verifier_max_tokens,
            )
            text = self._json_response(generated, VERIFIER_JSON_PREFILL)
            try:
                return VerificationResult.from_mapping(
                    extract_json_object(text, required_schema_version=VERIFIER_SCHEMA_VERSION),
                    rubric,
                )
            except Exception as exc:
                last_error = exc
                self._write_raw_generation(
                    component="verifier",
                    phase="initial",
                    prompt=prompt,
                    raw_response=text,
                    error=exc,
                )
                repaired = await self._repair_verifier(base_prompt, text, rubric, exc)
                if repaired is not None:
                    return repaired
        raise ROPDValidationError(f"Verifier failed to produce a valid score: {last_error}") from last_error

    async def score_blind_pool(
        self,
        question: str,
        rubric: Rubric,
        teacher_responses: Sequence[str],
        student_responses: Sequence[str],
        *,
        prompt_id: str,
        include_teacher: bool = True,
    ) -> list[tuple[BlindPoolEntry, VerificationResult]]:
        pool = build_blind_pool(
            teacher_responses,
            student_responses,
            seed_material=f"{prompt_id}:{rubric.max_weighted_sum}:{len(student_responses)}",
            include_teacher=include_teacher,
        )
        tasks = [self.verify_response(question, entry.response, rubric) for entry in pool]
        scores = await asyncio.gather(*tasks)
        return list(zip(pool, scores, strict=True))

    def _parse_rubric(
        self,
        text: str,
        question: str,
        teacher_responses: Sequence[str],
        student_responses: Sequence[str],
    ) -> Rubric:
        try:
            candidates = extract_json_objects(text, required_schema_version=RUBRIC_SCHEMA_VERSION)
            last_error: Exception | None = None
            for mapping in candidates:
                try:
                    rubric = Rubric.from_mapping(
                        mapping,
                        min_items=self.client.config.min_rubric_items,
                        max_items=self.client.config.max_rubric_items,
                    )
                    validate_rubric_specificity(rubric, question, teacher_responses, student_responses)
                    return rubric
                except Exception as candidate_exc:
                    last_error = candidate_exc
            if last_error is not None:
                raise last_error
            raise ROPDValidationError("response did not contain any rubric JSON candidates")
        except Exception as exc:
            salvaged = salvage_rubric_object(text)
            if salvaged is None:
                raise
            try:
                rubric = Rubric.from_mapping(
                    salvaged,
                    min_items=self.client.config.min_rubric_items,
                    max_items=self.client.config.max_rubric_items,
                )
                validate_rubric_specificity(rubric, question, teacher_responses, student_responses)
                write_generation_record(
                    artifact_dir_from_env(self.client.config.artifact_dir),
                    {
                        "component": "rubricator",
                        "phase": "salvage",
                        "prompt": "",
                        "raw_response": text,
                        "error": f"strict JSON parse failed; salvaged {len(rubric.items)} rubric items",
                    },
                )
                return rubric
            except Exception:
                raise exc from None

    def _json_prompt(self, prompt: str, prefix: str = "{") -> str:
        if not self.client.config.json_prefill:
            return prompt
        return prompt.rstrip() + "\n" + prefix

    def _rubric_json_prefix(self) -> str:
        return RUBRIC_ITEM_JSON_PREFILL

    def _rubric_repair_json_prefix(self) -> str:
        return RUBRIC_ITEM_JSON_PREFILL

    def _json_response(self, generated_text: str, prefix: str = "{") -> str:
        if not self.client.config.json_prefill:
            return generated_text
        generated_text = self._trim_to_prefilled_json_continuation(generated_text, prefix)
        stripped = generated_text.lstrip()
        if stripped.startswith("```"):
            return generated_text
        if stripped.startswith('"schema_version"'):
            return "{" + generated_text
        if prefix == RUBRIC_JSON_PREFILL and stripped.startswith('"criterion_id"'):
            return prefix + "{" + stripped
        if prefix == RUBRIC_JSON_PREFILL and stripped.startswith("["):
            return prefix + stripped[1:].lstrip()
        if prefix == RUBRIC_ITEM_JSON_PREFILL and stripped.startswith('"criterion_id"'):
            return RUBRIC_JSON_PREFILL + "{" + stripped
        if prefix.endswith('"') and stripped.startswith('"'):
            return prefix + stripped[1:]
        if prefix != "{" and stripped.startswith("{"):
            inner = stripped[1:].lstrip()
            if inner.startswith('"schema_version"'):
                return generated_text
            if inner.startswith('"criterion_id"'):
                return RUBRIC_JSON_PREFILL + generated_text
            return prefix + generated_text
        if stripped.startswith("{"):
            return generated_text
        return prefix + generated_text

    @staticmethod
    def _trim_to_prefilled_json_continuation(generated_text: str, prefix: str) -> str:
        text = str(generated_text).lstrip()
        if prefix == "{":
            return text
        if prefix == RUBRIC_ITEM_JSON_PREFILL:
            text = re.sub(r"(?is)^\s*<think>.*?</think>\s*", "", text).lstrip()

        anchors: list[str] = ['{"schema_version"', '"schema_version"']
        if prefix == RUBRIC_JSON_PREFILL:
            anchors.extend(['{"criterion_id"', '"criterion_id"', '[{"criterion_id"'])
        elif prefix == VERIFIER_JSON_PREFILL:
            anchors.extend(["true", "false"])
        elif prefix == RUBRIC_ITEM_JSON_PREFILL:
            anchors.extend(['{"criterion_id"', '"criterion_id"', '","weight"', '"weight"'])

        starts = [idx for anchor in anchors if (idx := text.find(anchor)) >= 0]
        if not starts:
            return text
        start = min(starts)
        if start <= 0:
            return text
        if prefix in {RUBRIC_JSON_PREFILL, VERIFIER_JSON_PREFILL}:
            return text[start:]
        leading = text[:start].strip().lower()
        if not leading:
            return text[start:]
        if (
            "<think" in leading
            or "</think>" in leading
            or leading.startswith("```")
            or "final answer" in leading
            or re.search(r"\b(answer|solution|explanation)\b", leading)
        ):
            return text[start:]
        return text

    async def _repair_rubric(
        self,
        original_prompt: str,
        invalid_response: str,
        question: str,
        teacher_responses: Sequence[str],
        student_responses: Sequence[str],
        validation_error: Exception | None = None,
    ) -> Rubric | None:
        if self.client.config.min_rubric_items == self.client.config.max_rubric_items:
            item_count_hint = f"exactly {self.client.config.min_rubric_items}"
        else:
            item_count_hint = f"{self.client.config.min_rubric_items}-{self.client.config.max_rubric_items}"
        schema_hint = (
            "black_opd.rubric.v1 with "
            f"{item_count_hint} prompt-specific rubric item objects, "
            "K matching rubric count, max_weighted_sum matching weights, "
            "weights 1-5, no generic template criteria, "
            "each criterion grounded in concrete terms/numbers/operations from the question and the "
            "teacher/student contrast, and no trailing prose."
        )
        rubric_prefix = self._rubric_repair_json_prefix()
        current_invalid = self._rubric_repair_invalid_response(invalid_response)
        current_error = validation_error
        for attempt in range(self.client.config.json_repair_retries):
            repair_prompt = build_json_repair_prompt(
                "Rubricator",
                original_prompt,
                current_invalid,
                schema_hint,
                response_prefill=rubric_prefix,
                validation_error="" if current_error is None else str(current_error),
            )
            prompt = self._json_prompt(repair_prompt, rubric_prefix)
            generated = await self.client.generate_text(
                prompt,
                temperature=0.0,
                top_p=self.client.config.top_p,
                max_new_tokens=self.client.config.rubricator_max_tokens,
            )
            text = self._json_response(generated, rubric_prefix)
            try:
                rubric = self._parse_rubric(text, question, teacher_responses, student_responses)
                self._write_raw_generation(
                    component="rubricator",
                    phase=f"repair_{attempt + 1}_accepted",
                    prompt=prompt,
                    raw_response=text,
                    error=None,
                    extra={
                        "specificity": rubric_specificity_report(
                            rubric, question, teacher_responses, student_responses
                        )
                    },
                )
                return rubric
            except Exception as exc:
                current_invalid = self._rubric_repair_invalid_response(text)
                current_error = exc
                self._write_raw_generation(
                    component="rubricator",
                    phase=f"repair_{attempt + 1}",
                    prompt=prompt,
                    raw_response=text,
                    error=exc,
                )
        return None

    @staticmethod
    def _rubric_repair_invalid_response(invalid_response: str) -> str:
        if not invalid_response.strip():
            return "[empty Rubricator response]"
        return (
            "[omitted from repair prompt: previous Rubricator output was invalid. "
            "Use the validation error and re-induce the rubric from the original question, "
            "teacher responses, and student rollouts instead of copying the invalid shape.]"
        )

    async def _repair_verifier(
        self,
        original_prompt: str,
        invalid_response: str,
        rubric: Rubric,
        validation_error: Exception | None = None,
    ) -> VerificationResult | None:
        schema_hint = (
            f"black_opd.verifier.v1 with exactly {len(rubric.items)} judgements "
            f"for criteria {[item.criterion_id for item in rubric.items]}, "
            f"weights {[item.weight for item in rubric.items]}; weighted_score and pass_rate "
            "are audited downstream and may be recomputed, but the judgement count must match."
        )
        current_invalid = invalid_response
        current_error = validation_error
        for attempt in range(self.client.config.json_repair_retries):
            repair_prompt = build_json_repair_prompt(
                "Verifier",
                original_prompt,
                current_invalid,
                schema_hint,
                response_prefill=VERIFIER_JSON_PREFILL,
                validation_error="" if current_error is None else str(current_error),
            )
            prompt = self._json_prompt(repair_prompt, VERIFIER_JSON_PREFILL)
            generated = await self.client.generate_text(
                prompt,
                temperature=0.0,
                top_p=self.client.config.top_p,
                max_new_tokens=self.client.config.verifier_max_tokens,
            )
            text = self._json_response(generated, VERIFIER_JSON_PREFILL)
            try:
                return VerificationResult.from_mapping(
                    extract_json_object(text, required_schema_version=VERIFIER_SCHEMA_VERSION),
                    rubric,
                )
            except Exception as exc:
                current_invalid = text
                current_error = exc
                self._write_raw_generation(
                    component="verifier",
                    phase=f"repair_{attempt + 1}",
                    prompt=prompt,
                    raw_response=text,
                    error=exc,
                )
        return None

    def _write_raw_generation(
        self,
        *,
        component: str,
        phase: str,
        prompt: str,
        raw_response: str,
        error: Exception | str | None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        write_generation_record(
            artifact_dir_from_env(self.client.config.artifact_dir),
            {
                "component": component,
                "phase": phase,
                "prompt": prompt,
                "raw_response": raw_response,
                "error": None if error is None else str(error),
            }
            | (extra or {}),
        )


def config_from_args(args: Any) -> ROPDClientConfig:
    signal = config_mapping(args, "opd_signal_config")
    client = signal.get("client") or {}
    if not isinstance(client, dict):
        raise TypeError("opd_signal_config.client must be a mapping")

    def pick(key: str, name: str, default: Any) -> Any:
        if key in client:
            return client[key]
        value = getattr(args, name, None)
        if value is not None:
            return value
        return os.environ.get(name.upper(), default)

    def pick_bool(key: str, name: str, default: bool) -> bool:
        value = pick(key, name, "1" if default else "0")
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() not in {"0", "false", "no", "off"}

    url = signal.get("url") or signal.get("endpoint") or getattr(args, "rm_url", None)
    if not url:
        url = os.environ.get("ROPD_TEACHER_URL", "")

    return ROPDClientConfig(
        url=str(url),
        artifact_dir=str(signal["artifact_dir"]) if signal.get("artifact_dir") else None,
        timeout_seconds=float(pick("timeout_seconds", "ropd_timeout_seconds", 600.0)),
        retries=int(pick("retries", "ropd_retries", 2)),
        teacher_temperature=float(pick("teacher_temperature", "ropd_teacher_temperature", 0.0)),
        rubricator_temperature=float(pick("rubricator_temperature", "ropd_rubricator_temperature", 0.7)),
        verifier_temperature=float(pick("verifier_temperature", "ropd_verifier_temperature", 0.0)),
        top_p=float(pick("top_p", "ropd_top_p", 0.95)),
        teacher_max_tokens=int(
            pick("teacher_max_tokens", "ropd_teacher_max_tokens", getattr(args, "rollout_max_response_len", 8192))
        ),
        rubricator_max_tokens=int(pick("rubricator_max_tokens", "ropd_rubricator_max_tokens", 4096)),
        verifier_max_tokens=int(pick("verifier_max_tokens", "ropd_verifier_max_tokens", 2048)),
        min_rubric_items=int(pick("min_rubric_items", "ropd_rubric_min_items", 4)),
        max_rubric_items=int(pick("max_rubric_items", "ropd_rubric_max_items", 12)),
        json_repair_retries=int(pick("json_repair_retries", "ropd_json_repair_retries", 4)),
        json_prefill=pick_bool("json_prefill", "ropd_json_prefill", True),
    )
