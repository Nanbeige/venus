"""Core data structures, JSON extraction, and blind-pool scoring for Black-Box ROPD.

Deliberately torch-free so rubric parsing, specificity diagnostics, and teacher-student
agreement metrics can be unit-tested offline before training.

Reference:
    Zhepei Hong, Yukai Wang, Mao Zheng, Mingyang Song, Gengsheng Li, Houcheng Jiang,
    Dan Zhang, Haiyun Guo, Junfeng Fang, and Tat-Seng Chua.
    *Rethinking Black-Box On-Policy Distillation: A Rubric-based Analysis* (2026).
    https://arxiv.org/abs/2605.07396
    Official repository: https://github.com/Peregrine123/ROPD_official (Apache-2.0)
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

RUBRIC_SCHEMA_VERSION = "black_opd.rubric.v1"
VERIFIER_SCHEMA_VERSION = "black_opd.verifier.v1"
PROMPT_TEMPLATE_VERSION = "ropd.paper_prompt.v8.dynamic_k_item_prefill_metadata"

RUBRIC_CATEGORIES = {"Task Completion", "Observable Quality", "General Reasoning"}
RUBRIC_ITEM_KEYS = {"criterion_id", "category", "criterion", "weight"}
RUBRIC_TOP_LEVEL_KEYS = {
    "schema_version",
    "question_domain",
    "rubrics",
    "K",
    "max_weighted_sum",
    "estimated_student_pass_rate",
    "prompt_template_version",
}
RUBRIC_FORBIDDEN_TOP_LEVEL_KEYS = {
    "answer",
    "criterion_count",
    "criterion_threshold",
    "criterion_type",
    "estimated_pass_rate",
    "estimated_weighted_sum",
    "final_answer",
    "messages",
    "output",
    "solution",
    "student_response",
    "student_responses",
    "taskCompletion",
    "teacher_response",
    "teacher_responses",
    "total_weight",
    "weight",
    "weights",
}
GENERIC_RUBRIC_PHRASES = {
    "clear understanding",
    "correctly addresses the question",
    "complete answer",
    "expected pattern",
    "general reasoning",
    "logical and coherent",
    "logical reasoning",
    "rubric criteria",
    "shows understanding",
    "strong reasoning",
    "student's answer",
    "student's response",
    "the response demonstrates",
    "the response exhibits",
    "the response must answer",
    "the student demonstrated",
    "the student response",
    "the student responses",
    "thorough understanding",
    "weight is",
    "weight for this criterion",
}

_STOP_TERMS = {
    "answer",
    "assistant",
    "boxed",
    "criterion",
    "final",
    "following",
    "form",
    "math",
    "problem",
    "remember",
    "response",
    "solve",
    "step",
    "student",
    "teacher",
    "user",
}

_CHAT_WRAPPER_TOKENS = (
    "<｜begin▁of▁sentence｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<｜end▁of▁sentence｜>",
    "<think>",
    "</think>",
)


class ROPDValidationError(ValueError):
    """Raised when a Rubricator or Verifier payload violates the ROPD schema."""


@dataclass(frozen=True)
class RubricItem:
    criterion_id: str
    category: str
    criterion: str
    weight: int

    @classmethod
    def from_mapping(cls, value: dict[str, Any], index: int) -> RubricItem:
        if not isinstance(value, dict):
            raise ROPDValidationError(f"rubric item {index + 1} must be an object")
        keys = set(value)
        if keys != RUBRIC_ITEM_KEYS:
            missing = sorted(RUBRIC_ITEM_KEYS - keys)
            extra = sorted(keys - RUBRIC_ITEM_KEYS)
            detail = []
            if missing:
                detail.append(f"missing keys {missing}")
            if extra:
                detail.append(f"unexpected keys {extra}")
            raise ROPDValidationError(
                f"rubric item c{index + 1} must contain exactly {sorted(RUBRIC_ITEM_KEYS)}: {', '.join(detail)}"
            )

        expected_id = f"c{index + 1}"
        criterion_id = str(value.get("criterion_id") or "").strip()
        if criterion_id != expected_id:
            raise ROPDValidationError(
                f"rubric criterion_id at position {index + 1} must be {expected_id!r}, got {criterion_id!r}"
            )
        category = str(value.get("category") or "").strip()
        criterion = str(value.get("criterion") or "").strip()
        raw_weight = value.get("weight")
        if isinstance(raw_weight, bool) or not isinstance(raw_weight, int):
            raise ROPDValidationError(f"rubric {criterion_id} has non-integer weight")
        weight = raw_weight

        if category not in RUBRIC_CATEGORIES:
            raise ROPDValidationError(f"rubric {criterion_id} has invalid category: {category!r}")
        if not criterion:
            raise ROPDValidationError(f"rubric {criterion_id} has empty criterion text")
        if not 1 <= weight <= 5:
            raise ROPDValidationError(f"rubric {criterion_id} weight must be in [1, 5], got {weight}")
        return cls(criterion_id=criterion_id, category=category, criterion=criterion, weight=weight)

    def to_dict(self) -> dict[str, Any]:
        return {
            "criterion_id": self.criterion_id,
            "category": self.category,
            "criterion": self.criterion,
            "weight": self.weight,
        }


@dataclass(frozen=True)
class Rubric:
    items: tuple[RubricItem, ...]
    question_domain: str = "math"
    estimated_student_pass_rate: float | None = None
    schema_version: str = RUBRIC_SCHEMA_VERSION
    prompt_template_version: str = PROMPT_TEMPLATE_VERSION

    @classmethod
    def from_mapping(
        cls,
        value: dict[str, Any],
        *,
        min_items: int = 4,
        max_items: int = 12,
    ) -> Rubric:
        if not isinstance(value, dict):
            raise ROPDValidationError("rubric payload must be a JSON object")
        value = _canonicalize_rubric_payload(value)
        keys = set(value)
        # Fail-closed: rubricator outputs containing answers, student responses, or total scores would leak into the blind judge.
        forbidden = sorted(keys & RUBRIC_FORBIDDEN_TOP_LEVEL_KEYS)
        if forbidden:
            raise ROPDValidationError(f"rubric payload contains forbidden top-level keys: {forbidden}")
        extra = sorted(keys - RUBRIC_TOP_LEVEL_KEYS)
        if extra:
            raise ROPDValidationError(f"rubric payload contains unexpected top-level keys: {extra}")

        if value.get("schema_version") != RUBRIC_SCHEMA_VERSION:
            raise ROPDValidationError(
                f"rubric schema_version must be {RUBRIC_SCHEMA_VERSION!r}, got {value.get('schema_version')!r}"
            )
        raw_items = value.get("rubrics")
        if not isinstance(raw_items, list):
            raise ROPDValidationError("rubric payload must contain a rubrics list")
        if not min_items <= len(raw_items) <= max_items:
            raise ROPDValidationError(f"rubric item count must be in [{min_items}, {max_items}], got {len(raw_items)}")

        items = tuple(RubricItem.from_mapping(item, i) for i, item in enumerate(raw_items))
        if len({item.criterion_id for item in items}) != len(items):
            raise ROPDValidationError("rubric criterion_id values must be unique")
        categories = {item.category for item in items}
        missing_categories = RUBRIC_CATEGORIES - categories
        if missing_categories:
            raise ROPDValidationError(
                f"rubric must include all required categories, missing {sorted(missing_categories)}"
            )

        declared_k = value.get("K")
        if isinstance(declared_k, bool) or not isinstance(declared_k, int):
            raise ROPDValidationError("rubric K must be an integer matching the rubric item count")
        if declared_k != len(items):
            raise ROPDValidationError(f"rubric K={declared_k} does not match item count {len(items)}")

        max_weighted_sum = sum(item.weight for item in items)
        declared_max = value.get("max_weighted_sum")
        if isinstance(declared_max, bool) or not isinstance(declared_max, int):
            raise ROPDValidationError("rubric max_weighted_sum must be an integer matching the sum of weights")
        if declared_max != max_weighted_sum:
            raise ROPDValidationError(
                f"rubric max_weighted_sum={declared_max} does not match weight sum {max_weighted_sum}"
            )

        estimated = value.get("estimated_student_pass_rate")
        estimated_float = None if estimated is None else float(estimated)
        if estimated_float is not None and not 0.0 <= estimated_float <= 1.0:
            raise ROPDValidationError("estimated_student_pass_rate must be in [0, 1]")

        return cls(
            items=items,
            question_domain=str(value.get("question_domain") or "math"),
            estimated_student_pass_rate=estimated_float,
        )

    @property
    def max_weighted_sum(self) -> int:
        return sum(item.weight for item in self.items)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "prompt_template_version": self.prompt_template_version,
            "question_domain": self.question_domain,
            "rubrics": [item.to_dict() for item in self.items],
            "K": len(self.items),
            "max_weighted_sum": self.max_weighted_sum,
            "estimated_student_pass_rate": self.estimated_student_pass_rate,
        }


def _canonicalize_rubric_payload(value: dict[str, Any]) -> dict[str, Any]:
    """Normalize redundant rubric metadata without inventing rubric criteria."""
    normalized = dict(value)
    if "estimated_pass_rate" in normalized:
        normalized.setdefault("estimated_student_pass_rate", normalized["estimated_pass_rate"])
        normalized.pop("estimated_pass_rate", None)

    raw_items = normalized.get("rubrics")
    if not isinstance(raw_items, list):
        return normalized
    if not raw_items or any(not isinstance(item, dict) or set(item) != RUBRIC_ITEM_KEYS for item in raw_items):
        return normalized

    weights = [item.get("weight") for item in raw_items]
    if any(isinstance(weight, bool) or not isinstance(weight, int) for weight in weights):
        return normalized

    normalized["K"] = len(raw_items)
    normalized["max_weighted_sum"] = sum(int(weight) for weight in weights)
    return normalized


def rubric_specificity_report(
    rubric: Rubric,
    question: str,
    teacher_responses: Sequence[str] = (),
    student_responses: Sequence[str] = (),
) -> dict[str, Any]:
    """Return audit signals showing whether a rubric is prompt/contrast specific."""
    question_terms = _meaningful_terms(question)
    response_terms = _meaningful_terms("\n".join([*teacher_responses, *student_responses]))
    contrast_terms = sorted(response_terms - question_terms)
    item_reports = []
    errors: list[str] = []
    normalized_texts: list[str] = []

    for item in rubric.items:
        text = item.criterion.strip()
        normalized = _normalize_criterion_text(text)
        normalized_texts.append(normalized)
        item_terms = _meaningful_terms(text)
        question_overlap = sorted(item_terms & question_terms)
        contrast_overlap = sorted(item_terms & response_terms)
        generic_hits = sorted(phrase for phrase in GENERIC_RUBRIC_PHRASES if phrase in text.lower())
        has_question_number = bool(_numbers(text) & _numbers(question))
        has_response_number = bool(_numbers(text) & _numbers("\n".join([*teacher_responses, *student_responses])))
        non_punct = re.sub(r"[\W_]+", "", text, flags=re.UNICODE)

        item_errors = []
        if len(non_punct) < 45:
            item_errors.append("criterion text too short to be a concrete prompt-specific check")
        if re.fullmatch(r"[\s\d.,;:+\\/\-]+", text):
            item_errors.append("criterion text is numeric/punctuation only")
        if "teacher" in text.lower():
            item_errors.append("criterion text references teacher responses instead of a single response")
        if "student responses" in text.lower():
            item_errors.append("criterion text discusses the response set instead of a single response")
        if len(generic_hits) >= 2 and len(question_overlap) + int(has_question_number) < 2:
            item_errors.append("criterion is dominated by generic rubric wording")
        if len(question_overlap) + int(has_question_number) == 0:
            item_errors.append("criterion lacks explicit terms/numbers from this prompt")

        if item_errors:
            errors.extend(f"{item.criterion_id}: {error}" for error in item_errors)

        item_reports.append(
            {
                "criterion_id": item.criterion_id,
                "category": item.category,
                "weight": item.weight,
                "question_term_overlap": question_overlap[:12],
                "contrast_term_overlap": contrast_overlap[:12],
                "generic_phrase_hits": generic_hits,
                "has_question_number": has_question_number,
                "has_response_number": has_response_number,
                "specificity_errors": item_errors,
            }
        )

    for i, left in enumerate(normalized_texts):
        for j, right in enumerate(normalized_texts[i + 1 :], start=i + 1):
            if left and left == right:
                errors.append(f"c{i + 1}/c{j + 1}: duplicate criterion text")
            elif _jaccard(left.split(), right.split()) >= 0.82:
                errors.append(f"c{i + 1}/c{j + 1}: near-duplicate generic criterion text")

    specific_items = sum(1 for item in item_reports if not item["specificity_errors"])
    if specific_items < max(3, len(rubric.items) - 1):
        errors.append(f"only {specific_items}/{len(rubric.items)} rubric items passed prompt-specificity checks")

    prompt_specific = not errors
    return {
        "prompt_template_version": rubric.prompt_template_version,
        "prompt_specific": prompt_specific,
        "question_terms": sorted(question_terms)[:40],
        "contrast_terms": contrast_terms[:40],
        "specific_item_count": specific_items,
        "item_count": len(rubric.items),
        "item_reports": item_reports,
        "errors": errors,
    }


def validate_rubric_specificity(
    rubric: Rubric,
    question: str,
    teacher_responses: Sequence[str],
    student_responses: Sequence[str],
) -> dict[str, Any]:
    report = rubric_specificity_report(rubric, question, teacher_responses, student_responses)
    if not report["prompt_specific"]:
        preview = "; ".join(str(error) for error in report["errors"][:4])
        raise ROPDValidationError(f"rubric is not prompt-specific teacher/student contrast induced: {preview}")
    return report


@dataclass(frozen=True)
class VerificationResult:
    judgements: tuple[bool, ...]
    weighted_score: int
    pass_rate: float
    schema_version: str = VERIFIER_SCHEMA_VERSION

    @classmethod
    def from_mapping(cls, value: dict[str, Any], rubric: Rubric) -> VerificationResult:
        if value.get("schema_version") != VERIFIER_SCHEMA_VERSION:
            raise ROPDValidationError(
                f"verifier schema_version must be {VERIFIER_SCHEMA_VERSION!r}, got {value.get('schema_version')!r}"
            )
        judgements = value.get("judgements")
        if not isinstance(judgements, list):
            raise ROPDValidationError("verifier payload must contain a judgements list")
        if len(judgements) != len(rubric.items):
            raise ROPDValidationError(
                f"verifier judgements length {len(judgements)} does not match rubric length {len(rubric.items)}"
            )
        bools = tuple(cls._parse_bool(item, index=i) for i, item in enumerate(judgements))
        expected_score = sum(item.weight for item, passed in zip(rubric.items, bools, strict=True) if passed)
        max_score = max(rubric.max_weighted_sum, 1)
        expected_rate = expected_score / max_score

        return cls(judgements=bools, weighted_score=expected_score, pass_rate=expected_rate)

    @staticmethod
    def _parse_bool(value: Any, *, index: int) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized == "true":
                return True
            if normalized == "false":
                return False
        raise ROPDValidationError(f"verifier judgement {index} must be a JSON boolean, got {value!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "judgements": list(self.judgements),
            "weighted_score": self.weighted_score,
            "pass_rate": self.pass_rate,
        }


@dataclass(frozen=True)
class BlindPoolEntry:
    response_id: str
    role: str
    response: str
    original_index: int

    def to_private_dict(self) -> dict[str, Any]:
        return {
            "response_id": self.response_id,
            "role": self.role,
            "original_index": self.original_index,
            "response": self.response,
        }


# JSON extraction controls repair candidates; when multiple objects appear, selection must avoid stale schemas or example blobs.
def _find_balanced_json_end(text: str, start: int) -> int | None:
    depth = 0
    in_string = False
    escaped = False
    for pos, ch in enumerate(text[start:], start=start):
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return pos + 1
    return None


def _try_parse_whole_json(
    stripped: str, required_schema_version: str | None
) -> tuple[list[dict[str, Any]] | None, json.JSONDecodeError | None]:
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return None, exc
    if isinstance(value, dict):
        if required_schema_version is None or value.get("schema_version") == required_schema_version:
            return [value], None
        return None, None
    if required_schema_version is None:
        raise ROPDValidationError("expected a JSON object")
    return None, None


def _scan_embedded_json_objects(
    stripped: str, starts: list[int], required_schema_version: str | None, initial_error: json.JSONDecodeError | None
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, json.JSONDecodeError | None, bool]:
    objects: list[dict[str, Any]] = []
    first_object: dict[str, Any] | None = None
    last_error = initial_error
    unterminated = False
    for start in starts:
        end = _find_balanced_json_end(stripped, start)
        if end is None:
            unterminated = True
            continue
        try:
            value = json.loads(stripped[start:end])
        except json.JSONDecodeError as exc:
            last_error = exc
            continue
        if not isinstance(value, dict):
            if first_object is None:
                last_error = json.JSONDecodeError("expected a JSON object", stripped[start:end], 0)
            continue
        first_object = first_object or value
        if required_schema_version is None or value.get("schema_version") == required_schema_version:
            objects.append(value)
    return objects, first_object, last_error, unterminated


def extract_json_objects(text: str, *, required_schema_version: str | None = None) -> list[dict[str, Any]]:
    """Extract JSON objects from an LLM response in appearance order."""
    stripped = _strip_json_wrappers(text)
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?", "", stripped.strip(), flags=re.IGNORECASE).strip()
        stripped = re.sub(r"```$", "", stripped).strip()
    whole, full_parse_error = _try_parse_whole_json(stripped, required_schema_version)
    if whole is not None:
        return whole

    starts = [match.start() for match in re.finditer(r"\{", stripped)]
    if not starts:
        raise ROPDValidationError("response does not contain a JSON object")
    objects, first_object, last_error, unterminated = _scan_embedded_json_objects(
        stripped, starts, required_schema_version, full_parse_error
    )
    if objects:
        return objects
    if required_schema_version is not None:
        raise ROPDValidationError(
            f"response does not contain a JSON object with schema_version {required_schema_version!r}"
        )
    if first_object is not None:
        return [first_object]
    if last_error is not None:
        raise last_error
    if unterminated:
        raise ROPDValidationError("response contains an unterminated JSON object")
    raise ROPDValidationError("response does not contain a valid JSON object")


def extract_json_object(text: str, *, required_schema_version: str | None = None) -> dict[str, Any]:
    """Extract the first JSON object from an LLM response."""
    return extract_json_objects(text, required_schema_version=required_schema_version)[0]


def _strip_json_wrappers(text: str) -> str:
    cleaned = str(text)
    for token in _CHAT_WRAPPER_TOKENS:
        cleaned = cleaned.replace(token, "\n")
    cleaned = re.sub(r"```(?:json)?", "\n", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"(?<![A-Za-z])\d+(?:\.\d+)?(?![A-Za-z])", str(text)))


def _meaningful_terms(text: str) -> set[str]:
    raw = str(text)
    terms = set()
    for token in re.findall(r"\\[A-Za-z]+|[A-Za-z][A-Za-z0-9_]{2,}|[0-9]+(?:\.[0-9]+)?|[\u4e00-\u9fff]{2,}", raw):
        term = token.strip("\\").lower()
        if len(term) < 2 or term in _STOP_TERMS:
            continue
        terms.add(term)
    return terms


def _normalize_criterion_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text.lower())).strip()


def _jaccard(left: Sequence[str], right: Sequence[str]) -> float:
    left_set = set(left)
    right_set = set(right)
    if not left_set and not right_set:
        return 1.0
    union = left_set | right_set
    if not union:
        return 0.0
    return len(left_set & right_set) / len(union)


def salvage_rubric_object(text: str) -> dict[str, Any] | None:
    """Recover a malformed Rubricator JSON object when all rubric fields are present.

    This is intentionally narrow: it only repairs syntactic breakage around
    c1-c4 rubric item objects. It does not invent rubric criteria or weights.
    """

    if RUBRIC_SCHEMA_VERSION not in text:
        return None
    matches = list(re.finditer(r'"criterion_id"\s*:\s*"c([1-4])"', text))
    if not matches:
        return None

    by_id: dict[str, re.Match[str]] = {}
    for match in matches:
        by_id.setdefault(f"c{match.group(1)}", match)
    if set(by_id) != {"c1", "c2", "c3", "c4"}:
        return None

    ordered = [by_id[f"c{i}"] for i in range(1, 5)]
    ordered.sort(key=lambda item: item.start())
    if [match.group(1) for match in ordered] != ["1", "2", "3", "4"]:
        return None

    def extract_string(segment: str, key: str) -> str | None:
        match = re.search(rf'"{re.escape(key)}"\s*:\s*"((?:\\.|[^"\\])*)"', segment, flags=re.DOTALL)
        if match is None:
            return None
        raw = match.group(1)
        try:
            return json.loads(f'"{raw}"').strip()
        except json.JSONDecodeError:
            return raw.strip()

    items: list[dict[str, Any]] = []
    for idx, match in enumerate(ordered):
        end = ordered[idx + 1].start() if idx + 1 < len(ordered) else min(len(text), match.start() + 2500)
        segment = text[match.start() : end]
        category = extract_string(segment, "category")
        criterion = extract_string(segment, "criterion")
        weight_match = re.search(r'"weight"\s*:\s*([1-5])(?!\d)', segment)
        if category is None or criterion is None or weight_match is None:
            return None
        category = category.strip()
        if category not in RUBRIC_CATEGORIES:
            return None
        if not criterion:
            return None
        items.append(
            {
                "criterion_id": f"c{idx + 1}",
                "category": category,
                "criterion": criterion,
                "weight": int(weight_match.group(1)),
            }
        )

    return {
        "schema_version": RUBRIC_SCHEMA_VERSION,
        "question_domain": "math",
        "rubrics": items,
        "K": len(items),
        "max_weighted_sum": sum(int(item["weight"]) for item in items),
        "estimated_student_pass_rate": 0.3,
    }


def stable_prompt_id(prompt: Any, group_index: int | None = None) -> str:
    if group_index is not None:
        return f"group_{group_index}"
    payload = json.dumps(prompt, ensure_ascii=False, sort_keys=True, default=str)
    return "prompt_" + hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def build_blind_pool(
    teacher_responses: Sequence[str],
    student_responses: Sequence[str],
    *,
    seed_material: str,
    include_teacher: bool = True,
) -> list[BlindPoolEntry]:
    entries: list[BlindPoolEntry] = []
    if include_teacher:
        entries.extend(
            BlindPoolEntry(response_id=f"r{i + 1}", role="teacher", response=response, original_index=i)
            for i, response in enumerate(teacher_responses)
        )
    offset = len(entries)
    entries.extend(
        BlindPoolEntry(response_id=f"r{offset + i + 1}", role="student", response=response, original_index=i)
        for i, response in enumerate(student_responses)
    )
    rng = random.Random(hashlib.sha1(seed_material.encode("utf-8")).hexdigest())
    shuffled = list(entries)
    rng.shuffle(shuffled)
    return shuffled


def normalize_rewards_by_group(
    raw_rewards: Sequence[float],
    group_ids: Sequence[Any],
    *,
    std_normalization: bool = True,
    eps: float = 1e-6,
) -> list[float]:
    if len(raw_rewards) != len(group_ids):
        raise ValueError("raw_rewards and group_ids must have the same length")
    positions_by_group: dict[Any, list[int]] = {}
    for i, gid in enumerate(group_ids):
        positions_by_group.setdefault(gid, []).append(i)

    output = [0.0] * len(raw_rewards)
    for positions in positions_by_group.values():
        vals = [float(raw_rewards[i]) for i in positions]
        mean = sum(vals) / len(vals)
        centered = [v - mean for v in vals]
        if std_normalization:
            variance = sum(v * v for v in centered) / len(centered)
            std = math.sqrt(variance)
            centered = [v / (std + eps) for v in centered]
        for pos, value in zip(positions, centered, strict=True):
            output[pos] = value
    return output


def binary_auc(scores: Sequence[float], labels: Sequence[int | bool]) -> float | None:
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length")
    pairs = [(float(score), int(bool(label))) for score, label in zip(scores, labels, strict=True)]
    positives = sum(label for _, label in pairs)
    negatives = len(pairs) - positives
    if positives == 0 or negatives == 0:
        return None

    sorted_pairs = sorted(enumerate(pairs), key=lambda item: item[1][0])
    rank_sum_pos = 0.0
    i = 0
    while i < len(sorted_pairs):
        j = i + 1
        while j < len(sorted_pairs) and sorted_pairs[j][1][0] == sorted_pairs[i][1][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            if sorted_pairs[k][1][1] == 1:
                rank_sum_pos += avg_rank
        i = j

    return (rank_sum_pos - positives * (positives + 1) / 2.0) / (positives * negatives)


def rubric_teacher_agreement(
    teacher_scores: Sequence[float],
    student_scores: Sequence[float],
) -> dict[str, float | int | None]:
    teacher = [float(x) for x in teacher_scores]
    student = [float(x) for x in student_scores]
    pair_total = len(teacher) * len(student)
    pair_gt = sum(1 for t in teacher for s in student if t > s)
    pair_ge = sum(1 for t in teacher for s in student if t >= s)
    teacher_mean = sum(teacher) / len(teacher) if teacher else None
    student_mean = sum(student) / len(student) if student else None
    return {
        "teacher_mean_score": teacher_mean,
        "student_mean_score": student_mean,
        "teacher_student_score_gap": (
            None if teacher_mean is None or student_mean is None else teacher_mean - student_mean
        ),
        "pairwise_teacher_gt_student_rate": None if pair_total == 0 else pair_gt / pair_total,
        "pairwise_teacher_ge_student_rate": None if pair_total == 0 else pair_ge / pair_total,
        "teacher_count": len(teacher),
        "student_count": len(student),
    }


def mean_or_none(values: Iterable[float | None]) -> float | None:
    vals = [float(value) for value in values if value is not None]
    return None if not vals else sum(vals) / len(vals)
