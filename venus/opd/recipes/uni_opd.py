"""Utilities for reproducing Uni-OPD balancing and margin calibration.

The functions in this module are deliberately independent from the training
backend so that the paper logic can be unit tested before it is wired into the
Megatron/slime loss path.

Reference:
    Wenjin Hou, Shangpin Peng, Weinong Wang, Zheng Ruan, Yue Zhang, Zhenglin Zhou,
    Mingqi Gao, Yifei Chen, Kaiqi Wang, Hongming Yang, Chengquan Zhang, Zhuotao Tian,
    Han Hu, Yi Yang, Fei Wu, and Hehe Fan.
    *Uni-OPD: Unifying On-Policy Distillation with a Dual-Perspective Recipe* (2026).
    https://arxiv.org/abs/2605.03677
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Literal

DifficultyShape = Literal["u_shaped", "mirrored_j"]
MarginMode = Literal["mean", "minmax"]
ShiftDirection = Literal["lift", "suppress", "spread"]
CalibrationMethod = Literal["none", "shift", "mask"]
BalanceScope = Literal["batch", "prompt"]


@dataclass(frozen=True)
class PromptDifficulty:
    """Offline difficulty estimate from N verified student rollouts."""

    prompt_id: str
    correct_count: int
    rollout_count: int = 8

    @property
    def pass_rate(self) -> float:
        if self.rollout_count <= 0:
            raise ValueError("rollout_count must be positive.")
        return self.correct_count / self.rollout_count

    @property
    def bucket(self) -> str:
        return f"{self.correct_count}_of_{self.rollout_count}"

    @property
    def coarse_bucket(self) -> str:
        if self.correct_count == 0:
            return "all_wrong"
        if self.correct_count == self.rollout_count:
            return "all_correct"
        return "mid_difficulty"


@dataclass(frozen=True)
class TrajectoryRecord:
    """Prompt-level rollout record used by Uni-OPD scalar operations."""

    prompt_id: str
    trajectory_id: str
    verifier_correct: bool
    sequence_return: float
    response_length: int | None = None
    keep_for_training: bool = True
    calibrated_return: float | None = None
    balancing_bucket: str = ""
    calibration_strength: float = 0.0
    calibration_method: str = "none"

    @property
    def active_return(self) -> float:
        return self.sequence_return if self.calibrated_return is None else self.calibrated_return


@dataclass(frozen=True)
class OfflineBalancingPlan:
    weights_by_prompt: dict[str, float]
    buckets_by_prompt: dict[str, str]
    counts_by_bucket: dict[str, int]
    shape: DifficultyShape


@dataclass(frozen=True)
class OnlineBalanceResult:
    trajectories: list[TrajectoryRecord]
    input_correct: int
    input_incorrect: int
    kept_correct: int
    kept_incorrect: int
    masked_correct: int
    masked_incorrect: int
    target_correct_ratio: float
    observed_correct_ratio: float
    kept_correct_ratio: float


@dataclass(frozen=True)
class PromptReturnMetrics:
    prompt_id: str
    correct_count: int
    incorrect_count: int
    comparable: bool
    mean_margin: float | None
    minmax_margin: float | None
    mean_order_consistent: bool | None
    minmax_order_consistent: bool | None
    correct_mean_return: float | None
    incorrect_mean_return: float | None
    correct_min_return: float | None
    incorrect_max_return: float | None


@dataclass(frozen=True)
class ReturnOrderSummary:
    group_count: int
    comparable_group_count: int
    degenerate_group_count: int
    all_correct_group_count: int
    all_wrong_group_count: int
    mean_margin_avg: float | None
    minmax_margin_avg: float | None
    mean_order_violation_count: int
    minmax_order_violation_count: int
    mean_order_violation_rate: float | None
    minmax_order_violation_rate: float | None
    correct_vs_wrong_return_order_rate: float | None
    prompt_metrics: list[PromptReturnMetrics]


@dataclass(frozen=True)
class CalibrationResult:
    trajectories: list[TrajectoryRecord]
    method: CalibrationMethod
    mode: MarginMode
    target_margin: float
    comparable_group_count: int
    calibrated_group_count: int
    masked_count: int
    mean_calibration_strength: float
    mean_margin_before: float | None
    mean_margin_after: float | None
    minmax_margin_before: float | None
    minmax_margin_after: float | None
    order_violation_count_before: int
    order_violation_count_after: int


def validate_prompt_difficulty(item: PromptDifficulty) -> None:
    if item.rollout_count <= 0:
        raise ValueError("rollout_count must be positive.")
    if item.correct_count < 0 or item.correct_count > item.rollout_count:
        raise ValueError("correct_count must be within [0, rollout_count].")


def build_offline_difficulty_balancing_plan(
    difficulties: Sequence[PromptDifficulty],
    *,
    shape: DifficultyShape = "u_shaped",
) -> OfflineBalancingPlan:
    """Create paper-style upsampling weights without dropping any prompt.

    For U-shaped data, the paper upsamples mid-difficulty prompts. For
    mirrored-J data, it upsamples non-trivial prompts with 1..N correct
    responses. We flatten only the selected region toward the largest bucket in
    that region; unselected buckets are preserved with weight 1.
    """

    if not difficulties:
        return OfflineBalancingPlan({}, {}, {}, shape)

    for item in difficulties:
        validate_prompt_difficulty(item)

    counts = Counter(item.correct_count for item in difficulties)
    rollout_counts = {item.rollout_count for item in difficulties}
    if len(rollout_counts) != 1:
        raise ValueError("All prompt difficulty records must use the same rollout_count.")

    rollout_count = next(iter(rollout_counts))
    if shape == "u_shaped":
        selected = [k for k in range(1, rollout_count) if counts.get(k, 0) > 0]
    elif shape == "mirrored_j":
        selected = [k for k in range(1, rollout_count + 1) if counts.get(k, 0) > 0]
    else:
        raise ValueError(f"Unsupported difficulty shape: {shape}")

    selected_target = max((counts[k] for k in selected), default=0)
    weights_by_count: dict[int, float] = {}
    for correct_count, count in counts.items():
        if correct_count in selected and count > 0 and selected_target > count:
            weights_by_count[correct_count] = selected_target / count
        else:
            weights_by_count[correct_count] = 1.0

    return OfflineBalancingPlan(
        weights_by_prompt={item.prompt_id: weights_by_count[item.correct_count] for item in difficulties},
        buckets_by_prompt={item.prompt_id: item.bucket for item in difficulties},
        counts_by_bucket={f"{k}_of_{rollout_count}": counts[k] for k in sorted(counts)},
        shape=shape,
    )


def build_offline_balanced_prompt_ids(
    difficulties: Sequence[PromptDifficulty],
    *,
    shape: DifficultyShape = "u_shaped",
    seed: int = 0,
) -> list[str]:
    """Return prompt ids after exact bucket-level offline upsampling.

    Each prompt appears at least once. Selected informative buckets are expanded
    toward the largest selected bucket by cycling through prompts in that
    bucket. This materializes the paper's sampling weights into a JSONL dataset
    without requiring a custom dataloader inside slime.
    """

    if not difficulties:
        return []

    plan = build_offline_difficulty_balancing_plan(difficulties, shape=shape)
    by_count: dict[int, list[PromptDifficulty]] = defaultdict(list)
    for item in difficulties:
        by_count[item.correct_count].append(item)

    rollout_counts = {item.rollout_count for item in difficulties}
    rollout_count = next(iter(rollout_counts))
    if shape == "u_shaped":
        selected_counts = [k for k in range(1, rollout_count) if by_count.get(k)]
    elif shape == "mirrored_j":
        selected_counts = [k for k in range(1, rollout_count + 1) if by_count.get(k)]
    else:
        raise ValueError(f"Unsupported difficulty shape: {shape}")

    selected_target = max((len(by_count[k]) for k in selected_counts), default=0)
    output = [item.prompt_id for item in difficulties]
    rng = random.Random(seed)
    for correct_count in selected_counts:
        bucket = list(by_count[correct_count])
        if not bucket:
            continue
        target = max(selected_target, len(bucket))
        extras_needed = target - len(bucket)
        if extras_needed <= 0:
            continue
        shuffled = list(bucket)
        rng.shuffle(shuffled)
        for offset in range(extras_needed):
            output.append(shuffled[offset % len(shuffled)].prompt_id)

    expected_weighted_size = sum(plan.weights_by_prompt[item.prompt_id] for item in difficulties)
    if len(output) < math.floor(expected_weighted_size):
        raise RuntimeError("Offline balancing produced fewer rows than expected from bucket weights.")
    return output


def _copy_with(record: TrajectoryRecord, **changes) -> TrajectoryRecord:
    return replace(record, **changes)


def _split_correct(records: Sequence[TrajectoryRecord]) -> tuple[list[int], list[int]]:
    correct = [idx for idx, item in enumerate(records) if item.verifier_correct]
    incorrect = [idx for idx, item in enumerate(records) if not item.verifier_correct]
    return correct, incorrect


def _ratio(correct: int, total: int) -> float:
    return correct / total if total else 0.0


def _select_masked_indices(
    records: Sequence[TrajectoryRecord],
    indices: Sequence[int],
    target_correct_ratio: float,
    tolerance: float,
    rng: random.Random,
) -> list[int]:
    rel_correct, rel_incorrect = _split_correct([records[idx] for idx in indices])
    correct = [indices[idx] for idx in rel_correct]
    incorrect = [indices[idx] for idx in rel_incorrect]
    total = len(correct) + len(incorrect)
    if not correct or not incorrect or abs(_ratio(len(correct), total) - target_correct_ratio) <= tolerance:
        return []
    if _ratio(len(correct), total) > target_correct_ratio:
        keep = max(
            1, min(len(correct), math.floor(target_correct_ratio * len(incorrect) / (1.0 - target_correct_ratio)))
        )
        return rng.sample(correct, len(correct) - keep) if len(correct) > keep else []
    keep = max(1, min(len(incorrect), math.floor((1.0 - target_correct_ratio) * len(correct) / target_correct_ratio)))
    return rng.sample(incorrect, len(incorrect) - keep) if len(incorrect) > keep else []


def apply_online_correctness_balancing(
    trajectories: Sequence[TrajectoryRecord],
    *,
    target_correct_ratio: float = 0.5,
    tolerance: float = 0.0,
    scope: BalanceScope = "batch",
    seed: int | None = 0,
) -> OnlineBalanceResult:
    """Mask the over-represented outcome side to preserve outcome diversity."""

    if not 0.0 < target_correct_ratio < 1.0:
        raise ValueError("target_correct_ratio must be in (0, 1).")
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative.")

    records = [_copy_with(item, keep_for_training=True) for item in trajectories]
    rng = random.Random(seed)
    groups = {"__batch__": list(range(len(records)))}
    if scope == "prompt":
        by_prompt: dict[str, list[int]] = defaultdict(list)
        for idx, item in enumerate(records):
            by_prompt[item.prompt_id].append(idx)
        groups = by_prompt
    elif scope != "batch":
        raise ValueError(f"Unsupported balance scope: {scope}")

    masked: set[int] = set()
    for indices in groups.values():
        masked.update(_select_masked_indices(records, indices, target_correct_ratio, tolerance, rng))

    balanced: list[TrajectoryRecord] = []
    for idx, item in enumerate(records):
        bucket = _online_bucket(item, trajectories)
        if idx in masked:
            bucket = "balanced_masked_correct" if item.verifier_correct else "balanced_masked_wrong"
        elif bucket == "mixed":
            bucket = "balanced_kept"
        balanced.append(_copy_with(item, keep_for_training=idx not in masked, balancing_bucket=bucket))

    input_correct = sum(1 for item in trajectories if item.verifier_correct)
    input_incorrect = len(trajectories) - input_correct
    kept = [item for item in balanced if item.keep_for_training]
    kept_correct = sum(1 for item in kept if item.verifier_correct)
    kept_incorrect = len(kept) - kept_correct
    return OnlineBalanceResult(
        trajectories=balanced,
        input_correct=input_correct,
        input_incorrect=input_incorrect,
        kept_correct=kept_correct,
        kept_incorrect=kept_incorrect,
        masked_correct=input_correct - kept_correct,
        masked_incorrect=input_incorrect - kept_incorrect,
        target_correct_ratio=target_correct_ratio,
        observed_correct_ratio=_ratio(input_correct, len(trajectories)),
        kept_correct_ratio=_ratio(kept_correct, len(kept)),
    )


def _online_bucket(item: TrajectoryRecord, all_records: Sequence[TrajectoryRecord]) -> str:
    same_prompt = [record for record in all_records if record.prompt_id == item.prompt_id]
    correct = sum(1 for record in same_prompt if record.verifier_correct)
    if correct == 0:
        return "all_wrong"
    if correct == len(same_prompt):
        return "all_correct"
    return "mixed"


def group_by_prompt(trajectories: Iterable[TrajectoryRecord]) -> dict[str, list[TrajectoryRecord]]:
    groups: dict[str, list[TrajectoryRecord]] = defaultdict(list)
    for item in trajectories:
        groups[item.prompt_id].append(item)
    return dict(groups)


def _returns(records: Sequence[TrajectoryRecord]) -> list[float]:
    return [item.active_return for item in records if item.keep_for_training]


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _margin(correct_returns: Sequence[float], incorrect_returns: Sequence[float], mode: MarginMode) -> float | None:
    if not correct_returns or not incorrect_returns:
        return None
    if mode == "mean":
        return sum(correct_returns) / len(correct_returns) - sum(incorrect_returns) / len(incorrect_returns)
    if mode == "minmax":
        return min(correct_returns) - max(incorrect_returns)
    raise ValueError(f"Unsupported margin mode: {mode}")


def compute_prompt_return_metrics(prompt_id: str, records: Sequence[TrajectoryRecord]) -> PromptReturnMetrics:
    correct = _returns([item for item in records if item.verifier_correct])
    incorrect = _returns([item for item in records if not item.verifier_correct])
    mean_margin = _margin(correct, incorrect, "mean")
    minmax_margin = _margin(correct, incorrect, "minmax")
    return PromptReturnMetrics(
        prompt_id=prompt_id,
        correct_count=len(correct),
        incorrect_count=len(incorrect),
        comparable=bool(correct and incorrect),
        mean_margin=mean_margin,
        minmax_margin=minmax_margin,
        mean_order_consistent=None if mean_margin is None else mean_margin >= 0.0,
        minmax_order_consistent=None if minmax_margin is None else minmax_margin >= 0.0,
        correct_mean_return=_mean(correct),
        incorrect_mean_return=_mean(incorrect),
        correct_min_return=min(correct) if correct else None,
        incorrect_max_return=max(incorrect) if incorrect else None,
    )


def summarize_return_order(trajectories: Sequence[TrajectoryRecord]) -> ReturnOrderSummary:
    prompt_metrics = [
        compute_prompt_return_metrics(prompt_id, records)
        for prompt_id, records in sorted(group_by_prompt(trajectories).items())
    ]
    comparable = [item for item in prompt_metrics if item.comparable]
    mean_margins = [item.mean_margin for item in comparable if item.mean_margin is not None]
    minmax_margins = [item.minmax_margin for item in comparable if item.minmax_margin is not None]
    mean_violations = sum(1 for item in comparable if item.mean_margin is not None and item.mean_margin < 0.0)
    minmax_violations = sum(1 for item in comparable if item.minmax_margin is not None and item.minmax_margin < 0.0)
    comparable_count = len(comparable)
    all_correct = sum(1 for item in prompt_metrics if item.correct_count > 0 and item.incorrect_count == 0)
    all_wrong = sum(1 for item in prompt_metrics if item.correct_count == 0 and item.incorrect_count > 0)
    return ReturnOrderSummary(
        group_count=len(prompt_metrics),
        comparable_group_count=comparable_count,
        degenerate_group_count=len(prompt_metrics) - comparable_count,
        all_correct_group_count=all_correct,
        all_wrong_group_count=all_wrong,
        mean_margin_avg=_mean(mean_margins),
        minmax_margin_avg=_mean(minmax_margins),
        mean_order_violation_count=mean_violations,
        minmax_order_violation_count=minmax_violations,
        mean_order_violation_rate=None if comparable_count == 0 else mean_violations / comparable_count,
        minmax_order_violation_rate=None if comparable_count == 0 else minmax_violations / comparable_count,
        correct_vs_wrong_return_order_rate=(
            None if comparable_count == 0 else 1.0 - (mean_violations / comparable_count)
        ),
        prompt_metrics=prompt_metrics,
    )


def apply_margin_shift_to_group(
    records: Sequence[TrajectoryRecord],
    *,
    mode: MarginMode = "mean",
    target_margin: float = 0.4,
    direction: ShiftDirection = "spread",
) -> tuple[list[TrajectoryRecord], float]:
    """Apply outcome-guided margin shift to one prompt group."""

    if direction not in ("lift", "suppress", "spread"):
        raise ValueError(f"Unsupported shift direction: {direction}")

    correct_indices = [idx for idx, item in enumerate(records) if item.keep_for_training and item.verifier_correct]
    incorrect_indices = [
        idx for idx, item in enumerate(records) if item.keep_for_training and not item.verifier_correct
    ]
    if not correct_indices or not incorrect_indices:
        return [_copy_with(item, calibration_method="shift") for item in records], 0.0

    correct_returns = [records[idx].active_return for idx in correct_indices]
    incorrect_returns = [records[idx].active_return for idx in incorrect_indices]
    margin = _margin(correct_returns, incorrect_returns, mode)
    if margin is None or margin >= target_margin:
        return [_copy_with(item, calibration_method="shift") for item in records], 0.0

    strength = target_margin - margin
    shifted: list[TrajectoryRecord] = []
    for item in records:
        delta = 0.0
        if item.keep_for_training:
            if direction == "lift" and item.verifier_correct:
                delta = strength
            elif direction == "suppress" and not item.verifier_correct:
                delta = -strength
            elif direction == "spread":
                delta = strength / 2.0 if item.verifier_correct else -strength / 2.0
        shifted.append(
            _copy_with(
                item,
                calibrated_return=item.active_return + delta,
                calibration_strength=abs(delta),
                calibration_method="shift",
            )
        )
    return shifted, strength


def apply_greedy_margin_mask_to_group(
    records: Sequence[TrajectoryRecord],
    *,
    mode: MarginMode = "minmax",
    target_margin: float = 0.0,
    min_retain_ratio: float = 0.5,
) -> tuple[list[TrajectoryRecord], int]:
    """Greedy margin mask from the Uni-OPD appendix."""

    if not 0.0 <= min_retain_ratio <= 1.0:
        raise ValueError("min_retain_ratio must be in [0, 1].")

    working = list(records)
    correct_initial = [idx for idx, item in enumerate(working) if item.keep_for_training and item.verifier_correct]
    incorrect_initial = [
        idx for idx, item in enumerate(working) if item.keep_for_training and not item.verifier_correct
    ]
    if not correct_initial or not incorrect_initial:
        return [_copy_with(item, calibration_method="mask") for item in working], 0

    min_correct = math.ceil(min_retain_ratio * len(correct_initial))
    min_incorrect = math.ceil(min_retain_ratio * len(incorrect_initial))
    masked: set[int] = set()

    def active_indices(verifier_correct: bool) -> list[int]:
        return [
            idx
            for idx, item in enumerate(working)
            if idx not in masked and item.keep_for_training and item.verifier_correct == verifier_correct
        ]

    def current_margin(mask_extra: set[int] | None = None) -> float:
        excluded = masked | (mask_extra or set())
        correct_returns = [
            item.active_return
            for idx, item in enumerate(working)
            if idx not in excluded and item.keep_for_training and item.verifier_correct
        ]
        incorrect_returns = [
            item.active_return
            for idx, item in enumerate(working)
            if idx not in excluded and item.keep_for_training and not item.verifier_correct
        ]
        value = _margin(correct_returns, incorrect_returns, mode)
        return float("inf") if value is None else value

    while current_margin() < target_margin:
        correct_active = active_indices(True)
        incorrect_active = active_indices(False)
        candidates: list[tuple[float, int]] = []
        if len(correct_active) > min_correct:
            worst_correct = min(correct_active, key=lambda idx: working[idx].active_return)
            candidates.append((current_margin({worst_correct}) - current_margin(), worst_correct))
        if len(incorrect_active) > min_incorrect:
            best_incorrect = max(incorrect_active, key=lambda idx: working[idx].active_return)
            candidates.append((current_margin({best_incorrect}) - current_margin(), best_incorrect))
        if not candidates:
            break
        gain, drop_idx = max(candidates, key=lambda item: item[0])
        if gain <= 0.0:
            break
        masked.add(drop_idx)

    output: list[TrajectoryRecord] = []
    for idx, item in enumerate(working):
        output.append(
            _copy_with(
                item,
                keep_for_training=item.keep_for_training and idx not in masked,
                calibration_method="mask",
            )
        )
    return output, len(masked)


def calibrate_margin_by_prompt(
    trajectories: Sequence[TrajectoryRecord],
    *,
    method: CalibrationMethod = "shift",
    mode: MarginMode = "mean",
    target_margin: float = 0.4,
    shift_direction: ShiftDirection = "spread",
    min_retain_ratio: float = 0.5,
) -> CalibrationResult:
    """Apply margin calibration independently inside each prompt group."""

    before = summarize_return_order(trajectories)
    calibrated: list[TrajectoryRecord] = []
    strengths: list[float] = []
    masked_count = 0
    calibrated_group_count = 0

    for _, records in sorted(group_by_prompt(trajectories).items()):
        prompt_metrics = compute_prompt_return_metrics(records[0].prompt_id, records)
        comparable = prompt_metrics.comparable
        if method == "none" or not comparable:
            calibrated.extend(_copy_with(item, calibration_method=method) for item in records)
            continue
        if method == "shift":
            shifted, strength = apply_margin_shift_to_group(
                records,
                mode=mode,
                target_margin=target_margin,
                direction=shift_direction,
            )
            if strength > 0.0:
                calibrated_group_count += 1
                strengths.append(strength)
            calibrated.extend(shifted)
        elif method == "mask":
            masked, count = apply_greedy_margin_mask_to_group(
                records,
                mode=mode,
                target_margin=target_margin,
                min_retain_ratio=min_retain_ratio,
            )
            if count > 0:
                calibrated_group_count += 1
                masked_count += count
            calibrated.extend(masked)
        else:
            raise ValueError(f"Unsupported calibration method: {method}")

    after = summarize_return_order(calibrated)
    return CalibrationResult(
        trajectories=calibrated,
        method=method,
        mode=mode,
        target_margin=target_margin,
        comparable_group_count=before.comparable_group_count,
        calibrated_group_count=calibrated_group_count,
        masked_count=masked_count,
        mean_calibration_strength=_mean(strengths) or 0.0,
        mean_margin_before=before.mean_margin_avg,
        mean_margin_after=after.mean_margin_avg,
        minmax_margin_before=before.minmax_margin_avg,
        minmax_margin_after=after.minmax_margin_avg,
        order_violation_count_before=(
            before.mean_order_violation_count if mode == "mean" else before.minmax_order_violation_count
        ),
        order_violation_count_after=(
            after.mean_order_violation_count if mode == "mean" else after.minmax_order_violation_count
        ),
    )


def metrics_to_dict(
    summary: ReturnOrderSummary | CalibrationResult | OnlineBalanceResult,
) -> dict[str, float | int | str | None]:
    """Flatten key metrics into log-friendly scalar names."""

    if isinstance(summary, ReturnOrderSummary):
        return {
            "uni_opd/group_count": summary.group_count,
            "uni_opd/comparable_group_count": summary.comparable_group_count,
            "uni_opd/degenerate_group_count": summary.degenerate_group_count,
            "uni_opd/all_correct_group_count": summary.all_correct_group_count,
            "uni_opd/all_wrong_group_count": summary.all_wrong_group_count,
            "uni_opd/outcome_margin_mean": summary.mean_margin_avg,
            "uni_opd/outcome_margin_minmax": summary.minmax_margin_avg,
            "uni_opd/mean_order_violation_count": summary.mean_order_violation_count,
            "uni_opd/minmax_order_violation_count": summary.minmax_order_violation_count,
            "uni_opd/mean_order_violation_rate": summary.mean_order_violation_rate,
            "uni_opd/minmax_order_violation_rate": summary.minmax_order_violation_rate,
            "uni_opd/correct_vs_wrong_return_order_rate": summary.correct_vs_wrong_return_order_rate,
        }
    if isinstance(summary, CalibrationResult):
        return {
            "uni_opd/calibration_method": summary.method,
            "uni_opd/calibration_mode": summary.mode,
            "uni_opd/target_margin": summary.target_margin,
            "uni_opd/comparable_group_count": summary.comparable_group_count,
            "uni_opd/calibrated_group_count": summary.calibrated_group_count,
            "uni_opd/masked_count": summary.masked_count,
            "uni_opd/calibration_strength": summary.mean_calibration_strength,
            "uni_opd/outcome_margin_before_mean": summary.mean_margin_before,
            "uni_opd/outcome_margin_after_mean": summary.mean_margin_after,
            "uni_opd/outcome_margin_before_minmax": summary.minmax_margin_before,
            "uni_opd/outcome_margin_after_minmax": summary.minmax_margin_after,
            "uni_opd/order_violation_count_before": summary.order_violation_count_before,
            "uni_opd/order_violation_count_after": summary.order_violation_count_after,
        }
    if isinstance(summary, OnlineBalanceResult):
        return {
            "uni_opd/online_balance_input_correct": summary.input_correct,
            "uni_opd/online_balance_input_incorrect": summary.input_incorrect,
            "uni_opd/online_balance_kept_correct": summary.kept_correct,
            "uni_opd/online_balance_kept_incorrect": summary.kept_incorrect,
            "uni_opd/online_balance_masked_correct": summary.masked_correct,
            "uni_opd/online_balance_masked_incorrect": summary.masked_incorrect,
            "uni_opd/online_balance_target_correct_ratio": summary.target_correct_ratio,
            "uni_opd/online_balance_observed_correct_ratio": summary.observed_correct_ratio,
            "uni_opd/online_balance_kept_correct_ratio": summary.kept_correct_ratio,
        }
    raise TypeError(f"Unsupported summary type: {type(summary)!r}")
