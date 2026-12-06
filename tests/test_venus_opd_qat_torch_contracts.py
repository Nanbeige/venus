"""PyTorch CPU contract tests for Venus modular OPD divergences and QAT/QAD kernels."""

from __future__ import annotations

import torch

from venus.opd.divergences import (
    DistributionNormalization,
    KLDirection,
    categorical_kl,
    low_variance_reverse_kl,
    power_reward,
    reference_corrected_reward,
    sampled_reverse_kl_reward,
)
from venus.qat.dense_int4_qat import dense_fake_quantize
from venus.qat.loss import forward_kl
from venus.qat.response_logits import predictor_positions


def test_opd_divergences_numerical_contracts() -> None:
    student_lp = torch.tensor([-1.2, -0.5, -2.0], dtype=torch.float32)
    teacher_lp = torch.tensor([-0.8, -0.5, -1.5], dtype=torch.float32)
    ref_lp = torch.tensor([-1.0, -0.6, -1.8], dtype=torch.float32)

    rev = sampled_reverse_kl_reward(student_lp, teacher_lp)
    assert torch.allclose(rev, teacher_lp - student_lp)

    pwr = power_reward(student_lp, teacher_lp, alpha=0.5)
    assert torch.isfinite(pwr).all() and pwr.shape == student_lp.shape

    ref_corr = reference_corrected_reward(student_lp, teacher_lp, ref_lp, teacher_scale=0.5)
    assert torch.isfinite(ref_corr).all() and ref_corr.shape == student_lp.shape

    lv_kl = low_variance_reverse_kl(student_lp, teacher_lp)
    assert torch.isfinite(lv_kl).all()
    assert (lv_kl >= -1e-6).all()

    s_logp = torch.log_softmax(torch.tensor([[1.0, 2.0, -0.5], [0.2, -0.1, 0.7]]), dim=-1)
    t_logp = torch.log_softmax(torch.tensor([[1.0, 2.0, -0.5], [0.5, 0.2, 0.1]]), dim=-1)
    fkl = categorical_kl(
        s_logp,
        t_logp,
        direction=KLDirection.TEACHER_TO_STUDENT,
        normalization=DistributionNormalization.NORMALIZE,
    )
    assert fkl.shape == (2,)
    assert float(fkl[0].abs()) < 1e-5
    assert float(fkl[1]) > 0.0


def test_qat_forward_kl_and_response_positions_contract() -> None:
    logits = torch.randn(4, 16, requires_grad=True)
    zero_kl = forward_kl(logits, logits.detach(), temperature=1.0)
    assert zero_kl.shape == (4,)
    assert float(zero_kl.abs().max()) < 1e-5

    shifted = logits.detach() + 0.5
    pos_kl = forward_kl(logits, shifted, temperature=2.0)
    assert (pos_kl >= -1e-5).all()
    pos_kl.sum().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    positions = predictor_positions(total_lengths=[6, 5], response_lengths=[2, 3], device=torch.device("cpu"))
    assert positions.tolist() == [3, 4, 7, 8, 9]


def test_dense_int4_fallback_ste_gradient() -> None:
    w = torch.randn(8, 32, dtype=torch.bfloat16, requires_grad=True)

    def ref_fq(tensor: torch.Tensor, group_size: int) -> torch.Tensor:
        assert group_size == 32
        scale = tensor.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 7.0
        q = torch.clamp(torch.round(tensor / scale), -8, 7) * scale
        return tensor + (q - tensor).detach()

    out = dense_fake_quantize(w, 32, ref_fq)
    assert out.shape == w.shape and torch.isfinite(out).all()
    out.float().sum().backward()
    assert w.grad is not None and torch.isfinite(w.grad).all()


def test_modelopt_qdq_processor_weight_sync_contract() -> None:
    from slime.backends.megatron_utils.megatron_to_hf.processors import quantize_params

    w = torch.randn(4, 8, dtype=torch.bfloat16)
    qcfg = {
        "quant_method": "venus_modelopt_qdq",
        "scales": {
            "decoder.layers.0.mlp.linear_fc2.weight": {
                "weight": torch.tensor(0.5),
                "input": torch.tensor(0.25),
            }
        },
    }
    out = dict(
        quantize_params(
            args=None,
            megatron_name="module.decoder.layers.0.mlp.linear_fc2.weight",
            converted_named_params=[("model.layers.0.mlp.down_proj.weight", w)],
            quantization_config=qcfg,
        )
    )
    assert out["model.layers.0.mlp.down_proj.weight"] is w
    assert torch.allclose(out["model.layers.0.mlp.down_proj.qat_weight_amax"], torch.tensor(0.5))
    assert torch.allclose(out["model.layers.0.mlp.down_proj.qat_input_amax"], torch.tensor(0.25))


def test_opd_metrics_as_sample_fields_contract() -> None:
    from venus.opd.strategy import opd_metrics_as_sample_fields

    fields = opd_metrics_as_sample_fields(
        {"opd/kl": [torch.tensor(1.0), torch.tensor(3.0)], "opd/scalar": 2.5},
        num_samples=2,
        device=torch.device("cpu"),
    )
    assert [float(t.item()) for t in fields["opd/kl"]] == [1.0, 3.0]
    assert [float(t.item()) for t in fields["opd/scalar"]] == [2.5, 2.5]


def test_response_logits_empty_positions_and_bf16_qat_loss() -> None:
    import types

    from venus.qat import loss as qat_loss
    from venus.qat import response_logits

    head = torch.nn.Linear(4, 8)
    wrapper = torch.nn.Module()
    wrapper.output_layer = head
    response_logits.install([wrapper])

    hidden = torch.randn(5, 4, requires_grad=True)
    empty = torch.empty((0,), dtype=torch.long)
    with response_logits.only_positions(wrapper, empty):
        out = wrapper.output_layer(hidden)
    assert out.shape == (0, 8)
    (out.sum() + 0.0 * hidden.sum()).backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()

    # BF16 logits must not fail scatter() in per_token_losses/distill_loss.
    bf16_logits = torch.randn(1, 2, 8, dtype=torch.bfloat16, requires_grad=True)
    args = types.SimpleNamespace(
        qat_ce_coef=1.0,
        qat_kl_coef=0.0,
        qat_kl_temperature=1.0,
        qat_loss_chunk_size=4,
        rollout_function_path="",
    )
    batch = {
        "loss_masks": [torch.tensor([1, 0, 1], dtype=torch.int64)],
        "unconcat_tokens": [torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)],
        "response_lengths": [3],
        "total_lengths": [5],
        "response_only_logits": True,
    }
    loss_val, metrics = qat_loss.distill_loss(args, batch, bf16_logits, lambda x: x.mean())
    assert loss_val.dtype == torch.float32 and torch.isfinite(loss_val)
    assert torch.isfinite(metrics["ce"])
    loss_val.backward()
    assert bf16_logits.grad is not None and torch.isfinite(bf16_logits.grad).all()


def test_fp32_parameters_mixin_recurse_meta_and_precision(monkeypatch) -> None:
    import importlib
    import sys
    import types

    class _BaseModel(torch.nn.Module):
        def __init__(self, config, quant_config=None, prefix=""):
            super().__init__()

    fake_qwen3 = types.ModuleType("sglang.srt.models.qwen3")
    fake_qwen3.Qwen3ForCausalLM = _BaseModel
    fake_qwen35 = types.ModuleType("sglang.srt.models.qwen3_5")
    fake_qwen35.Qwen3_5ForCausalLM = _BaseModel
    fake_qwen35.Qwen3_5ForConditionalGeneration = _BaseModel
    fake_models_pkg = types.ModuleType("sglang.srt.models")
    fake_srt = types.ModuleType("sglang.srt")
    fake_sglang = types.ModuleType("sglang")
    fake_sglang_qdq = types.ModuleType("venus.qat.sglang_qdq")
    fake_sglang_qdq.quantization_from_env = lambda q: q

    for name, mod in [
        ("sglang", fake_sglang),
        ("sglang.srt", fake_srt),
        ("sglang.srt.models", fake_models_pkg),
        ("sglang.srt.models.qwen3", fake_qwen3),
        ("sglang.srt.models.qwen3_5", fake_qwen35),
        ("venus.qat.sglang_qdq", fake_sglang_qdq),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)
    sys.modules.pop("venus.qat.sglang_models.models", None)
    sgl_models = importlib.import_module("venus.qat.sglang_models.models")

    class _Tiny(sgl_models._FP32ParametersMixin, torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.float32))
            self.qat_weight_amax = torch.nn.Parameter(torch.tensor([0.12345678], dtype=torch.float32))
            self.child = torch.nn.Module()
            self.child.qat_input_amax = torch.nn.Parameter(torch.tensor([0.87654321], dtype=torch.float32))

    m = _Tiny()
    m.to(dtype=torch.bfloat16)
    assert m.w.dtype == torch.bfloat16
    assert m.qat_weight_amax.dtype == torch.float32
    assert torch.allclose(m.qat_weight_amax.data, torch.tensor([0.12345678]), atol=1e-7)
    assert m.child.qat_input_amax.dtype == torch.float32

    # recurse=False must only touch self, not child.
    seen_ids: list[int] = []
    m._apply(lambda t: (seen_ids.append(t.data_ptr()), t)[1], recurse=False)
    assert m.child.qat_input_amax.data.data_ptr() not in seen_ids

    # Meta tensor materialization via to_empty must not crash.
    with torch.device("meta"):
        m_meta = _Tiny()
    m_meta.to_empty(device="cpu")
    assert not m_meta.qat_weight_amax.is_meta and m_meta.qat_weight_amax.dtype == torch.float32


def test_get_opd_strategy_resolves_builtin_objectives_without_strategy_path() -> None:
    import types

    from venus.opd.strategy import clear_opd_strategy_cache, get_opd_strategy

    clear_opd_strategy_cache()
    for obj in ("vanilla", "gopd", "exopd", "uni", "power", "tropd", "many_faces"):
        strat = get_opd_strategy(types.SimpleNamespace(opd_objective=obj, opd_strategy_path=None))
        assert strat is not None


def test_uni_strategy_zero_comparable_groups_emits_finite_metrics() -> None:
    import types

    from venus.opd.strategies.uni import UniStrategy
    from venus.opd.strategy import TokenRewardContext, opd_metrics_as_sample_fields

    strat = UniStrategy(objective="uni", config={})
    student_lps = [torch.tensor([-0.5, -0.4]), torch.tensor([-0.6, -0.3])]
    teacher_lps = [torch.tensor([-0.2, -0.2]), torch.tensor([-0.3, -0.2])]
    rollout_data = {
        "loss_masks": [torch.ones(2), torch.ones(2)],
        "opd_aux_outcome_reward": [torch.tensor([1.0]), torch.tensor([1.0])],
        "opd_aux_prompt_group_index": [torch.tensor([0]), torch.tensor([0])],
        "opd_aux_trajectory_id": [torch.tensor([10]), torch.tensor([11])],
    }
    ctx = TokenRewardContext(
        args=types.SimpleNamespace(opd_objective="uni", opd_strategy_config={}),
        objective="uni",
        config={},
        rollout_data=rollout_data,
        student_log_probs=student_lps,
        teacher_log_probs=teacher_lps,
        device=torch.device("cpu"),
        sequence_mean=lambda v, _i: v.mean(),
        gather_objects=lambda vals: list(vals),
    )
    res = strat.compute_token_rewards(ctx)
    assert res.metrics["opd/uni/comparable_group_count"] == 0
    assert res.metrics["opd/uni/outcome_margin_before_mean"] == 0.0
    assert res.metrics["opd/uni/outcome_margin_after_mean"] == 0.0
    fields = opd_metrics_as_sample_fields(res.metrics, num_samples=2, device=torch.device("cpu"))
    assert all(torch.isfinite(t).all() for vals in fields.values() for t in vals)


def test_divergences_peaked_tail_and_all_false_mask_finite_forward_and_backward() -> None:
    # Peaked distribution with log_mass == 0.0 under TAIL normalization.
    peaked_s = torch.tensor([[0.0, -50.0], [-0.5, -1.0]], dtype=torch.float32, requires_grad=True)
    peaked_t = torch.tensor([[0.0, -40.0], [-0.3, -1.5]], dtype=torch.float32)
    for direction in (KLDirection.STUDENT_TO_TEACHER, KLDirection.TEACHER_TO_STUDENT):
        s = peaked_s.detach().clone().requires_grad_(True)
        kl = categorical_kl(s, peaked_t, direction=direction, normalization=DistributionNormalization.TAIL)
        assert torch.isfinite(kl).all()
        kl.sum().backward()
        assert s.grad is not None and torch.isfinite(s.grad).all()

    # All-False mask row under NORMALIZE, TAIL, and TRUNCATE.
    mask = torch.tensor([[False, False, False], [True, True, False]])
    s_raw = torch.tensor([[-0.5, -1.0, -2.0], [-0.7, -0.9, -2.5]], dtype=torch.float32)
    t_raw = torch.tensor([[-0.4, -1.1, -2.0], [-0.6, -1.0, -2.5]], dtype=torch.float32)
    for norm in (
        DistributionNormalization.NORMALIZE,
        DistributionNormalization.TAIL,
        DistributionNormalization.TRUNCATE,
    ):
        for direction in (KLDirection.STUDENT_TO_TEACHER, KLDirection.TEACHER_TO_STUDENT):
            s = s_raw.detach().clone().requires_grad_(True)
            kl = categorical_kl(s, t_raw, direction=direction, normalization=norm, mask=mask)
            assert torch.isfinite(kl).all()
            assert float(kl[0].abs()) < 1e-6
            kl.sum().backward()
            assert s.grad is not None and torch.isfinite(s.grad).all()


def test_apply_venus_opd_policy_loss_many_faces_and_tropd_produce_gradients() -> None:
    import types

    from venus.opd.hooks import apply_venus_opd_policy_loss

    # 1. ManyFaces Eq. 12 policy loss produces non-zero gradient on logits.
    logits = torch.randn(1, 5, 8, dtype=torch.float32, requires_grad=True)
    t_ids = [torch.tensor([[0, 1, 2], [2, 3, 4]], dtype=torch.long)]
    t_lps = [torch.log_softmax(torch.tensor([[2.0, 1.0, 0.5], [1.5, 0.5, 0.1]]), dim=-1)]
    batch = {
        "total_lengths": [5],
        "response_lengths": [2],
        "teacher_topk_ids": t_ids,
        "teacher_topk_log_probs": t_lps,
    }
    args_mf = types.SimpleNamespace(
        use_opd=True,
        opd_objective="many_faces",
        opd_strategy_path=None,
        opd_strategy_config={"topk_loss_coef": 1.0},
        opd_monitor_topk=8,
        opd_kl_coef=1.0,
        rollout_temperature=1.0,
    )
    sampled_lps = [torch.zeros(2)]
    delta, metrics = apply_venus_opd_policy_loss(args_mf, batch, logits, sampled_lps, lambda x: x.mean())
    assert delta is not None and torch.isfinite(delta)
    assert "opd/many_faces/eq12_loss" in metrics
    delta.backward()
    assert logits.grad is not None and logits.grad.abs().sum() > 0

    # 2. TrOPD FKL + teacher-prefix loss produces non-zero gradient on both logits and sampled_log_probs.
    logits2 = torch.randn(1, 5, 8, dtype=torch.float32, requires_grad=True)
    sampled_lp2 = [torch.nn.functional.log_softmax(logits2[0, 2:4], dim=-1)[:, 0]]
    batch2 = {
        "total_lengths": [5],
        "response_lengths": [2],
        "teacher_topk_ids": t_ids,
        "teacher_topk_log_probs": t_lps,
        "opd_outlier_mask": [torch.tensor([1.0, 1.0])],
        "opd_aux_teacher_prefix_mask": [torch.tensor([1.0, 0.0])],
        "opd_aux_teacher_prefix_token_count": [torch.tensor([1.0])],
        "teacher_log_probs": [torch.tensor([-0.2, -0.3])],
    }
    args_tr = types.SimpleNamespace(
        use_opd=True,
        opd_objective="tropd",
        opd_strategy_path=None,
        opd_strategy_config={"outlier_action": "fkl", "fkl_coef": 1.0, "prefix_beta": 0.5},
        opd_monitor_topk=3,
        opd_kl_coef=1.0,
        rollout_temperature=1.0,
        calculate_per_token_loss=False,
    )
    delta2, metrics2 = apply_venus_opd_policy_loss(args_tr, batch2, logits2, sampled_lp2, lambda x: x.mean())
    assert delta2 is not None and torch.isfinite(delta2)
    assert "opd/tropd/outlier_fkl_loss" in metrics2
    assert "opd/tropd/teacher_prefix_sampled_fkl_loss" in metrics2
    delta2.backward()
    assert logits2.grad is not None and logits2.grad.abs().sum() > 0


def test_opd_extra_batch_keys_teacher_kd_and_prepare_actor_preserves_2d() -> None:
    import types

    from venus.opd.hooks import opd_extra_batch_keys, prepare_actor_opd_aux

    # teacher_kd keys must be returned even when use_opd=False.
    kd_args = types.SimpleNamespace(
        use_opd=False,
        custom_loss_function_path="venus.opd.recipes.teacher_kd.forward_kl_loss",
    )
    assert opd_extra_batch_keys(kd_args) == ["teacher_topk_ids", "teacher_topk_log_probs"]

    # prepare_actor_opd_aux slices and transfers 2D teacher_topk_* tensors without flattening.
    mf_args = types.SimpleNamespace(
        use_opd=True,
        opd_objective="many_faces",
        opd_strategy_path=None,
        opd_strategy_config={},
    )
    rollout_data = {
        "total_lengths": [6],
        "response_lengths": [4],
        "teacher_topk_ids": [[[1, 2], [3, 4], [5, 6], [7, 8]]],
        "teacher_topk_log_probs": [[[-0.1, -2.0], [-0.2, -1.9], [-0.3, -1.8], [-0.4, -1.7]]],
    }
    prepare_actor_opd_aux(
        mf_args,
        rollout_data,
        device=torch.device("cpu"),
        slice_log_prob_with_cp=lambda x, _t, _r: x[:2],
    )
    assert rollout_data["teacher_topk_ids"][0].shape == (2, 2)
    assert rollout_data["teacher_topk_ids"][0].dtype == torch.int64
    assert rollout_data["teacher_topk_log_probs"][0].shape == (2, 2)
    assert rollout_data["teacher_topk_log_probs"][0].dtype == torch.float32


def test_batch_builder_forwards_metadata_and_opd_and_train_metric_utils(monkeypatch) -> None:
    import sys
    import types

    import pytest

    pytest.importorskip("ray")
    if "wandb" not in sys.modules:
        monkeypatch.setitem(sys.modules, "wandb", types.ModuleType("wandb"))
    from slime.data import batch_builder
    from slime.observability import train_metric_utils
    from slime.utils.types import Sample

    # 1. BatchBuilder.convert() + split_by_dp() forwards metadata & Uni/ManyFaces OPD fields.
    args = types.SimpleNamespace(
        use_opd=True,
        opd_objective="uni",
        opd_strategy_path=None,
        opd_strategy_config={},
        custom_reward_post_process_path=None,
        custom_convert_samples_to_train_data_path=None,
        custom_loss_function_path=None,
        advantage_estimator="grpo",
        rewards_normalization=False,
        grpo_std_normalization=False,
        reward_key=None,
        n_samples_per_prompt=2,
        rollout_batch_size=1,
        global_batch_size=2,
        micro_batch_size=1,
        use_dynamic_batch_size=False,
        balance_data=False,
        balance_by_flops=False,
        use_rollout_routing_replay=False,
        num_experts=1,
        num_layers=1,
        moe_router_topk=1,
        rollout_data_transport="object-store",
        rollout_top_p=1.0,
    )
    s0 = Sample(index=0, group_index=0, tokens=[1, 2, 3, 4], response_length=2, loss_mask=[1, 1], reward=1.0)
    s0.train_metadata = {"qad_prompt_length": 2}
    s0.opd_aux = {"outcome_reward": 1.0, "prompt_group_index": 0, "trajectory_id": 100}
    s1 = Sample(index=1, group_index=0, tokens=[1, 2, 5, 6], response_length=2, loss_mask=[1, 1], reward=0.0)
    s1.train_metadata = {"qad_prompt_length": 2}
    s1.opd_aux = {"outcome_reward": 0.0, "prompt_group_index": 0, "trajectory_id": 101}

    builder = batch_builder.BatchBuilder(args)
    builder.train_parallel_config = {"dp_size": 2}
    converted = builder.convert([s0, s1])
    assert converted["metadata"] == [{"qad_prompt_length": 2}, {"qad_prompt_length": 2}]
    assert converted["opd_aux_outcome_reward"] == [1.0, 0.0]
    assert converted["opd_aux_trajectory_id"] == [100, 101]

    monkeypatch.setattr(
        batch_builder,
        "build_dp_schedule",
        lambda *_a, **_kw: ([[0], [1]], [[[0]], [[0]]], [1], [2]),
    )
    monkeypatch.setattr(batch_builder.ray, "put", lambda obj, **_kw: obj)
    boxes = builder.split_by_dp(converted)
    rank0, rank1 = boxes[0].inner, boxes[1].inner
    assert rank0["metadata"] == [{"qad_prompt_length": 2}]
    assert rank1["metadata"] == [{"qad_prompt_length": 2}]
    assert rank0["opd_aux_outcome_reward"] == [1.0]
    assert rank1["opd_aux_outcome_reward"] == [0.0]

    # 2. RATIO_METRICS in reduce_train_step_metrics.
    monkeypatch.setattr(train_metric_utils.dist, "all_reduce", lambda tensor, group=None: None)
    reduced = train_metric_utils.reduce_train_step_metrics(
        [
            {
                "keys": [
                    "loss",
                    "qad_kl_head_prompt_numerator",
                    "qad_kl_head_prompt_count",
                    "qad_kl_tail_prompt_numerator",
                    "qad_kl_tail_prompt_count",
                    "qad_kl_response_numerator",
                    "qad_kl_response_count",
                ],
                "values": torch.tensor([0.0, 4.0, 6.0, 3.0, 0.0, 0.0, 10.0, 4.0]),
            }
        ],
        calculate_per_token_loss=False,
        step_global_batch_size=2,
        cp_size=1,
        dp_with_cp_group=None,
    )
    assert reduced["loss"] == 2.0
    assert reduced["qad_kl_head_prompt"] == 2.0
    assert reduced["qad_kl_response"] == 2.5
    assert "qad_kl_tail_prompt" not in reduced
    assert "qad_kl_head_prompt_numerator" not in reduced
    assert "qad_kl_response_count" not in reduced

    # 3. log_rollout_data ignores metadata/opd_aux_*/teacher_topk_*/opd_trust_*/opd_outlier_mask and avoids CP>1 opd/* inflation.
    fake_mpu = types.SimpleNamespace(
        get_tensor_model_parallel_rank=lambda: 0,
        is_pipeline_last_stage=lambda: True,
        get_context_parallel_world_size=lambda: 2,
        get_data_parallel_world_size=lambda with_context_parallel=False: 2 if with_context_parallel else 1,
    )
    fake_core = types.ModuleType("megatron.core")
    fake_core.mpu = fake_mpu
    fake_megatron = types.ModuleType("megatron")
    fake_megatron.core = fake_core
    fake_cp_utils = types.ModuleType("slime.backends.megatron_utils.cp_utils")
    fake_cp_utils.get_sum_of_sample_mean = lambda *_a, **_kw: (lambda t: t.sum())
    monkeypatch.setitem(sys.modules, "megatron", fake_megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", fake_core)
    monkeypatch.setitem(sys.modules, "slime.backends.megatron_utils.cp_utils", fake_cp_utils)

    captured_log: dict[str, object] = {}

    def _fake_gather(name, _args, _rid, log_dict):
        captured_log.update(log_dict)
        return {}

    monkeypatch.setattr(train_metric_utils, "gather_log_data", _fake_gather)
    log_args = types.SimpleNamespace(
        ci_test=False, log_multi_turn=False, log_passrate=False, log_correct_samples=False
    )
    train_metric_utils.log_rollout_data(
        0,
        log_args,
        {
            "response_lengths": [2, 2],
            "loss_masks": [torch.ones(2), torch.ones(2)],
            "total_lengths": [4, 4],
            "global_batch_sizes": [2],
            "metadata": [{"a": 1}, {"a": 2}],
            "opd_aux_trajectory_id": [torch.tensor([1], dtype=torch.int64), torch.tensor([2], dtype=torch.int64)],
            "teacher_topk_ids": [torch.zeros((2, 2), dtype=torch.int64), torch.zeros((2, 2), dtype=torch.int64)],
            "opd_trust_mask": [torch.ones(2), torch.ones(2)],
            "opd_outlier_mask": [torch.zeros(2), torch.zeros(2)],
            "opd/uni/sequence_reward": [torch.tensor([3.0]), torch.tensor([3.0])],
        },
    )
    assert "metadata" not in captured_log
    assert "opd_aux_trajectory_id" not in captured_log
    assert "teacher_topk_ids" not in captured_log
    assert "opd_trust_mask" not in captured_log
    assert "opd_outlier_mask" not in captured_log
    # Under CP=2 with 2 samples each=3.0: sum_value must be 6.0 (count=2), NOT 12.0.
    assert captured_log["opd/uni/sequence_reward"] == (6.0, 2)


def test_apply_venus_opd_token_rewards_cp_slicing_and_dp_gathering(monkeypatch) -> None:
    import sys
    import types

    from venus.opd.hooks import apply_venus_opd_token_rewards
    from venus.opd.strategy import clear_opd_strategy_cache

    clear_opd_strategy_cache()

    fake_mpu = types.SimpleNamespace(
        model_parallel_is_initialized=lambda: True,
        get_context_parallel_world_size=lambda: 2,
        get_context_parallel_group=lambda: "cp-group",
        get_data_parallel_group_gloo=lambda with_context_parallel=True: "dp-cp-group",
    )
    fake_core = types.ModuleType("megatron.core")
    fake_core.mpu = fake_mpu
    fake_megatron = types.ModuleType("megatron")
    fake_megatron.core = fake_core
    fake_cp_utils = types.ModuleType("slime.backends.megatron_utils.cp_utils")
    fake_cp_utils.slice_log_prob_with_cp = lambda t, _tot, _resp: t[:2]

    monkeypatch.setitem(sys.modules, "megatron", fake_megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", fake_core)
    monkeypatch.setitem(sys.modules, "slime.backends.megatron_utils.cp_utils", fake_cp_utils)

    all_reduce_calls = []
    all_gather_calls = []

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)

    def _fake_all_reduce(tensor, group=None):
        all_reduce_calls.append(group)
        tensor.mul_(2.0)

    def _fake_all_gather_object(gathered, obj, group=None):
        all_gather_calls.append(group)
        gathered[0] = list(obj)
        gathered[1] = list(obj)

    monkeypatch.setattr(torch.distributed, "all_reduce", _fake_all_reduce)
    monkeypatch.setattr(torch.distributed, "all_gather_object", _fake_all_gather_object)

    args = types.SimpleNamespace(
        use_opd=True,
        opd_objective="power",
        opd_strategy_path=None,
        opd_strategy_config={"alpha": 0.5, "calibration": {"mode": "first_batch_rms"}},
        opd_kl_coef=1.0,
        opd_reward_clip=None,
    )
    # Full response_length=4, CP=2 local slice length=2.
    rollout_data = {
        "total_lengths": [6],
        "response_lengths": [4],
        "loss_masks": [torch.tensor([1.0, 1.0, 1.0, 1.0])],
        "teacher_log_probs": [torch.tensor([-0.2, -0.4])],
    }
    advantages = [torch.zeros(2)]
    student_lps = [torch.tensor([-0.5, -0.7])]
    handled = apply_venus_opd_token_rewards(args, rollout_data, advantages, student_lps)
    assert handled is True
    assert all_reduce_calls and all(g == "cp-group" for g in all_reduce_calls)
    assert all_gather_calls == ["dp-cp-group"]
    assert torch.isfinite(advantages[0]).all() and advantages[0].abs().sum() > 0
