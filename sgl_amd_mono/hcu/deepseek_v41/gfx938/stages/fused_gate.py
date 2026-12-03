"""K2 BF16 gate GEMM, sqrtsoftplus and TopK for ordinary TP decode."""

from contextvars import ContextVar
from functools import partial
from math import isfinite
from typing import NamedTuple

import torch

from ....common.device import is_gfx938
from ....common.lightop import aligned_tensor, log_dispatch, native


SGLANG_READS = {
    "srt/environ.py": ("envs",),
    "srt/layers/moe/topk.py": ("StandardTopKOutput", "TopKOutputFormat"),
    "srt/runtime_context.py": ("get_exec",),
}


class PendingGate(NamedTuple):
    topk: object
    output: object
    baseline: object


pending_gate = ContextVar("dsv41_fused_gate", default=None)


def forward_gate(original, moe, hidden_states, gemm_output_zero_allocator, *, fused_gate):
    baseline = partial(
        original, moe, hidden_states, gemm_output_zero_allocator, fused_gate=fused_gate,
    )
    op, _ = native()
    if not (
        fused_gate and hasattr(op, "_bf16_mega_gate_hcu")
        and getattr(op, "bf16_mega_gate_hcu_api_version", 0) >= 4
        and moe.gate.is_deepseek_v4 and not moe.is_hash and not moe.is_nextn
        and 0 < hidden_states.shape[0] <= 4 and is_gfx938(hidden_states.device)
    ):
        return baseline()

    from sglang.srt.environ import envs
    from sglang.srt.layers.moe.topk import StandardTopKOutput, TopKOutputFormat
    from sglang.srt.runtime_context import get_exec

    cfg = moe.topk.topk_config
    exec_config = get_exec()
    x, weight, bias = hidden_states, moe.gate.weight, cfg.correction_bias
    if not (
        envs.SGLANG_OPT_BF16_FP32_GEMM_ALGO.get() == "cublas"
        and not envs.SGLANG_USE_AITER.get()
        and cfg.top_k == 6 and cfg.scoring_func == "sqrtsoftplus" and cfg.sqrtsoftplus_log1p
        and not cfg.use_grouped_topk and cfg.num_fused_shared_experts == 0
        and cfg.custom_routing_function is None
        and cfg.output_format in (None, TopKOutputFormat.STANDARD)
        and not moe.topk.enable_waterfill and not exec_config.moe.enable_eplb
        and not exec_config.deterministic.enable_deterministic_inference
        and not any(flag.get() for flag in (
            envs.SGLANG_SIMULATE_UNIFORM_EXPERTS,
            envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS,
            envs.SGLANG_SIMULATED_EXPERT_BALANCE,
        ))
        and aligned_tensor(x, torch.bfloat16, 2, x.device) and x.shape[1] == 5120
        and aligned_tensor(weight, torch.bfloat16, 2, x.device) and weight.shape == (384, 5120)
        and bias is not None and aligned_tensor(bias, torch.float32, 1, x.device)
        and bias.shape == (384,)
        and cfg.routed_scaling_factor is not None and isfinite(cfg.routed_scaling_factor)
    ):
        return baseline()

    # DAS's default HCU router rounds its GEMM result to BF16 before scoring.
    weights, ids, logits = op._bf16_mega_gate_hcu(
        x, weight, bias, cfg.top_k, cfg.renormalize, cfg.routed_scaling_factor,
        bool(cfg.apply_routed_scaling_factor_on_output),
        round_logits_to_bf16=True,
    )
    output = StandardTopKOutput(weights, ids.to(torch.int32), logits)
    pending_gate.set(PendingGate(moe.topk, output, baseline))
    return logits, None


def forward_topk(original, topk, hidden_states, router_logits, *,
                 num_token_non_padded=None, expert_location_dispatch_info=None,
                 dynamic_expert_bias=None, router_logits_partials=None, backend=None):
    pending = pending_gate.get()
    if pending is not None and pending.topk is topk and pending.output.router_logits is router_logits:
        pending_gate.set(None)
        if (
            backend is None and num_token_non_padded is None and expert_location_dispatch_info is None
            and dynamic_expert_bias is None and router_logits_partials is None
        ):
            topk.record_mega_gate_output(pending.output)
            log_dispatch("K2", "bf16_mega_gate_hcu", hidden_states.device.index)
            return pending.output
        router_logits, router_logits_partials = pending.baseline()
    return original(
        topk, hidden_states, router_logits, num_token_non_padded=num_token_non_padded,
        expert_location_dispatch_info=expert_location_dispatch_info,
        dynamic_expert_bias=dynamic_expert_bias, router_logits_partials=router_logits_partials,
        backend=backend,
    )
