"""K1 compressed RoPE and paged KV storage."""

import torch

from ....common.device import is_gfx938
from ....common.lightop import aligned_tensor, log_dispatch, native


def k1_store(kv, cache, slots, page_size, freqs):
    """Write compressed V4.1 KV to the paged V4 layout."""
    device = kv.device
    if not (
        is_gfx938(device)
        and aligned_tensor(kv, torch.bfloat16, 2, device)
        and kv.shape[1] == 512
        and 0 < kv.shape[0]
        and aligned_tensor(cache, torch.uint8, 2, device)
        and page_size > 0
        and page_size & (page_size - 1) == 0
        and cache.shape[1] == ((page_size * 584 + 575) // 576) * 576
        and slots.dtype in (torch.int32, torch.int64)
        and aligned_tensor(slots, slots.dtype, 1, device)
        and slots.numel() == kv.shape[0]
        and aligned_tensor(freqs, freqs.dtype, 2, device)
        and freqs.shape
        == (kv.shape[0], {torch.complex64: 32, torch.float32: 64}.get(freqs.dtype))
    ):
        return False
    op, _ = native()
    if not hasattr(op, "dsv41_rope_fake_quant_store"):
        return False
    if freqs.is_complex():
        freqs = torch.view_as_real(freqs).flatten(-2)
    op.dsv41_rope_fake_quant_store(kv, freqs, cache, slots, page_size)
    log_dispatch("K1", "dsv41_rope_fake_quant_store", device.index)
    return True


SGLANG_READS = {
    "kernels/ops/attention/dsv4/unified_kv_kernels/env_gate.py": ("is_unified_kv_triton",),
    "srt/environ.py": ("envs",),
    "srt/model_executor/forward_context.py": ("get_token_to_kv_pool",),
}


def qk_swa_prepare(original, attn, x, positions, forward_batch, attn_backend,
                   q_out=None, x_quant=None, q_rope_out=None, k_nope_out=None,
                   k_rope_out=None, overlap_layer_split_prefetch=False):
    """Fuse the Q and SWA store portion of the K1 decode path."""
    def fallback():
        return original(attn, x, positions, forward_batch, attn_backend, q_out,
                        x_quant, q_rope_out, k_nope_out, k_rope_out,
                        overlap_layer_split_prefetch)

    op, _ = native()
    if not (
        hasattr(op, "dsv41_qk_swa")
        and attn.is_dsv41 and forward_batch.forward_mode.is_decode()
        and is_gfx938(x.device) and x.dtype == torch.bfloat16
        and 0 < x.shape[0] <= 4 and attn.head_dim == 512
        and attn.qk_rope_head_dim == 64 and attn.q_head_norm
        and not attn.use_mega_attention
        and q_rope_out is None and k_nope_out is None and k_rope_out is None
        and not overlap_layer_split_prefetch
        and aligned_tensor(positions, torch.int64, 1, x.device)
        and aligned_tensor(attn.freqs_cis, torch.complex64, 2, x.device)
        and aligned_tensor(attn.kv_norm.weight, torch.bfloat16, 1, x.device)
    ):
        return fallback()

    from sglang.kernels.ops.attention.dsv4.unified_kv_kernels.env_gate import (
        is_unified_kv_triton,
    )
    from sglang.srt.environ import envs
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

    if is_unified_kv_triton() or envs.SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE.get():
        return fallback()
    pool = get_token_to_kv_pool()
    if (
        getattr(getattr(pool, "kv_layout", None), "name", None) != "V4"
        or getattr(pool, "uniform_fp8", False)
        or getattr(pool, "is_bf16_attention_kv_cache", False)
        or getattr(pool, "request_window", None) is not None
    ):
        return fallback()
    slots = attn_backend.get_swa_out_cache_loc(forward_batch)
    if not aligned_tensor(slots, torch.int32, 1, x.device) or slots.numel() != x.shape[0]:
        return fallback()
    heads = attn.n_local_heads
    if q_out is not None and (
        q_out.dtype != torch.bfloat16 or q_out.device != x.device
        or q_out.shape != (x.shape[0], heads, 512)
        or q_out.stride(1) != 512 or q_out.stride(2) != 1
    ):
        return fallback()

    operand = x if x_quant is None else x_quant
    if attn.fuse_wqa_wkv:
        qkv, _ = attn.wqkv_a(operand)
        q_raw, kv = qkv.split((attn.q_lora_rank, 512), dim=-1)
    else:
        q_raw, _ = attn.wq_a(operand)
        kv, _ = attn.wkv(operand)
    q_lora, q_for_wqb = attn._normalize_q_lora(q_raw)
    q, _ = attn.wq_b(q_for_wqb)
    q = q.view(-1, heads, 512)
    if q_out is None:
        q_out = torch.empty_like(q)
    op.dsv41_qk_swa(
        q, kv, attn.kv_norm.weight, torch.view_as_real(attn.freqs_cis).flatten(-2),
        positions, slots, pool.get_swa_raw_buffer(attn.layer_id), q_out,
        pool.swa_page_size, attn.eps,
    )
    log_dispatch("K1", "dsv41_qk_swa", x.device.index)

    if attn.compress_ratio in (1, 2) and (attn.compressor is not None or attn.indexer is not None):
        attn_backend.forward_low_ratio_sources(
            layer=attn, x=x, q_lora=q_lora, positions=positions, forward_batch=forward_batch,
        )
    else:
        if attn.indexer is not None:
            attn.indexer(x=x, q_lora=q_lora, forward_batch=forward_batch, attn_backend=attn_backend)
        if attn.compressor is not None:
            attn_backend.forward_core_compressor(x, forward_batch, attn.layer_id, attn.compressor)
    return q_out, None
