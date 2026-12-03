# SPDX-License-Identifier: Apache-2.0
"""DAS Q and KV kernels are the reference for the fused LightOP SWA path."""

import pytest
import torch

from sgl_amd_mono.hcu.common.device import is_gfx938
from sgl_amd_mono.hcu.common.lightop import native


@pytest.mark.parametrize("rows", (1, 2, 3, 4))
@pytest.mark.parametrize("heads,page_size", ((8, 128), (16, 64)))
@pytest.mark.parametrize("normalize_q", (True, False))
def test_qk_swa_matches_das_and_replays(rows, heads, page_size, normalize_q, monkeypatch):
    if not torch.cuda.is_available() or not is_gfx938(torch.device("cuda", 0)):
        pytest.skip("requires gfx938")
    op, _ = native()
    if not hasattr(op, "dsv41_qk_swa"):
        pytest.skip("requires the LightOP dsv41_qk_swa binding")

    from sglang.kernels.ops.attention import deepseek_v4_rope
    from sglang.kernels.ops.attention.dsv4.elementwise import (
        fused_k_norm_rope_flashmla,
        fused_rope_inplace,
        fused_q_norm_rope,
    )

    bf16 = {"device": "cuda", "dtype": torch.bfloat16}
    rng = torch.Generator(device="cuda").manual_seed(522)
    q = torch.randn((rows, heads, 512), generator=rng, **bf16)
    # Real wqkv_a produces KV as a strided slice. The Q output can be padded.
    kv = torch.randn((rows, 1792), generator=rng, **bf16)[:, 1280:]
    kv_weight = torch.randn(512, generator=rng, **bf16)
    freqs = torch.polar(
        torch.ones((32, 32), device="cuda"),
        torch.randn((32, 32), device="cuda", generator=rng),
    )
    if not normalize_q:
        monkeypatch.setattr(deepseek_v4_rope, "_USE_BATCHED_ROPE", True)
        # This pair lands on opposite sides of a BF16 rounding boundary if
        # the cosine multiply is rounded before the addition.
        q[0, 0, 448:450] = torch.tensor([-1.3515625, 0.451171875], **bf16)
        freqs[0, 0] = complex(0.3088066577911377, -0.9511248469352722)
    positions = torch.arange(rows, device="cuda")
    slots = torch.arange(rows, device="cuda", dtype=torch.int32) + page_size - 1
    if rows > 1:
        slots[-1] = -1
    page_bytes = ((page_size * 584 + 575) // 576) * 576
    cache = torch.full((2, page_bytes), 197, device="cuda", dtype=torch.uint8)
    expected = torch.full_like(cache, 197)
    reference_q = torch.empty_like(q)
    out_q = torch.empty((rows, heads + 3, 512), **bf16)[:, :heads, :]

    def fused():
        op.dsv41_qk_swa(
            q, kv, kv_weight, torch.view_as_real(freqs).flatten(-2),
            positions, slots, cache, out_q, page_size, 1e-6, normalize_q,
        )

    fused()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused()

    for advance in (0, 3):
        cache.fill_(197)
        expected.fill_(197)
        positions.add_(advance)
        if normalize_q:
            fused_q_norm_rope(q, reference_q, 1e-6, freqs, positions)
        else:
            reference_q.copy_(q)
            fused_rope_inplace(reference_q[..., -64:], None, freqs, positions=positions)
        fused_k_norm_rope_flashmla(
            kv, kv_weight, 1e-6, freqs, positions, slots, expected, page_size,
        )
        graph.replay()
        torch.testing.assert_close(cache, expected, rtol=0, atol=0)
        if normalize_q:
            torch.testing.assert_close(out_q, reference_q, rtol=1 / 128, atol=1e-6)
        else:
            torch.testing.assert_close(out_q, reference_q, rtol=0, atol=0)
