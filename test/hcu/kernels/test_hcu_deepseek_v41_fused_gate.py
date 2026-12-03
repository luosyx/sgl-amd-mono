# SPDX-License-Identifier: Apache-2.0
"""K2 gate GEMM and TopK share a single HIP launch."""

import pytest
import torch

from sgl_amd_mono.hcu.common.device import is_gfx938
from sgl_amd_mono.hcu.common.lightop import native


@pytest.mark.parametrize("rows", (1, 2, 3, 4))
@pytest.mark.parametrize("apply_scale", (False, True))
def test_fused_gate_matches_separate_gemm_and_topk(rows, apply_scale):
    if not torch.cuda.is_available() or not is_gfx938(torch.device("cuda", 0)):
        pytest.skip("requires gfx938")
    op, _ = native()
    if getattr(op, "bf16_mega_gate_hcu_api_version", 0) < 4:
        pytest.skip("requires LightOP's fused router with BF16 rounding")

    g = torch.Generator(device="cuda").manual_seed(825)
    x = torch.randn((rows, 5120), generator=g, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((384, 5120), generator=g, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(384, generator=g, device="cuda", dtype=torch.float32)

    def forward():
        return op._bf16_mega_gate_hcu(
            x, weight, bias, 6, True, 1.5, apply_scale,
            round_logits_to_bf16=True,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual_weight, actual_ids, actual_logits = forward()

    for _ in range(3):
        x.normal_(generator=g)
        expected_logits = torch.mm(x, weight.t(), out_dtype=torch.bfloat16).float()
        ref_weight, ref_ids = op.moe_fused_gate_sqrtsoftplus_v41_hcu(
            expected_logits, bias, 6, 0, True, 1.5, apply_scale,
        )
        graph.replay()
        torch.testing.assert_close(actual_logits, actual_logits.bfloat16().float(), rtol=0, atol=0)
        torch.testing.assert_close(actual_logits, expected_logits, rtol=1 / 128, atol=2e-4)
        order = actual_ids.argsort(dim=1)
        ref_order = ref_ids.argsort(dim=1)
        torch.testing.assert_close(
            actual_ids.gather(1, order), ref_ids.gather(1, ref_order).long(), rtol=0, atol=0,
        )
        torch.testing.assert_close(
            actual_weight.gather(1, order), ref_weight.gather(1, ref_order),
            rtol=2e-5, atol=2e-6,
        )
