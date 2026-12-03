# DeepSeek V4.1 Flash 的 FlyDSL 与 gfx938 HIP 路径

参考版本为本仓库上游 `f7f6f6c`。gfx938 验收配置为 DAS
`f0de515`、单节点 TP8 / MoE EP1、channel-wise FP8 checkpoint、
普通 decode，图宽 1–4 行。用算子参考对照计算、舍入和缓存写入，
用服务响应确认命中和端到端数值。

| 上游入口 | gfx950 融合边界 | gfx938 HIP 入口 | 仍由 DAS 调用的阶段 |
| --- | --- | --- | --- |
| [K1 `build_mono_k1`](../deepseek_v41/gfx950/layer.py#L225) | mHC、RMSNorm、Q/KV 投影、Q/KV 规范化与 RoPE | `lightop.op.hc_mix_stats_sinkhorn_deepgemm`、新增 `lightop.op.dsv41_qk_swa` | Q/KV GEMM、低压缩比缓存写入及索引 Q/K 投影 |
| [K2i `build_k2i`](../deepseek_v41/gfx950/indexer/k2i.py#L28) | 遍历分页索引并评分，交给消费者选择和重排 | `lightop.op.paged_mqa_logits_fp4`；紧凑候选可用 `lightop.op.paged_mqa_topk_fp4`，内部为分块选择与合并两次 launch | Dense TopK、候选源层策略与分组发布 |
| [K2 `build_mono_k2`](../deepseek_v41/gfx950/layer.py#L1004) / [`run_ffn`](../deepseek_v41/gfx950/layer.py#L695) | 稀疏注意力、输出投影、attention TP 归约、mHC 和 FFN 及其归约 | `lightop.op._bf16_mega_gate_hcu` 将 gate GEMM、sqrtsoftplus 和 TopK 放在一次 launch；`lightop.op.dsv41_mhc_post_norm` 融合归约后的残差重建、combine 和 RMSNorm | 稀疏 MLA、输出投影、routed/shared expert GEMM、TP 归约 |

## 开关与接入点

- `SGLANG_HCU_DSV41_QK_SWA=1` 在 DAS `MQALayer._forward_prepare` 的普通 decode 调用接入 K1。新 kernel 对 Q 按 DAS 顺序先舍入 BF16 再做 RoPE。KV 保留 FP32 归一化值，写 584 B/token 的 V4 SWA 页，分别向 NoPE FP8 数据、RoPE BF16 尾部和 UE8M0 scale 写入。负 slot 保留原页。
- `SGLANG_HCU_DSV41_COMPACT_TOPK=1` 在 DAS `LightopCandidateIndexer.select_decode` 接入 K2i；沿用八槽紧凑候选块，Top512 在并列时优先较小逻辑 ID。
- `SGLANG_HCU_DSV41_FUSED_GATE=1` 在 DAS `forward_gate` 和 `TopK.forward` 间传递同一轮 routing 结果。融合使用 FP32 gate logits，并在原 TopK 调用处记录路由统计。
- `SGLANG_HCU_DSV41_MHC_POST_NORM=1` 在 DAS `_post_fusion` 接入 K2 mHC。该路径消费已归约的张量。

这些开关可单独对照。Triton GEMM 和 DAS 后端完整保留，配置或 ABI 超出候选支持范围时仍使用原调用。
