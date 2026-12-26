# M3 任务实现状态（W10a）

日期：2026-12-23。范围仅为 Python 侧任务契约、原创 NumPy oracle、确定性输入、诚实 Python 参考实现和反作弊测试。**10/10 个候选任务均已落地，0 个 deferred。** C/RVV baseline 与 QEMU harness 属于 W10b，本表不表示它们已经完成。

| ID | Task | Python 契约/oracle | 公开参考 | 隐藏 case | 定向错误实现 | Full / proxy 状态 |
|---|---|---|---|---:|---|---|
| C1 | `fused_swiglu_mlp` | implemented | implemented | 4 + precision | 漏 down projection 被抓 | 均未运行；full 资源受限 |
| C2 | `qk_rmsnorm_rope` | implemented | implemented | 4 + precision | Q/K norm 权重混用被抓 | 均未运行 |
| C3 | `rmsnorm_quantize_int8` | implemented | implemented | 5 + precision | ties-away 替代 RNE 被抓 | 均未运行 |
| C4 | `fp8_blockwise_dequant_gemm` | implemented | implemented | 4 + precision | 丢弃 FP8 subnormal 被抓 | 均未运行；full 资源受限 |
| C5 | `moe_noaux_router` | implemented | implemented | 5 + precision | 用 biased score 做权重被抓 | 均未运行 |
| C6 | `moe_dispatch_grouped_swiglu` | implemented | implemented | 4 + precision | 路由权重平方被抓 | 均未运行；full 资源受限 |
| C7 | `flash_attention_causal_gqa_online` | implemented | implemented | 4 + precision | 读取未来 token 被抓 | 均未运行 |
| C8 | `paged_gqa_decode` | implemented | implemented | 4 + precision | 忽略 block table 被抓 | 均未运行 |
| C9 | `mla_decode_cached` | implemented | implemented | 4 + precision | 固定 1/sqrt(128) scale 被抓 | 均未运行 |
| C10 | `gemm_bf16_real_shape` | implemented | implemented | 4 + precision | 丢弃 K 尾块被抓 | 均未运行；full 资源受限 |

## 契约与资源说明

- 所有任务均为 `track: general`，隐藏 shape 不是固定 shape 特化轨道。
- 每个 YAML 的 `precision_lock` 明确输入、中间/累加和输出 dtype；`tolerance_basis` 记录容差依据。整数 indices/quantized 输出要求精确一致。
- `full_model_shape` 与 `qemu_proxy_shape` 分列。W10a 只运行小 shape CPU 正确性；未运行 full shape 或 QEMU，不生成 cycles、speedup 或板级声明。
- C4 使用 E4M3FN 软件解码，合法输入排除 NaN 编码；C7 的 causal 行至少有 diagonal，不允许全 mask 行；C8/C9 的 Q/K 均已预先应用 RoPE。
- C2/C3/C5 需要多输出。`verify.py` 做了向后兼容的逐输出协议扩展，旧任务测试保持通过；C ABI 多输出支持留给 W10b。
- 来源、固定 commit、license、访问日期和用途见 `data/sources.yaml`。所有 oracle 和 examples 均为本项目原创，没有复制外部 kernel。
