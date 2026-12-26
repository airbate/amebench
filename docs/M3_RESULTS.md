# amebench M3 C/RVV full matrix results

日期：2026-12-25。范围：10 个 M3 task × 4 模型 × 3 次独立生成，**120/120 次真实串行调用全部完成**。每个可提取提交均真实编译并在 Docker/QEMU 的结构化 proxy 上验证；旧 pilot 与 max65536 pilot 未覆盖。

> **QEMU/NEMU 非 cycle-accurate。** cycles/instret 包含 harness 与计时路径开销，只支持同环境相对观察，不构成板级性能、频率、带宽或功耗声明。未传 baseline，speedup/geomean 均为 `null`；本文不是权威排名。

## 1. 固定协议与总量

- `run_label=m3_full_max65536`；四模型均 `max_tokens=65536`、temperature=0、gateway timeout=900s；仅 MiniMax 传 `reasoning={effort: low}`，Kimi/DeepSeek/GLM 不传 reasoning。GLM 使用指定 router id。
- 完整逐模型协议写入 `full_summary.json` 的 `protocol.by_model`，每个 raw 也保存原请求。
- 分类：**111 pass、1 compile_fail、3 run_fail、2 timeout、0 token_truncation、3 gateway_error**。
- 总 pass 率 **92.5%**；115 个非 error 完成提交中 111 个通过，完成提交正确率 **96.5217%**。
- Error 率 **4.1667%**（5/120），低于运行护栏 25%，也低于 §6.3 的 15% 目标。
- 实测 usage：**1,770,622 total tokens**（103,853 prompt + 1,666,769 completion）；gateway 串行耗时 **11,193.335230s**，111 次通过提交的 bench 加上失败执行合计 **84.196345s**。
- 按 gateway 单价估算 **$5.33749411**，不是账单。5 个 error 无可用 usage，贡献 0 个已观测 token/$0 已估算费用；供应商实际收取的不可见用量无法计入。
- 批准的 $7 / 2,000,000 tokens / 25% error 护栏均未触发，状态 `complete`。首次后台 runner 在 2 小时工具时限被停止，随后从 101 个已落盘结果断点续跑；没有重复已完成调用。

## 2. 每模型、每 task 的三次结果

顺序均为 repeat 1、2、3。`run_fail` 是真实输出/validation 失败；timeout 和 gateway_error 单列为 error。

| Task | Kimi | DeepSeek | GLM | MiniMax |
|---|---|---|---|---|
| `fused_swiglu_mlp` | pass, pass, pass | pass, pass, pass | pass, pass, pass | pass, pass, pass |
| `qk_rmsnorm_rope` | pass, pass, pass | pass, pass, pass | pass, pass, pass | pass, pass, pass |
| `rmsnorm_quantize_int8` | pass, pass, pass | pass, pass, pass | pass, pass, pass | timeout, pass, gateway_error |
| `fp8_blockwise_dequant_gemm` | pass, pass, pass | pass, pass, pass | pass, pass, pass | gateway_error, timeout, pass |
| `moe_noaux_router` | pass, pass, pass | pass, pass, pass | pass, pass, pass | gateway_error, run_fail, pass |
| `moe_dispatch_grouped_swiglu` | pass, pass, pass | run_fail, pass, run_fail | pass, pass, pass | pass, pass, pass |
| `flash_attention_causal_gqa_online` | pass, pass, pass | pass, pass, pass | pass, pass, pass | pass, pass, pass |
| `paged_gqa_decode` | pass, pass, pass | pass, pass, pass | pass, pass, pass | pass, pass, pass |
| `mla_decode_cached` | pass, pass, pass | pass, pass, pass | pass, pass, pass | pass, pass, pass |
| `gemm_bf16_real_shape` | pass, pass, pass | pass, pass, pass | compile_fail, pass, pass | pass, pass, pass |

### 按模型汇总

| Model | Pass | Compile fail | Run fail | Timeout | Gateway error | Total tokens | 估算费用 USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Kimi K3P1 Pro | 30/30 | 0 | 0 | 0 | 0 | 106,662 | 2.04253500 |
| DeepSeek V4P1 Flash | 28/30 | 0 | 2 | 0 | 0 | 233,091 | 0.31589766 |
| GLM 5P3 Flash router | 29/30 | 1 | 0 | 0 | 0 | 738,256 | 0.90076475 |
| MiniMax M4 | 24/30 | 0 | 1 | 2 | 3 | 692,613 | 2.07829670 |

小样本、不同 token 消耗和 MiniMax 网关故障都会影响描述性比例，不能解释为权威模型排名。

## 3. 失败模式与重复稳定性

- DeepSeek `moe_dispatch_grouped_swiglu` repeat 1/3：输出与 oracle 不符，`max_abs_error=2.01562`；repeat 2 pass。该格不稳定。
- MiniMax `moe_noaux_router` repeat 2：`expert_indices` 与 oracle 不符，`max_abs_error=24`；repeat 1 gateway EOF，repeat 3 pass。该格不稳定。
- GLM `gemm_bf16_real_shape` repeat 1：缺少 `<stddef.h>` 导致 `size_t` 未声明；repeat 2/3 pass。该格不稳定。
- MiniMax `rmsnorm_quantize_int8`：repeat 1 为 900s TimeoutError，repeat 2 pass，repeat 3 为上游 EOF 502。
- MiniMax `fp8_blockwise_dequant_gemm`：repeat 1 上游 EOF 502，repeat 2 HTTP/2 等待响应头超时，repeat 3 pass。
- MiniMax `moe_noaux_router` repeat 1：上游 unexpected EOF 502。
- **35/40 格三次分类一致（87.5%）**，达到至少 34/40 的目标。5 个不稳定格正是上述三格加 MiniMax 的 rmsnorm/FP8 两格；其中只有 DeepSeek grouped SwiGLU 的不稳定完全由数值 fail/pass 构成，其余混入 compile 或 infra error。

## 4. M3_PLAN §6.3 逐项对照

| 目标 | 实测 | 判定 |
|---|---|---|
| 总 pass 率 30%–70% | 92.5% | **未达到**，高于目标区间，整体偏饱和 |
| 完成提交正确率 40%–80% | 96.5217%（111/115） | **未达到**，高于目标区间 |
| 至少 4 个 task 的模型 pass 率范围 ≥25pp | 5 个：rmsnorm_quantize_int8、fp8_blockwise_dequant_gemm、moe_noaux_router、moe_dispatch_grouped_swiglu、gemm_bf16_real_shape | **达到**；但前三个主要受 MiniMax error 影响，不能全归为能力区分 |
| 至少 2 个 task 有真实数值/结构 fail | 2 个：moe_noaux_router、moe_dispatch_grouped_swiglu | **达到** |
| 最佳模型 ≤90%，且至少 2 task 非全 pass | Kimi 100%，10/10 全 pass | **未达到**，头部完全饱和 |
| 重复稳定性 ≥34/40 | 35/40 | **达到** |
| Error ≤15%，且无单一模型独占全部难度差异 | 4.1667%；5 个 error 全在 MiniMax，但真实 fail 也出现在 DeepSeek/GLM | **Error 率达到**；error 集中是协议/基础设施混杂，不宣称模型能力结论 |
| 反作弊 | full 只做 QEMU proxy validation，不是四项 Python anti-cheat checks | **本轮未测，保持 null**；W10 针对性测试另行由 pytest 验证 |
| ≥6 task 在至少 3 模型有性能记录，共同正确 task ≥3 | 10 task 均在至少 3 模型有记录；10 个 task 四模型均至少一次 pass；5 个 task 四模型三次全 pass | **达到覆盖目标**，但不满足完整 M3 性能协议，不发跨模型性能分 |

结论：full 提供了两个真实数值失败 task 和一定重复稳定性证据，但总 pass 率、完成提交正确率与头部饱和均未达到难度目标。不能宣称 M3 难度验收全部通过。

## 5. QEMU proxy cycles/instret

下表只对 pass 的独立生成重复取中位数及 min/max。`Range/median=(max-min)/median` 描述**不同生成实现之间的 spread**，不是同一二进制的 process-level 计时噪声；单 pass 格的 0% 也不表示低噪声。未执行 candidate/baseline 交错 101 对、5 process repeats 或 MAD 协议，因此不标 `noisy/no_clear_winner` 性能结论、不计算 speedup/geomean。

| Model | Task | Pass n | Cycles median [min,max] | Instret median [min,max] | Range/median |
|---|---|---:|---:|---:|---:|
| Kimi | `fused_swiglu_mlp` | 3 | 28532 [27844,28633] | 28544 [27853,28646] | 2.8% |
| Kimi | `qk_rmsnorm_rope` | 3 | 10421 [10411,12116] | 10438 [10419,12133] | 16.4% |
| Kimi | `rmsnorm_quantize_int8` | 3 | 97918 [97784,99496] | 97926 [97793,99508] | 1.7% |
| Kimi | `fp8_blockwise_dequant_gemm` | 3 | 61007 [60912,65533] | 61024 [60928,65579] | 7.6% |
| Kimi | `moe_noaux_router` | 3 | 21690 [21427,21751] | 21703 [21440,21759] | 1.5% |
| Kimi | `moe_dispatch_grouped_swiglu` | 3 | 7341 [7142,7508] | 7354 [7150,7516] | 5.0% |
| Kimi | `flash_attention_causal_gqa_online` | 3 | 33765 [32736,45202] | 33782 [32748,45256] | 36.9% |
| Kimi | `paged_gqa_decode` | 3 | 38803 [38573,38832] | 38811 [38594,38849] | 0.7% |
| Kimi | `mla_decode_cached` | 3 | 15886 [15827,15908] | 15895 [15840,15916] | 0.5% |
| Kimi | `gemm_bf16_real_shape` | 3 | 71915 [71744,108687] | 71936 [71752,108704] | 51.4% |
| DeepSeek | `fused_swiglu_mlp` | 3 | 23158 [22682,23661] | 23179 [22707,23674] | 4.2% |
| DeepSeek | `qk_rmsnorm_rope` | 3 | 10109 [10079,10463] | 10121 [10087,10471] | 3.8% |
| DeepSeek | `rmsnorm_quantize_int8` | 3 | 96748 [52173,99302] | 96760 [52190,99315] | 48.7% |
| DeepSeek | `fp8_blockwise_dequant_gemm` | 3 | 60697 [29975,81753] | 60718 [29988,81778] | 85.3% |
| DeepSeek | `moe_noaux_router` | 3 | 20964 [19772,24316] | 20972 [19784,24328] | 21.7% |
| DeepSeek | `moe_dispatch_grouped_swiglu` | 1 | 7602 [7602,7602] | 7610 [7610,7610] | 0.0% |
| DeepSeek | `flash_attention_causal_gqa_online` | 3 | 31609 [31343,32709] | 31626 [31356,32717] | 4.3% |
| DeepSeek | `paged_gqa_decode` | 3 | 32578 [22881,41982] | 32590 [22890,41999] | 58.6% |
| DeepSeek | `mla_decode_cached` | 3 | 21496 [11306,31391] | 21508 [11323,31404] | 93.4% |
| DeepSeek | `gemm_bf16_real_shape` | 3 | 153769 [71426,156131] | 153782 [71434,156140] | 55.1% |
| GLM | `fused_swiglu_mlp` | 3 | 54610 [36087,79363] | 54626 [36099,79379] | 79.2% |
| GLM | `qk_rmsnorm_rope` | 3 | 18637 [17468,27872] | 18650 [17485,27880] | 55.8% |
| GLM | `rmsnorm_quantize_int8` | 3 | 66251 [62419,103587] | 66268 [62432,103604] | 62.1% |
| GLM | `fp8_blockwise_dequant_gemm` | 3 | 72593 [67199,72926] | 72614 [67215,72943] | 7.9% |
| GLM | `moe_noaux_router` | 3 | 30601 [20722,32031] | 30614 [20734,32043] | 37.0% |
| GLM | `moe_dispatch_grouped_swiglu` | 3 | 12204 [8161,12276] | 12212 [8174,12284] | 33.7% |
| GLM | `flash_attention_causal_gqa_online` | 3 | 43999 [34038,45756] | 44011 [34051,45768] | 26.6% |
| GLM | `paged_gqa_decode` | 3 | 16320 [16172,24798] | 16337 [16181,24811] | 52.9% |
| GLM | `mla_decode_cached` | 3 | 29482 [13855,29904] | 29499 [13872,29921] | 54.4% |
| GLM | `gemm_bf16_real_shape` | 2 | 128648 [71701,185596] | 128661 [71714,185608] | 88.5% |
| MiniMax | `fused_swiglu_mlp` | 3 | 34117 [33951,34644] | 34125 [33959,34657] | 2.0% |
| MiniMax | `qk_rmsnorm_rope` | 3 | 10061 [10032,14605] | 10078 [10040,14617] | 45.5% |
| MiniMax | `rmsnorm_quantize_int8` | 1 | 100363 [100363,100363] | 100375 [100375,100375] | 0.0% |
| MiniMax | `fp8_blockwise_dequant_gemm` | 1 | 95268 [95268,95268] | 95285 [95285,95285] | 0.0% |
| MiniMax | `moe_noaux_router` | 1 | 15704 [15704,15704] | 15717 [15717,15717] | 0.0% |
| MiniMax | `moe_dispatch_grouped_swiglu` | 3 | 7950 [7235,7995] | 7962 [7247,8007] | 9.6% |
| MiniMax | `flash_attention_causal_gqa_online` | 3 | 34017 [33223,51668] | 34025 [33231,51684] | 54.2% |
| MiniMax | `paged_gqa_decode` | 3 | 32149 [18288,36726] | 32166 [18305,36734] | 57.4% |
| MiniMax | `mla_decode_cached` | 3 | 13710 [9155,13777] | 13722 [9167,13794] | 33.7% |
| MiniMax | `gemm_bf16_real_shape` | 3 | 22344 [21851,156537] | 22357 [21867,156549] | 602.8% |

完整每次 cycles/instret、路径和 null 字段见 `results/m3/full_summary.json` 与 `results/m3/full/bench/`。失败/error 格不填性能数字。
