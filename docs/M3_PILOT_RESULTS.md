# amebench M3 C/RVV evaluation pilot results

日期：2026-12-23。范围：4 个代表 task × 4 模型 × 1 次，合计 16 次真实串行网关调用；每次可提取的提交均在 Docker/QEMU 中执行结构化 proxy。**未运行 full 120，未自动重试，未修改 token/reasoning 参数。**

> **QEMU/NEMU 非 cycle-accurate。** 下文 cycles/instret 来自每个通过格的一次真实 `bench --proxy`，包含 harness 与计时路径开销，只支持同环境相对观察，不是完整 M3 性能协议，不构成板级性能或权威排名。未传 baseline，因此 speedup 全部为 `null`。

## 1. 结论与护栏

- 分类：**9 pass、0 compile_fail、0 run_fail、0 timeout、7 token_truncation、0 gateway_error**。
- 总 pass 率 **56.25%**；9 份完成并执行的提交全部通过，完成提交正确率 **100%**。本轮没有真实数值/结构 fail，不能据此宣称达到 M3 的非 error 难度区分目标。
- 7 个 error 都是网关 HTTP 502 空响应，响应正文明确说明 completion token 限额被 reasoning 耗尽。它们归为 `token_truncation`，不是数值 fail；没有 usage 的响应在表中保持 0 个已观测 token 和 $0 已估算费用，但实际供应商用量/费用不可见。
- 实测 usage 合计 **83,568 tokens**（8,135 prompt + 75,433 completion），网关串行耗时 **807.546918s**，9 次 Docker bench 合计 **5.788509s**；按网关单价估算 **$0.447333175**，不是账单。
- Full 120 线性预测：**626,760 tokens、$3.3549988125**；pilot + full 136 次合计预测 **710,328 tokens、$3.8023319875**。预测基于 4 task × 1 repeat 到 10 task × 3 repeat 的 7.5 倍缩放，不是报价，且无法补上无 usage 响应的隐藏用量。
- **error 率 43.75% > 25%，触发暂停护栏。** 虽然费用和 token 预测低于限额，仍不启动 full。需要主人决定是否调整协议、缩减矩阵或先做单独的基础设施重试。

## 2. 每格真实结果

`—` 表示未运行/未测量。token=0 和 cost=$0 仅表示失败响应没有可用 usage，不证明供应商实际为零。

| Model | Task | Category | Tokens | Est. cost USD | Gateway s | Cycles | Instret | Max abs error |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Kimi K3P1 Pro | `fused_swiglu_mlp` | pass | 2485 | 0.045425000 | 6.35 | 18380 | 18388 | 3.814697265625e-06 |
| Kimi K3P1 Pro | `moe_noaux_router` | pass | 5282 | 0.113590000 | 16.02 | 25192 | 25196 | 0.0 |
| Kimi K3P1 Pro | `flash_attention_causal_gqa_online` | pass | 2744 | 0.050580000 | 4.66 | 26442 | 26459 | 1.4901161193847656e-07 |
| Kimi K3P1 Pro | `paged_gqa_decode` | pass | 3126 | 0.059090000 | 10.79 | 29427 | 29440 | 1.1920928955078125e-07 |
| DeepSeek V4P1 Flash | `fused_swiglu_mlp` | pass | 6221 | 0.008413500 | 7.01 | 28814 | 28831 | 3.814697265625e-06 |
| DeepSeek V4P1 Flash | `moe_noaux_router` | token_truncation | 0 | 0.000000000 | 7.87 | — | — | — |
| DeepSeek V4P1 Flash | `flash_attention_causal_gqa_online` | pass | 6393 | 0.008593875 | 5.85 | 28977 | 28990 | 1.4901161193847656e-07 |
| DeepSeek V4P1 Flash | `paged_gqa_decode` | pass | 6654 | 0.008932500 | 5.57 | 25529 | 25542 | 1.1920928955078125e-07 |
| GLM 5P3 Flash (router) | `fused_swiglu_mlp` | token_truncation | 0 | 0.000000000 | 17.54 | — | — | — |
| GLM 5P3 Flash (router) | `moe_noaux_router` | token_truncation | 0 | 0.000000000 | 11.42 | — | — | — |
| GLM 5P3 Flash (router) | `flash_attention_causal_gqa_online` | token_truncation | 0 | 0.000000000 | 11.31 | — | — | — |
| GLM 5P3 Flash (router) | `paged_gqa_decode` | token_truncation | 0 | 0.000000000 | 12.21 | — | — | — |
| MiniMax M4 | `fused_swiglu_mlp` | pass | 26184 | 0.079082000 | 162.73 | 22342 | 22355 | 3.814697265625e-06 |
| MiniMax M4 | `moe_noaux_router` | token_truncation | 0 | 0.000000000 | 193.28 | — | — | — |
| MiniMax M4 | `flash_attention_causal_gqa_online` | pass | 24479 | 0.073626300 | 144.60 | 29411 | 29427 | 2.384185791015625e-07 |
| MiniMax M4 | `paged_gqa_decode` | token_truncation | 0 | 0.000000000 | 190.33 | — | — | — |

### 按模型汇总

| Model | pass | token_truncation | 已观测 total tokens | 估算费用 USD |
|---|---:|---:|---:|---:|
| Kimi K3P1 Pro | 4/4 | 0 | 13,637 | 0.268685000 |
| DeepSeek V4P1 Flash | 3/4 | 1 | 19,268 | 0.025939875 |
| GLM 5P3 Flash (router) | 0/4 | 4 | 0（无 usage） | 0（不可见部分未计） |
| MiniMax M4 | 2/4 | 2 | 50,663 | 0.152708300 |

这些比例受 token 耗尽严重影响，不能解释为模型算子能力排名。

## 3. 失败模式

所有 7 个失败格具有相同结构：HTTP 502，`response_text` 为 Fireworks Nexus `api_error`，说明空回复且全部输出用于 reasoning、在请求长度处截断。GLM 四格和 DeepSeek 一格的请求上限为 8192；MiniMax 两格为 32768、reasoning low。原始正文完整保存在对应 `results/m3/pilot/raw/*.json`。

- `moe_noaux_router` 最严重：仅 Kimi 通过，DeepSeek/GLM/MiniMax 均为 token truncation。
- `paged_gqa_decode`：Kimi/DeepSeek 通过，GLM/MiniMax token truncation。
- `fused_swiglu_mlp` 与 `flash_attention_causal_gqa_online`：Kimi/DeepSeek/MiniMax 通过，GLM token truncation。
- 没有编译失败、validation 失败或运行超时，因此本轮不能评价生成 C 代码的非 error 失败分布。

## 4. 建议

1. **保持 full 暂停。** 先解决协议与 token 预算混杂；不能把 43.75% error 当作任务难度。
2. 若主人批准重试，使用非破坏性 run label 保存新响应，保留本轮全部原始记录；任何 token/reasoning 调整都应成为明确的新协议版本，而不是中途静默修改。
3. 在扩大矩阵前，至少让 GLM router 产生可提取的 C 提交，并观察 error 是否降至护栏内；否则 full 会继续被基础设施/token 问题主导。
4. 本轮 9 个通过提交只跑了一个 proxy case，不等于四个 Python anti-cheat checks 或全部 hidden shapes 均通过。full 若恢复，应继续明确区分 proxy 正确性与完整性能协议。
