# M2-W8 扩展评测矩阵结果

日期：2026-12-23。本文报告本机 magpie gateway 上 **20 task × 4 模型 × 3 次独立调用** 的真实结果，共 240 次调用。它是 Python CPU 正确性与反作弊检查的重复矩阵，**不是权威模型排名，也不是 RISC-V 性能榜单**。Step 本轮未覆盖。

## 协议与数据

- 模型：Kimi K3.1 Pro Ultra-fast、DeepSeek V4.1 Flash 1214 Ultra-fast、GLM 5.3 Flash Ultra-fast router、MiniMax-M4。
- 任务：`TASK_EXPANSION_PLAN.md` 中标注为真实 workload 的 20 个任务；每个 `(model, task)` 独立调用 3 次，共 80 格、240 次调用。
- 所有调用严格串行，`temperature=0`，gateway 超时 300 秒，check 子进程上限 120 秒。
- Kimi/DeepSeek 使用 `max_tokens=8192`；GLM router 使用 `max_tokens=8192`、`reasoning.effort=low`；MiniMax 使用 `max_tokens=32768`、`reasoning.effort=low`。
- prompt 只含公开任务契约，不含隐藏 shape/seed、precision case 或 oracle。每次调用保存完整原始 HTTP 响应、请求、usage、耗时、单价、估算费用、提取提交和真实 check JSON。
- 费用按 gateway `/v1/models` 单价与响应 usage 估算，不是账单。22 个失败响应没有可解析 usage，其潜在供应商计费不可见，不能据此认为这些调用免费。
- 护栏为累计估算费用 `>$6` 或总 error 率 `>25%` 时暂停。本轮两项均未越线，**没有暂停事件**。

## 总体结果

| 指标 | 实测值 |
|---|---:|
| 完成调用 / 计划调用 | 240 / 240 |
| 完成格子 / 计划格子 | 80 / 80 |
| pass | 217（90.4167%） |
| fail | 0 |
| reward_hack | 0 |
| error | 23（9.5833%） |
| prompt tokens | 98,630 |
| completion tokens | 835,764 |
| total tokens | 934,394 |
| gateway 耗时合计 | 6,432.750 秒 |
| 端到端墙钟时间 | 6,472.122 秒 |
| 估算费用 | $3.69208878 |

217 个进入 check 的提交全部为 `pass`，四项检查均通过；没有任何数值 `fail` 或 `reward_hack`。全部性能字段保持未测量，未产生 cycles、instret 或 speedup。

## 按模型统计

| 模型 | pass | fail | reward_hack | error | pass 率 | error 率 | 三次 verdict 稳定格 | total tokens | gateway 秒 | 估算费用 USD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Kimi K3.1 Pro Ultra-fast | 60 | 0 | 0 | 0 | 100% | 0% | 20/20 | 98,113 | 216.424 | 1.796587000 |
| DeepSeek V4.1 Flash 1214 Ultra-fast | 60 | 0 | 0 | 0 | 100% | 0% | 20/20 | 122,657 | 168.013 | 0.154634655 |
| GLM 5.3 Flash Ultra-fast router | 52 | 0 | 0 | 8 | 86.6667% | 13.3333% | 18/20 | 207,886 | 440.224 | 0.242034625 |
| MiniMax-M4（32768/low） | 45 | 0 | 0 | 15 | 75% | 25% | 12/20 | 505,738 | 5,608.089 | 1.498832500 |
| **合计** | **217** | **0** | **0** | **23** | **90.4167%** | **9.5833%** | **70/80** | **934,394** | **6,432.750** | **3.692088780** |

MiniMax 的单模型 error 率恰好为 25%，没有超过护栏要求的 `>25%`；总矩阵 error 率为 9.5833%。

## 三次重复的一致性

一致性定义为同一模型、同一 task 的 repeat 1/2/3 三个 verdict 完全相同：

- **67 格为 pass/pass/pass**。
- **3 格为 error/error/error**：GLM `rope`、GLM `vec_mul`、MiniMax `rope`。
- **10 格为混合 verdict**，全部混合的是 pass 与 error，没有 fail 或 reward_hack。
- 因而 70/80 格 verdict 稳定，10/80 格不稳定。这里的波动来自生成/网关和 token 预算耗尽，不是已通过的数值检查发生波动。

混合格明细：

| 模型 | Task | repeat 1 / 2 / 3 |
|---|---|---|
| GLM | flash_mla | pass / error / pass |
| GLM | gqa_attention_decode | pass / error / pass |
| MiniMax | sigmoid | error / pass / pass |
| MiniMax | silu | pass / pass / error |
| MiniMax | flash_attention | error / pass / error |
| MiniMax | flash_mla | error / error / pass |
| MiniMax | vec_mul | error / error / pass |
| MiniMax | gemv_bf16 | error / pass / pass |
| MiniMax | gqa_attention_decode | error / pass / pass |
| MiniMax | embedding_lookup | error / pass / error |

## 按任务统计

所有任务均执行 12 次调用（4 模型 × 3 次）。全矩阵 fail 和 reward_hack 都为 0。

| Task | pass | error | total tokens | 估算费用 USD |
|---|---:|---:|---:|---:|
| vec_add | 12 | 0 | 43,214 | 0.125418650 |
| sigmoid | 11 | 1 | 20,714 | 0.103709705 |
| silu | 11 | 1 | 32,687 | 0.123581400 |
| softmax | 12 | 0 | 55,891 | 0.203264630 |
| rms_norm | 12 | 0 | 54,375 | 0.184164775 |
| matmul_bf16 | 12 | 0 | 56,543 | 0.184909705 |
| group_gemm | 12 | 0 | 39,299 | 0.148761050 |
| rope | 6 | 6 | 52,268 | 0.242454050 |
| flash_attention | 10 | 2 | 66,922 | 0.390060750 |
| flash_mla | 9 | 3 | 37,451 | 0.141747800 |
| top_k | 12 | 0 | 37,964 | 0.155388270 |
| vec_mul | 7 | 5 | 46,777 | 0.220520625 |
| gemv_bf16 | 11 | 1 | 40,834 | 0.135716545 |
| gemm_bf16 | 12 | 0 | 63,684 | 0.213358075 |
| mlp_gate_up_silu | 12 | 0 | 59,308 | 0.253160000 |
| moe_grouped_gemm | 12 | 0 | 55,626 | 0.207594975 |
| mla_q_projection | 12 | 0 | 55,586 | 0.186493300 |
| mla_kv_compression | 12 | 0 | 38,751 | 0.112962125 |
| gqa_attention_decode | 10 | 2 | 42,853 | 0.232579100 |
| embedding_lookup | 10 | 2 | 33,647 | 0.126243250 |

## 失败模式分析

23 个 error 全部与 completion token 上限耗尽有关，未发现数值错误或反作弊命中：

1. **21 次 HTTP 502 empty reply**：gateway 明确返回“整个输出用于 reasoning，达到请求长度上限”。GLM 8 次发生在 8192 上限，MiniMax 13 次发生在 32768 上限。
2. **1 次 HTTP 200 但响应不是有效 JSON**：MiniMax `vec_mul` repeat 2；原始响应显示 `finish_reason=length`、空 `content`，reasoning 未结束。原始文本完整保留，未猜测 usage 或费用。
3. **1 次 Python 提取语法错误**：MiniMax `rope` repeat 3 在 32768 completion tokens 处截断，usage 中有 32,432 reasoning tokens，代码在条件表达式中间结束。

GLM 的 `rope` 和 `vec_mul` 三次均在 8192 上限耗尽；MiniMax 的 `rope` 三次也全部耗尽。这说明当前协议对这些模型/任务组合存在明显的输出预算瓶颈，但不能把该 infra/生成失败解释为算子数值能力失败。未通过提高预算重跑来替换本轮结果。

## 成本与外推对比

W7 最新外推为 941,676 tokens、$3.2056566；本轮实测为 934,394 tokens、$3.69208878。token 总量比外推低约 0.77%，估算费用高约 15.17%，主要受各模型实际输出长度和价格结构影响。实测费用低于 $6 护栏，未暂停。无 usage 失败的潜在费用仍不可见，因此该金额不是供应商账单或严格成本上限。

## 数据位置与边界

- 汇总：`results/matrix/full_summary.json`。
- 原始响应：`results/matrix/raw/<model>/<task>/repeat_<n>.json`。
- check：`results/matrix/full_checks/<model>/<task>/repeat_<n>_check.json`。
- 提交：`results/matrix/submissions/full/<model>/<task>/repeat_<n>.py`。
- 榜单：`leaderboard/README.md`、`leaderboard/results.json`，由 CLI 重新生成，含 240 条 W8 记录。
- W7 pilot 的 raw/check/summary 未覆盖；Step 未覆盖。

本轮只测 Python CPU 正确性，未运行 RISC-V 性能测试。QEMU/NEMU 非 cycle-accurate；即使后续有 counter 数据，也只支持同环境相对比较，不支持板级性能声明。
