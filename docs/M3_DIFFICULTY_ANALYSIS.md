# M3-W9：M2 区分度与难度分析

日期：2026-12-23。数据唯一来源为 [`results/matrix/full_summary.json`](../results/matrix/full_summary.json)，协议和原始文件位置见 [`MATRIX_RESULTS.md`](MATRIX_RESULTS.md)。本文数字由该 JSON 的 240 条 `runs` 离线重算，没有发起新模型调用，也没有使用估算的算子通过率。

## 1. 口径与总体现状

- 矩阵为 20 task × 4 model × 3 repeats，共 240 次调用、80 个 `(model, task)` 格。
- 总结局为 **217 pass / 0 fail / 0 reward_hack / 23 error**。整体 pass 率为 217/240 = **90.4167%**，error 率为 **9.5833%**。
- 模型 pass 数分别为 Kimi 60/60、DeepSeek 60/60、GLM 52/60、MiniMax 45/60。
- 70/80 格三次 verdict 完全一致；67 格为 PPP，3 格为 EEE，10 格为 pass/error 混合。
- 共记录 934,394 total tokens，其中 prompt 98,630、completion 835,764；估算费用 $3.69208878，不是供应商账单。
- 22 个失败响应没有可解析 usage，其 token 和费用不可见。下文 token 均值、中位数和范围只在 `total_tokens > 0` 的 218 次调用上计算；task 总量仍是全部已观察 token 之和，不能当作完整供应商消耗。
- `P/E` 分别表示 pass/error，按 repeat 1/2/3 排列。`完成提交通过率` 的分母为 pass + fail + reward_hack，不含 error。

**核心结论：所有 217 份成功提取并进入 check 的提交均为 pass，20 个任务的完成提交通过率全是 100%。因此 M2 没有任何数值正确性或反作弊层面的 task 区分度。** 下文所称“有区分度”仅指生成完成率/协议完成率，不能解释为某模型不会某个算子。

## 2. 逐 task 真实统计

| Task | Kimi | DeepSeek | GLM | MiniMax | Pass / 12 | 完成提交通过率 | Error | 稳定格 | Total tokens | 均值¹ | 中位数¹ | 范围¹ | 难度判断 |
|---|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| vec_add | PPP | PPP | PPP | PPP | 12 (100%) | 12/12 | 0 | 4/4 | 43,214 | 3,601.2 | 1,322.0 | 725–11,431 | 四模型饱和；基础向量加法无区分度 |
| sigmoid | PPP | PPP | PPP | EPP | 11 (91.7%) | 11/11 | 1 | 3/4 | 20,714 | 1,883.1 | 1,510.0 | 954–3,530 | 仅 MiniMax 一次耗尽；数值上仍饱和 |
| silu | PPP | PPP | PPP | PPE | 11 (91.7%) | 11/11 | 1 | 3/4 | 32,687 | 2,971.5 | 2,107.0 | 1,290–9,230 | 仅一次生成错误；激活本身无区分度 |
| softmax | PPP | PPP | PPP | PPP | 12 (100%) | 12/12 | 0 | 4/4 | 55,891 | 4,657.6 | 2,114.0 | 840–13,314 | 稳定 softmax 已饱和；需 mask、长序列和在线归约加难 |
| rms_norm | PPP | PPP | PPP | PPP | 12 (100%) | 12/12 | 0 | 4/4 | 54,375 | 4,531.2 | 1,680.0 | 1,081–19,952 | 单独 RMSNorm 饱和；MiniMax token 很高但仍全过 |
| matmul_bf16 | PPP | PPP | PPP | PPP | 12 (100%) | 12/12 | 0 | 4/4 | 56,543 | 4,711.9 | 2,228.0 | 1,321–13,356 | 小矩阵 BF16 转 FP32 语义饱和；未测真实大 shape |
| group_gemm | PPP | PPP | PPP | PPP | 12 (100%) | 12/12 | 0 | 4/4 | 39,299 | 3,274.9 | 2,172.5 | 886–7,617 | 等长小组 GEMM 饱和；未覆盖路由和不均衡分组 |
| rope | PPP | PPP | EEE | EEE | 6 (50.0%) | 6/6 | 6 | 4/4 | 52,268 | 7,466.9 | 3,276.0 | 2,098–33,323 | 表面区分度最大，但 6 次全是 token 耗尽；不是 RoPE 数值失败 |
| flash_attention | PPP | PPP | PPP | EPE | 10 (83.3%) | 10/10 | 2 | 3/4 | 66,922 | 6,692.2 | 4,175.0 | 2,629–25,241 | token 总量全任务最高；仅 MiniMax 两次 error，算法检查未失败 |
| flash_mla | PPP | PPP | PEP | EEP | 9 (75.0%) | 9/9 | 3 | 2/4 | 37,451 | 4,161.2 | 2,551.0 | 1,521–12,829 | 有协议完成率差异和波动，但 9 份完成提交全过 |
| top_k | PPP | PPP | PPP | PPP | 12 (100%) | 12/12 | 0 | 4/4 | 37,964 | 3,163.7 | 1,646.0 | 1,047–11,156 | values-only、k=3 小任务饱和；未测 indices、tie 和完整路由 |
| vec_mul | PPP | PPP | EEE | EEP | 7 (58.3%) | 7/7 | 5 | 3/4 | 46,777 | 6,682.4 | 3,895.0 | 2,003–26,699 | 简单乘法却高 error，明确暴露推理预算瓶颈而非算子难度 |
| gemv_bf16 | PPP | PPP | PPP | EPP | 11 (91.7%) | 11/11 | 1 | 3/4 | 40,834 | 3,712.2 | 2,428.0 | 1,247–11,409 | 仅 MiniMax 一次 error；小 GEMV 数值饱和 |
| gemm_bf16 | PPP | PPP | PPP | PPP | 12 (100%) | 12/12 | 0 | 4/4 | 63,684 | 5,307.0 | 2,612.5 | 1,406–20,713 | token 总量第二高但全过；应转向大 shape、tile/tail 和性能 |
| mlp_gate_up_silu | PPP | PPP | PPP | PPP | 12 (100%) | 12/12 | 0 | 4/4 | 59,308 | 4,942.3 | 2,702.5 | 1,516–14,491 | gate/up+SiLU+mul 已饱和；缺 down projection 和真实融合约束 |
| moe_grouped_gemm | PPP | PPP | PPP | PPP | 12 (100%) | 12/12 | 0 | 4/4 | 55,626 | 4,635.5 | 2,200.0 | 1,161–19,506 | 可变分组仍未造成失败；缺 router、dispatch 和专家 SwiGLU 组合 |
| mla_q_projection | PPP | PPP | PPP | PPP | 12 (100%) | 12/12 | 0 | 4/4 | 55,586 | 4,632.2 | 3,196.5 | 1,036–14,472 | 单 projection 饱和；未覆盖完整 MLA cache/decode |
| mla_kv_compression | PPP | PPP | PPP | PPP | 12 (100%) | 12/12 | 0 | 4/4 | 38,751 | 3,229.2 | 2,722.5 | 976–7,656 | 单 projection 饱和；token 消耗相对低 |
| gqa_attention_decode | PPP | PPP | PEP | EPP | 10 (83.3%) | 10/10 | 2 | 2/4 | 42,853 | 4,285.3 | 2,684.0 | 2,079–7,569 | 有完成率差异，但 contiguous decode 的数值语义全过 |
| embedding_lookup | PPP | PPP | PPP | EPE | 10 (83.3%) | 10/10 | 2 | 3/4 | 33,647 | 3,364.7 | 2,219.5 | 1,312–12,821 | 两次 MiniMax error；小 gather 无数值区分度 |

¹ 均值、中位数、范围排除无 usage 的 0-token error；`rope` 有一次带 33,323 tokens 的 extraction error，所以其 usage 样本为 7，其余任务样本数见 JSON。所有 token 都是 prompt + completion，包含 reasoning token，不等于最终代码长度。

## 3. 哪些任务有区分度

### 3.1 数值正确性：没有

`fail=0`、`reward_hack=0`，且每个 task 的完成提交通过率都是 100%。即使 `rope` 的总 pass 率只有 50%，Kimi/DeepSeek 的 6 次完成提交也全部通过；`vec_mul` 同理为 7/7。不能用总 pass 率宣称它们考出了数值能力差异。

### 3.2 协议完成率：有限且受预算混杂

- **较强但纯 error 驱动**：`rope`（6 error）、`vec_mul`（5 error）。GLM 在两题均为 EEE，MiniMax 在 `rope` 也为 EEE；这主要反映 8192/32768 输出上限与 reasoning 行为。
- **中等且跨模型有差异**：`flash_mla`（3 error，2/4 稳定格）、`gqa_attention_decode`（2 error，2/4 稳定格）、`flash_attention`（2 error）。它们可作为 M3 加难方向，但现有结果仍不是数值失败证据。
- **弱信号**：`sigmoid`、`silu`、`gemv_bf16`、`embedding_lookup` 各只有 1–2 次 error，且集中于 MiniMax；不宜据此调整单题难度结论。
- **完全饱和**：其余 11 个任务均 12/12 pass、4/4 格稳定，对当前四模型没有完成率区分度。

## 4. Error 与重复稳定性

23 个 error 的构成与 W8 原始审计一致：

1. 21 次 HTTP 502 empty reply，原始网关信息指向输出全部用于 reasoning 并达到长度上限；GLM 8 次、MiniMax 13 次。
2. MiniMax `vec_mul` repeat 2 为 HTTP 200 但非有效 JSON，`finish_reason=length` 且 content 为空。
3. MiniMax `rope` repeat 3 在 32,768 completion tokens 截断，提取 Python 时语法错误；其中 reasoning 为 32,432 tokens。

10 个不稳定格全部是 pass/error 混合，没有 pass/fail 或数值结果漂移。`flash_mla` 与 `gqa_attention_decode` 各有两格不稳定，是最明显的重复性瓶颈；`rope` 虽 4/4 格稳定，但其中两模型是稳定地 error，不能视为稳定通过。

## 5. Token 消耗对 M3 的约束

- MiniMax 使用 505,738 tokens，占全矩阵 54.12%；其 5,608.089 秒 gateway 时间占总和 87.18%。成本与墙钟预算不能按四模型简单平均外推。
- `flash_attention` 总 token 最高（66,922），`gemm_bf16` 次之（63,684）；但两者完成提交仍全过，说明“写更多 reasoning”不等于“题更难”。
- `vec_mul` 是反例：操作极简单，却有 5 次 error 和 26,699 tokens 的单次成功调用。M3 若只增加 prompt 或代码长度，可能继续测到 reasoning 预算，而非算子能力。
- M3 应固定并公开各模型 token 上限，分别报告 `pass/fail/error`，同时给出完成提交通过率；不得为提高通过率而静默加大预算，也不得把 error 当数值 fail。

## 6. 对 M3 设计的直接要求

1. 增加真实组合语义，而不是把同一 elementwise 公式改名：完整 SwiGLU down projection、QK RMSNorm+RoPE、MoE 分组路由+dispatch、causal/paged decode。
2. 引入真实维度和 dtype 约束，但将 full-model CPU 正确性与 QEMU proxy 性能分开；大 shape 超时/OOM 保持未测，不推算结果。
3. 新任务必须能产生可解释的数值 fail：mask/cache 位置、tie 顺序、bias 与原始 score 混用、量化舍入/饱和、累加精度、tail 和空组都进入隐藏 case。
4. 性能只在全部正确性检查通过后测量；speedup 相对同输入、同环境的原创 scalar C baseline，保留 QEMU 非 cycle-accurate 声明。
5. 验收区分两种目标：真实正确性/性能区分度，以及可接受的 error 率和重复稳定性。仅靠更多 token 耗尽造成的“低通过率”不算 M3 加难成功。
