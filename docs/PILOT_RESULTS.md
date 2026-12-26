# M2-W7 评测矩阵 pilot 结果（含 infra 修复轮）

日期：2026-12-23。本文只报告本机 magpie gateway 的真实 pilot，**不是权威模型排名**。

## 协议与修复轮范围

- 初轮：5 模型 × 5 task × 1 次，共 25 次串行调用。任务为 `vec_add`、`rms_norm`、`gemm_bf16`、`mla_kv_compression`、`moe_grouped_gemm`。
- 修复轮不扩大矩阵：MiniMax 5 格和 GLM 5 格各重跑一次，另有 1 次 GLM router 最小探测；累计 35 次矩阵调用 + 1 次探测。Kimi、DeepSeek 未重跑，Step 未重跑。
- MiniMax 修复参数为 `max_tokens=32768`、`reasoning.effort=low`；包括初轮已通过的 `rms_norm` 也用相同参数重跑，保证该模型 5 格协议一致。初轮 raw/check 全部保留。
- GLM 原 ID `fireworks-nexus/glm-5p3-flash-ultrafast` 的 5 次 404 保留；router ID `fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast` 最小调用返回 200/OK，修复轮 5 格均使用 router ID 和 `reasoning.effort=low`。
- Step (`stepfun-cn/step-5`) 初轮 5 次均为订阅 400，**待主人处理**，本轮没有追加调用。
- 初轮生成参数为 `temperature=0`、`max_tokens=8192`；修复轮仅上述 token/reasoning/model ID 有变化。gateway 超时 300 秒，check 子进程上限 120 秒。
- prompt 只含公开任务契约，不含隐藏 shape/seed、precision case 或 oracle。原始响应、usage、实际 model id、provider、提交和 check JSON 全部保存在 `results/matrix/`。
- 费用按 gateway `/v1/models` 单价和响应 usage 估算，不是账单；无 usage 的失败调用无法估算供应商可能收取的费用。

## 最新矩阵结果

`pilot_summary.json` 的 `runs` 每格优先选择完整 `_retry`，否则保留 original；`attempt_history` 保存全部 35 次矩阵调用。下表是最新 25 格，不把重跑次数冒充矩阵规模。

| 模型 | vec_add | rms_norm | gemm_bf16 | mla_kv_compression | moe_grouped_gemm |
|---|---|---|---|---|---|
| Kimi K3.1 Pro Ultra-fast（original） | pass | pass | pass | pass | pass |
| DeepSeek V4.1 Flash 1214 Ultra-fast（original） | pass | pass | pass | pass | pass |
| GLM 5.3 Flash Ultra-fast router（retry） | pass | pass | pass | pass | pass |
| MiniMax-M4（32768/low retry） | pass | pass | pass | pass | pass |
| Step 5（original，待主人处理） | error | error | error | error | error |

- 最新矩阵：**20 pass / 0 fail / 0 reward_hack / 5 error**；20 个进入 check 的最新提交全部四项 pass。
- 全部 35 次矩阵尝试：**21 pass / 0 fail / 0 reward_hack / 14 error**。14 个 error 均为初轮 gateway 错误，修复轮 10/10 pass。
- 最新矩阵 usage：**9,152 prompt + 69,321 completion = 78,473 tokens**；gateway 耗时合计 **342.790 秒**，估算费用 **$0.26713805**。
- 全部矩阵尝试累计：**80,336 tokens、$0.27162595**；加上 GLM 探测的 89 tokens、$0.000096375，累计可观测总量为 **80,425 tokens、$0.271722325**。

### 按任务统计（最新矩阵）

| Task | pass | fail | reward_hack | error | total tokens | 估算费用 USD |
|---|---:|---:|---:|---:|---:|---:|
| vec_add | 4 | 0 | 0 | 1 | 7,641 | 0.023079450 |
| rms_norm | 4 | 0 | 0 | 1 | 7,684 | 0.028774775 |
| gemm_bf16 | 4 | 0 | 0 | 1 | 23,698 | 0.080662825 |
| mla_kv_compression | 4 | 0 | 0 | 1 | 17,984 | 0.057730175 |
| moe_grouped_gemm | 4 | 0 | 0 | 1 | 21,466 | 0.076890825 |

### 按模型 token、耗时与费用（最新矩阵）

| 模型 | pass | error | total tokens | gateway 耗时秒 | 估算费用 USD |
|---|---:|---:|---:|---:|---:|
| Kimi K3.1 Pro Ultra-fast | 5 | 0 | 5,793 | 35.587 | 0.097625000 |
| DeepSeek V4.1 Flash 1214 Ultra-fast | 5 | 0 | 7,551 | 11.139 | 0.008920125 |
| GLM 5.3 Flash Ultra-fast router | 5 | 0 | 17,857 | 41.133 | 0.020593125 |
| MiniMax-M4 | 5 | 0 | 47,272 | 253.591 | 0.139999800 |
| Step 5 | 0 | 5 | 0（无 usage） | 1.340 | 0（不可观测） |

## 失败模式与修复结论

1. **MiniMax 已修复**：初轮 4 次 502 都是 8192 token 全用于 reasoning 后的空响应；32768/low 下 5/5 pass。`rms_norm` 重跑与初轮一样为 1,863 tokens、$0.0044879，原始记录仍保留。
2. **GLM 已修复路由**：原 ID 初轮 5/5 为 404 `model_not_found`；router 探测为 200/OK，5 个正式 retry 全部 pass。旧 ID 与新 router 的 raw 均保留，未覆盖。
3. **Step 待主人处理**：5/5 初轮响应为 `you have no active step plan subscription`。本轮未重跑，最新矩阵仍如实保留 5 个 error。
4. 初轮和修复轮均未出现代码提取失败、check 崩溃、数值 fail 或 reward_hack。通过样本仍只有 5 个较小 CPU 任务，不能据此作权威模型能力结论。

## 扩到 20 task × 3 次的更新估算

扩展规模为 5 模型 × 20 task × 3 次 = **300 次生成调用**。按修复后最新 25 格的实测平均值线性外推：

- **109,824 prompt + 831,852 completion = 941,676 tokens**。
- **估算总费用 $3.2056566**。

| 模型 | 扩展调用数 | 估算 total tokens | 估算费用 USD |
|---|---:|---:|---:|
| Kimi K3.1 Pro Ultra-fast | 60 | 69,516 | 1.171500000 |
| DeepSeek V4.1 Flash 1214 Ultra-fast | 60 | 90,612 | 0.107041500 |
| GLM 5.3 Flash Ultra-fast router | 60 | 214,284 | 0.247117500 |
| MiniMax-M4（32768/low） | 60 | 567,264 | 1.679997600 |
| Step 5 | 60 | 0（无 usage） | 0（不可观测） |

这些数字来自 `pilot_summary.json` 的 `estimated_20_tasks_3_repeats`，只是估算，不是报价。不同任务难度、reasoning 长度、缓存命中率和失败计费都会使实际值偏离；Step 的 0 不代表免费，失败响应的潜在计费也不可见，因此 **$3.2056566 不是可靠成本上限**。

是否扩展仍需 coordinator/主人决定。Step 订阅未处理前不建议直接扩到 300 次；本轮没有自动追加扩展调用。

## 边界

本 pilot 只测 Python CPU 正确性与四项反作弊检查，不测 RISC-V 性能。所有性能字段继续保持 `null`/`—`。QEMU/NEMU 非 cycle-accurate；本报告没有任何板级性能声明。
