# amebench M3 C/RVV pilot（max_tokens=65536 重跑）结果

日期：2026-12-24。范围：4 个代表 task × 4 模型 × 1 次，合计 16 次真实串行网关调用；每次提交均在 Docker/QEMU 中执行结构化 proxy。**这是第一次 pilot（`m3_pilot`，8192/32768）的新协议重跑，旧 raw 全部保留；full 120 未启动。**

> **QEMU/NEMU 非 cycle-accurate。** 下文 cycles/instret 来自每个通过格的一次真实 `bench --proxy`，包含 harness 与计时路径开销，只支持同环境相对观察，不是完整 M3 性能协议，不构成板级性能或权威排名。未传 baseline，因此 speedup 全部为 `null`。

## 1. 协议变化（唯一变量：max_tokens）

| 项 | 第一次 pilot `m3_pilot` | 本次 `m3_pilot_max65536` |
|---|---|---|
| Kimi K3P1 Pro | max_tokens 8192 | **65536** |
| DeepSeek V4P1 Flash | max_tokens 8192 | **65536** |
| GLM 5P3 Flash (router) | max_tokens 8192 | **65536** |
| MiniMax M4 | max_tokens 32768 + reasoning low | **65536** + reasoning low |
| temperature | 0 | 0 |
| 请求超时 | 300s | 900s |
| 输出目录 | `results/m3/pilot/` | `results/m3/pilot_max65536/` |

- 没有选 32768：MiniMax 第一次 pilot 本来就是 32768 仍被 reasoning 吃光 2/4，统一到 32768 对它没有变化；因此统一提到 65536。
- reasoning 参数不变（MiniMax 仍为 `low`），只有 max_tokens 变化；协议写入 `pilot_summary.json` 的 `protocol.by_model`，每个 raw 的 `run_label` 为 `m3_pilot_max65536`。
- 运行命令：

```bash
python3 tools/eval_matrix_m3.py --max-tokens 65536 --timeout 900 \
  --output results/m3/pilot_max65536 --run-label m3_pilot_max65536 \
  > results/m3/pilot_max65536_run.log 2>&1
```

- 说明：正式启动前有一次因 `--output` 相对路径导致 `relative_to(ROOT)` 报错而中止的尝试，仅完成 1 次 Kimi 调用（未写 raw，约 $0.045，不计入下表）；已修复为 `Path(args.output).resolve()` 后重跑。

## 2. 结果

| 分类 | 数量 |
|---|---:|
| pass | **16** |
| compile_fail | 0 |
| run_fail（含 validation） | 0 |
| timeout | 0 |
| token_truncation | 0 |
| gateway_error | 0 |

- **总 pass 率 100%，error 率 0%**（第一次 pilot 为 9 pass / 7 token_truncation，43.75% error）。
- 16 个响应 `finish_reason` 全为 `stop`，无长度截断；16 份 C 提交全部在 Docker/QEMU 中 `validated=true`。
- 总 usage **237,883 tokens**（14,388 prompt + 223,495 completion，其中 reasoning 约 202,269），gateway 串行耗时 **1106.42s**，9 次之外全部 16 次 bench 合计 **6.79s**，估算费用 **$0.810459**（不是账单）。
- 16 次响应均有 usage，没有不可见用量；费用口径同前（gateway `/v1/models` 单价 × response usage）。

### 按模型汇总

| Model | pass | 已观测 tokens | reasoning tokens | 估算费用 USD |
|---|---:|---:|---:|---:|
| Kimi K3P1 Pro | 4/4 | 15,394 | 8,079 | 0.308857 |
| DeepSeek V4P1 Flash | 4/4 | 25,811 | 17,935 | 0.034730 |
| GLM 5P3 Flash (router) | 4/4 | 70,669 | 61,631 | 0.085430 |
| MiniMax M4 | 4/4 | 126,009 | 114,624 | 0.381443 |

### 每格结果（一次 proxy bench，仅作同环境相对观察）

| Model | Task | Tokens | Est. cost USD | Cycles | Max abs error |
|---|---|---:|---:|---:|---:|
| Kimi K3P1 Pro | `fused_swiglu_mlp` | 3989 | 0.0793 | 13586 | 3.81e-06 |
| Kimi K3P1 Pro | `moe_noaux_router` | 5535 | 0.1199 | 19891 | 0.0 |
| Kimi K3P1 Pro | `flash_attention_causal_gqa_online` | 2744 | 0.0506 | 16107 | 1.49e-07 |
| Kimi K3P1 Pro | `paged_gqa_decode` | 3126 | 0.0591 | 18691 | 1.19e-07 |
| DeepSeek V4P1 Flash | `fused_swiglu_mlp` | 6663 | 0.0091 | 13002 | 3.81e-06 |
| DeepSeek V4P1 Flash | `moe_noaux_router` | 10836 | 0.0152 | 13290 | 0.0 |
| DeepSeek V4P1 Flash | `flash_attention_causal_gqa_online` | 4412 | 0.0056 | 15524 | 1.49e-07 |
| DeepSeek V4P1 Flash | `paged_gqa_decode` | 3900 | 0.0048 | 14961 | 1.19e-07 |
| GLM 5P3 Flash | `fused_swiglu_mlp` | 8696 | 0.0102 | 11056 | 3.81e-06 |
| GLM 5P3 Flash | `moe_noaux_router` | 33747 | 0.0414 | 13982 | 0.0 |
| GLM 5P3 Flash | `flash_attention_causal_gqa_online` | 6930 | 0.0079 | 23521 | 1.49e-07 |
| GLM 5P3 Flash | `paged_gqa_decode` | 21296 | 0.0258 | 18195 | 1.19e-07 |
| MiniMax M4 | `fused_swiglu_mlp` | 24154 | 0.0728 | 17066 | 3.81e-06 |
| MiniMax M4 | `moe_noaux_router` | 43755 | 0.1334 | 13173 | 0.0 |
| MiniMax M4 | `flash_attention_causal_gqa_online` | 25055 | 0.0753 | 7443 | 2.38e-07 |
| MiniMax M4 | `paged_gqa_decode` | 33045 | 0.1000 | 9773 | 1.19e-07 |

## 3. 护栏与 full 预测

- 护栏（脚本内置，未改）：pilot error > 25%；full 预测 cost > $6；full 预测 tokens > 1.5M；pilot+full > $6 / 1.5M。
- Full 120 线性预测（4 task × 1 repeat → 10 task × 3 repeat，7.5×）：**1,784,122 tokens / $6.078442**；pilot+full 136 次：**2,022,005 tokens / $6.888901**。
- **error 率 0% 已达标，但 full 预测同时略超 $6 与 1.5M token 两条线，`status = paused`、`full_authorized = false`，full 仍未启动。**
- 预测是线性外推，不是报价：M3 的另外 6 个 task 难度未知，MiniMax 单模型占本轮 token 的 53%（126k/238k）和费用的 47%（$0.38/$0.81）。

**需要主人决定**：

1. 放宽护栏到 full 预测之上（如 $7 / 2.0M tokens）并启动 full 120（10 task × 4 模型 × 3 次；预测约 $6.1 / 1.78M tokens）；或
2. 缩减矩阵（如减少 MiniMax 重复次数、或 8 task × 3 次）后再跑；或
3. 只保留两次 pilot，暂停 M3。

## 4. 边界

- 16/16 pass 只说明「在 65536 预算下四个代表 task 都能写对」，**没有真实数值/结构 fail**，因此仍不满足 M3 的「非 error 难度证据」目标（至少 2 个 task 出现真实 fail）；难度区分要等 full 或换更难 task。
- 每格只有 1 次重复、1 个 proxy bench case，不等于 4 个 Python anti-cheat checks 或全部 hidden shapes 都通过；full 恢复后仍需区分 proxy 正确性与完整性能协议。
- 旧 pilot（`results/m3/pilot/`）与旧文档 `docs/M3_PILOT_RESULTS.md` 原样保留，未覆盖。
- 未建 GitHub 仓库、未 push、未对外发布。
