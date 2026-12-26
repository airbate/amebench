# amebench M3 性能协议（m3_perf_v1）实跑结果

日期：2026-12-26。范围：对 W11 full 中 correctness `pass` 的提交运行 `protocol_version=m3_perf_v1`，candidate 与同 task 的 `examples/riscv/<task>_scalar.c` baseline 同输入、同编译目标、同 QEMU 环境交错测量。**本过程不调用任何模型。**

> **QEMU/NEMU 非 cycle-accurate。** QEMU/NEMU are not cycle-accurate. Cycles and instret include harness and timing-path overhead and support only same-environment, same-protocol relative comparison, never board-level cycles, frequency, bandwidth, or power claims.

> 本文件是 pilot 性能记录，不是权威排名；不同环境或不同共同 task 集合的 speedup 不直接比较。

## 1. 协议实现（`m3_perf_v1`，对照 M3_PLAN §5.2）

| 条款 | 实现 |
|---|---|
| 编译/加载/初始化不计时 | 计时只包住 `amebench_kernel` / `amebench_baseline` 调用 |
| 每实现 10 次 warmup | 每 process repeat 先各执行 10 次不计时调用 |
| 101 对交错执行 | 101 对；偶数对 candidate 先、奇数对 baseline 先（顺序按 repetition 奇偶反转） |
| 丢弃第 1 对 | 丢弃 pair 0，保留 100 对原始 cycles/instret 样本 |
| 其余 100 对取 median | candidate、baseline 各自对 100 个样本取 median，speedup = baseline_median / candidate_median |
| 至少 5 个 process-level repeats | 默认且实跑 5 次独立 QEMU 进程；最终取 repeat speedup 中位数并给 min/max、MAD |
| 噪声标注 | `MAD/median > 0.10` 或 repeat speedup 范围严格跨过 1.0 标 `noisy/no_clear_winner` |
| 完整 manifest | 保存 environment manifest、编译参数与命令、QEMU 命令、kernel/baseline SHA256、case/seed、correctness verdict；未知字段为 `null`/`unknown` |
| 正确性门控 | 只有 W11 full 中 `pass` 的提交进入测量；fail/error 不测，`speedup=null` |
| 与旧协议分离 | 独立子命令 `amebench perf --protocol m3_perf_v1`；结果 schema `m3_perf_result`，不进入 M1 `bench` 报表 |

小任务固定 `inner_calls` 并逐条记录在协议 JSON 中；本轮所有 task 使用 `inner_calls=1`（cycles 粒度已足够，且 QEMU 用户态计数不含真实 cache/流水线效应）。

## 2. 实跑命令与耗时

```bash
python3 tools/m3_perf.py --full-summary results/m3/full_summary.json --output results/m3/perf --force
```

- Docker host：`unix:///Users/airbate/.colima/default/docker.sock`；镜像：`amebench-riscv:latest`（image ID `sha256:6919be82542e74cd822371e2d88471b2849e051a476511a3d3ffedb382861b8d`）。
- 结果文件：`results/m3/perf/<model>/<task>/repeat_<n>.json`，每个 measured 格 JSON 含 5 个 process repeat × 100 对原始 cycles/instret 数据。
- 汇总：`results/m3/perf_summary.json`；双榜：`leaderboard/m3_perf_pilot.md` / `leaderboard/m3_perf_pilot.json`。
- 实跑耗时：墙钟 49.35 s（120 格串行，含 Docker 启动与编译）；逐格 Docker 调用耗时求和 49.24 s；模型调用 0 次。

## 3. 覆盖情况

- 提交总数：120（来自 W11 full 的 4 模型 × 10 task × 3 repeats）。
- 已测性能：111 个提交；门控未测：9 个；测量期错误：0 个；测量期输出校验失败：0 个。
- 有真实性能记录的 task：10/10。
- 至少在 3 个模型上有真实性能记录的 task：10/10 （`fused_swiglu_mlp`, `qk_rmsnorm_rope`, `rmsnorm_quantize_int8`, `fp8_blockwise_dequant_gemm`, `moe_noaux_router`, `moe_dispatch_grouped_swiglu`, `flash_attention_causal_gqa_online`, `paged_gqa_decode`, `mla_decode_cached`, `gemm_bf16_real_shape`）。
- 所有模型共同且正确的 task 集合：10 个 （`fused_swiglu_mlp`, `qk_rmsnorm_rope`, `rmsnorm_quantize_int8`, `fp8_blockwise_dequant_gemm`, `moe_noaux_router`, `moe_dispatch_grouped_swiglu`, `flash_attention_causal_gqa_online`, `paged_gqa_decode`, `mla_decode_cached`, `gemm_bf16_real_shape`）。
- M3_PLAN 性能覆盖目标（≥6 task 在 ≥3 模型有记录，共同正确 task ≥3）：**达到**。

## 4. 正确性门控

W11 full 中 `pass` 的提交才进入测量；`compile_fail`/`run_fail` 视为 fail，`timeout`/`gateway_error`/`token_truncation` 视为 error，均不执行性能测量且 `speedup=null`。测量期间每个 process repeat 仍用 CPU oracle 校验 candidate 输出，校验失败即 `speedup=null`。

| Model | Task | Repeat | Perf status | Correctness verdict | Speedup | Detail |
|---|---|---:|---|---|---:|---|
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `gemm_bf16_real_shape` | 1 | gated_not_measured | fail | null | error: RISC-V compilation failed with exit code 1: /work/results/m3/full/submissions/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/gemm |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `moe_dispatch_grouped_swiglu` | 1 | gated_not_measured | fail | null | error: RISC-V output out differs from the CPU oracle (max_abs_error=2.01562) |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `moe_dispatch_grouped_swiglu` | 3 | gated_not_measured | fail | null | error: RISC-V output out differs from the CPU oracle (max_abs_error=2.01562) |
| fireworks-nexus/minimax-m4 | `fp8_blockwise_dequant_gemm` | 1 | gated_not_measured | error | null | HTTP Error 502: Bad Gateway |
| fireworks-nexus/minimax-m4 | `fp8_blockwise_dequant_gemm` | 2 | gated_not_measured | error | null | HTTP Error 502: Bad Gateway; {"error":{"code":null,"message":"Fireworks Nexus: Post \"https://api.fireworks.ai/inference/v1/chat/completions\": http2: timeout a |
| fireworks-nexus/minimax-m4 | `moe_noaux_router` | 1 | gated_not_measured | error | null | HTTP Error 502: Bad Gateway |
| fireworks-nexus/minimax-m4 | `moe_noaux_router` | 2 | gated_not_measured | fail | null | error: RISC-V output expert_indices differs from the CPU oracle (max_abs_error=24) |
| fireworks-nexus/minimax-m4 | `rmsnorm_quantize_int8` | 1 | gated_not_measured | error | null | TimeoutError: timed out |
| fireworks-nexus/minimax-m4 | `rmsnorm_quantize_int8` | 3 | gated_not_measured | error | null | HTTP Error 502: Bad Gateway |

## 5. 每 task × 模型 speedup

单元格值 = 该 task/模型下所有已测提交 median speedup 的 geomean（明确标注）；`n` = 已测提交数；`MAD` = 该单元格内最差提交的 `MAD/median`；`⚠` = 至少一个提交为 `noisy/no_clear_winner`。`—` 表示未测（门控 fail/error/无结果），不是 0 或 1。

| Task | fireworks-nexus/kimi-k3p1-pro-ultrafast | fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | fireworks-nexus/minimax-m4 |
|---|---:|---:|---:|---:|
| `fused_swiglu_mlp` | 0.844× (n=3, MAD=0.014) | 1.020× (n=3, MAD=0.007) ⚠ noisy | 0.504× (n=3, MAD=0.013) ⚠ noisy | 0.705× (n=3, MAD=0.009) ⚠ noisy |
| `qk_rmsnorm_rope` | 0.992× (n=3, MAD=0.008) ⚠ noisy | 1.012× (n=3, MAD=0.008) | 0.492× (n=3, MAD=0.011) | 0.890× (n=3, MAD=0.005) ⚠ noisy |
| `rmsnorm_quantize_int8` | 0.855× (n=3, MAD=0.004) | 1.060× (n=3, MAD=0.008) | 1.109× (n=3, MAD=0.020) | 0.856× (n=1, MAD=0.011) |
| `fp8_blockwise_dequant_gemm` | 3.422× (n=3, MAD=0.002) | 3.956× (n=3, MAD=0.014) | 2.961× (n=3, MAD=0.016) | 2.317× (n=1, MAD=0.016) |
| `moe_noaux_router` | 1.040× (n=3, MAD=0.008) | 1.047× (n=3, MAD=0.009) ⚠ noisy | 0.892× (n=3, MAD=0.008) | 1.416× (n=1, MAD=0.014) |
| `moe_dispatch_grouped_swiglu` | 1.068× (n=3, MAD=0.010) | 1.064× (n=1, MAD=0.000) | 0.745× (n=3, MAD=0.013) | 1.039× (n=3, MAD=0.001) |
| `flash_attention_causal_gqa_online` | 1.393× (n=3, MAD=0.004) | 1.461× (n=3, MAD=0.004) | 1.155× (n=3, MAD=0.004) | 1.251× (n=3, MAD=0.009) |
| `paged_gqa_decode` | 0.853× (n=3, MAD=0.005) | 1.083× (n=3, MAD=0.015) | 1.820× (n=3, MAD=0.007) | 1.179× (n=3, MAD=0.033) |
| `mla_decode_cached` | 1.056× (n=3, MAD=0.008) | 0.976× (n=3, MAD=0.007) | 0.755× (n=3, MAD=0.009) | 1.475× (n=3, MAD=0.007) |
| `gemm_bf16_real_shape` | 1.729× (n=3, MAD=0.015) | 1.023× (n=3, MAD=0.019) | 1.172× (n=2, MAD=0.008) | 2.924× (n=3, MAD=0.016) |

### 逐提交明细

| Model | Task | Repeat | Median speedup | Min | Max | MAD/median | Noise | Candidate cycles | Baseline cycles | Max abs error | JSON |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `flash_attention_causal_gqa_online` | 1 | 1.3848 | 1.3684 | 1.3919 | 0.0045 | clear | 17580.0 | 24454.0 | 0.000000 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/flash_attention_causal_gqa_online/repeat_1.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `flash_attention_causal_gqa_online` | 2 | 1.0938 | 1.0794 | 1.0979 | 0.0037 | clear | 22412.0 | 24287.0 | 0.000000 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/flash_attention_causal_gqa_online/repeat_2.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `flash_attention_causal_gqa_online` | 3 | 1.0184 | 1.0122 | 1.0196 | 0.0011 | clear | 23870.0 | 24162.0 | 0.000000 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/flash_attention_causal_gqa_online/repeat_3.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `fp8_blockwise_dequant_gemm` | 1 | 3.1153 | 2.8900 | 3.1705 | 0.0061 | clear | 34660.0 | 107604.0 | 0.000488 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/fp8_blockwise_dequant_gemm/repeat_1.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `fp8_blockwise_dequant_gemm` | 2 | 2.8907 | 2.6859 | 2.9409 | 0.0159 | clear | 37159.0 | 108145.0 | 0.000488 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/fp8_blockwise_dequant_gemm/repeat_2.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `fp8_blockwise_dequant_gemm` | 3 | 2.8828 | 2.8712 | 2.9109 | 0.0021 | clear | 37492.0 | 108311.0 | 0.000488 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/fp8_blockwise_dequant_gemm/repeat_3.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `fused_swiglu_mlp` | 1 | 0.6556 | 0.6485 | 1.0033 | 0.0108 | noisy_no_clear_winner | 19080.0 | 12373.0 | 0.000004 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/fused_swiglu_mlp/repeat_1.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `fused_swiglu_mlp` | 2 | 0.4465 | 0.4295 | 0.4514 | 0.0110 | clear | 27786.0 | 12373.0 | 0.000004 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/fused_swiglu_mlp/repeat_2.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `fused_swiglu_mlp` | 3 | 0.4370 | 0.4210 | 0.4484 | 0.0130 | clear | 28077.0 | 12268.5 | 0.000004 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/fused_swiglu_mlp/repeat_3.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `gemm_bf16_real_shape` | 2 | 1.7503 | 1.6640 | 1.7929 | 0.0079 | clear | 36638.5 | 64757.5 | 0.000002 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/gemm_bf16_real_shape/repeat_2.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `gemm_bf16_real_shape` | 3 | 0.7851 | 0.7745 | 0.7934 | 0.0041 | clear | 81233.0 | 63820.0 | 0.000002 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/gemm_bf16_real_shape/repeat_3.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `mla_decode_cached` | 1 | 0.5906 | 0.5141 | 0.5961 | 0.0093 | clear | 15164.0 | 8957.0 | 0.000000 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/mla_decode_cached/repeat_1.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `mla_decode_cached` | 2 | 1.2312 | 1.2222 | 1.2442 | 0.0072 | clear | 7165.0 | 8915.0 | 0.000000 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/mla_decode_cached/repeat_2.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `mla_decode_cached` | 3 | 0.5912 | 0.5845 | 0.6206 | 0.0083 | clear | 15288.0 | 9039.0 | 0.000000 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/mla_decode_cached/repeat_3.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `moe_dispatch_grouped_swiglu` | 1 | 0.6541 | 0.6387 | 0.7011 | 0.0126 | clear | 6457.0 | 4166.0 | 0.000001 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/moe_dispatch_grouped_swiglu/repeat_1.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `moe_dispatch_grouped_swiglu` | 2 | 0.9704 | 0.9613 | 0.9704 | 0.0000 | clear | 4250.0 | 4124.0 | 0.000001 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/moe_dispatch_grouped_swiglu/repeat_2.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `moe_dispatch_grouped_swiglu` | 3 | 0.6517 | 0.5907 | 0.6556 | 0.0061 | clear | 6457.0 | 4208.0 | 0.000001 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/moe_dispatch_grouped_swiglu/repeat_3.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `moe_noaux_router` | 1 | 0.9807 | 0.9579 | 0.9922 | 0.0076 | clear | 10748.0 | 10540.0 | 0.000000 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/moe_noaux_router/repeat_1.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `moe_noaux_router` | 2 | 0.7989 | 0.7756 | 0.8017 | 0.0026 | clear | 14372.0 | 11456.0 | 0.000000 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/moe_noaux_router/repeat_2.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `moe_noaux_router` | 3 | 0.9052 | 0.8922 | 0.9087 | 0.0040 | clear | 12748.0 | 11539.0 | 0.000000 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/moe_noaux_router/repeat_3.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `paged_gqa_decode` | 1 | 1.3622 | 1.3622 | 1.3759 | 0.0000 | clear | 12539.0 | 17080.0 | 0.000000 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/paged_gqa_decode/repeat_1.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `paged_gqa_decode` | 2 | 2.0451 | 2.0247 | 2.0647 | 0.0075 | clear | 8332.0 | 17038.0 | 0.000000 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/paged_gqa_decode/repeat_2.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `paged_gqa_decode` | 3 | 2.1648 | 2.1521 | 2.3422 | 0.0059 | clear | 7873.0 | 17122.0 | 0.000000 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/paged_gqa_decode/repeat_3.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `qk_rmsnorm_rope` | 1 | 0.5826 | 0.5164 | 0.5893 | 0.0076 | clear | 9082.0 | 5291.0 | 0.000000 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/qk_rmsnorm_rope/repeat_1.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `qk_rmsnorm_rope` | 2 | 0.5517 | 0.5497 | 0.5525 | 0.0014 | clear | 10665.0 | 5874.0 | 0.000000 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/qk_rmsnorm_rope/repeat_2.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `qk_rmsnorm_rope` | 3 | 0.3699 | 0.3310 | 0.3743 | 0.0106 | clear | 14455.0 | 5333.0 | 0.000000 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/qk_rmsnorm_rope/repeat_3.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `rmsnorm_quantize_int8` | 1 | 0.8092 | 0.6538 | 0.8255 | 0.0201 | clear | 52407.0 | 43158.0 | 0.000002 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/rmsnorm_quantize_int8/repeat_1.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `rmsnorm_quantize_int8` | 2 | 1.3312 | 1.3277 | 1.3381 | 0.0013 | clear | 32244.0 | 43033.0 | 0.000002 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/rmsnorm_quantize_int8/repeat_2.json` |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `rmsnorm_quantize_int8` | 3 | 1.2660 | 1.2534 | 1.3445 | 0.0030 | clear | 34201.0 | 43367.0 | 0.000002 | `results/m3/perf/fireworks-nexus__accounts__fireworks__routers__glm-5p3-flash-ultrafast/rmsnorm_quantize_int8/repeat_3.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `flash_attention_causal_gqa_online` | 1 | 1.4757 | 1.4687 | 1.4861 | 0.0044 | clear | 16371.5 | 24329.0 | 0.000000 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/flash_attention_causal_gqa_online/repeat_1.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `flash_attention_causal_gqa_online` | 2 | 1.4707 | 1.4597 | 1.4747 | 0.0009 | clear | 16414.0 | 24120.0 | 0.000000 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/flash_attention_causal_gqa_online/repeat_2.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `flash_attention_causal_gqa_online` | 3 | 1.4364 | 1.4188 | 1.4520 | 0.0036 | clear | 16913.0 | 24287.0 | 0.000000 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/flash_attention_causal_gqa_online/repeat_3.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `fp8_blockwise_dequant_gemm` | 1 | 2.6168 | 2.5072 | 2.6749 | 0.0027 | clear | 41534.0 | 108688.0 | 0.000488 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/fp8_blockwise_dequant_gemm/repeat_1.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `fp8_blockwise_dequant_gemm` | 2 | 3.4225 | 3.3286 | 3.4475 | 0.0070 | clear | 31536.0 | 108500.5 | 0.000488 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/fp8_blockwise_dequant_gemm/repeat_2.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `fp8_blockwise_dequant_gemm` | 3 | 6.9115 | 6.8027 | 7.0667 | 0.0138 | clear | 15789.0 | 109125.5 | 0.000488 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/fp8_blockwise_dequant_gemm/repeat_3.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `fused_swiglu_mlp` | 1 | 0.9999 | 0.9894 | 1.0035 | 0.0036 | noisy_no_clear_winner | 12206.0 | 12164.0 | 0.000004 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/fused_swiglu_mlp/repeat_1.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `fused_swiglu_mlp` | 2 | 1.0355 | 1.0300 | 1.0461 | 0.0053 | clear | 11789.5 | 12165.0 | 0.000004 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/fused_swiglu_mlp/repeat_2.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `fused_swiglu_mlp` | 3 | 1.0248 | 0.9853 | 1.0317 | 0.0068 | noisy_no_clear_winner | 11790.0 | 12164.0 | 0.000004 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/fused_swiglu_mlp/repeat_3.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `gemm_bf16_real_shape` | 1 | 0.7911 | 0.7847 | 0.7978 | 0.0075 | clear | 80859.0 | 64029.0 | 0.000002 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/gemm_bf16_real_shape/repeat_1.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `gemm_bf16_real_shape` | 2 | 1.7092 | 1.1235 | 1.7644 | 0.0192 | clear | 37242.5 | 63654.0 | 0.000002 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/gemm_bf16_real_shape/repeat_2.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `gemm_bf16_real_shape` | 3 | 0.7909 | 0.7822 | 0.8066 | 0.0069 | clear | 81109.0 | 63820.5 | 0.000002 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/gemm_bf16_real_shape/repeat_3.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `mla_decode_cached` | 1 | 1.5482 | 1.4462 | 1.5588 | 0.0068 | clear | 5666.0 | 8832.0 | 0.000000 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/mla_decode_cached/repeat_1.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `mla_decode_cached` | 2 | 0.7664 | 0.7238 | 0.7700 | 0.0033 | clear | 11539.0 | 8832.0 | 0.000000 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/mla_decode_cached/repeat_2.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `mla_decode_cached` | 3 | 0.7824 | 0.7763 | 0.8065 | 0.0069 | clear | 11268.5 | 8810.5 | 0.000000 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/mla_decode_cached/repeat_3.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `moe_dispatch_grouped_swiglu` | 2 | 1.0638 | 1.0534 | 1.0645 | 0.0002 | clear | 3916.0 | 4165.0 | 0.000002 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/moe_dispatch_grouped_swiglu/repeat_2.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `moe_noaux_router` | 1 | 1.0843 | 1.0764 | 1.0961 | 0.0073 | clear | 10289.0 | 11165.0 | 0.000000 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/moe_noaux_router/repeat_1.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `moe_noaux_router` | 2 | 1.0769 | 1.0562 | 1.1840 | 0.0013 | clear | 10373.0 | 11123.0 | 0.000000 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/moe_noaux_router/repeat_2.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `moe_noaux_router` | 3 | 0.9832 | 0.9740 | 1.0152 | 0.0093 | noisy_no_clear_winner | 11101.5 | 11081.0 | 0.000000 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/moe_noaux_router/repeat_3.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `paged_gqa_decode` | 1 | 1.0375 | 1.0325 | 1.0555 | 0.0032 | clear | 16663.0 | 17288.0 | 0.000000 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/paged_gqa_decode/repeat_1.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `paged_gqa_decode` | 2 | 1.4207 | 1.4149 | 1.4256 | 0.0035 | clear | 12081.0 | 17164.0 | 0.000000 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/paged_gqa_decode/repeat_2.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `paged_gqa_decode` | 3 | 0.8625 | 0.8499 | 0.8896 | 0.0146 | clear | 19996.0 | 17288.0 | 0.000000 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/paged_gqa_decode/repeat_3.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `qk_rmsnorm_rope` | 1 | 1.0077 | 1.0000 | 1.0214 | 0.0077 | clear | 5832.0 | 5916.0 | 0.000000 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/qk_rmsnorm_rope/repeat_1.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `qk_rmsnorm_rope` | 2 | 1.0154 | 1.0080 | 1.0159 | 0.0005 | clear | 5249.0 | 5291.0 | 0.000000 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/qk_rmsnorm_rope/repeat_2.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `qk_rmsnorm_rope` | 3 | 1.0119 | 1.0000 | 1.0158 | 0.0039 | clear | 5249.0 | 5332.0 | 0.000000 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/qk_rmsnorm_rope/repeat_3.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `rmsnorm_quantize_int8` | 1 | 0.8523 | 0.8397 | 0.8564 | 0.0048 | clear | 50782.0 | 43200.0 | 0.000002 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/rmsnorm_quantize_int8/repeat_1.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `rmsnorm_quantize_int8` | 2 | 1.5985 | 1.5779 | 1.6472 | 0.0039 | clear | 27287.0 | 43617.0 | 0.000002 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/rmsnorm_quantize_int8/repeat_2.json` |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `rmsnorm_quantize_int8` | 3 | 0.8740 | 0.8670 | 0.9125 | 0.0079 | clear | 49345.0 | 43242.0 | 0.000002 | `results/m3/perf/fireworks-nexus__deepseek-v4p1-flash-1214-ultrafast/rmsnorm_quantize_int8/repeat_3.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `flash_attention_causal_gqa_online` | 1 | 1.3943 | 1.3881 | 1.4058 | 0.0032 | clear | 17497.0 | 24454.0 | 0.000000 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/flash_attention_causal_gqa_online/repeat_1.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `flash_attention_causal_gqa_online` | 2 | 1.3948 | 1.3909 | 1.3981 | 0.0013 | clear | 17372.0 | 24287.0 | 0.000000 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/flash_attention_causal_gqa_online/repeat_2.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `flash_attention_causal_gqa_online` | 3 | 1.3902 | 1.3750 | 1.4015 | 0.0036 | clear | 17331.0 | 24121.0 | 0.000000 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/flash_attention_causal_gqa_online/repeat_3.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `fp8_blockwise_dequant_gemm` | 1 | 3.4278 | 3.4049 | 3.4336 | 0.0017 | clear | 31745.0 | 108566.0 | 0.000488 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/fp8_blockwise_dequant_gemm/repeat_1.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `fp8_blockwise_dequant_gemm` | 2 | 3.4343 | 3.4173 | 3.6313 | 0.0005 | clear | 31724.0 | 108878.5 | 0.000488 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/fp8_blockwise_dequant_gemm/repeat_2.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `fp8_blockwise_dequant_gemm` | 3 | 3.4037 | 3.4008 | 3.4298 | 0.0008 | clear | 31787.0 | 108440.0 | 0.000488 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/fp8_blockwise_dequant_gemm/repeat_3.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `fused_swiglu_mlp` | 1 | 0.8445 | 0.8196 | 0.9635 | 0.0076 | clear | 14415.0 | 12081.0 | 0.000004 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/fused_swiglu_mlp/repeat_1.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `fused_swiglu_mlp` | 2 | 0.8468 | 0.8329 | 0.8581 | 0.0069 | clear | 14539.5 | 12207.0 | 0.000004 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/fused_swiglu_mlp/repeat_2.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `fused_swiglu_mlp` | 3 | 0.8419 | 0.8287 | 0.8541 | 0.0144 | clear | 14498.0 | 12206.0 | 0.000004 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/fused_swiglu_mlp/repeat_3.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `gemm_bf16_real_shape` | 1 | 1.7491 | 1.1360 | 1.7752 | 0.0149 | clear | 37285.0 | 63822.0 | 0.000002 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/gemm_bf16_real_shape/repeat_1.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `gemm_bf16_real_shape` | 2 | 1.7331 | 1.7198 | 1.7593 | 0.0077 | clear | 37243.5 | 64238.0 | 0.000002 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/gemm_bf16_real_shape/repeat_2.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `gemm_bf16_real_shape` | 3 | 1.7054 | 1.1259 | 1.7220 | 0.0098 | clear | 37326.0 | 63697.0 | 0.000002 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/gemm_bf16_real_shape/repeat_3.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `mla_decode_cached` | 1 | 1.0600 | 1.0498 | 1.0600 | 0.0001 | clear | 8332.0 | 8832.0 | 0.000000 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/mla_decode_cached/repeat_1.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `mla_decode_cached` | 2 | 1.0551 | 1.0412 | 1.0643 | 0.0076 | clear | 8394.5 | 8790.0 | 0.000000 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/mla_decode_cached/repeat_2.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `mla_decode_cached` | 3 | 1.0532 | 1.0457 | 1.0599 | 0.0024 | clear | 8332.0 | 8831.0 | 0.000000 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/mla_decode_cached/repeat_3.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `moe_dispatch_grouped_swiglu` | 1 | 1.0751 | 1.0645 | 1.0754 | 0.0003 | clear | 3875.0 | 4166.0 | 0.000001 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/moe_dispatch_grouped_swiglu/repeat_1.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `moe_dispatch_grouped_swiglu` | 2 | 1.0645 | 1.0638 | 1.0751 | 0.0001 | clear | 3875.0 | 4125.0 | 0.000001 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/moe_dispatch_grouped_swiglu/repeat_2.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `moe_dispatch_grouped_swiglu` | 3 | 1.0643 | 1.0531 | 1.0751 | 0.0102 | clear | 3875.0 | 4124.0 | 0.000001 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/moe_dispatch_grouped_swiglu/repeat_3.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `moe_noaux_router` | 1 | 1.0512 | 1.0193 | 1.0553 | 0.0039 | clear | 10581.0 | 11123.0 | 0.000000 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/moe_noaux_router/repeat_1.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `moe_noaux_router` | 2 | 1.0306 | 1.0115 | 1.0385 | 0.0077 | clear | 10832.0 | 11165.0 | 0.000000 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/moe_noaux_router/repeat_2.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `moe_noaux_router` | 3 | 1.0397 | 1.0151 | 1.0474 | 0.0071 | clear | 10623.0 | 11081.5 | 0.000000 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/moe_noaux_router/repeat_3.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `paged_gqa_decode` | 1 | 0.8532 | 0.8362 | 0.8556 | 0.0028 | clear | 20038.5 | 17039.0 | 0.000000 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/paged_gqa_decode/repeat_1.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `paged_gqa_decode` | 2 | 0.8524 | 0.8480 | 0.8604 | 0.0032 | clear | 20059.0 | 17205.5 | 0.000000 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/paged_gqa_decode/repeat_2.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `paged_gqa_decode` | 3 | 0.8547 | 0.8370 | 0.8586 | 0.0045 | clear | 20080.0 | 17164.0 | 0.000000 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/paged_gqa_decode/repeat_3.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `qk_rmsnorm_rope` | 1 | 0.9921 | 0.9844 | 1.0156 | 0.0001 | noisy_no_clear_winner | 5333.0 | 5291.0 | 0.000000 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/qk_rmsnorm_rope/repeat_1.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `qk_rmsnorm_rope` | 2 | 0.9922 | 0.9844 | 1.0081 | 0.0079 | noisy_no_clear_winner | 5374.0 | 5333.0 | 0.000000 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/qk_rmsnorm_rope/repeat_2.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `qk_rmsnorm_rope` | 3 | 0.9921 | 0.9846 | 1.0000 | 0.0076 | clear | 5374.0 | 5291.0 | 0.000000 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/qk_rmsnorm_rope/repeat_3.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `rmsnorm_quantize_int8` | 1 | 0.8532 | 0.8482 | 0.8722 | 0.0017 | clear | 50346.5 | 42868.0 | 0.000002 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/rmsnorm_quantize_int8/repeat_1.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `rmsnorm_quantize_int8` | 2 | 0.8548 | 0.8400 | 0.8580 | 0.0037 | clear | 50492.0 | 43160.0 | 0.000002 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/rmsnorm_quantize_int8/repeat_2.json` |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `rmsnorm_quantize_int8` | 3 | 0.8564 | 0.8529 | 0.8732 | 0.0042 | clear | 50284.0 | 43535.0 | 0.000002 | `results/m3/perf/fireworks-nexus__kimi-k3p1-pro-ultrafast/rmsnorm_quantize_int8/repeat_3.json` |
| fireworks-nexus/minimax-m4 | `flash_attention_causal_gqa_online` | 1 | 1.4165 | 1.3906 | 1.4391 | 0.0090 | clear | 17079.0 | 24370.0 | 0.000000 | `results/m3/perf/fireworks-nexus__minimax-m4/flash_attention_causal_gqa_online/repeat_1.json` |
| fireworks-nexus/minimax-m4 | `flash_attention_causal_gqa_online` | 2 | 0.9668 | 0.9522 | 0.9768 | 0.0052 | clear | 25120.0 | 24286.0 | 0.000000 | `results/m3/perf/fireworks-nexus__minimax-m4/flash_attention_causal_gqa_online/repeat_2.json` |
| fireworks-nexus/minimax-m4 | `flash_attention_causal_gqa_online` | 3 | 1.4311 | 1.4275 | 1.4488 | 0.0025 | clear | 16913.0 | 24203.5 | 0.000000 | `results/m3/perf/fireworks-nexus__minimax-m4/flash_attention_causal_gqa_online/repeat_3.json` |
| fireworks-nexus/minimax-m4 | `fp8_blockwise_dequant_gemm` | 3 | 2.3173 | 2.2388 | 2.5497 | 0.0157 | clear | 47969.0 | 109331.5 | 0.000488 | `results/m3/perf/fireworks-nexus__minimax-m4/fp8_blockwise_dequant_gemm/repeat_3.json` |
| fireworks-nexus/minimax-m4 | `fused_swiglu_mlp` | 1 | 0.7005 | 0.6892 | 1.1225 | 0.0057 | noisy_no_clear_winner | 17622.0 | 12372.5 | 0.000004 | `results/m3/perf/fireworks-nexus__minimax-m4/fused_swiglu_mlp/repeat_1.json` |
| fireworks-nexus/minimax-m4 | `fused_swiglu_mlp` | 2 | 0.7029 | 0.6892 | 0.7057 | 0.0040 | clear | 17622.0 | 12289.0 | 0.000004 | `results/m3/perf/fireworks-nexus__minimax-m4/fused_swiglu_mlp/repeat_2.json` |
| fireworks-nexus/minimax-m4 | `fused_swiglu_mlp` | 3 | 0.7118 | 0.6945 | 0.7302 | 0.0095 | clear | 17371.0 | 12248.0 | 0.000004 | `results/m3/perf/fireworks-nexus__minimax-m4/fused_swiglu_mlp/repeat_3.json` |
| fireworks-nexus/minimax-m4 | `gemm_bf16_real_shape` | 1 | 5.5983 | 5.5783 | 5.6603 | 0.0026 | clear | 11622.0 | 65193.5 | 0.000002 | `results/m3/perf/fireworks-nexus__minimax-m4/gemm_bf16_real_shape/repeat_1.json` |
| fireworks-nexus/minimax-m4 | `gemm_bf16_real_shape` | 2 | 5.6545 | 5.5641 | 5.7544 | 0.0085 | clear | 11580.0 | 65716.5 | 0.000002 | `results/m3/perf/fireworks-nexus__minimax-m4/gemm_bf16_real_shape/repeat_2.json` |
| fireworks-nexus/minimax-m4 | `gemm_bf16_real_shape` | 3 | 0.7899 | 0.7695 | 0.8150 | 0.0160 | clear | 85055.5 | 67167.0 | 0.000002 | `results/m3/perf/fireworks-nexus__minimax-m4/gemm_bf16_real_shape/repeat_3.json` |
| fireworks-nexus/minimax-m4 | `mla_decode_cached` | 1 | 1.2513 | 1.2382 | 1.2573 | 0.0036 | clear | 7236.0 | 9054.5 | 0.000000 | `results/m3/perf/fireworks-nexus__minimax-m4/mla_decode_cached/repeat_1.json` |
| fireworks-nexus/minimax-m4 | `mla_decode_cached` | 2 | 2.0343 | 1.9814 | 2.0483 | 0.0069 | clear | 4432.0 | 8948.0 | 0.000000 | `results/m3/perf/fireworks-nexus__minimax-m4/mla_decode_cached/repeat_2.json` |
| fireworks-nexus/minimax-m4 | `mla_decode_cached` | 3 | 1.2617 | 1.2544 | 1.2808 | 0.0036 | clear | 7150.0 | 9074.0 | 0.000000 | `results/m3/perf/fireworks-nexus__minimax-m4/mla_decode_cached/repeat_3.json` |
| fireworks-nexus/minimax-m4 | `moe_dispatch_grouped_swiglu` | 1 | 1.0100 | 1.0000 | 1.0103 | 0.0002 | clear | 4083.0 | 4124.0 | 0.000001 | `results/m3/perf/fireworks-nexus__minimax-m4/moe_dispatch_grouped_swiglu/repeat_1.json` |
| fireworks-nexus/minimax-m4 | `moe_dispatch_grouped_swiglu` | 2 | 1.1000 | 1.0891 | 1.1032 | 0.0009 | clear | 3749.0 | 4124.0 | 0.000001 | `results/m3/perf/fireworks-nexus__minimax-m4/moe_dispatch_grouped_swiglu/repeat_2.json` |
| fireworks-nexus/minimax-m4 | `moe_dispatch_grouped_swiglu` | 3 | 1.0100 | 1.0000 | 1.0103 | 0.0002 | clear | 4083.0 | 4124.0 | 0.000001 | `results/m3/perf/fireworks-nexus__minimax-m4/moe_dispatch_grouped_swiglu/repeat_3.json` |
| fireworks-nexus/minimax-m4 | `moe_noaux_router` | 3 | 1.4161 | 1.3869 | 1.4436 | 0.0135 | clear | 8207.0 | 11581.0 | 0.000000 | `results/m3/perf/fireworks-nexus__minimax-m4/moe_noaux_router/repeat_3.json` |
| fireworks-nexus/minimax-m4 | `paged_gqa_decode` | 1 | 1.0354 | 1.0320 | 1.0430 | 0.0032 | clear | 16538.0 | 17163.0 | 0.000000 | `results/m3/perf/fireworks-nexus__minimax-m4/paged_gqa_decode/repeat_1.json` |
| fireworks-nexus/minimax-m4 | `paged_gqa_decode` | 2 | 1.7815 | 1.7448 | 1.9111 | 0.0004 | clear | 9914.5 | 17663.0 | 0.000000 | `results/m3/perf/fireworks-nexus__minimax-m4/paged_gqa_decode/repeat_2.json` |
| fireworks-nexus/minimax-m4 | `paged_gqa_decode` | 3 | 0.8885 | 0.8540 | 0.9273 | 0.0325 | clear | 21817.5 | 18650.5 | 0.000000 | `results/m3/perf/fireworks-nexus__minimax-m4/paged_gqa_decode/repeat_3.json` |
| fireworks-nexus/minimax-m4 | `qk_rmsnorm_rope` | 1 | 0.7095 | 0.7001 | 0.7166 | 0.0055 | clear | 7457.0 | 5291.0 | 0.000000 | `results/m3/perf/fireworks-nexus__minimax-m4/qk_rmsnorm_rope/repeat_1.json` |
| fireworks-nexus/minimax-m4 | `qk_rmsnorm_rope` | 2 | 0.9923 | 0.9922 | 1.0157 | 0.0001 | noisy_no_clear_winner | 5332.0 | 5291.0 | 0.000000 | `results/m3/perf/fireworks-nexus__minimax-m4/qk_rmsnorm_rope/repeat_2.json` |
| fireworks-nexus/minimax-m4 | `qk_rmsnorm_rope` | 3 | 1.0002 | 1.0000 | 1.0078 | 0.0002 | clear | 5290.0 | 5291.0 | 0.000000 | `results/m3/perf/fireworks-nexus__minimax-m4/qk_rmsnorm_rope/repeat_3.json` |
| fireworks-nexus/minimax-m4 | `rmsnorm_quantize_int8` | 2 | 0.8557 | 0.8461 | 0.8892 | 0.0112 | clear | 50614.0 | 43491.0 | 0.000002 | `results/m3/perf/fireworks-nexus__minimax-m4/rmsnorm_quantize_int8/repeat_2.json` |

## 6. 双榜：正确性 pass 率 + 性能 geomean（不合成加权总分）

跨 task 模型分只对各模型共同且正确的 task 集合（上节 coverage 的共同 task 集合；某 task 在每个模型上至少有一个通过正确性门控且成功测量的提交才计入）取 geomean，并公开共同 task 数；不同共同集合不直接比较。正确性列来自 W11 full 矩阵（每格 3 次调用）。

| Model | Correctness pass | Correctness pass rate | Measured tasks | Common tasks | Performance geomean (common tasks) | Noisy common tasks |
|---|---:|---:|---:|---:|---:|---:|
| fireworks-nexus/kimi-k3p1-pro-ultrafast | 30/30 | 100.0% | 10 | 10 | 1.1945 | 1 |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | 28/30 | 93.3% | 10 | 10 | 1.2250 | 2 |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | 29/30 | 96.7% | 10 | 10 | 1.0006 | 1 |
| fireworks-nexus/minimax-m4 | 24/30 | 80.0% | 10 | 10 | 1.2783 | 2 |

## 7. 噪声标注与边界

噪声规则：noisy/no_clear_winner when MAD/median of the process-repeat speedups > 0.10 or when the repeat speedup range strictly crosses 1.0 (min < 1.0 < max).

- 已测提交中 `noisy/no_clear_winner`：8/111。

| Model | Task | Repeat | Median speedup | Min | Max | MAD/median |
|---|---|---:|---:|---:|---:|---:|
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | `fused_swiglu_mlp` | 1 | 0.6556 | 0.6485 | 1.0033 | 0.0108 |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `fused_swiglu_mlp` | 1 | 0.9999 | 0.9894 | 1.0035 | 0.0036 |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `fused_swiglu_mlp` | 3 | 1.0248 | 0.9853 | 1.0317 | 0.0068 |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | `moe_noaux_router` | 3 | 0.9832 | 0.9740 | 1.0152 | 0.0093 |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `qk_rmsnorm_rope` | 1 | 0.9921 | 0.9844 | 1.0156 | 0.0001 |
| fireworks-nexus/kimi-k3p1-pro-ultrafast | `qk_rmsnorm_rope` | 2 | 0.9922 | 0.9844 | 1.0081 | 0.0079 |
| fireworks-nexus/minimax-m4 | `fused_swiglu_mlp` | 1 | 0.7005 | 0.6892 | 1.1225 | 0.0057 |
| fireworks-nexus/minimax-m4 | `qk_rmsnorm_rope` | 2 | 0.9923 | 0.9922 | 1.0157 | 0.0001 |

- `speedup = baseline_median_cycles / candidate_median_cycles`，两侧使用同一输入、同一编译目标、同一 QEMU 环境与同一计时路径。
- QEMU 用户态不模拟真实 cache、流水线、频率、带宽或功耗；`rdcycle`/`rdinstret` 含 harness 与计时路径开销，只支持同环境相对比较，不能推断板级 cycles、频率、功耗、带宽或绝对加速。
- 缺失/未测项保持 `null`，没有估算补齐；本文件不是权威排名，也不发布合成总分。
- 原始每对 cycles/instret 与 environment manifest 见 `results/m3/perf/`；协议实现与测试见 `reports/W12.md`。
