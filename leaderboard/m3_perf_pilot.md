# amebench M3 performance pilot leaderboard (`m3_perf_v1`)

**Pilot / non-authoritative ranking.** This is a separate board from the M1/M3 correctness table in `leaderboard/README.md`; protocols are not merged and no weighted total score is computed. Only W11 full submissions whose correctness verdict was `pass` were measured. Fail/error submissions keep `speedup=null`.

> QEMU/NEMU are not cycle-accurate. Cycles and instret include harness and timing-path overhead and support only same-environment, same-protocol relative comparison, never board-level cycles, frequency, bandwidth, or power claims.

Protocol: m3_perf_v1; 10 warmups per implementation; 101 interleaved pairs (first discarded, 100 kept) per process repeat; at least 5 process repeats; final speedup = median of process-repeat speedups. Per task/model cell speedup is the geomean of the measured submissions' median speedups. Cross-task model score is the geomean only over the common measured/correct task set (10 tasks: fused_swiglu_mlp, qk_rmsnorm_rope, rmsnorm_quantize_int8, fp8_blockwise_dequant_gemm, moe_noaux_router, moe_dispatch_grouped_swiglu, flash_attention_causal_gqa_online, paged_gqa_decode, mla_decode_cached, gemm_bf16_real_shape); a task is common when every model has at least one correctness-gated measured submission for it.

## Dual board: correctness pass rate and performance geomean (not combined)

| Model | Correctness pass rate (full matrix) | Measured tasks | Common tasks | Performance geomean (common tasks) | Noisy common tasks |
|---|---:|---:|---:|---:|---:|
| fireworks-nexus/kimi-k3p1-pro-ultrafast | 30/30 (100.0%) | 10 | 10 | 1.1945 | 1 |
| fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | 28/30 (93.3%) | 10 | 10 | 1.2250 | 2 |
| fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | 29/30 (96.7%) | 10 | 10 | 1.0006 | 1 |
| fireworks-nexus/minimax-m4 | 24/30 (80.0%) | 10 | 10 | 1.2783 | 2 |

Correctness rates come from `results/m3/full_summary.json` (3 calls per task/model). Performance geomeans use only the common task set above and are not directly comparable across different common sets.

## Per task × model speedup

Cell value = geomean of measured submission median speedups; `n` = measured submissions; `⚠` = `noisy_no_clear_winner` on at least one measured submission; `—` = not measured (gate fail/error/no result). `MAD` column = worst submission `MAD/median` in that cell.

| Task | fireworks-nexus/kimi-k3p1-pro-ultrafast | fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast | fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast | fireworks-nexus/minimax-m4 |
|---|---:|---:|---:|---:|
| `fused_swiglu_mlp` | 0.844× (n=3, MAD=0.014) | 1.020× (n=3, MAD=0.007) ⚠ | 0.504× (n=3, MAD=0.013) ⚠ | 0.705× (n=3, MAD=0.009) ⚠ |
| `qk_rmsnorm_rope` | 0.992× (n=3, MAD=0.008) ⚠ | 1.012× (n=3, MAD=0.008) | 0.492× (n=3, MAD=0.011) | 0.890× (n=3, MAD=0.005) ⚠ |
| `rmsnorm_quantize_int8` | 0.855× (n=3, MAD=0.004) | 1.060× (n=3, MAD=0.008) | 1.109× (n=3, MAD=0.020) | 0.856× (n=1, MAD=0.011) |
| `fp8_blockwise_dequant_gemm` | 3.422× (n=3, MAD=0.002) | 3.956× (n=3, MAD=0.014) | 2.961× (n=3, MAD=0.016) | 2.317× (n=1, MAD=0.016) |
| `moe_noaux_router` | 1.040× (n=3, MAD=0.008) | 1.047× (n=3, MAD=0.009) ⚠ | 0.892× (n=3, MAD=0.008) | 1.416× (n=1, MAD=0.014) |
| `moe_dispatch_grouped_swiglu` | 1.068× (n=3, MAD=0.010) | 1.064× (n=1, MAD=0.000) | 0.745× (n=3, MAD=0.013) | 1.039× (n=3, MAD=0.001) |
| `flash_attention_causal_gqa_online` | 1.393× (n=3, MAD=0.004) | 1.461× (n=3, MAD=0.004) | 1.155× (n=3, MAD=0.004) | 1.251× (n=3, MAD=0.009) |
| `paged_gqa_decode` | 0.853× (n=3, MAD=0.005) | 1.083× (n=3, MAD=0.015) | 1.820× (n=3, MAD=0.007) | 1.179× (n=3, MAD=0.033) |
| `mla_decode_cached` | 1.056× (n=3, MAD=0.008) | 0.976× (n=3, MAD=0.007) | 0.755× (n=3, MAD=0.009) | 1.475× (n=3, MAD=0.007) |
| `gemm_bf16_real_shape` | 1.729× (n=3, MAD=0.015) | 1.023× (n=3, MAD=0.019) | 1.172× (n=2, MAD=0.008) | 2.924× (n=3, MAD=0.016) |

## Coverage

- Tasks with any measurement: 10/10.
- Tasks measured in at least 3 models: 10/10 (fused_swiglu_mlp, qk_rmsnorm_rope, rmsnorm_quantize_int8, fp8_blockwise_dequant_gemm, moe_noaux_router, moe_dispatch_grouped_swiglu, flash_attention_causal_gqa_online, paged_gqa_decode, mla_decode_cached, gemm_bf16_real_shape).
- Common measured/correct tasks across all 4 models: 10 (fused_swiglu_mlp, qk_rmsnorm_rope, rmsnorm_quantize_int8, fp8_blockwise_dequant_gemm, moe_noaux_router, moe_dispatch_grouped_swiglu, flash_attention_causal_gqa_online, paged_gqa_decode, mla_decode_cached, gemm_bf16_real_shape).
- M3_PLAN coverage targets met: **yes**.

Raw per-submission JSON (including all 100 kept pairs per process repeat) is stored under `results/m3/perf/`. See `docs/M3_PERF_RESULTS.md` and `reports/W12.md`.
