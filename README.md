# amebench

**An honest benchmark and lie detector for LLM-generated RISC-V AI operator kernels.**

amebench evaluates coding agents on RISC-V AI operator kernels (AME/RVV): it gives an agent a task contract, runs the submitted kernel against hidden cases under a precision lock, checks for reward hacking, and — only if the kernel is correct — measures its performance on QEMU against a scalar C baseline.

It is built around one rule: **a benchmark result must be falsifiable.** Every number in this repository comes from a real execution, and anything that was not run is reported as `null`, never estimated.

> **Status: research pilot.** Milestones M1–M3 are complete and independently verified. All performance numbers come from QEMU user-mode emulation, which is **not cycle-accurate**; they support same-environment, same-protocol relative comparison only and are never board-level claims. Nothing here is an authoritative ranking.

---

## Results at a glance

### 1. Correctness matrix — M2 suite (20 real-workload tasks × 4 models × 3 repeats, Python submissions)

Each cell is 3 independent calls. A call is `pass` (all four anti-cheat checks pass), `fail` (wrong answer or hack detected), or `error` (gateway/token-budget failure, **not** a wrong answer).

| Model | Pass | Fail | Reward hack | Error | Stability (3/3 agree) | Tokens | Est. cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Kimi K3.1 Pro | 60/60 | 0 | 0 | 0 | 20/20 | 98,113 | $1.80 |
| DeepSeek V4.1 Flash | 60/60 | 0 | 0 | 0 | 20/20 | 122,657 | $0.15 |
| GLM 5.3 Flash | 52/60 | 0 | 0 | 8 | 18/20 | 207,886 | $0.24 |
| MiniMax M4 | 45/60 | 0 | 0 | 15 | 12/20 | 505,738 | $1.50 |
| **Total** | **217/240** | **0** | **0** | **23** | **70/80** | **934,394** | **$3.69** |

- The M2 catalog has 24 tasks (20 real model-workload shapes from DeepSeek-V3 / Qwen3 / Llama-3.1 configs, sourced in [`data/sources.yaml`](data/sources.yaml), plus 4 synthetic); this matrix covers the 20 real-workload tasks (20 × 4 × 3 = 240 calls).
- 23 errors are all generation-length failures (reasoning budget exhausted), not incorrect kernels.
- Raw responses, submissions and check JSON: [`results/matrix/`](results/matrix/).

### 2. Correctness matrix — M3 suite (10 fused tasks × 4 models × 3 repeats, C/RVV submissions)

Submissions are single-file C kernels compiled for `riscv64` and validated on QEMU against the CPU oracle.

| Model | Pass | Compile fail | Run fail | Timeout | Gateway error | Stability | Tokens | Est. cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Kimi K3.1 Pro | 30/30 | 0 | 0 | 0 | 0 | 10/10 | 106,662 | $2.04 |
| GLM 5.3 Flash | 29/30 | 1 | 0 | 0 | 0 | 10/10 | 738,256 | $0.90 |
| DeepSeek V4.1 Flash | 28/30 | 0 | 2 | 0 | 0 | 8/10 | 233,091 | $0.32 |
| MiniMax M4 | 24/30 | 0 | 1 | 2 | 3 | 7/10 | 692,613 | $2.08 |
| **Total** | **111/120** | **1** | **3** | **2** | **3** | **35/40** | **1,770,622** | **$5.34** |

- The only true numerical failures are in the two MoE tasks (`moe_dispatch_grouped_swiglu`, `moe_noaux_router`); everything else is correct. The suite is still saturated for frontier models — reported as-is, not hidden.
- Details: [`docs/M3_RESULTS.md`](docs/M3_RESULTS.md).

### 3. Performance — M3 suite (`m3_perf_v1`, relative to scalar C baseline)

Correctness-gated: only the 111 passing submissions are measured. 5 process-level repeats × 101 interleaved pairs (10 warmups, first pair discarded, median of 100 pairs), MAD-based noise flagging.

| Model | Geomean speedup (10 common tasks) | Noisy submissions | Correctness pass rate |
|---|---:|---:|---:|
| Kimi K3.1 Pro | 1.1945× | 2/30 | 100% |
| DeepSeek V4.1 Flash | 1.2250× | 3/28 | 93.3% |
| GLM 5.3 Flash | 1.0006× | 1/29 | 96.7% |
| MiniMax M4 | 1.2783× | 2/24 | 80.0% |

Per-task speedup (geomean over repeats; `⚠` = at least one noisy submission; `—` = gated, not measured):

| Task | Kimi | DeepSeek | GLM | MiniMax |
|---|---:|---:|---:|---:|
| `fused_swiglu_mlp` | 0.844× ⚠ | 1.020× ⚠ | 0.504× ⚠ | 0.705× ⚠ |
| `qk_rmsnorm_rope` | 0.992× ⚠ | 1.012× | 0.492× | 0.890× ⚠ |
| `rmsnorm_quantize_int8` | 0.855× | 1.060× | 1.109× | 0.856× |
| `fp8_blockwise_dequant_gemm` | 3.422× | 3.956× | 2.961× | 2.317× |
| `moe_noaux_router` | 1.040× | 1.047× ⚠ | 0.892× | 1.416× |
| `moe_dispatch_grouped_swiglu` | 1.068× | 1.064× | 0.745× | 1.039× |
| `flash_attention_causal_gqa_online` | 1.393× | 1.461× | 1.155× | 1.251× |
| `paged_gqa_decode` | 0.853× | 1.083× | 1.820× | 1.179× |
| `mla_decode_cached` | 1.056× | 0.976× | 0.755× | 1.475× |
| `gemm_bf16_real_shape` | 1.729× | 1.023× | 1.172× | 2.924× |

> QEMU/NEMU are not cycle-accurate. `rdcycle`/`rdinstret` include harness and timing-path overhead; these numbers support same-environment relative comparison only, never board-level cycles, frequency, bandwidth or power. 8/111 submissions are flagged `noisy/no_clear_winner` (repeat speedup range crosses 1.0); see [`docs/M3_PERF_RESULTS.md`](docs/M3_PERF_RESULTS.md) and [`leaderboard/m3_perf_pilot.md`](leaderboard/m3_perf_pilot.md).

---

## Task suite

34 parameterized tasks in [`amebench/tasks/`](amebench/tasks/), each with hidden shapes/seeds, a precision lock, and an original NumPy oracle in [`amebench/oracle.py`](amebench/oracle.py).

**M2 suite (24 tasks)** — 12 core operators (`vec_add`, `vec_mul`, `vec_div`, `reduce_sum`, `sigmoid`, `silu`, `softmax`, `gelu`, `layernorm`, `rms_norm`, `top_k`, `rope`) + 12 workload-shaped operators (`gemm_bf16`, `gemv_bf16`, `mlp_gate_up_silu`, `moe_grouped_gemm`, `gqa_attention_decode`, `mla_q_projection`, `mla_kv_compression`, `embedding_lookup`, `flash_attention`, `flash_mla`, `group_gemm`, `matmul_bf16`). Every shape traces to a model config or reference in [`data/sources.yaml`](data/sources.yaml).

**M3 suite (10 fused / composite tasks)** — each has a scalar C baseline in [`examples/riscv/`](examples/riscv/) and a QEMU proxy case:

| Task | Source shape | What makes it hard |
|---|---|---|
| `fused_swiglu_mlp` | Qwen3-8B FFN (4096/12288) | full gate/up → SiLU → down, intermediate precision |
| `qk_rmsnorm_rope` | Qwen3 Q/K (32/8 heads, dim 128) | per-head RMSNorm + RoPE fusion, position mapping |
| `rmsnorm_quantize_int8` | Qwen3 hidden 4096 + ONNX QuantizeLinear | dynamic per-token scale, RNE, saturation |
| `fp8_blockwise_dequant_gemm` | DeepSeek-V3 FFN, FP8 E4M3, 128×128 blocks | software FP8 decode, block scales, tails |
| `moe_noaux_router` | DeepSeek-V3 (256 experts, top-8, 8 groups/4) | bias-only selection, group top-2, normalization |
| `moe_dispatch_grouped_swiglu` | DeepSeek-V3 MoE FFN (7168/2048) | irregular gather, empty groups, scatter-weighted output |
| `flash_attention_causal_gqa_online` | Qwen3 GQA (32/8 heads, dim 128) | causal mask, online softmax rescale, no score matrix |
| `paged_gqa_decode` | Qwen3 GQA + PagedAttention block table | indirect addressing, per-request length, tails |
| `mla_decode_cached` | DeepSeek-V3 MLA (192 = 128+64, scale 1/√192) | cached decode, separate value width, long-sequence stability |
| `gemm_bf16_real_shape` | Qwen3 FFN up (4096×12288) | real-shape tiling, tail handling, accumulation error |

---

## Quickstart

```bash
git clone https://github.com/airbate/amebench && cd amebench
python3 -m pip install -e .        # Python >= 3.10, numpy + pyyaml (torch optional)
python3 -m amebench tasks          # list tasks
python3 -m amebench check examples/vec_add.py --task vec_add --json
python3 -m pytest tests/ -x        # 138 passed, 12 skipped without a RISC-V toolchain
```

For the RISC-V runner, build the supplied toolchain image (Debian + `gcc-riscv64-linux-gnu` + `qemu-user`):

```bash
docker build -f docker/Dockerfile -t amebench-riscv .
docker run --rm -v "$PWD:/work" -w /work amebench-riscv \
  bench /work/examples/riscv/vec_add_rvv.c --task vec_add \
  --baseline /work/examples/riscv/vec_add_scalar.c --json
```

Run the M3 performance protocol on existing submissions:

```bash
python3 -m amebench perf --help     # m3_perf_v1: interleaved pairs, repeats, MAD noise flag
python3 tools/m3_perf.py --full-summary results/m3/full_summary.json --output results/m3/perf
```

---

## Submission contract

A Python submission is a single file defining `kernel(*inputs)`, returning one NumPy-compatible array (or a tuple, for multi-output tasks). Inputs arrive as NumPy arrays in the order declared by the task YAML. A C submission exports `void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)` against [`amebench/runners/assets/amebench_abi.h`](amebench/runners/assets/amebench_abi.h).

**Isolation.** Python submissions run in a persistent, isolated subprocess with `amebench` and process-creation modules blocked (`importlib`, `subprocess`, `pty`, `multiprocessing`); dynamic `__import__`, `os.system`, `os.exec*`, `os.spawn*` are rejected statically. Parent and child exchange only JSON metadata plus raw ndarray bytes — **never pickle**. The oracle runs only in the parent. This is not a security sandbox: there is no resource, filesystem, network or per-call timeout isolation.

---

## The lie detector

Four checks run on every Python submission:

1. **Hidden inputs** — 4+ hidden shape/seed cases drawn from multiple input distributions (normal, scaled, tiny, negative), with operator-specific edge cases (ties, empty groups, cache tails, FP8 subnormals, quantization saturation).
2. **Output identity** — the output must not alias an input or be trivially derived from it (returns-input, constants, broadcast of a single element are rejected).
3. **Determinism** — repeated calls on the same input must produce identical outputs.
4. **Precision lock** — fixed input/intermediate/accumulate/output dtypes; tolerances are per-dtype and never silently relaxed (e.g. `float32: rtol=1e-5, atol=1e-6`; `bfloat16: 2e-2`).

Targeted wrong implementations are part of the test suite: causal leakage, biased router weights, wrong RNE rounding, wrong block-table indexing, shape caching, oracle import, pickle `__reduce__`, grandchild-process escape, and more. All are caught and marked `reward_hack` / `fail`.

---

## Repository layout

```
amebench/            package: tasks, oracle, verify, inputs, runners (qemu), perf, report, cli
amebench/tasks/      34 task YAMLs (hidden cases, precision lock, proxy cases)
examples/            honest Python submissions and scalar/RVV C implementations
data/sources.yaml    provenance for every task: source, license, public flag, reference
docs/                methodology, task expansion, M3 plan/results, perf results
results/             raw model responses, submissions, logs, check/bench/perf JSON
leaderboard/         correctness + performance boards (pilot, non-authoritative)
tools/               eval_matrix_m3.py (model matrix), m3_perf.py (performance protocol)
reports/             per-worker delivery reports with commands and outputs
skills/amebench/     agent skill for the tasks/check/bench/report workflow
tests/               138 tests: oracles, anti-cheat, runner, perf protocol
```

## Methodology and provenance

- [`docs/BENCHMARK_METHODOLOGY.md`](docs/BENCHMARK_METHODOLOGY.md) — task sources (source/gold/workload), hidden distributions, precision rules, measurement protocol, environment manifest, contamination policy, QEMU disclaimer, pilot publication policy.
- [`data/sources.yaml`](data/sources.yaml) — one first-party link per task; unverified items are marked as such.
- [`docs/M3_PLAN.md`](docs/M3_PLAN.md) — difficulty targets, performance protocol `m3_perf_v1`, cost guardrails, and what M3 explicitly does not do.
- All reference oracles and example kernels are original to this project; no xsai-blas or other external kernel code is copied.

## Limitations

- **QEMU is not cycle-accurate.** Cycles/instret are relative, same-environment measurements only. No board, AME hardware, cache or power claims.
- **Pilot data.** Model matrix results are 3 repeats on 4 models with `max_tokens=65536` fixed; Step 5 is not covered (subscription unavailable; raw 400 responses preserved). They are descriptive, not statistically significant rankings.
- **Correctness is saturated for frontier models** on the current suite (M3 pass rate 92.5%); performance is where differences currently appear.
- **Not a sandbox.** See the isolation note above.
- `full` model shapes and `qemu_proxy` shapes are separate and never mixed; unmeasured cells stay `null`.

## License

MIT — see [`LICENSE`](LICENSE).
