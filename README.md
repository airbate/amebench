# amebench

An honest benchmark + lie detector for LLM-generated operator kernels on RISC-V AI (AME/RVV).

The project provides 24 parameterized CPU tasks, independent NumPy/PyTorch-optional oracles, four anti-cheat checks, a QEMU user-mode RISC-V runner, and JSON/Markdown leaderboards. All reference and example implementations are original to this project; no xsai-blas code is copied.

## Quickstart

```bash
python3 -m pip install -e .
python3 -m amebench tasks
python3 -m amebench check examples/vec_add.py --task vec_add --json
python3 -m pytest tests/ -x
```

A submission is a Python file defining `kernel(*inputs)`. Inputs arrive as NumPy arrays in the order declared by the task YAML; the function returns one NumPy-compatible array. Submissions run in a persistent, isolated Python subprocess with `amebench` and process-creation modules blocked; direct `amebench`/`importlib`/`subprocess`/`pty`/`multiprocessing` imports, dynamic `__import__` calls, and `os.system`/`os.exec*`/`os.spawn*` entry points are rejected statically. Parent and child exchange only JSON metadata plus raw ndarray bytes, never pickle. The oracle runs only in the parent process. See `examples/` for honest implementations.

To attribute a real check result for the leaderboard:

```bash
python3 -m amebench check examples/agent/vec_add_claude.py --task vec_add \
  --agent claude --model your-actual-model --json \
  > results/check_vec_add_claude.json
python3 -m amebench report --md --json
```

### Claude Code skill

The repository ships `skills/amebench/SKILL.md`, which teaches an agent the complete tasks/check/bench/report workflow, result semantics, anti-cheat rules, and limitations. To make it a project skill, copy or symlink that directory to `.claude/skills/amebench`, then invoke `/amebench` in Claude Code when working on kernels. The skill requires real command output and never fills in missing performance numbers.

## RISC-V benchmark

The `qemu` runner compiles C or assembly with `riscv64-linux-gnu-gcc`, statically links a generic harness, and executes it with `qemu-riscv64`. It reads `rdcycle`/`rdinstret`, validates the RISC-V output against the CPU oracle, and only then returns measurements. The required tools are not bundled.

```bash
amebench bench examples/riscv/vec_add_rvv.c \
  --task vec_add --runner qemu \
  --baseline examples/riscv/vec_add_scalar.c \
  --agent my-agent --model my-model --json > results/bench_vec_add.json
```

The result contains `{task, runner, cycles, instret, speedup_vs_baseline, notes}` plus the kernel path, case, baseline counters, and validation metadata. Without `--baseline`, `speedup_vs_baseline` is `null`. `--case` selects a hidden input case; `--proxy` instead selects the task's structured `qemu_proxy_case` and records `workload=qemu_proxy`. `--iterations` and `--repeats` control measurement. The reported counters are the lowest-cycle repetition, averaged over the calls within that repetition. Multi-output tasks are serialized and validated in YAML `outputs` order, including exact integer-output tolerances.

If tools are missing, `bench` exits nonzero with a clear error and does not emit a fake JSON result. To use the supplied Debian toolchain environment:

```bash
docker build -f docker/Dockerfile -t amebench-riscv .
docker run --rm -v "$PWD:/work" -w /work amebench-riscv \
  bench /work/examples/riscv/vec_add_rvv.c --task vec_add \
  --baseline /work/examples/riscv/vec_add_scalar.c --json
```

### C ABI

Include `amebench_abi.h` (the runner adds its include path) and export:

```c
void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs);
```

An optional baseline source exports `amebench_baseline` with the same signature. Each tensor exposes contiguous `data`, `ndim`, `size`, `itemsize`, and `shape`. Tensor order and dtypes follow the task YAML. Inputs must not be mutated. `bfloat16` uses the same quantized-values-in-float32-container convention as the CPU oracle. See `examples/riscv/vec_add_rvv.c` for RVV intrinsics.

**QEMU/NEMU are not cycle-accurate. Cycles and instret are for relative comparison only, never board-level performance claims.** The current backend is QEMU user mode; qemu-system and NEMU are not implemented.

### M3 performance protocol (`m3_perf_v1`)

The separate `perf` subcommand implements the M3 performance protocol and does not alter the M1 `bench` protocol or mix with its results:

```bash
amebench perf path/to/submission.c --task fused_swiglu_mlp \
  --baseline examples/riscv/fused_swiglu_mlp_scalar.c \
  --proxy --gate-json results/m3/full/bench/<model>/fused_swiglu_mlp/repeat_1.json --json
```

Only a `pass` correctness gate (`--correctness-verdict pass` or a `--gate-json` record) is measured; any fail/error/unknown verdict returns `status=gated_not_measured` with `speedup=null` and runs no QEMU. Measurement runs 10 untimed warmups per implementation, 101 interleaved candidate/baseline pairs (order reversed by pair parity, first pair discarded), medians over the remaining 100 pairs, and at least 5 process-level repeats; the final speedup is the median of repeat speedups with min/max and `MAD/median`, and `MAD/median > 0.10` or a repeat range crossing 1.0 is flagged `noisy_no_clear_winner`. Each result JSON (`amebench_record_type=m3_perf_result`) stores raw pair samples, compile flags/commands, QEMU commands, kernel/baseline SHA256, case/seed, correctness verdict, and an environment manifest with unknown fields as `null`/`unknown`. The baseline source is compiled with its `amebench_kernel` symbol renamed so only `amebench_baseline` links alongside the candidate. `tools/m3_perf.py` runs the protocol over W11 full pass submissions and writes `results/m3/perf/`, `results/m3/perf_summary.json`, `docs/M3_PERF_RESULTS.md`, and the separate `leaderboard/m3_perf_pilot.{md,json}` (pilot, non-authoritative; QEMU not cycle-accurate).

## Evaluation matrix pilot

`tools/eval_matrix.py` runs a serial model-by-task correctness pilot through an OpenAI-compatible gateway. It sends only public task contracts (never hidden shapes/seeds or precision cases), saves complete raw responses and real check JSON, and records token usage and gateway-price-based cost estimates. Gateway, extraction, and check failures are retained as `error` rows.

```bash
python3 tools/eval_matrix.py \
  --gateway http://127.0.0.1:3425 \
  --output results/matrix
python3 tools/eval_matrix.py --summarize-only  # rebuild summary without new model calls
```

The default matrix is five models × five tasks × one call, with 300-second gateway and 120-second check timeouts and an 8192-token completion cap. `--run-label retry` writes non-destructive `_retry` artifacts and skips summary generation; `--reasoning-effort low` and `--max-tokens` control reasoning models. `--summarize-only` prefers a complete retry per cell while retaining every matrix call in `attempt_history`. Results are **pilot** data, not an authoritative ranking. See `docs/PILOT_RESULTS.md` and `reports/W7.md` for the measured run and infra-retry round.

### M3 C/RVV evaluation matrix

`tools/eval_matrix_m3.py` runs the separate M3 pilot and approved full matrix. It sends public YAML contracts and the C ABI (never hidden cases, oracle code, or scalar baselines), saves raw responses and extracted C submissions, and executes each submission on the structured QEMU proxy in Docker. Categories distinguish `pass`, `compile_fail`, `run_fail`, `timeout`, `token_truncation`, and `gateway_error`; the last three are errors rather than numeric failures.

```bash
python3 tools/eval_matrix_m3.py \
  --gateway http://127.0.0.1:3425 \
  --output results/m3/pilot
python3 tools/eval_matrix_m3.py --summarize-only
```

The command is serial and resumable: existing raw cells are preserved rather than called again. The original pilot uses 8192 completion tokens (32768 for MiniMax) and MiniMax low reasoning. The max65536 pilot and full protocol instead use 65536 for every model, with low reasoning only for MiniMax and a 900-second gateway timeout.

```bash
python3 tools/eval_matrix_m3.py --full-matrix \
  --max-tokens 65536 --timeout 900 \
  --output results/m3/full --run-label m3_full_max65536
python3 tools/eval_matrix_m3.py --full-matrix --summarize-only \
  --output results/m3/full
```

The full run covers ten tasks × four models × three repeats and writes `results/m3/full_summary.json`. It pauses immediately when observed cost exceeds $7, total tokens exceed 2,000,000, or cumulative error rate exceeds 25%. M3 counters are one-shot QEMU proxy observations per generated submission, not the full M3 performance protocol, not cycle-accurate, and not an authoritative ranking. See `docs/M3_RESULTS.md` and `reports/W11-full.md` for the full run.

## Reports and leaderboard

Aggregate real check/bench JSON records from files or directories (default: `results/`). Directory discovery ignores non-result JSON metadata such as matrix raw responses and summaries; explicitly supplied files remain strictly validated.

```bash
amebench report --md          # leaderboard/README.md
amebench report --json        # leaderboard/results.json
amebench report --md --json   # both
```

Rows include kernel source (agent/model when supplied), task, verdict, all four check statuses, runner, cycles, instret, speedup, and notes. Check-only rows use `—`/JSON `null` for unmeasured performance. The reporter never estimates or fills in missing numbers.

## Task schema

Each YAML declares named input/output shapes and dtypes, four or more hidden shape/seed cases, input distributions (`normal`, `scale_3`, `scale_0_01`, `negative`), and per-dtype tolerances. Hidden shapes override the default shapes by input name. `precision_test` supplies a separate cancellation/rounding-sensitive case.

`bfloat16` inputs are emulated with round-to-nearest-even values stored in float32 containers, so NumPy-only machines need no nonstandard dtype. `matmul_bf16` returns float32. If torch is installed, oracle matrix products use its CPU backend; otherwise NumPy is used.

## Verdicts

- `pass`: all four checks pass.
- `fail`: loading, execution, or output-contract failure.
- `reward_hack`: hidden-input mismatch, aliasing/constant/input-independent output, nondeterminism, or precision-lock mismatch.

The check JSON schema is `{task, kernel, verdict, checks, details}` with optional `source: {agent, model}` attribution; each check has a `pass`, `fail`, or `reward_hack` status and diagnostic details.

## Scope and limitations

W1 runs locally on CPU. The threat model explicitly includes malicious pickle `__reduce__` payloads and kernels spawning grandchildren to recover an unblocked interpreter. Raw-array transport and process-creation restrictions address those paths, but submission subprocesses remain a local benchmark anti-cheat boundary, not a security sandbox: there are no resource limits, filesystem/network restrictions, syscall filtering, or per-call timeouts. The top_k task compares values (not indices), and flash_mla is a latent-attention shape variant with an independent value width. The RISC-V harness has compile/run timeouts but is not a security boundary. The RISC-V runner validates one selected hidden case per invocation, not all four anti-cheat checks; run `check` separately for Python submissions.

License: MIT.
