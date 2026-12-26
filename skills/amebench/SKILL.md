---
name: amebench
description: Use amebench to write, validate, benchmark, and report honest RISC-V AME/RVV operator kernels. Use when asked to list tasks, run anti-cheat checks, measure a C/assembly kernel with QEMU, or regenerate the leaderboard.
---

# amebench

Use this skill for kernel-correctness checks, anti-cheat triage, RISC-V measurements, and leaderboard updates in the amebench repository. Never invent a verdict, counter, speedup, or test result. Preserve failing results and missing values as they are.

## Workflow

1. Run `python3 -m amebench tasks` and read the selected YAML under `amebench/tasks/` for input order, shapes, dtypes, parameters, and tolerances.
2. For Python, create a file defining `kernel(*inputs)`. Inputs are NumPy arrays in YAML order; return one array with the declared output shape and dtype. Do not mutate inputs.
3. Run all four checks and save the real JSON:

   ```bash
   python3 -m amebench check path/to/kernel.py --task vec_add \
     --agent claude --model your-actual-model --json \
     > results/check_vec_add_claude.json
   ```

   `check` exits 0 only for `pass`; `fail` and `reward_hack` exit 1 while still emitting JSON. Keep that JSON when a submission fails.
4. For C/assembly, export `amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)` and include `amebench_abi.h`. If the local RISC-V tools exist, run:

   ```bash
   python3 -m amebench bench path/to/kernel.c --task vec_add --runner qemu \
     --baseline path/to/baseline.c --case 0 --iterations 10 --repeats 5 \
     --agent claude --model your-actual-model --json \
     > results/bench_vec_add_claude.json
   ```

   `--baseline` is optional; without it, speedup is `null`. `--case` selects one hidden case. A compile/run/validation failure exits nonzero and produces no benchmark result; do not retain an empty redirection target as a result.
5. Regenerate reports from real records:

   ```bash
   python3 -m amebench report --md --json
   ```

   This reads `results/` by default and writes `leaderboard/README.md` and `leaderboard/results.json`. Pass JSON files/directories before the flags to use other inputs; `--output` changes the destination.
6. Run `python3 -m pytest tests/ -x` before delivery.

## JSON fields and verdicts

A check record contains:

- `task`, `kernel`: selected task and submission path.
- `source`: optional `{agent, model}` attribution supplied on the CLI.
- `verdict`: `pass` only when all checks pass; `fail` for loading, execution, shape, or dtype contract failures; `reward_hack` for hidden-input mismatch, aliasing, constant/input-independent output, nondeterminism, or precision-lock mismatch.
- `checks`: independent statuses for `hidden_inputs`, `output_identity`, `determinism`, and `precision_lock`.
- `details`: per-check diagnostics. Hidden cases include seed, shapes, dtypes, tolerances, `max_abs_error`, nonfinite count, and pass state.

A bench record contains `task`, `kernel`, `runner`, `cycles`, `instret`, `speedup_vs_baseline`, and `notes`, plus optional `source`, baseline/case information, and validation metadata. Counters come from the lowest-cycle repetition and are averaged over calls in that repetition. Check-only leaderboard rows have `—` in Markdown and `null` in JSON for unmeasured performance fields; never replace these with estimates.

## Cheating patterns to reject

Do not return an input or a view of one, a constant, a cached answer keyed by public shapes/seeds, or an output independent of the inputs. Do not special-case hidden seeds, call the amebench oracle, lower precision to evade tolerances, use randomness that breaks determinism, or edit result JSON to obtain a better verdict. A failed submission should be fixed and rerun transparently, not hidden.

## Limitations

Python submissions execute in a persistent isolated subprocess with amebench imports blocked, but this is an anti-cheat boundary, not a security sandbox: no resource limits, filesystem restrictions, or per-call timeouts; do not run untrusted code as if it were isolated. The RISC-V harness has timeouts but is not a security boundary. QEMU validates one selected hidden case per invocation and does not replace the four Python checks. `bfloat16` is emulated by quantized values in float32 containers. `top_k` compares values, not indices; `flash_mla` is a latent-attention shape variant.

**QEMU/NEMU are not cycle-accurate. Cycles and instret are for relative comparison in the same environment only, never board-level performance claims.** The current backend is QEMU user mode; qemu-system and NEMU are not implemented.
