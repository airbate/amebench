# AGENTS.md

## Purpose

amebench is an MIT-licensed honesty benchmark and lie detector for LLM-generated RISC-V AME/RVV operator kernels. It combines parameterized CPU tasks, independent NumPy/PyTorch-optional oracles, four anti-cheat checks, a QEMU user-mode runner, and JSON/Markdown leaderboards.

## Repository map

- `amebench/tasks/*.yaml`: task contracts, hidden cases, distributions, and tolerances.
- `amebench/oracle.py`, `inputs.py`: independent reference evaluation and deterministic input generation.
- `amebench/verify.py`: Python kernel loading and the four checks.
- `amebench/runners/`: runner interface, QEMU backend, C ABI, and harness.
- `amebench/cli.py`, `report.py`, `perf.py`: `tasks`, `check`, `bench`, `perf` (`m3_perf_v1`), and `report` commands, protocol statistics/gating, and leaderboard generation.
- `examples/`: original Python and RISC-V submissions; `examples/agent/` contains attributed agent-written kernels.
- `tests/`: oracle, anti-cheat, report, and runner tests.
- `results/`: real command output consumed by the reporter.
- `leaderboard/`: generated Markdown and JSON; do not hand-edit rows.
- `skills/amebench/SKILL.md`: Claude Code workflow for using the benchmark.
- `reports/`: milestone evidence and actual command results.

## Setup and verification

Run from the repository root:

```bash
python3 -m pip install -e .
python3 -m pytest tests/ -x
python3 -m amebench tasks
python3 -m amebench check examples/vec_add.py --task vec_add --json
python3 -m amebench report --md --json
```

The QEMU backend additionally requires `riscv64-linux-gnu-gcc` and `qemu-riscv64`; `docker/Dockerfile` describes the toolchain. If tools are unavailable, record the skip/error honestly and leave performance fields unmeasured.

## Contribution rules

1. Keep all code and documentation original to this project and compatible with MIT. Do not copy xsai-blas or other external kernel code.
2. Never fabricate or beautify numbers, verdicts, test output, environment support, or attribution. Save real check/bench JSON under `results/`; regenerate `leaderboard/` with the CLI instead of editing rows manually. Failed checks remain failures until a real rerun says otherwise.
3. Preserve `null`/`—` for unmeasured values. Do not infer cycles, instructions, or speedups from correctness results.
4. Keep the QEMU/NEMU non-cycle-accurate disclaimer in user-facing reports. Counter data supports same-environment relative comparisons only, never board-level claims.
5. Add or update tests for behavior changes and run the full suite. Keep all four check statuses independent and JSON output finite and machine-readable.
6. Follow task YAML input order, shapes, dtypes, and output contract. Python kernels define `kernel(*inputs)`; C/assembly kernels export the ABI in `amebench_abi.h` and must not mutate inputs.
7. Treat submissions as untrusted: neither Python loading nor the RISC-V harness is a security sandbox. Do not weaken validation or error handling to make a submission pass.
8. Do not create a GitHub repository, push, or publish externally without explicit authorization.

See `README.md` for the public interface and `skills/amebench/SKILL.md` for the detailed agent workflow.
