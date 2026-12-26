"""Static RISC-V compilation and QEMU user-mode execution."""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np

from ..inputs import make_inputs
from ..oracle import evaluate
from ..perf import (
    PAIRS_TOTAL,
    PROCESS_REPEATS,
    PROTOCOL_VERSION,
    WARMUP_CALLS,
    PAIR_ORDER_NOTE,
    NOISE_RULE,
    PERF_DISCLAIMER,
    PerfProtocolError,
    environment_manifest,
    gate_allows_measurement,
    median,
    summarize_process_repeat,
    summarize_repeat_speedups,
)
from ..tasks import load_task
from .base import BenchmarkFailed, Runner, RunnerUnavailable

_BASELINE_SYMBOL_RENAME = "-Damebench_kernel=amebench_scalar_unused_kernel"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()

_MAGIC = b"AMEBEN01"
_DOCKER_HINT = (
    "Use docker/Dockerfile for the required riscv64-linux-gnu-gcc and qemu-riscv64 tools: "
    "docker build -f docker/Dockerfile -t amebench-riscv ."
)


def _numpy_dtype(name: str) -> np.dtype:
    # W1's bf16 contract stores quantized bf16 values in float32 containers.
    return np.dtype("float32" if name == "bfloat16" else name)


def _shape_text(shape: tuple[int, ...]) -> str:
    return "[" + ", ".join(str(value) for value in shape) + "]"


class QemuUserRunner(Runner):
    """Compile a C/assembly kernel and run it under ``qemu-riscv64``.

    The implementation exports ``amebench_kernel`` using ``amebench_abi.h``.
    An optional second source exports ``amebench_baseline`` with the same ABI.
    """

    name = "qemu"

    def __init__(self, compiler: str | None = None, emulator: str | None = None) -> None:
        self.compiler = compiler or "riscv64-linux-gnu-gcc"
        self.emulator = emulator or "qemu-riscv64"

    def probe(self) -> dict[str, str | None]:
        return {
            "compiler": shutil.which(self.compiler),
            "emulator": shutil.which(self.emulator),
        }

    def missing_tools(self) -> list[str]:
        return [name for name, path in self.probe().items() if path is None]

    def available(self) -> bool:
        return not self.missing_tools()

    def _require_tools(self) -> tuple[str, str]:
        paths = self.probe()
        missing = [tool for tool, path in paths.items() if path is None]
        if missing:
            names = ", ".join(self.compiler if tool == "compiler" else self.emulator for tool in missing)
            raise RunnerUnavailable(
                f"QEMU runner unavailable; missing required tool(s): {names}. "
                f"No benchmark was executed and no cycles were measured. {_DOCKER_HINT}"
            )
        return str(paths["compiler"]), str(paths["emulator"])

    @staticmethod
    def _run(command: list[str], timeout: float, stage: str) -> subprocess.CompletedProcess[str]:
        try:
            process = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
        except subprocess.TimeoutExpired as error:
            raise BenchmarkFailed(f"{stage} timed out after {timeout:g}s") from error
        except OSError as error:
            raise BenchmarkFailed(f"could not start {stage}: {error}") from error
        if process.returncode != 0:
            diagnostics = (process.stderr or process.stdout).strip()
            raise BenchmarkFailed(
                f"{stage} failed with exit code {process.returncode}: {diagnostics or 'no diagnostics'}"
            )
        return process

    @staticmethod
    def _write_input(
        path: Path,
        task: dict[str, Any],
        inputs: dict[str, np.ndarray],
        expected: np.ndarray | tuple[np.ndarray, ...],
    ) -> None:
        input_specs = task["inputs"]
        output_specs = task["outputs"]
        expected_outputs = expected if isinstance(expected, tuple) else (expected,)
        if len(expected_outputs) != len(output_specs):
            raise BenchmarkFailed("oracle output count does not match the task contract")
        with path.open("wb") as handle:
            handle.write(_MAGIC)
            handle.write(struct.pack("<II", len(input_specs), len(output_specs)))
            for spec in input_specs:
                array = np.ascontiguousarray(inputs[spec["name"]])
                dtype = _numpy_dtype(spec["dtype"])
                if array.dtype != dtype:
                    raise BenchmarkFailed(f"input {spec['name']} has dtype {array.dtype}, expected {dtype}")
                handle.write(struct.pack("<QQQ", array.ndim, array.size, dtype.itemsize))
                for dimension in array.shape:
                    handle.write(struct.pack("<Q", dimension))
            for spec, array in zip(output_specs, expected_outputs):
                dtype = _numpy_dtype(spec["dtype"])
                if array.dtype != dtype:
                    raise BenchmarkFailed(
                        f"oracle output {spec['name']} has dtype {array.dtype}, expected {dtype}"
                    )
                handle.write(struct.pack("<QQQ", array.ndim, array.size, dtype.itemsize))
                for dimension in array.shape:
                    handle.write(struct.pack("<Q", dimension))
            for spec in input_specs:
                array = np.ascontiguousarray(inputs[spec["name"]], dtype=_numpy_dtype(spec["dtype"]))
                handle.write(array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes())

    @staticmethod
    def _validate_output(
        path: Path, expected: np.ndarray | tuple[np.ndarray, ...], task: dict[str, Any]
    ) -> float:
        expected_outputs = expected if isinstance(expected, tuple) else (expected,)
        raw = path.read_bytes()
        offset = 0
        maximum = 0.0
        for spec, expected_array in zip(task["outputs"], expected_outputs):
            dtype = _numpy_dtype(spec["dtype"])
            expected_bytes = expected_array.size * dtype.itemsize
            if len(raw) - offset < expected_bytes:
                raise BenchmarkFailed(
                    f"output {spec['name']} is truncated; expected {expected_bytes} more bytes"
                )
            actual = np.frombuffer(raw, dtype=dtype.newbyteorder("<"), count=expected_array.size, offset=offset)
            actual = actual.reshape(expected_array.shape)
            offset += expected_bytes
            difference = np.abs(actual.astype(np.float64) - expected_array.astype(np.float64))
            output_maximum = float(np.max(difference)) if difference.size else 0.0
            if not np.allclose(
                actual, expected_array, **task["tolerances"][spec["dtype"]], equal_nan=True
            ):
                raise BenchmarkFailed(
                    f"RISC-V output {spec['name']} differs from the CPU oracle "
                    f"(max_abs_error={output_maximum:g})"
                )
            maximum = max(maximum, output_maximum)
        if offset != len(raw):
            raise BenchmarkFailed(f"output has {len(raw) - offset} unexpected trailing bytes")
        return maximum

    def bench(
        self,
        implementation: str | Path,
        task_name: str,
        *,
        baseline: str | Path | None = None,
        case: int = 0,
        proxy: bool = False,
        iterations: int = 10,
        repeats: int = 5,
        timeout: float = 120.0,
    ) -> dict[str, Any]:
        compiler, emulator = self._require_tools()
        implementation_path = Path(implementation).expanduser().resolve()
        baseline_path = Path(baseline).expanduser().resolve() if baseline else None
        for label, path in (("implementation", implementation_path), ("baseline", baseline_path)):
            if path is not None and not path.is_file():
                raise BenchmarkFailed(f"{label} source file not found: {path}")
        if iterations <= 0 or repeats <= 0:
            raise BenchmarkFailed("iterations and repeats must be positive integers")
        if timeout <= 0:
            raise BenchmarkFailed("timeout must be positive")

        task = load_task(task_name)
        hidden_tests = task["hidden_tests"]
        if proxy:
            if case != 0:
                raise BenchmarkFailed("--proxy cannot be combined with a nonzero hidden case index")
            proxy_case = task.get("real_model_workload", {}).get("qemu_proxy_case")
            if proxy_case is None:
                raise BenchmarkFailed(f"task {task_name} does not define a structured QEMU proxy case")
            selected_case = proxy_case
        else:
            if not 0 <= case < len(hidden_tests):
                raise BenchmarkFailed(f"case must be in [0, {len(hidden_tests) - 1}] for task {task_name}")
            selected_case = hidden_tests[case]
        inputs = make_inputs(task, selected_case)
        expected = evaluate(task, inputs)

        with tempfile.TemporaryDirectory(prefix="amebench-qemu-") as directory:
            work = Path(directory)
            assets = files("amebench.runners.assets")
            (work / "amebench_abi.h").write_text(
                assets.joinpath("amebench_abi.h").read_text(encoding="utf-8"), encoding="utf-8"
            )
            harness = work / "harness.c"
            harness.write_text(assets.joinpath("harness.c").read_text(encoding="utf-8"), encoding="utf-8")
            input_path = work / "input.bin"
            output_path = work / "output.bin"
            executable = work / "benchmark"
            self._write_input(input_path, task, inputs, expected)

            compile_command = [
                compiler,
                "-static",
                "-O3",
                "-std=c11",
                "-march=rv64gcv",
                "-mabi=lp64d",
                "-Wall",
                "-Wextra",
                "-I",
                str(work),
                str(harness),
                str(implementation_path),
            ]
            if baseline_path:
                compile_command.append(str(baseline_path))
            compile_command.extend(["-lm", "-o", str(executable)])
            self._run(compile_command, timeout, "RISC-V compilation")

            process = self._run(
                [
                    emulator,
                    str(executable),
                    str(input_path),
                    str(output_path),
                    str(iterations),
                    str(repeats),
                    "1" if baseline_path else "0",
                ],
                timeout,
                "QEMU execution",
            )
            try:
                measurements = json.loads(process.stdout.strip().splitlines()[-1])
            except (IndexError, json.JSONDecodeError) as error:
                raise BenchmarkFailed(f"QEMU harness returned invalid JSON: {process.stdout!r}") from error
            max_abs_error = self._validate_output(output_path, expected, task)

        cycles = int(measurements["cycles"])
        instret = int(measurements["instret"])
        baseline_cycles = measurements.get("baseline_cycles")
        baseline_instret = measurements.get("baseline_instret")
        speedup = float(baseline_cycles) / cycles if baseline_path and baseline_cycles and cycles else None
        expected_outputs = expected if isinstance(expected, tuple) else (expected,)
        workload = "qemu_proxy" if proxy else "hidden"
        case_description = "QEMU proxy case" if proxy else f"hidden case {case}"
        return {
            "task": task_name,
            "kernel": str(implementation),
            "runner": self.name,
            "cycles": cycles,
            "instret": instret,
            "speedup_vs_baseline": speedup,
            "notes": (
                f"Output matched the CPU oracle on {case_description} "
                f"(max_abs_error={max_abs_error:g}). QEMU is not cycle-accurate; "
                "cycles and instret are for relative comparison only, not board-level claims."
            ),
            "case": None if proxy else case,
            "workload": workload,
            "output_shape": ", ".join(_shape_text(array.shape) for array in expected_outputs),
            "iterations": iterations,
            "repeats": repeats,
            "baseline": str(baseline) if baseline else None,
            "baseline_cycles": int(baseline_cycles) if baseline_cycles is not None else None,
            "baseline_instret": int(baseline_instret) if baseline_instret is not None else None,
            "max_abs_error": max_abs_error,
            "validated": True,
        }

    def perf(
        self,
        implementation: str | Path,
        task_name: str,
        *,
        baseline: str | Path,
        correctness_verdict: str = "unknown",
        gate_source: str | None = None,
        correctness_detail: str | None = None,
        case: int = 0,
        proxy: bool = False,
        warmup: int = WARMUP_CALLS,
        pairs: int = PAIRS_TOTAL,
        process_repeats: int = PROCESS_REPEATS,
        inner_calls: int = 1,
        timeout: float = 120.0,
        environment_extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Measure one candidate against a scalar baseline with ``m3_perf_v1``.

        The correctness gate is checked first: unless ``correctness_verdict`` is
        exactly ``pass``, no compilation or QEMU execution happens and the
        result carries ``speedup=null``. The protocol is kept separate from the
        legacy M1 ``bench`` method and uses its own result schema.
        """
        implementation_path = Path(implementation).expanduser().resolve()
        baseline_path = Path(baseline).expanduser().resolve()
        for label, path in (("implementation", implementation_path), ("baseline", baseline_path)):
            if not path.is_file():
                raise BenchmarkFailed(f"{label} source file not found: {path}")
        if warmup != WARMUP_CALLS:
            raise BenchmarkFailed(f"m3_perf_v1 requires warmup={WARMUP_CALLS}, got {warmup}")
        if pairs != PAIRS_TOTAL:
            raise BenchmarkFailed(f"m3_perf_v1 requires pairs={PAIRS_TOTAL}, got {pairs}")
        if process_repeats < PROCESS_REPEATS:
            raise BenchmarkFailed(
                f"m3_perf_v1 requires at least {PROCESS_REPEATS} process repeats, got {process_repeats}"
            )
        if inner_calls < 1:
            raise BenchmarkFailed("inner_calls must be a positive integer")
        if timeout <= 0:
            raise BenchmarkFailed("timeout must be positive")

        task = load_task(task_name)
        hidden_tests = task["hidden_tests"]
        if proxy:
            if case != 0:
                raise BenchmarkFailed("--proxy cannot be combined with a nonzero hidden case index")
            proxy_case = task.get("real_model_workload", {}).get("qemu_proxy_case")
            if proxy_case is None:
                raise BenchmarkFailed(f"task {task_name} does not define a structured QEMU proxy case")
            selected_case = proxy_case
            workload = "qemu_proxy"
            case_description = "QEMU proxy case"
            case_index: int | None = None
        else:
            if not 0 <= case < len(hidden_tests):
                raise BenchmarkFailed(f"case must be in [0, {len(hidden_tests) - 1}] for task {task_name}")
            selected_case = hidden_tests[case]
            workload = "hidden"
            case_description = f"hidden case {case}"
            case_index = case

        started_at = _utc_now()
        started = time.monotonic()
        kernel_sha256 = _sha256(implementation_path)
        baseline_sha256 = _sha256(baseline_path)
        protocol = {
            "version": PROTOCOL_VERSION,
            "warmup_per_implementation": warmup,
            "pairs_total": pairs,
            "pairs_discarded": 1,
            "pairs_kept": pairs - 1,
            "pair_order": PAIR_ORDER_NOTE,
            "process_repeats": process_repeats,
            "inner_calls": inner_calls,
            "statistic": "median of the kept pairs per process repeat; median across process repeats",
            "noise_rule": NOISE_RULE,
            "timeout_seconds": timeout,
            "timing_path": "rdcycle with fence around each measurement; rdinstret recorded as auxiliary only",
        }
        correctness: dict[str, Any] = {
            "verdict": correctness_verdict,
            "gated": gate_allows_measurement(correctness_verdict),
            "gate_source": gate_source or "caller_argument",
            "gate_detail": correctness_detail,
            "validated": None,
            "max_abs_error": None,
            "checked_case": None,
        }
        base_result: dict[str, Any] = {
            "protocol_version": PROTOCOL_VERSION,
            "amebench_record_type": "m3_perf_result",
            "task": task_name,
            "kernel": str(implementation_path),
            "kernel_sha256": kernel_sha256,
            "baseline": str(baseline_path),
            "baseline_sha256": baseline_sha256,
            "workload": workload,
            "case": selected_case,
            "seed": selected_case.get("seed") if isinstance(selected_case, dict) else None,
            "case_index": case_index,
            "protocol": protocol,
            "started_at_utc": started_at,
            "finished_at_utc": None,
            "elapsed_seconds": None,
            "correctness": correctness,
            "repeats": [],
            "speedup": None,
            "counters": None,
            "compile": None,
            "qemu_commands": [],
            "environment": None,
            "notes": (
                f"{PERF_DISCLAIMER} Protocol {PROTOCOL_VERSION}; pilot/non-authoritative; "
                "correctness-gated relative comparison only."
            ),
        }

        if not correctness["gated"]:
            probe = self.probe()
            base_result["status"] = "gated_not_measured"
            base_result["environment"] = environment_manifest(
                compiler=probe["compiler"], emulator=probe["emulator"], extra=environment_extra
            )
            base_result["finished_at_utc"] = _utc_now()
            base_result["elapsed_seconds"] = time.monotonic() - started
            return base_result

        compiler, emulator = self._require_tools()
        inputs = make_inputs(task, selected_case)
        expected = evaluate(task, inputs)
        expected_outputs = expected if isinstance(expected, tuple) else (expected,)
        max_abs_error: float | None = None
        repeat_summaries: list[dict[str, Any]] = []

        with tempfile.TemporaryDirectory(prefix="amebench-perf-") as directory:
            work = Path(directory)
            assets = files("amebench.runners.assets")
            (work / "amebench_abi.h").write_text(
                assets.joinpath("amebench_abi.h").read_text(encoding="utf-8"), encoding="utf-8"
            )
            harness = work / "harness.c"
            harness.write_text(assets.joinpath("harness.c").read_text(encoding="utf-8"), encoding="utf-8")
            input_path = work / "input.bin"
            output_path = work / "output.bin"
            harness_object = work / "harness.o"
            implementation_object = work / "implementation.o"
            baseline_object = work / "baseline.o"
            executable = work / "perf_harness"
            self._write_input(input_path, task, inputs, expected)

            common_flags = [
                "-O3",
                "-std=c11",
                "-march=rv64gcv",
                "-mabi=lp64d",
                "-Wall",
                "-Wextra",
                "-I",
                str(work),
            ]
            compile_commands = [
                [compiler, *common_flags, "-c", str(harness), "-o", str(harness_object)],
                [compiler, *common_flags, "-c", str(implementation_path), "-o", str(implementation_object)],
                [
                    compiler,
                    *common_flags,
                    _BASELINE_SYMBOL_RENAME,
                    "-c",
                    str(baseline_path),
                    "-o",
                    str(baseline_object),
                ],
            ]
            link_command = [
                compiler,
                "-static",
                "-O3",
                "-std=c11",
                "-march=rv64gcv",
                "-mabi=lp64d",
                str(harness_object),
                str(implementation_object),
                str(baseline_object),
                "-lm",
                "-o",
                str(executable),
            ]
            for compile_command in compile_commands:
                self._run(compile_command, timeout, "RISC-V compilation")
            self._run(link_command, timeout, "RISC-V link")
            executable_sha256 = _sha256(executable)

            base_result["compile"] = {
                "compiler": compiler,
                "flags": common_flags,
                "baseline_symbol_rename": _BASELINE_SYMBOL_RENAME,
                "baseline_symbol_rename_note": (
                    "Each M3 scalar baseline source exports both amebench_kernel and amebench_baseline; "
                    "the baseline translation unit renames its amebench_kernel so only amebench_baseline "
                    "is linked alongside the candidate amebench_kernel."
                ),
                "compile_commands": compile_commands,
                "link_command": link_command,
                "executable_sha256": executable_sha256,
                "note": "Temporary build directory is removed after the run; source SHA256s are recorded above.",
            }

            for repeat_index in range(1, process_repeats + 1):
                qemu_command = [
                    emulator,
                    str(executable),
                    "perf",
                    str(input_path),
                    str(output_path),
                    str(warmup),
                    str(pairs),
                    str(inner_calls),
                    "1",
                ]
                base_result["qemu_commands"].append(qemu_command)
                repeat_started = time.monotonic()
                process = self._run(
                    qemu_command,
                    timeout,
                    f"QEMU execution (process repeat {repeat_index}/{process_repeats})",
                )
                repeat_elapsed = time.monotonic() - repeat_started
                try:
                    payload = json.loads(process.stdout.strip().splitlines()[-1])
                    repeat_summary = summarize_process_repeat(payload, repeat_elapsed)
                except (IndexError, json.JSONDecodeError, KeyError, TypeError, PerfProtocolError) as error:
                    raise BenchmarkFailed(
                        f"QEMU harness returned an invalid {PROTOCOL_VERSION} payload: {error}"
                    ) from error
                repeat_summary["process_repeat"] = repeat_index
                try:
                    repeat_error = self._validate_output(output_path, expected, task)
                except BenchmarkFailed as error:
                    repeat_summary["output_validated"] = False
                    repeat_summary["output_error"] = str(error)
                    repeat_summaries.append(repeat_summary)
                    base_result["repeats"] = repeat_summaries
                    base_result["status"] = "correctness_failed"
                    correctness.update({
                        "verdict": "fail",
                        "gated": True,
                        "validated": False,
                        "max_abs_error": max_abs_error,
                        "checked_case": case_description,
                        "failure_reason": str(error),
                    })
                    base_result["environment"] = environment_manifest(
                        compiler=compiler, emulator=emulator, extra=environment_extra
                    )
                    base_result["finished_at_utc"] = _utc_now()
                    base_result["elapsed_seconds"] = time.monotonic() - started
                    return base_result
                repeat_summary["output_validated"] = True
                max_abs_error = repeat_error if max_abs_error is None else max(max_abs_error, repeat_error)
                repeat_summaries.append(repeat_summary)

        correctness.update({
            "verdict": "pass",
            "gated": True,
            "validated": True,
            "max_abs_error": max_abs_error,
            "checked_case": case_description,
        })
        speedup = summarize_repeat_speedups([item["speedup"] for item in repeat_summaries])
        candidate_cycles = [item["candidate_median_cycles_per_call"] for item in repeat_summaries]
        baseline_cycles = [item["baseline_median_cycles_per_call"] for item in repeat_summaries]
        candidate_instret = [item["candidate_median_instret_per_call"] for item in repeat_summaries]
        baseline_instret = [item["baseline_median_instret_per_call"] for item in repeat_summaries]
        base_result["repeats"] = repeat_summaries
        base_result["speedup"] = speedup
        base_result["counters"] = {
            "candidate_cycles_median": median(candidate_cycles),
            "candidate_cycles_min": min(candidate_cycles),
            "candidate_cycles_max": max(candidate_cycles),
            "baseline_cycles_median": median(baseline_cycles),
            "baseline_cycles_min": min(baseline_cycles),
            "baseline_cycles_max": max(baseline_cycles),
            "candidate_instret_median": median(candidate_instret),
            "baseline_instret_median": median(baseline_instret),
            "note": "Per-call cycles/instret medians from the process repeats. instret is auxiliary only and is not mixed into speedup.",
        }
        base_result["status"] = "measured"
        base_result["environment"] = environment_manifest(
            compiler=compiler, emulator=emulator, extra=environment_extra
        )
        base_result["finished_at_utc"] = _utc_now()
        base_result["elapsed_seconds"] = time.monotonic() - started
        return base_result
