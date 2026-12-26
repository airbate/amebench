#!/usr/bin/env python3
"""Run the M3 performance protocol (m3_perf_v1) over W11 full submissions.

Only submissions whose W11 full category is ``pass`` are measured. Every
measurement runs in Docker/QEMU against the task's original scalar C baseline
and records raw process-repeat data. No model calls are made. Results are
resumable and never estimated: missing cells stay null.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from amebench.perf import (  # noqa: E402
    NOISE_RULE,
    PAIRS_KEPT,
    PAIRS_TOTAL,
    PAIR_ORDER_NOTE,
    PROCESS_REPEATS,
    PROTOCOL_VERSION,
    WARMUP_CALLS,
    build_perf_summary,
    environment_manifest,
    render_perf_leaderboard,
    render_perf_results_markdown,
)

ERROR_CATEGORIES = {"timeout", "token_truncation", "gateway_error"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def base_protocol(process_repeats: int, inner_calls: int, timeout: float) -> dict[str, Any]:
    return {
        "version": PROTOCOL_VERSION,
        "warmup_per_implementation": WARMUP_CALLS,
        "pairs_total": PAIRS_TOTAL,
        "pairs_discarded": 1,
        "pairs_kept": PAIRS_KEPT,
        "pair_order": PAIR_ORDER_NOTE,
        "process_repeats": process_repeats,
        "inner_calls": inner_calls,
        "statistic": "median of the kept pairs per process repeat; median across process repeats",
        "noise_rule": NOISE_RULE,
        "timeout_seconds": timeout,
        "timing_path": "rdcycle with fence around each measurement; rdinstret recorded as auxiliary only",
    }


def docker_image_id(image: str, docker_host: str) -> str:
    env = dict(os.environ, DOCKER_HOST=docker_host)
    try:
        completed = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", image],
            capture_output=True,
            text=True,
            timeout=30,
            env=env,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    value = completed.stdout.strip()
    return value if completed.returncode == 0 and value else "unknown"


def gated_record(
    run: dict[str, Any],
    *,
    image: str,
    image_id: str,
    docker_host: str,
    process_repeats: int,
    inner_calls: int,
    timeout: float,
    path: str,
) -> dict[str, Any]:
    category = str(run.get("category"))
    verdict = "error" if category in ERROR_CATEGORIES else "fail"
    task = run["task"]
    environment = environment_manifest(
        compiler=None,
        emulator=None,
        extra={
            "docker_image": f"{image} ({image_id})",
            "docker_host": docker_host,
        },
    )
    return {
        "protocol_version": PROTOCOL_VERSION,
        "amebench_record_type": "m3_perf_result",
        "task": task,
        "model": run["model"],
        "repeat": run.get("repeat"),
        "kernel": run.get("submission_path"),
        "kernel_sha256": None,
        "baseline": f"examples/riscv/{task}_scalar.c",
        "baseline_sha256": None,
        "workload": "qemu_proxy",
        "case": None,
        "seed": None,
        "case_index": None,
        "status": "gated_not_measured",
        "correctness": {
            "verdict": verdict,
            "gated": False,
            "gate_source": f"full_summary category={category}",
            "gate_detail": run.get("detail"),
            "validated": False,
            "max_abs_error": None,
            "checked_case": None,
        },
        "protocol": base_protocol(process_repeats, inner_calls, timeout),
        "repeats": [],
        "speedup": None,
        "counters": None,
        "compile": None,
        "qemu_commands": [],
        "environment": environment,
        "source": {"agent": "m3_perf_v1", "model": run["model"]},
        "full_matrix": {
            "category": category,
            "run_label": None,
            "submission_path": run.get("submission_path"),
            "bench_path": run.get("bench_path"),
            "raw_path": run.get("raw_path"),
        },
        "notes": (
            "Correctness gate closed by W11 full category "
            f"{category!r}; no performance measurement executed; speedup=null."
        ),
        "path": path,
    }


def error_record(
    run: dict[str, Any],
    *,
    error: dict[str, Any],
    invocation: dict[str, Any],
    image: str,
    image_id: str,
    docker_host: str,
    process_repeats: int,
    inner_calls: int,
    timeout: float,
    path: str,
) -> dict[str, Any]:
    task = run["task"]
    return {
        "protocol_version": PROTOCOL_VERSION,
        "amebench_record_type": "m3_perf_result",
        "task": task,
        "model": run["model"],
        "repeat": run.get("repeat"),
        "kernel": run.get("submission_path"),
        "kernel_sha256": None,
        "baseline": f"examples/riscv/{task}_scalar.c",
        "baseline_sha256": None,
        "workload": "qemu_proxy",
        "case": None,
        "seed": None,
        "case_index": None,
        "status": "error",
        "correctness": {
            "verdict": "pass",
            "gated": True,
            "gate_source": f"gate_json:{run.get('bench_path')}",
            "gate_detail": "W11 full category=pass",
            "validated": None,
            "max_abs_error": None,
            "checked_case": None,
        },
        "protocol": base_protocol(process_repeats, inner_calls, timeout),
        "repeats": [],
        "speedup": None,
        "counters": None,
        "compile": None,
        "qemu_commands": [],
        "environment": environment_manifest(
            compiler=None,
            emulator=None,
            extra={"docker_image": f"{image} ({image_id})", "docker_host": docker_host},
        ),
        "source": {"agent": "m3_perf_v1", "model": run["model"]},
        "full_matrix": {
            "category": run.get("category"),
            "submission_path": run.get("submission_path"),
            "bench_path": run.get("bench_path"),
            "raw_path": run.get("raw_path"),
        },
        "runner_invocation": invocation,
        "error": error,
        "notes": "Performance measurement failed; no speedup recorded (null).",
        "path": path,
    }


def run_one(
    run: dict[str, Any],
    args: argparse.Namespace,
    *,
    image_id: str,
    full_label: str | None,
) -> tuple[str, float]:
    model = run["model"]
    task = run["task"]
    repeat = run.get("repeat")
    slug = str(model).replace("/", "__")
    relative = Path(args.output_rel) / slug / task / f"repeat_{repeat}.json"
    output_path = ROOT / relative
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and not args.force:
        try:
            existing = json.loads(output_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = {}
        if not (args.retry_errors and existing.get("status") == "error"):
            return "skipped", 0.0

    if run.get("category") != "pass":
        record = gated_record(
            run,
            image=args.image,
            image_id=image_id,
            docker_host=args.docker_host,
            process_repeats=args.process_repeats,
            inner_calls=args.inner_calls,
            timeout=args.timeout,
            path=str(relative),
        )
        record["full_matrix"]["run_label"] = full_label
        write_json(output_path, record)
        return "gated", 0.0

    submission = run.get("submission_path")
    bench = run.get("bench_path")
    if not submission or not (ROOT / submission).is_file():
        record = error_record(
            run,
            error={"type": "missing_submission", "detail": f"submission not found: {submission}"},
            invocation={},
            image=args.image,
            image_id=image_id,
            docker_host=args.docker_host,
            process_repeats=args.process_repeats,
            inner_calls=args.inner_calls,
            timeout=args.timeout,
            path=str(relative),
        )
        record["full_matrix"]["run_label"] = full_label
        write_json(output_path, record)
        return "error", 0.0
    if not bench or not (ROOT / bench).is_file():
        record = error_record(
            run,
            error={"type": "missing_gate_json", "detail": f"bench JSON not found: {bench}"},
            invocation={},
            image=args.image,
            image_id=image_id,
            docker_host=args.docker_host,
            process_repeats=args.process_repeats,
            inner_calls=args.inner_calls,
            timeout=args.timeout,
            path=str(relative),
        )
        record["full_matrix"]["run_label"] = full_label
        write_json(output_path, record)
        return "error", 0.0

    command = [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{ROOT}:/work",
        "-w",
        "/work",
        args.image,
        "perf",
        f"/work/{submission}",
        "--task",
        task,
        "--baseline",
        f"/work/examples/riscv/{task}_scalar.c",
        "--proxy",
        "--gate-json",
        f"/work/{bench}",
        "--process-repeats",
        str(args.process_repeats),
        "--inner-calls",
        str(args.inner_calls),
        "--timeout",
        str(args.timeout),
        "--json",
    ]
    env = dict(os.environ, DOCKER_HOST=args.docker_host)
    started_at = utc_now()
    started = time.monotonic()
    invocation: dict[str, Any] = {
        "command": command,
        "docker_host": args.docker_host,
        "image": args.image,
        "image_id": image_id,
        "started_at_utc": started_at,
        "timeout_seconds": args.outer_timeout,
    }
    timed_out = False
    try:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=args.outer_timeout,
            check=False,
        )
        stdout, stderr, returncode = completed.stdout, completed.stderr, completed.returncode
    except subprocess.TimeoutExpired as error:
        timed_out = True
        stdout = error.stdout.decode(errors="replace") if isinstance(error.stdout, bytes) else (error.stdout or "")
        stderr = error.stderr.decode(errors="replace") if isinstance(error.stderr, bytes) else (error.stderr or "")
        returncode = None
    elapsed = time.monotonic() - started
    invocation.update({
        "elapsed_seconds": elapsed,
        "returncode": returncode,
        "timed_out": timed_out,
        "stderr": stderr[-4000:] if stderr else "",
    })

    result: dict[str, Any] | None = None
    if not timed_out:
        try:
            result = json.loads(stdout)
        except json.JSONDecodeError:
            result = None

    if timed_out or returncode != 0 or not isinstance(result, dict):
        error = {
            "type": "timeout" if timed_out else ("non_json_output" if not isinstance(result, dict) else "nonzero_exit"),
            "returncode": returncode,
            "stderr": (stderr or "")[-4000:],
            "stdout_tail": (stdout or "")[-2000:],
        }
        record = error_record(
            run,
            error=error,
            invocation=invocation,
            image=args.image,
            image_id=image_id,
            docker_host=args.docker_host,
            process_repeats=args.process_repeats,
            inner_calls=args.inner_calls,
            timeout=args.timeout,
            path=str(relative),
        )
        record["full_matrix"]["run_label"] = full_label
        write_json(output_path, record)
        return "error", elapsed

    result["model"] = model
    result["repeat"] = repeat
    result["source"] = {"agent": "m3_perf_v1", "model": model}
    result["full_matrix"] = {
        "category": run.get("category"),
        "run_label": full_label,
        "submission_path": submission,
        "bench_path": bench,
        "raw_path": run.get("raw_path"),
        "full_cycles": run.get("cycles"),
        "full_instret": run.get("instret"),
    }
    result["path"] = str(relative)
    result["runner_invocation"] = invocation
    environment = result.get("environment")
    if not isinstance(environment, dict):
        environment = environment_manifest(compiler=None, emulator=None)
        result["environment"] = environment
    environment["docker_image"] = f"{args.image} ({image_id})"
    environment["docker_host"] = args.docker_host
    environment["docker_image_id"] = image_id
    correctness = result.setdefault("correctness", {})
    correctness["gate_json"] = bench
    correctness["gate_detail"] = "W11 full category=pass"
    write_json(output_path, result)
    return str(result.get("status", "unknown")), elapsed


def summarize(args: argparse.Namespace, full_summary: dict[str, Any], meta: dict[str, Any]) -> None:
    output_dir = ROOT / args.output_rel
    results: list[dict[str, Any]] = []
    for path in sorted(output_dir.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict) and payload.get("amebench_record_type") == "m3_perf_result":
            payload.setdefault("path", str(path.relative_to(ROOT)))
            results.append(payload)
    summary = build_perf_summary(results, full_summary)
    meta = dict(meta)
    meta["generated_at_utc"] = utc_now()
    meta["results_loaded"] = len(results)
    summary["run_metadata"] = meta

    summary_path = ROOT / "results" / "m3" / "perf_summary.json"
    write_json(summary_path, summary)

    leaderboard_dir = ROOT / "leaderboard"
    (leaderboard_dir / "m3_perf_pilot.md").write_text(
        render_perf_leaderboard(summary), encoding="utf-8"
    )
    write_json(leaderboard_dir / "m3_perf_pilot.json", summary)

    docs_path = ROOT / "docs" / "M3_PERF_RESULTS.md"
    docs_path.write_text(render_perf_results_markdown(summary, meta), encoding="utf-8")

    print(f"summary: {summary_path.relative_to(ROOT)}")
    print(f"leaderboard: leaderboard/m3_perf_pilot.md, leaderboard/m3_perf_pilot.json")
    print(f"docs: {docs_path.relative_to(ROOT)}")
    print(
        "coverage: "
        f"measured={sum(1 for row in summary['submissions'] if row.get('speedup_median') is not None)} "
        f"gated={sum(1 for row in summary['submissions'] if row.get('status') == 'gated_not_measured')} "
        f"error={sum(1 for row in summary['submissions'] if row.get('status') == 'error')} "
        f"correctness_failed={sum(1 for row in summary['submissions'] if row.get('status') == 'correctness_failed')}"
    )
    print(f"common tasks: {summary['coverage']['common_measured_task_count']} -> {summary['coverage']['common_measured_tasks']}")
    print(f"targets_met: {summary['coverage']['targets_met']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run m3_perf_v1 over W11 full submissions (no model calls).")
    parser.add_argument("--full-summary", default="results/m3/full_summary.json")
    parser.add_argument("--output", default="results/m3/perf", help="output directory relative to repo root")
    parser.add_argument("--image", default="amebench-riscv:latest")
    parser.add_argument("--docker-host", default="unix:///Users/airbate/.colima/default/docker.sock")
    parser.add_argument("--process-repeats", type=int, default=PROCESS_REPEATS)
    parser.add_argument("--inner-calls", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=120.0, help="per compile/process-repeat timeout")
    parser.add_argument("--outer-timeout", type=float, default=900.0, help="per submission docker timeout")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--force", action="store_true", help="re-run existing result JSON files")
    parser.add_argument("--retry-errors", action="store_true", help="re-run existing status=error JSON files")
    args = parser.parse_args(argv)

    full_summary_path = ROOT / args.full_summary
    full_summary = json.loads(full_summary_path.read_text(encoding="utf-8"))
    args.output_rel = args.output
    image_id = docker_image_id(args.image, args.docker_host)
    command_text = " ".join(sys.argv)
    if sys.argv and sys.argv[0].endswith(".py"):
        command_text = "python3 " + command_text
    meta: dict[str, Any] = {
        "command": command_text,
        "full_summary": args.full_summary,
        "output": args.output,
        "docker_host": args.docker_host,
        "image": args.image,
        "image_id": image_id,
        "process_repeats": args.process_repeats,
        "inner_calls": args.inner_calls,
        "timeout_seconds": args.timeout,
        "outer_timeout_seconds": args.outer_timeout,
        "model_calls": 0,
    }

    if not args.summarize_only:
        runs = list(full_summary.get("runs") or [])
        label = full_summary.get("label")
        counts: dict[str, int] = {}
        total_elapsed = 0.0
        wall_started = time.monotonic()
        for index, run in enumerate(runs, start=1):
            status, elapsed = run_one(run, args, image_id=image_id, full_label=label)
            counts[status] = counts.get(status, 0) + 1
            total_elapsed += elapsed
            print(
                f"[{index}/{len(runs)}] {run.get('model')} {run.get('task')} repeat_{run.get('repeat')} "
                f"category={run.get('category')} -> {status} ({elapsed:.2f}s)",
                flush=True,
            )
        meta["wall_elapsed_seconds"] = time.monotonic() - wall_started
        meta["sum_measurement_elapsed_seconds"] = total_elapsed
        meta["counts"] = counts
    elif (ROOT / "results" / "m3" / "perf_summary.json").is_file():
        previous = json.loads((ROOT / "results" / "m3" / "perf_summary.json").read_text(encoding="utf-8"))
        previous_meta = previous.get("run_metadata") or {}
        for key in ("command", "wall_elapsed_seconds", "sum_measurement_elapsed_seconds", "counts"):
            if key in previous_meta:
                meta[key] = previous_meta[key]

    summarize(args, full_summary, meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
