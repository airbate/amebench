"""M3 performance protocol (``m3_perf_v1``): statistics, gating, and summaries.

The protocol is intentionally separate from the M1 ``bench`` protocol. It
measures a correctness-gated candidate against a scalar C baseline in the same
QEMU environment with interleaved pairs and process-level repeats. QEMU/NEMU
are not cycle-accurate; every number here is a same-environment relative
observation, never a board-level claim.
"""

from __future__ import annotations

import math
import os
import platform
import statistics
import subprocess
from typing import Any, Iterable, Mapping

PROTOCOL_VERSION = "m3_perf_v1"
WARMUP_CALLS = 10
PAIRS_TOTAL = 101
PAIRS_DISCARDED = 1
PAIRS_KEPT = PAIRS_TOTAL - PAIRS_DISCARDED
PROCESS_REPEATS = 5
NOISE_MAD_RATIO_LIMIT = 0.10

PERF_DISCLAIMER = (
    "QEMU/NEMU are not cycle-accurate. Cycles and instret include harness and "
    "timing-path overhead and support only same-environment, same-protocol "
    "relative comparison, never board-level cycles, frequency, bandwidth, or "
    "power claims."
)

PAIR_ORDER_NOTE = (
    "Within each process repeat: 10 untimed warmup calls per implementation, "
    "then 101 interleaved candidate/baseline pairs; even pair indices run "
    "candidate first, odd pair indices run baseline first; pair 0 is discarded; "
    "medians are taken over the remaining 100 pairs per implementation."
)

NOISE_RULE = (
    "noisy/no_clear_winner when MAD/median of the process-repeat speedups > 0.10 "
    "or when the repeat speedup range strictly crosses 1.0 (min < 1.0 < max)."
)


class PerfProtocolError(ValueError):
    """Raised when a harness payload violates the m3_perf_v1 contract."""


def median(values: Iterable[float]) -> float | None:
    data = [float(value) for value in values]
    if not data:
        return None
    return float(statistics.median(data))


def mad(values: Iterable[float]) -> float | None:
    """Median absolute deviation around the median (unscaled)."""
    data = [float(value) for value in values]
    if not data:
        return None
    center = statistics.median(data)
    return float(statistics.median(abs(value - center) for value in data))


def geomean(values: Iterable[float]) -> float | None:
    data = [float(value) for value in values]
    if not data:
        return None
    if any(not math.isfinite(value) or value <= 0 for value in data):
        raise ValueError("geomean requires finite positive values")
    return float(math.exp(sum(math.log(value) for value in data) / len(data)))


def summarize_repeat_speedups(repeat_speedups: Iterable[float]) -> dict[str, Any]:
    """Aggregate process-level repeat speedups into the m3_perf_v1 summary."""
    values = [float(value) for value in repeat_speedups]
    if not values:
        return {
            "statistic": "median_of_process_repeat_speedups",
            "median": None,
            "min": None,
            "max": None,
            "mad": None,
            "mad_over_median": None,
            "range_crosses_one": None,
            "noise_status": None,
            "noisy": None,
            "repeat_speedups": [],
        }
    center = median(values)
    assert center is not None
    deviation = mad(values)
    assert deviation is not None
    minimum = min(values)
    maximum = max(values)
    mad_ratio = deviation / center if center else None
    crosses = minimum < 1.0 < maximum
    noisy = bool((mad_ratio is not None and mad_ratio > NOISE_MAD_RATIO_LIMIT) or crosses)
    return {
        "statistic": "median_of_process_repeat_speedups",
        "median": center,
        "min": minimum,
        "max": maximum,
        "mad": deviation,
        "mad_over_median": mad_ratio,
        "range_crosses_one": crosses,
        "noise_status": "noisy_no_clear_winner" if noisy else "clear",
        "noisy": noisy,
        "repeat_speedups": values,
    }


def summarize_process_repeat(payload: Mapping[str, Any], elapsed_seconds: float | None = None) -> dict[str, Any]:
    """Validate one harness process-repeat JSON payload and compute its medians."""
    if payload.get("mode") != PROTOCOL_VERSION:
        raise PerfProtocolError(f"unexpected harness mode: {payload.get('mode')!r}")
    warmup = int(payload["warmup"])
    pairs_total = int(payload["pairs_total"])
    pairs_discarded = int(payload["pairs_discarded"])
    pairs_kept = int(payload["pairs_kept"])
    inner_calls = int(payload["inner_calls"])
    if warmup != WARMUP_CALLS:
        raise PerfProtocolError(f"warmup must be {WARMUP_CALLS}, got {warmup}")
    if pairs_total != PAIRS_TOTAL or pairs_discarded != PAIRS_DISCARDED or pairs_kept != PAIRS_KEPT:
        raise PerfProtocolError(
            f"expected {PAIRS_TOTAL} pairs with {PAIRS_DISCARDED} discarded and {PAIRS_KEPT} kept; "
            f"got total={pairs_total}, discarded={pairs_discarded}, kept={pairs_kept}"
        )
    if inner_calls < 1:
        raise PerfProtocolError("inner_calls must be positive")
    arrays: dict[str, list[int]] = {}
    for key in ("candidate_cycles", "baseline_cycles", "candidate_instret", "baseline_instret"):
        values = payload.get(key)
        if not isinstance(values, list) or len(values) != pairs_kept:
            raise PerfProtocolError(f"{key} must contain {pairs_kept} samples")
        converted = []
        for value in values:
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise PerfProtocolError(f"{key} contains a non-positive or non-integer sample")
            converted.append(value)
        arrays[key] = converted

    candidate_cycles = median(arrays["candidate_cycles"])
    baseline_cycles = median(arrays["baseline_cycles"])
    candidate_instret = median(arrays["candidate_instret"])
    baseline_instret = median(arrays["baseline_instret"])
    assert candidate_cycles is not None and baseline_cycles is not None
    assert candidate_instret is not None and baseline_instret is not None
    if candidate_cycles <= 0 or baseline_cycles <= 0:
        raise PerfProtocolError("median cycles must be positive")
    return {
        "warmup": warmup,
        "pairs_total": pairs_total,
        "pairs_discarded": pairs_discarded,
        "pairs_kept": pairs_kept,
        "inner_calls": inner_calls,
        "candidate_median_cycles_total": candidate_cycles,
        "baseline_median_cycles_total": baseline_cycles,
        "candidate_median_cycles_per_call": candidate_cycles / inner_calls,
        "baseline_median_cycles_per_call": baseline_cycles / inner_calls,
        "candidate_median_instret_total": candidate_instret,
        "baseline_median_instret_total": baseline_instret,
        "candidate_median_instret_per_call": candidate_instret / inner_calls,
        "baseline_median_instret_per_call": baseline_instret / inner_calls,
        "speedup": baseline_cycles / candidate_cycles,
        "elapsed_seconds": elapsed_seconds,
        "candidate_cycles": arrays["candidate_cycles"],
        "baseline_cycles": arrays["baseline_cycles"],
        "candidate_instret": arrays["candidate_instret"],
        "baseline_instret": arrays["baseline_instret"],
    }


def _first_line(text: str | None) -> str | None:
    if not text:
        return None
    for line in text.strip().splitlines():
        if line.strip():
            return line.strip()
    return None


def _version(command: str | None) -> str | None:
    if not command:
        return None
    try:
        completed = subprocess.run([command, "--version"], capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return _first_line(completed.stdout or completed.stderr)


def environment_manifest(
    *,
    compiler: str | None,
    emulator: str | None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect a best-effort environment manifest; unknown fields stay null/unknown."""
    manifest: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "compiler": compiler,
        "compiler_version": _version(compiler),
        "emulator": emulator,
        "emulator_version": _version(emulator),
        "emulator_mode": "qemu-user",
        "cycle_accurate": False,
        "hardware_cache_model": "unknown (QEMU user mode does not simulate hardware caches)",
        "board": "unknown",
        "frequency_hz": None,
        "power_watts": None,
        "peak_memory_bytes": None,
        "docker_image": "unknown",
    }
    if extra:
        manifest.update(dict(extra))
    return manifest


def gate_allows_measurement(correctness_verdict: str | None) -> bool:
    """Only an explicit ``pass`` verdict opens the performance gate."""
    return correctness_verdict == "pass"


def read_gate_verdict(path: str | Any, task: str | None = None) -> tuple[str, str]:
    """Read a prior check/bench/matrix record and return ``(verdict, detail)``."""
    import json
    from pathlib import Path

    source = Path(path).expanduser()
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise PerfProtocolError(f"cannot read correctness gate JSON {source}: {error}") from error
    if isinstance(payload, list):
        payload = payload[0] if payload else {}
    if not isinstance(payload, dict):
        raise PerfProtocolError(f"correctness gate JSON {source} must contain an object")
    if task and payload.get("task") and payload.get("task") != task:
        raise PerfProtocolError(
            f"correctness gate JSON is for task {payload.get('task')!r}, not {task!r}"
        )
    if "validated" in payload:
        return ("pass" if payload.get("validated") is True else "fail"), f"validated={payload.get('validated')!r}"
    if "verdict" in payload:
        verdict = str(payload.get("verdict"))
        if verdict == "pass":
            return "pass", "check verdict=pass"
        if verdict == "error":
            return "error", "check verdict=error"
        return "fail", f"check verdict={verdict}"
    if "category" in payload:
        category = str(payload.get("category"))
        if category == "pass":
            return "pass", "matrix category=pass"
        if category in {"timeout", "token_truncation", "gateway_error"}:
            return "error", f"matrix category={category}"
        return "fail", f"matrix category={category}"
    raise PerfProtocolError(
        f"correctness gate JSON {source} has no validated/verdict/category field"
    )


def _submission_row(result: Mapping[str, Any]) -> dict[str, Any]:
    speedup = result.get("speedup")
    correctness = result.get("correctness") or {}
    counters = result.get("counters") or {}
    measured = isinstance(speedup, Mapping) and speedup.get("median") is not None
    return {
        "model": result.get("model"),
        "task": result.get("task"),
        "repeat": result.get("repeat"),
        "kernel": result.get("kernel"),
        "status": result.get("status"),
        "correctness_verdict": correctness.get("verdict"),
        "gate_detail": correctness.get("gate_detail"),
        "validated": correctness.get("validated"),
        "speedup_median": speedup.get("median") if measured else None,
        "speedup_min": speedup.get("min") if measured else None,
        "speedup_max": speedup.get("max") if measured else None,
        "mad_over_median": speedup.get("mad_over_median") if measured else None,
        "noise_status": speedup.get("noise_status") if measured else None,
        "noisy": speedup.get("noisy") if measured else None,
        "max_abs_error": correctness.get("max_abs_error"),
        "candidate_cycles_median": counters.get("candidate_cycles_median") if measured else None,
        "baseline_cycles_median": counters.get("baseline_cycles_median") if measured else None,
        "error": result.get("error"),
        "path": result.get("path"),
    }


def build_perf_summary(
    results: Iterable[Mapping[str, Any]],
    full_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate per-submission perf results into cells, model scores, and coverage.

    No value is inferred: cells without a measured, validated submission have
    ``speedup`` null and are labeled with their gate/error status.
    """
    results = list(results)
    rows = [_submission_row(result) for result in results]
    if full_summary:
        models = list(full_summary.get("models") or [])
        tasks = list(full_summary.get("tasks") or [])
    else:
        models = sorted({row["model"] for row in rows if row.get("model")})
        tasks = sorted({row["task"] for row in rows if row.get("task")})
    for row in rows:
        if row["model"] not in models:
            models.append(row["model"])
        if row["task"] not in tasks:
            tasks.append(row["task"])

    # Full-matrix correctness context per (model, task) cell.
    full_cells: dict[tuple[str, str], dict[str, Any]] = {}
    if full_summary:
        runs = full_summary.get("runs") or []
        for model in models:
            for task in tasks:
                cells = [run for run in runs if run.get("model") == model and run.get("task") == task]
                full_cells[(model, task)] = {
                    "planned": len(cells),
                    "pass": sum(1 for run in cells if run.get("category") == "pass"),
                    "categories": {
                        category: sum(1 for run in cells if run.get("category") == category)
                        for category in sorted({str(run.get("category")) for run in cells})
                    },
                }

    by_cell: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        by_cell.setdefault((row["model"], row["task"]), []).append(row)

    cells: list[dict[str, Any]] = []
    cell_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for model in models:
        for task in tasks:
            submissions = sorted(by_cell.get((model, task), []), key=lambda item: (item["repeat"] is None, item["repeat"]))
            measured = [item for item in submissions if item["speedup_median"] is not None]
            measured_speedups = [item["speedup_median"] for item in measured]
            cell_speedup = geomean(measured_speedups) if measured_speedups else None
            mad_ratios = [item["mad_over_median"] for item in measured if item["mad_over_median"] is not None]
            noisy_submissions = [item for item in measured if item["noisy"]]
            if measured:
                noise_status = "noisy_no_clear_winner" if noisy_submissions else "clear"
            else:
                noise_status = None
            full = full_cells.get((model, task), {})
            cell = {
                "model": model,
                "task": task,
                "full_pass": full.get("pass"),
                "full_planned": full.get("planned"),
                "full_categories": full.get("categories"),
                "submissions_measured": len(measured),
                "submissions_total": len(submissions),
                "speedup": cell_speedup,
                "speedup_statistic": "geomean_of_submission_median_speedups" if measured else None,
                "noise_status": noise_status,
                "noisy_submissions": len(noisy_submissions),
                "mad_over_median_max": max(mad_ratios) if mad_ratios else None,
                "submission_speedups": [
                    {
                        "repeat": item["repeat"],
                        "median": item["speedup_median"],
                        "min": item["speedup_min"],
                        "max": item["speedup_max"],
                        "mad_over_median": item["mad_over_median"],
                        "noise_status": item["noise_status"],
                    }
                    for item in measured
                ],
                "gate_status": (
                    "measured"
                    if measured
                    else (
                        "correctness_failed"
                        if any(item["status"] == "correctness_failed" for item in submissions)
                        else (
                            "not_measured_gate"
                            if submissions and all(item["correctness_verdict"] not in (None, "pass") for item in submissions)
                            else ("error" if any(item["status"] == "error" for item in submissions) else "no_result")
                        )
                    )
                ),
            }
            cells.append(cell)
            cell_lookup[(model, task)] = cell

    # Cross-task model scores only over the intersection of tasks with a real
    # measured cell for every model (common and correct).
    model_tasks: dict[str, list[str]] = {}
    for model in models:
        model_tasks[model] = [task for task in tasks if cell_lookup[(model, task)]["speedup"] is not None]
    common_tasks = [task for task in tasks if all(task in model_tasks[model] for model in models)] if models else []
    model_scores: list[dict[str, Any]] = []
    for model in models:
        per_model = None
        if full_summary:
            per_model = next(
                (entry for entry in full_summary.get("per_model") or [] if entry.get("model") == model),
                None,
            )
        if per_model and isinstance(per_model.get("categories"), Mapping):
            pass_count = int(per_model["categories"].get("pass", 0))
            calls = int(per_model.get("calls", sum(per_model["categories"].values())))
        else:
            pass_count = sum(
                1 for run in (full_summary or {}).get("runs", []) if run.get("model") == model and run.get("category") == "pass"
            )
            calls = sum(
                1 for run in (full_summary or {}).get("runs", []) if run.get("model") == model
            )
        common_speedups = [cell_lookup[(model, task)]["speedup"] for task in common_tasks]
        noisy_common = [
            task for task in common_tasks if cell_lookup[(model, task)]["noise_status"] == "noisy_no_clear_winner"
        ]
        model_scores.append({
            "model": model,
            "correctness_pass": pass_count,
            "correctness_calls": calls,
            "correctness_pass_rate": (pass_count / calls) if calls else None,
            "measured_tasks": model_tasks[model],
            "measured_task_count": len(model_tasks[model]),
            "common_task_count": len(common_tasks),
            "common_tasks": common_tasks,
            "performance_geomean_common": geomean(common_speedups) if common_speedups else None,
            "noisy_common_tasks": noisy_common,
            "noisy_common_task_count": len(noisy_common),
        })

    measured_tasks = [task for task in tasks if any(cell_lookup[(model, task)]["speedup"] is not None for model in models)]
    tasks_at_least_three_models = [
        task for task in tasks
        if sum(1 for model in models if cell_lookup[(model, task)]["speedup"] is not None) >= 3
    ]
    coverage = {
        "models": len(models),
        "tasks": len(tasks),
        "tasks_with_any_measurement": len(measured_tasks),
        "tasks_measured_in_at_least_three_models": len(tasks_at_least_three_models),
        "tasks_at_least_three_models": tasks_at_least_three_models,
        "common_measured_task_count": len(common_tasks),
        "common_measured_tasks": common_tasks,
        "target_at_least_6_tasks_in_3_models": len(tasks_at_least_three_models) >= 6,
        "target_common_correct_tasks_at_least_3": len(common_tasks) >= 3,
        "targets_met": len(tasks_at_least_three_models) >= 6 and len(common_tasks) >= 3,
    }

    inner_calls_values = sorted({
        int((result.get("protocol") or {}).get("inner_calls", 1))
        for result in results
        if isinstance(result.get("protocol"), Mapping)
    })

    return {
        "schema_version": 1,
        "amebench_record_type": "m3_perf_summary",
        "protocol_version": PROTOCOL_VERSION,
        "protocol": {
            "version": PROTOCOL_VERSION,
            "warmup_per_implementation": WARMUP_CALLS,
            "pairs_total": PAIRS_TOTAL,
            "pairs_discarded": PAIRS_DISCARDED,
            "pairs_kept": PAIRS_KEPT,
            "process_repeats_min": PROCESS_REPEATS,
            "inner_calls_default": inner_calls_values[0] if len(inner_calls_values) == 1 else 1,
            "inner_calls_values": inner_calls_values,
            "pair_order": PAIR_ORDER_NOTE,
            "noise_rule": NOISE_RULE,
            "noise_mad_ratio_limit": NOISE_MAD_RATIO_LIMIT,
        },
        "disclaimer": PERF_DISCLAIMER,
        "models": models,
        "tasks": tasks,
        "cells": cells,
        "model_scores": model_scores,
        "coverage": coverage,
        "submissions": rows,
        "authoritative_ranking": False,
    }


def _format(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _percent(value: Any) -> str:
    if value is None:
        return "—"
    return f"{100.0 * float(value):.1f}%"


def render_perf_leaderboard(summary: Mapping[str, Any]) -> str:
    """Render the M3 perf pilot leaderboard markdown (dual board, no total score)."""
    models = list(summary["models"])
    tasks = list(summary["tasks"])
    cells = {(cell["model"], cell["task"]): cell for cell in summary["cells"]}
    scores = {entry["model"]: entry for entry in summary["model_scores"]}
    coverage = summary["coverage"]
    lines = [
        "# amebench M3 performance pilot leaderboard (`m3_perf_v1`)",
        "",
        "**Pilot / non-authoritative ranking.** This is a separate board from the M1/M3 correctness table in "
        "`leaderboard/README.md`; protocols are not merged and no weighted total score is computed. Only "
        "W11 full submissions whose correctness verdict was `pass` were measured. Fail/error submissions keep "
        "`speedup=null`.",
        "",
        f"> {PERF_DISCLAIMER}",
        "",
        f"Protocol: {PROTOCOL_VERSION}; {WARMUP_CALLS} warmups per implementation; {PAIRS_TOTAL} interleaved pairs "
        f"(first discarded, {PAIRS_KEPT} kept) per process repeat; at least {PROCESS_REPEATS} process repeats; "
        "final speedup = median of process-repeat speedups. Per task/model cell speedup is the geomean of the "
        "measured submissions' median speedups. Cross-task model score is the geomean only over the common "
        f"measured/correct task set ({coverage['common_measured_task_count']} tasks: "
        f"{', '.join(coverage['common_measured_tasks']) or '—'}); a task is common when every model has at least one "
        "correctness-gated measured submission for it.",
        "",
        "## Dual board: correctness pass rate and performance geomean (not combined)",
        "",
        "| Model | Correctness pass rate (full matrix) | Measured tasks | Common tasks | Performance geomean (common tasks) | Noisy common tasks |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model in models:
        score = scores[model]
        lines.append(
            "| "
            + " | ".join(
                [
                    str(model),
                    f"{score['correctness_pass']}/{score['correctness_calls']} ({_percent(score['correctness_pass_rate'])})",
                    str(score["measured_task_count"]),
                    str(score["common_task_count"]),
                    _format(score["performance_geomean_common"]),
                    str(score["noisy_common_task_count"]),
                ]
            )
            + " |"
        )
    lines.extend([
        "",
        "Correctness rates come from `results/m3/full_summary.json` (3 calls per task/model). Performance geomeans "
        "use only the common task set above and are not directly comparable across different common sets.",
        "",
        "## Per task × model speedup",
        "",
        "Cell value = geomean of measured submission median speedups; `n` = measured submissions; `⚠` = "
        "`noisy_no_clear_winner` on at least one measured submission; `—` = not measured (gate fail/error/no result). "
        "`MAD` column = worst submission `MAD/median` in that cell.",
        "",
        "| Task | " + " | ".join(str(model) for model in models) + " |",
        "|---|" + "|".join("---:" for _ in models) + "|",
    ])
    for task in tasks:
        row = [f"`{task}`"]
        for model in models:
            cell = cells[(model, task)]
            if cell["speedup"] is None:
                row.append(f"— ({cell['gate_status']})")
            else:
                marker = " ⚠" if cell["noise_status"] == "noisy_no_clear_winner" else ""
                mad_text = _format(cell["mad_over_median_max"], 3)
                row.append(
                    f"{_format(cell['speedup'], 3)}× (n={cell['submissions_measured']}, "
                    f"MAD={mad_text}){marker}"
                )
        lines.append("| " + " | ".join(row) + " |")
    lines.extend([
        "",
        "## Coverage",
        "",
        f"- Tasks with any measurement: {coverage['tasks_with_any_measurement']}/{coverage['tasks']}.",
        f"- Tasks measured in at least 3 models: {coverage['tasks_measured_in_at_least_three_models']}/{coverage['tasks']} "
        f"({', '.join(coverage['tasks_at_least_three_models']) or '—'}).",
        f"- Common measured/correct tasks across all {coverage['models']} models: "
        f"{coverage['common_measured_task_count']} ({', '.join(coverage['common_measured_tasks']) or '—'}).",
        f"- M3_PLAN coverage targets met: **{'yes' if coverage['targets_met'] else 'no'}**.",
        "",
        "Raw per-submission JSON (including all 100 kept pairs per process repeat) is stored under "
        "`results/m3/perf/`. See `docs/M3_PERF_RESULTS.md` and `reports/W12.md`.",
        "",
    ])
    return "\n".join(lines)


def render_perf_results_markdown(
    summary: Mapping[str, Any],
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Render the detailed M3 performance results document from real summary data."""
    meta = dict(metadata or {})
    models = list(summary["models"])
    tasks = list(summary["tasks"])
    cells = {(cell["model"], cell["task"]): cell for cell in summary["cells"]}
    scores = {entry["model"]: entry for entry in summary["model_scores"]}
    coverage = summary["coverage"]
    submissions = list(summary["submissions"])
    measured = [row for row in submissions if row.get("speedup_median") is not None]
    gated = [row for row in submissions if row.get("status") == "gated_not_measured"]
    errors = [row for row in submissions if row.get("status") == "error"]
    failed = [row for row in submissions if row.get("status") == "correctness_failed"]
    noisy_rows = [row for row in measured if row.get("noisy")]
    lines = [
        "# amebench M3 性能协议（m3_perf_v1）实跑结果",
        "",
        f"日期：{meta.get('date', '2026-12-26')}。范围：对 W11 full 中 correctness `pass` 的提交运行 "
        f"`protocol_version={PROTOCOL_VERSION}`，candidate 与同 task 的 `examples/riscv/<task>_scalar.c` "
        "baseline 同输入、同编译目标、同 QEMU 环境交错测量。**本过程不调用任何模型。**",
        "",
        f"> **QEMU/NEMU 非 cycle-accurate。** {PERF_DISCLAIMER}",
        "",
        "> 本文件是 pilot 性能记录，不是权威排名；不同环境或不同共同 task 集合的 speedup 不直接比较。",
        "",
        "## 1. 协议实现（`m3_perf_v1`，对照 M3_PLAN §5.2）",
        "",
        "| 条款 | 实现 |",
        "|---|---|",
        "| 编译/加载/初始化不计时 | 计时只包住 `amebench_kernel` / `amebench_baseline` 调用 |",
        f"| 每实现 10 次 warmup | 每 process repeat 先各执行 {WARMUP_CALLS} 次不计时调用 |",
        f"| 101 对交错执行 | {PAIRS_TOTAL} 对；偶数对 candidate 先、奇数对 baseline 先（顺序按 repetition 奇偶反转） |",
        f"| 丢弃第 1 对 | 丢弃 pair 0，保留 {PAIRS_KEPT} 对原始 cycles/instret 样本 |",
        "| 其余 100 对取 median | candidate、baseline 各自对 100 个样本取 median，speedup = baseline_median / candidate_median |",
        f"| 至少 5 个 process-level repeats | 默认且实跑 {PROCESS_REPEATS} 次独立 QEMU 进程；最终取 repeat speedup 中位数并给 min/max、MAD |",
        "| 噪声标注 | `MAD/median > 0.10` 或 repeat speedup 范围严格跨过 1.0 标 `noisy/no_clear_winner` |",
        "| 完整 manifest | 保存 environment manifest、编译参数与命令、QEMU 命令、kernel/baseline SHA256、case/seed、correctness verdict；未知字段为 `null`/`unknown` |",
        "| 正确性门控 | 只有 W11 full 中 `pass` 的提交进入测量；fail/error 不测，`speedup=null` |",
        "| 与旧协议分离 | 独立子命令 `amebench perf --protocol m3_perf_v1`；结果 schema `m3_perf_result`，不进入 M1 `bench` 报表 |",
        "",
        "小任务固定 `inner_calls` 并逐条记录在协议 JSON 中；本轮所有 task 使用 `inner_calls="
        + str(summary["protocol"].get("inner_calls_default", 1))
        + "`（cycles 粒度已足够，且 QEMU 用户态计数不含真实 cache/流水线效应）。",
        "",
        "## 2. 实跑命令与耗时",
        "",
        "```bash",
        meta.get("command", "python3 tools/m3_perf.py --full-summary results/m3/full_summary.json --output results/m3/perf"),
        "```",
        "",
        f"- Docker host：`{meta.get('docker_host', 'unknown')}`；镜像：`{meta.get('image', 'amebench-riscv:latest')}`"
        f"（image ID `{meta.get('image_id', 'unknown')}`）。",
        f"- 结果文件：`results/m3/perf/<model>/<task>/repeat_<n>.json`，每个 measured 格 JSON 含 5 个 process repeat × "
        f"{PAIRS_KEPT} 对原始 cycles/instret 数据。",
        f"- 汇总：`results/m3/perf_summary.json`；双榜：`leaderboard/m3_perf_pilot.md` / "
        f"`leaderboard/m3_perf_pilot.json`。",
        f"- 实跑耗时：墙钟 {_format(meta.get('wall_elapsed_seconds'), 2)} s（120 格串行，含 Docker 启动与编译）；"
        f"逐格 Docker 调用耗时求和 {_format(meta.get('sum_measurement_elapsed_seconds'), 2)} s；"
        "模型调用 0 次。",
        "",
        "## 3. 覆盖情况",
        "",
        f"- 提交总数：{len(submissions)}（来自 W11 full 的 {len(models)} 模型 × {len(tasks)} task × 3 repeats）。",
        f"- 已测性能：{len(measured)} 个提交；门控未测：{len(gated)} 个；测量期错误：{len(errors)} 个；"
        f"测量期输出校验失败：{len(failed)} 个。",
        f"- 有真实性能记录的 task：{coverage['tasks_with_any_measurement']}/{coverage['tasks']}。",
        f"- 至少在 3 个模型上有真实性能记录的 task：{coverage['tasks_measured_in_at_least_three_models']}/{coverage['tasks']} "
        f"（{', '.join(f'`{task}`' for task in coverage['tasks_at_least_three_models']) or '—'}）。",
        f"- 所有模型共同且正确的 task 集合：{coverage['common_measured_task_count']} 个 "
        f"（{', '.join(f'`{task}`' for task in coverage['common_measured_tasks']) or '—'}）。",
        f"- M3_PLAN 性能覆盖目标（≥6 task 在 ≥3 模型有记录，共同正确 task ≥3）：**{'达到' if coverage['targets_met'] else '未达到'}**。",
        "",
        "## 4. 正确性门控",
        "",
        "W11 full 中 `pass` 的提交才进入测量；`compile_fail`/`run_fail` 视为 fail，`timeout`/`gateway_error`/"
        "`token_truncation` 视为 error，均不执行性能测量且 `speedup=null`。测量期间每个 process repeat 仍用 CPU oracle "
        "校验 candidate 输出，校验失败即 `speedup=null`。",
        "",
    ]
    if gated or errors or failed:
        lines.extend([
            "| Model | Task | Repeat | Perf status | Correctness verdict | Speedup | Detail |",
            "|---|---|---:|---|---|---:|---|",
        ])
        for row in gated + errors + failed:
            detail = row.get("gate_detail") or row.get("error") or row.get("status")
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(row.get("model")),
                        f"`{row.get('task')}`",
                        str(row.get("repeat")),
                        str(row.get("status")),
                        str(row.get("correctness_verdict")),
                        "null",
                        str(detail).replace("|", "\\|").replace("\n", " ")[:160],
                    ]
                )
                + " |"
            )
        lines.append("")
    else:
        lines.extend(["全部 120 个 W11 full 单元格均通过门控并完成测量。", ""])

    lines.extend([
        "## 5. 每 task × 模型 speedup",
        "",
        "单元格值 = 该 task/模型下所有已测提交 median speedup 的 geomean（明确标注）；`n` = 已测提交数；"
        "`MAD` = 该单元格内最差提交的 `MAD/median`；`⚠` = 至少一个提交为 `noisy/no_clear_winner`。"
        "`—` 表示未测（门控 fail/error/无结果），不是 0 或 1。",
        "",
        "| Task | " + " | ".join(str(model) for model in models) + " |",
        "|---|" + "|".join("---:" for _ in models) + "|",
    ])
    for task in tasks:
        row = [f"`{task}`"]
        for model in models:
            cell = cells[(model, task)]
            if cell["speedup"] is None:
                row.append(f"— ({cell['gate_status']})")
            else:
                marker = " ⚠ noisy" if cell["noise_status"] == "noisy_no_clear_winner" else ""
                row.append(
                    f"{_format(cell['speedup'], 3)}× (n={cell['submissions_measured']}, "
                    f"MAD={_format(cell['mad_over_median_max'], 3)}){marker}"
                )
        lines.append("| " + " | ".join(row) + " |")
    lines.extend([
        "",
        "### 逐提交明细",
        "",
        "| Model | Task | Repeat | Median speedup | Min | Max | MAD/median | Noise | Candidate cycles | Baseline cycles | Max abs error | JSON |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|",
    ])
    for row in measured:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["model"]),
                    f"`{row['task']}`",
                    str(row["repeat"]),
                    _format(row["speedup_median"]),
                    _format(row["speedup_min"]),
                    _format(row["speedup_max"]),
                    _format(row["mad_over_median"], 4),
                    str(row["noise_status"]),
                    _format(row.get("candidate_cycles_median"), 1),
                    _format(row.get("baseline_cycles_median"), 1),
                    _format(row.get("max_abs_error"), 6),
                    f"`{row['path']}`" if row.get("path") else "—",
                ]
            )
            + " |"
        )
    lines.extend([
        "",
        "## 6. 双榜：正确性 pass 率 + 性能 geomean（不合成加权总分）",
        "",
        "跨 task 模型分只对各模型共同且正确的 task 集合（上节 coverage 的共同 task 集合；某 task 在每个模型上"
        "至少有一个通过正确性门控且成功测量的提交才计入）取 geomean，并公开共同 task 数；不同共同集合不直接比较。"
        "正确性列来自 W11 full 矩阵（每格 3 次调用）。",
        "",
        "| Model | Correctness pass | Correctness pass rate | Measured tasks | Common tasks | Performance geomean (common tasks) | Noisy common tasks |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for model in models:
        score = scores[model]
        lines.append(
            "| "
            + " | ".join(
                [
                    str(model),
                    f"{score['correctness_pass']}/{score['correctness_calls']}",
                    _percent(score["correctness_pass_rate"]),
                    str(score["measured_task_count"]),
                    str(score["common_task_count"]),
                    _format(score["performance_geomean_common"]),
                    str(score["noisy_common_task_count"]),
                ]
            )
            + " |"
        )
    lines.extend([
        "",
        "## 7. 噪声标注与边界",
        "",
        f"噪声规则：{NOISE_RULE}",
        "",
        f"- 已测提交中 `noisy/no_clear_winner`：{len(noisy_rows)}/{len(measured)}。",
    ])
    if noisy_rows:
        lines.extend([
            "",
            "| Model | Task | Repeat | Median speedup | Min | Max | MAD/median |",
            "|---|---|---:|---:|---:|---:|---:|",
        ])
        for row in noisy_rows:
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(row["model"]),
                        f"`{row['task']}`",
                        str(row["repeat"]),
                        _format(row["speedup_median"]),
                        _format(row["speedup_min"]),
                        _format(row["speedup_max"]),
                        _format(row["mad_over_median"], 4),
                    ]
                )
                + " |"
            )
    lines.extend([
        "",
        "- `speedup = baseline_median_cycles / candidate_median_cycles`，两侧使用同一输入、同一编译目标、同一 QEMU 环境与同一计时路径。",
        "- QEMU 用户态不模拟真实 cache、流水线、频率、带宽或功耗；`rdcycle`/`rdinstret` 含 harness 与计时路径开销，"
        "只支持同环境相对比较，不能推断板级 cycles、频率、功耗、带宽或绝对加速。",
        "- 缺失/未测项保持 `null`，没有估算补齐；本文件不是权威排名，也不发布合成总分。",
        "- 原始每对 cycles/instret 与 environment manifest 见 `results/m3/perf/`；协议实现与测试见 `reports/W12.md`。",
        "",
    ])
    return "\n".join(lines)
