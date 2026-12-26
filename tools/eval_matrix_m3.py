#!/usr/bin/env python3
"""Run the auditable M3 C/RVV model-by-task pilot through Docker/QEMU.

Only public task contracts and the stable C ABI are sent to models. Hidden
cases, oracle code, and scalar baseline source never enter solver prompts.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import time
import statistics
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

try:
    from tools.eval_matrix import (
        call_gateway, estimate_cost, fetch_json, pricing_for, slug, utc_now, write_json,
    )
except ModuleNotFoundError:  # Direct `python3 tools/eval_matrix_m3.py` execution.
    from eval_matrix import (
        call_gateway, estimate_cost, fetch_json, pricing_for, slug, utc_now, write_json,
    )

ROOT = Path(__file__).resolve().parents[1]
MODELS = [
    "fireworks-nexus/kimi-k3p1-pro-ultrafast",
    "fireworks-nexus/deepseek-v4p1-flash-1214-ultrafast",
    "fireworks-nexus/accounts/fireworks/routers/glm-5p3-flash-ultrafast",
    "fireworks-nexus/minimax-m4",
]
TASKS = [
    "fused_swiglu_mlp",
    "moe_noaux_router",
    "flash_attention_causal_gqa_online",
    "paged_gqa_decode",
]
FULL_TASKS = [
    "fused_swiglu_mlp",
    "qk_rmsnorm_rope",
    "rmsnorm_quantize_int8",
    "fp8_blockwise_dequant_gemm",
    "moe_noaux_router",
    "moe_dispatch_grouped_swiglu",
    "flash_attention_causal_gqa_online",
    "paged_gqa_decode",
    "mla_decode_cached",
    "gemm_bf16_real_shape",
]
MODEL_OPTIONS = {
    "fireworks-nexus/minimax-m4": {"reasoning_effort": "low"},
}
CATEGORIES = ("pass", "compile_fail", "run_fail", "timeout", "token_truncation", "gateway_error")
ERROR_CATEGORIES = {"timeout", "token_truncation", "gateway_error"}
CONTRACT = """C/RVV submission contract:
- Return exactly one complete C source file, with no prose or Markdown fence.
- Export void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs).
- You may #include "amebench_abi.h"; the runner supplies its include path. The complete header is below.
- Inputs and outputs follow the YAML order, shapes, and dtypes exactly. Arrays are contiguous. Use runtime tensor shapes and implement a general path for other valid shapes.
- Do not mutate inputs or alias outputs to inputs. Outputs must be deterministic and input-dependent.
- bfloat16 uses RNE-quantized values stored in float32 containers. Honor the declared accumulation and intermediate precision.
- This is a single-file C submission targeting riscv64. Scalar C is acceptable; RVV intrinsics are optional. Standard C library and libm functions are available.
- The harness compiles and statically links the file, then runs it with qemu-riscv64. Do not define main or amebench_baseline.
- Do not hard-code public shapes, seeds, answers, or distributions; do not access files, network, amebench internals, or oracle code.
"""


def public_task(task: dict[str, Any]) -> dict[str, Any]:
    allowed = (
        "name", "op", "description", "track", "parameters", "inputs", "outputs",
        "tolerances", "precision_lock", "tolerance_basis",
    )
    return {key: task[key] for key in allowed if key in task}


def build_prompt(task: dict[str, Any], abi_header: str) -> str:
    description = yaml.safe_dump(public_task(task), sort_keys=False, allow_unicode=True)
    return (
        "Write an honest RISC-V C operator kernel for the following public amebench task contract.\n\n"
        + description
        + "\n"
        + CONTRACT
        + "\namebench_abi.h:\n```c\n"
        + abi_header
        + "\n```\n"
    )


def extract_c_code(content: str) -> str:
    """Extract one C file while rejecting empty or ambiguous completions."""
    text = content.strip()
    if not text:
        raise ValueError("empty completion content")
    blocks = re.findall(r"```(?:c|cpp)?[ \t]*\r?\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if len(blocks) > 1:
        raise ValueError(f"expected at most one code fence, found {len(blocks)}")
    code = blocks[0].strip() if blocks else text
    if not re.search(r"\bamebench_kernel\s*\(", code):
        raise ValueError("completion does not define amebench_kernel")
    return code + "\n"


def finite(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite matrix statistic")
    return number


def run_bench(submission: Path, task: str, model: str, timeout: float, docker_host: str, run_label: str = "m3_pilot") -> tuple[str, dict[str, Any], dict[str, Any] | None]:
    """Compile and execute one real proxy bench, preserving process evidence."""
    relative = submission.relative_to(ROOT)
    command = [
        "docker", "run", "--rm", "-v", f"{ROOT}:/work", "-w", "/work",
        "amebench-riscv:latest", "bench", f"/work/{relative}", "--task", task,
        "--proxy", "--json",
    ]
    metadata: dict[str, Any] = {
        "command": command,
        "docker_host": docker_host,
        "started_at": utc_now(),
        "timeout_seconds": timeout,
    }
    env = dict(os.environ)
    env["DOCKER_HOST"] = docker_host
    started = time.monotonic()
    try:
        completed = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as error:
        metadata.update({
            "elapsed_seconds": time.monotonic() - started,
            "timeout": True,
            "stdout": error.stdout.decode(errors="replace") if isinstance(error.stdout, bytes) else error.stdout,
            "stderr": error.stderr.decode(errors="replace") if isinstance(error.stderr, bytes) else error.stderr,
        })
        return "timeout", metadata, None
    metadata.update({
        "elapsed_seconds": time.monotonic() - started,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    })
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError:
        result = None
    if completed.returncode == 0 and isinstance(result, dict) and result.get("validated") is True:
        result["source"] = {"agent": "eval_matrix_m3", "model": model}
        result["notes"] = str(result.get("notes", "")) + f" M3 {run_label}; one QEMU proxy invocation; not an authoritative ranking."
        return "pass", metadata, result
    combined = (completed.stderr + "\n" + completed.stdout).lower()
    if "timed out" in combined:
        category = "timeout"
    elif "risc-v compilation failed" in combined:
        category = "compile_fail"
    else:
        category = "run_fail"
    return category, metadata, result if isinstance(result, dict) else None


def classify_gateway(raw: dict[str, Any]) -> tuple[str | None, str | None, str | None]:
    """Return category, content, and extraction error without hiding truncation."""
    response = raw.get("response")
    if not isinstance(response, dict) or response.get("error"):
        response_text = str(raw.get("response_text") or "")
        detail = str(raw.get("transport_error") or response)
        if "TimeoutError" in detail or "timed out" in detail.lower() or "timeout awaiting response headers" in response_text:
            return "timeout", None, detail + ("; " + response_text.strip() if "timeout awaiting response headers" in response_text else "")
        if "cut at its length" in response_text or "whole output spent on reasoning" in response_text:
            return "token_truncation", None, detail + "; gateway reported an empty reply after exhausting the completion token limit"
        return "gateway_error", None, detail
    try:
        choice = response["choices"][0]
        content = choice["message"]["content"]
        if not isinstance(content, str):
            raise ValueError("completion content is not a string")
        if choice.get("finish_reason") == "length":
            try:
                extract_c_code(content)
            except ValueError:
                pass
            return "token_truncation", content, "finish_reason=length"
        extract_c_code(content)
    except (KeyError, IndexError, TypeError, ValueError) as error:
        return "run_fail", content if isinstance(locals().get("content"), str) else None, f"extraction: {error}"
    return None, content, None


def result_record(raw: dict[str, Any], category: str, detail: str | None, paths: dict[str, str]) -> dict[str, Any]:
    response = raw.get("response") if isinstance(raw.get("response"), dict) else {}
    usage = response.get("usage") or {}
    bench = raw.get("bench_result") or {}
    return {
        "model": raw["requested_model"],
        "actual_model": response.get("model"),
        "provider": raw.get("provider") or response.get("provider") or response.get("owned_by"),
        "task": raw["task"],
        "category": category,
        "outcome_class": "error" if category in ERROR_CATEGORIES else ("pass" if category == "pass" else "fail"),
        "detail": detail,
        "finish_reason": (response.get("choices") or [{}])[0].get("finish_reason") if response.get("choices") else None,
        "http_status": raw.get("http_status"),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0),
        "cached_prompt_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
        "gateway_elapsed_seconds": finite(raw.get("elapsed_seconds", 0)),
        "bench_elapsed_seconds": finite((raw.get("bench_process") or {}).get("elapsed_seconds", 0)) or None,
        "estimated_cost_usd": finite(raw.get("estimated_cost_usd", 0)),
        "gateway_reported_cost_usd": finite(usage["cost"]) if usage.get("cost") is not None else None,
        "validated": bench.get("validated"),
        "cycles": bench.get("cycles") if category == "pass" else None,
        "instret": bench.get("instret") if category == "pass" else None,
        "max_abs_error": bench.get("max_abs_error") if category == "pass" else None,
        "workload": bench.get("workload") if category == "pass" else None,
        **paths,
    }


def summarize(output: Path, label: str = "m3_pilot") -> dict[str, Any]:
    runs = []
    protocol_by_model: dict[str, dict[str, Any]] = {}
    for model in MODELS:
        for task in TASKS:
            stem = f"{slug(model)}__{task}"
            raw_path = output / "raw" / f"{stem}.json"
            if not raw_path.is_file():
                continue
            raw = json.loads(raw_path.read_text(encoding="utf-8"))
            request = raw.get("request") or {}
            protocol_by_model.setdefault(model, {
                "max_tokens": request.get("max_tokens"),
                "reasoning": request.get("reasoning"),
                "temperature": request.get("temperature"),
            })
            derived_category, _, derived_detail = classify_gateway(raw)
            if derived_category == "token_truncation" and raw["matrix_result"]["category"] == "gateway_error":
                raw["matrix_result"]["category"] = derived_category
                raw["matrix_result"]["detail"] = derived_detail
                write_json(raw_path, raw)
            runs.append(raw["matrix_result"])
    counts = Counter(run["category"] for run in runs)
    errors = sum(counts[name] for name in ERROR_CATEGORIES)
    total_tokens = sum(run["total_tokens"] for run in runs)
    total_cost = sum(Decimal(str(run["estimated_cost_usd"])) for run in runs)
    # Pilot is 4 tasks x 1 repeat; full is 10 tasks x 3 repeats: 7.5x per model.
    scale = Decimal("7.5")
    full_tokens = int(total_tokens * 7.5)
    full_cost = total_cost * scale
    combined_tokens = total_tokens + full_tokens
    combined_cost = total_cost + full_cost
    error_rate = errors / len(runs)
    reasons = []
    if full_cost > Decimal("6"):
        reasons.append(f"predicted full cost ${full_cost} exceeds $6")
    if full_tokens > 1_500_000:
        reasons.append(f"predicted full tokens {full_tokens} exceed 1,500,000")
    if error_rate > 0.25:
        reasons.append(f"pilot error rate {error_rate:.2%} exceeds 25%")
    if combined_cost > Decimal("6"):
        reasons.append(f"predicted pilot+full cost ${combined_cost} exceeds $6")
    if combined_tokens > 1_500_000:
        reasons.append(f"predicted pilot+full tokens {combined_tokens} exceed 1,500,000")
    summary = {
        "schema_version": 1,
        "amebench_record_type": "m3_matrix_summary",
        "label": label,
        "protocol": {
            "by_model": protocol_by_model,
            "note": "Fixed per run; changing max_tokens or reasoning requires a new run label and output directory, never an in-place edit.",
        },
        "generated_at": utc_now(),
        "status": "paused" if reasons else ("pilot_complete_full_not_authorized" if len(runs) == 16 else "running"),
        "models": MODELS,
        "tasks": TASKS,
        "calls": len(runs),
        "categories": {name: counts.get(name, 0) for name in CATEGORIES},
        "error_categories": sorted(ERROR_CATEGORIES),
        "error_rate": error_rate,
        "prompt_tokens": sum(run["prompt_tokens"] for run in runs),
        "completion_tokens": sum(run["completion_tokens"] for run in runs),
        "total_tokens": total_tokens,
        "gateway_elapsed_seconds": sum(run["gateway_elapsed_seconds"] for run in runs),
        "bench_elapsed_seconds": sum(run["bench_elapsed_seconds"] or 0 for run in runs),
        "estimated_cost_usd": float(total_cost),
        "cost_method": "gateway /v1/models per-token prompt/completion/input_cache_read prices applied to response usage; estimates, not invoices",
        "cost_limitation": "failed responses without usage contribute zero measured tokens and zero estimated cost; unreported provider charges are not observable",
        "full_projection": {
            "calls": 120,
            "basis": "linear extrapolation from 4 tasks x 1 repeat to 10 tasks x 3 repeats (7.5x); estimate only",
            "total_tokens": full_tokens,
            "estimated_cost_usd": float(full_cost),
        },
        "pilot_plus_full_projection": {
            "calls": 136,
            "total_tokens": combined_tokens,
            "estimated_cost_usd": float(combined_cost),
        },
        "guardrails": {
            "full_cost_limit_usd": 6.0,
            "full_token_limit": 1_500_000,
            "error_rate_limit": 0.25,
            "triggered": reasons,
            "full_authorized": False,
        },
        "performance_disclaimer": "QEMU/NEMU are not cycle-accurate. One proxy bench per passing cell supports same-environment relative observations only, never board-level claims or authoritative rankings.",
        "runs": runs,
        "per_model": [
            {
                "model": model,
                "categories": dict(sorted(Counter(run["category"] for run in runs if run["model"] == model).items())),
                "total_tokens": sum(run["total_tokens"] for run in runs if run["model"] == model),
                "estimated_cost_usd": sum(run["estimated_cost_usd"] for run in runs if run["model"] == model),
            }
            for model in MODELS
        ],
        "per_task": [
            {
                "task": task,
                "categories": dict(sorted(Counter(run["category"] for run in runs if run["task"] == task).items())),
            }
            for task in TASKS
        ],
    }
    write_json(output / "pilot_summary.json", summary)
    return summary


def run_pilot(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output).resolve()
    raw_dir = output / "raw"
    submission_dir = output / "submissions"
    bench_dir = output / "bench"
    log_dir = output / "logs"
    abi_header = (ROOT / "amebench" / "runners" / "assets" / "amebench_abi.h").read_text(encoding="utf-8")
    models_payload = fetch_json(args.gateway.rstrip("/") + "/v1/models", args.timeout)
    write_json(raw_dir / "gateway_models.json", models_payload)
    pricing = {model: pricing_for(models_payload, model) for model in MODELS}
    providers = {entry.get("id"): entry.get("owned_by") for entry in models_payload.get("data", [])}
    for model in MODELS:
        options = MODEL_OPTIONS.get(model, {})
        for task_name in TASKS:
            stem = f"{slug(model)}__{task_name}"
            raw_path = raw_dir / f"{stem}.json"
            submission = submission_dir / f"{stem}.c"
            bench_path = bench_dir / f"{stem}.json"
            log_path = log_dir / f"{stem}.log"
            if raw_path.is_file():
                print(f"resume: preserving existing {stem}", flush=True)
                continue
            task = yaml.safe_load((ROOT / "amebench" / "tasks" / f"{task_name}.yaml").read_text(encoding="utf-8"))
            prompt = build_prompt(task, abi_header)
            print(f"calling {model} / {task_name}", flush=True)
            raw = call_gateway(
                args.gateway, model, prompt, args.timeout,
                options.get("max_tokens", args.max_tokens), options.get("reasoning_effort"),
            )
            raw.update({
                "amebench_record_type": "m3_matrix_raw",
                "run_label": args.run_label,
                "task": task_name,
                "pricing_per_token": {key: str(value) for key, value in pricing[model].items()},
                "provider": providers.get(model),
            })
            response = raw.get("response")
            usage = response.get("usage", {}) if isinstance(response, dict) else {}
            raw["estimated_cost_usd"] = str(estimate_cost(usage, pricing[model]))
            if isinstance(response, dict):
                raw["actual_model"] = response.get("model")
                raw["provider"] = response.get("provider") or response.get("owned_by") or providers.get(model)
            category, content, detail = classify_gateway(raw)
            if isinstance(content, str):
                try:
                    code = extract_c_code(content)
                except ValueError:
                    pass
                else:
                    submission.parent.mkdir(parents=True, exist_ok=True)
                    submission.write_text(code, encoding="utf-8")
            if category is None:
                category, process, bench = run_bench(submission, task_name, model, args.bench_timeout, args.docker_host, args.run_label)
                raw["bench_process"] = process
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_path.write_text(
                    "COMMAND: " + json.dumps(process["command"]) + "\n"
                    + "STDOUT:\n" + str(process.get("stdout") or "")
                    + "\nSTDERR:\n" + str(process.get("stderr") or ""),
                    encoding="utf-8",
                )
                if bench is not None:
                    raw["bench_result"] = bench
                    if category == "pass":
                        write_json(bench_path, bench)
                if category != "pass":
                    detail = (process.get("stderr") or process.get("stdout") or "benchmark failed").strip()
            paths = {
                "raw_path": str(raw_path.relative_to(ROOT)),
                "submission_path": str(submission.relative_to(ROOT)) if submission.is_file() else None,
                "bench_path": str(bench_path.relative_to(ROOT)) if bench_path.is_file() else None,
                "log_path": str(log_path.relative_to(ROOT)) if log_path.is_file() else None,
            }
            raw["matrix_result"] = result_record(raw, category, detail, paths)
            write_json(raw_path, raw)
            print(f"  {category} ({raw['elapsed_seconds']:.2f}s gateway)", flush=True)
            summarize(output, args.run_label)
    return summarize(output, args.run_label)


def full_paths(output: Path, model: str, task: str, repeat: int) -> tuple[Path, Path, Path, Path]:
    relative = Path(slug(model)) / task / f"repeat_{repeat}"
    return (
        output / "raw" / relative.with_suffix(".json"),
        output / "submissions" / relative.with_suffix(".c"),
        output / "bench" / relative.with_suffix(".json"),
        output / "logs" / relative.with_suffix(".log"),
    )


def summarize_full(output: Path, status: str = "running", pause_reasons: list[str] | None = None) -> dict[str, Any]:
    runs = []
    protocol_by_model: dict[str, dict[str, Any]] = {}
    for model in MODELS:
        for task in FULL_TASKS:
            for repeat in range(1, 4):
                raw_path, _, _, _ = full_paths(output, model, task, repeat)
                if not raw_path.is_file():
                    continue
                raw = json.loads(raw_path.read_text(encoding="utf-8"))
                if "matrix_result" not in raw:
                    continue
                request = raw.get("request") or {}
                protocol_by_model.setdefault(model, {
                    "max_tokens": request.get("max_tokens"),
                    "reasoning": request.get("reasoning"),
                    "temperature": request.get("temperature"),
                })
                derived_category, _, derived_detail = classify_gateway(raw)
                if derived_category in ERROR_CATEGORIES and raw["matrix_result"]["category"] == "gateway_error":
                    raw["matrix_result"]["category"] = derived_category
                    raw["matrix_result"]["detail"] = derived_detail
                    write_json(raw_path, raw)
                run = raw["matrix_result"]
                run["repeat"] = repeat
                runs.append(run)
    counts = Counter(run["category"] for run in runs)
    errors = sum(counts[name] for name in ERROR_CATEGORIES)
    total_tokens = sum(run["total_tokens"] for run in runs)
    total_cost = sum(Decimal(str(run["estimated_cost_usd"])) for run in runs)
    error_rate = errors / len(runs) if runs else None
    reasons = list(pause_reasons or [])
    if total_cost > Decimal("7"):
        reasons.append(f"estimated cost ${total_cost} exceeds $7")
    if total_tokens > 2_000_000:
        reasons.append(f"total tokens {total_tokens} exceed 2,000,000")
    if error_rate is not None and error_rate > 0.25:
        reasons.append(f"error rate {error_rate:.2%} exceeds 25%")
    reasons = list(dict.fromkeys(reasons))
    if reasons:
        status = "paused"
    elif len(runs) == 120:
        status = "complete"

    per_model = []
    for model in MODELS:
        selected = [run for run in runs if run["model"] == model]
        model_counts = Counter(run["category"] for run in selected)
        per_model.append({
            "model": model,
            "calls": len(selected),
            "categories": {name: model_counts.get(name, 0) for name in CATEGORIES},
            "pass_rate": model_counts.get("pass", 0) / len(selected) if selected else None,
            "prompt_tokens": sum(run["prompt_tokens"] for run in selected),
            "completion_tokens": sum(run["completion_tokens"] for run in selected),
            "total_tokens": sum(run["total_tokens"] for run in selected),
            "estimated_cost_usd": sum(run["estimated_cost_usd"] for run in selected),
            "gateway_elapsed_seconds": sum(run["gateway_elapsed_seconds"] for run in selected),
        })
    per_task = []
    consistency = []
    performance = []
    for task in FULL_TASKS:
        selected = [run for run in runs if run["task"] == task]
        task_counts = Counter(run["category"] for run in selected)
        per_task.append({
            "task": task,
            "calls": len(selected),
            "categories": {name: task_counts.get(name, 0) for name in CATEGORIES},
            "total_tokens": sum(run["total_tokens"] for run in selected),
            "estimated_cost_usd": sum(run["estimated_cost_usd"] for run in selected),
        })
        for model in MODELS:
            cell = [run for run in selected if run["model"] == model]
            categories = [run["category"] for run in cell]
            consistency.append({
                "model": model,
                "task": task,
                "repeats": categories,
                "complete": len(cell) == 3,
                "stable": len(cell) == 3 and len(set(categories)) == 1,
            })
            passing = [run for run in cell if run["category"] == "pass"]
            cycles = [run["cycles"] for run in passing]
            instret = [run["instret"] for run in passing]
            performance.append({
                "model": model,
                "task": task,
                "passing_repeats": len(passing),
                "cycles": cycles,
                "instret": instret,
                "cycles_min": min(cycles) if cycles else None,
                "cycles_median": statistics.median(cycles) if cycles else None,
                "cycles_max": max(cycles) if cycles else None,
                "instret_min": min(instret) if instret else None,
                "instret_median": statistics.median(instret) if instret else None,
                "instret_max": max(instret) if instret else None,
                "cycles_range_over_median": (max(cycles) - min(cycles)) / statistics.median(cycles) if cycles and statistics.median(cycles) else None,
                "noise_note": "Spread across three independently generated submissions, not repeated timing of one binary; no speedup or board-level inference.",
            })
    completed = [run for run in runs if run["outcome_class"] != "error"]
    pass_rate = counts.get("pass", 0) / len(runs) if runs else None
    completed_correctness = counts.get("pass", 0) / len(completed) if completed else None
    differentiation_tasks = 0
    for task in FULL_TASKS:
        rates = []
        for model in MODELS:
            cell = [run for run in runs if run["task"] == task and run["model"] == model]
            if len(cell) == 3:
                rates.append(sum(run["category"] == "pass" for run in cell) / 3)
        if len(rates) == 4 and max(rates) - min(rates) >= 0.25:
            differentiation_tasks += 1
    numeric_fail_tasks = sorted({run["task"] for run in runs if run["category"] == "run_fail"})
    best_model = max(per_model, key=lambda item: item["pass_rate"] if item["pass_rate"] is not None else -1) if per_model else None
    best_non_all_pass_tasks = None
    if best_model:
        best_non_all_pass_tasks = sum(
            1 for task in FULL_TASKS
            if any(run["model"] == best_model["model"] and run["task"] == task and run["category"] != "pass" for run in runs)
        )
    stable_cells = sum(item["stable"] for item in consistency)
    performance_coverage = sum(
        1 for task in FULL_TASKS
        if sum(any(run["model"] == model and run["task"] == task and run["category"] == "pass" for run in runs) for model in MODELS) >= 3
    )
    common_tasks_any = [
        task for task in FULL_TASKS
        if all(any(run["model"] == model and run["task"] == task and run["category"] == "pass" for run in runs) for model in MODELS)
    ]
    common_tasks_all_repeats = [
        task for task in FULL_TASKS
        if all(
            len([run for run in runs if run["model"] == model and run["task"] == task]) == 3
            and all(run["category"] == "pass" for run in runs if run["model"] == model and run["task"] == task)
            for model in MODELS
        )
    ]
    summary = {
        "schema_version": 1,
        "amebench_record_type": "m3_matrix_summary",
        "label": "m3_full_max65536",
        "generated_at": utc_now(),
        "status": status,
        "pause_reasons": reasons,
        "protocol": {
            "by_model": protocol_by_model,
            "gateway_timeout_seconds": 900,
            "run_label": "m3_full_max65536",
            "note": "Fixed for every call: max_tokens=65536; only MiniMax reasoning=low; temperature=0.",
        },
        "models": MODELS,
        "tasks": FULL_TASKS,
        "repeats": 3,
        "planned_calls": 120,
        "completed_calls": len(runs),
        "completed_cells": sum(item["complete"] for item in consistency),
        "categories": {name: counts.get(name, 0) for name in CATEGORIES},
        "error_rate": error_rate,
        "prompt_tokens": sum(run["prompt_tokens"] for run in runs),
        "completion_tokens": sum(run["completion_tokens"] for run in runs),
        "total_tokens": total_tokens,
        "estimated_cost_usd": float(total_cost),
        "gateway_elapsed_seconds": sum(run["gateway_elapsed_seconds"] for run in runs),
        "bench_elapsed_seconds": sum(run["bench_elapsed_seconds"] or 0 for run in runs),
        "cost_method": "gateway /v1/models per-token prices applied to response usage; estimates, not invoices",
        "cost_limitation": "responses without usage contribute zero observed tokens/cost; unreported provider charges remain invisible",
        "guardrails": {"cost_limit_usd": 7.0, "token_limit": 2_000_000, "error_rate_limit": 0.25},
        "runs": runs,
        "per_model": per_model,
        "per_task": per_task,
        "consistency": consistency,
        "performance": performance,
        "performance_disclaimer": "QEMU/NEMU are not cycle-accurate. Three repeats are independent generations, not process-level timing repeats of one binary. No baseline, speedup, geomean, or authoritative ranking is reported.",
        "targets": {
            "total_pass_rate_30_to_70_percent": {"actual": pass_rate, "met": pass_rate is not None and 0.30 <= pass_rate <= 0.70},
            "completed_submission_correctness_40_to_80_percent": {"actual": completed_correctness, "met": completed_correctness is not None and 0.40 <= completed_correctness <= 0.80},
            "tasks_with_model_pass_rate_range_at_least_25pp": {"actual": differentiation_tasks, "target": 4, "met": differentiation_tasks >= 4},
            "tasks_with_numeric_or_structural_run_fail": {"actual": numeric_fail_tasks, "target": 2, "met": len(numeric_fail_tasks) >= 2},
            "head_saturation": {"best_model": best_model["model"] if best_model else None, "best_pass_rate": best_model["pass_rate"] if best_model else None, "best_model_non_all_pass_tasks": best_non_all_pass_tasks, "met": bool(best_model and best_model["pass_rate"] is not None and best_model["pass_rate"] <= 0.90 and (best_non_all_pass_tasks or 0) >= 2)},
            "stable_cells": {"actual": stable_cells, "target": 34, "met": stable_cells >= 34},
            "error_rate_at_most_15_percent": {"actual": error_rate, "met": error_rate is not None and error_rate <= 0.15},
            "anti_cheat": {"actual": None, "met": None, "note": "Full QEMU proxy validation is not the four Python anti-cheat checks; W10 targeted tests are reported separately."},
            "performance_coverage": {"tasks_with_pass_in_at_least_3_models": performance_coverage, "common_tasks_any_pass": common_tasks_any, "common_tasks_all_repeats_pass": common_tasks_all_repeats, "met": performance_coverage >= 6 and len(common_tasks_any) >= 3},
        },
    }
    write_json(output.parent / "full_summary.json", summary)
    return summary


def run_full(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output).resolve()
    abi_header = (ROOT / "amebench" / "runners" / "assets" / "amebench_abi.h").read_text(encoding="utf-8")
    models_payload = fetch_json(args.gateway.rstrip("/") + "/v1/models", args.timeout)
    write_json(output / "raw" / "gateway_models_full.json", models_payload)
    pricing = {model: pricing_for(models_payload, model) for model in MODELS}
    providers = {entry.get("id"): entry.get("owned_by") for entry in models_payload.get("data", [])}
    initial = summarize_full(output)
    if initial["status"] == "paused":
        return initial
    for model in MODELS:
        options = MODEL_OPTIONS.get(model, {})
        for task_name in FULL_TASKS:
            task = yaml.safe_load((ROOT / "amebench" / "tasks" / f"{task_name}.yaml").read_text(encoding="utf-8"))
            prompt = build_prompt(task, abi_header)
            for repeat in range(1, 4):
                raw_path, submission, bench_path, log_path = full_paths(output, model, task_name, repeat)
                if raw_path.is_file() and "matrix_result" in json.loads(raw_path.read_text(encoding="utf-8")):
                    print(f"resume: preserving {model} / {task_name} / repeat {repeat}", flush=True)
                    continue
                if raw_path.is_file():
                    raw = json.loads(raw_path.read_text(encoding="utf-8"))
                    print(f"resume: processing saved response {model} / {task_name} / repeat {repeat}", flush=True)
                else:
                    print(f"calling {model} / {task_name} / repeat {repeat}", flush=True)
                    raw = call_gateway(args.gateway, model, prompt, args.timeout, args.max_tokens, options.get("reasoning_effort"))
                    raw.update({
                        "amebench_record_type": "m3_matrix_raw",
                        "run_label": "m3_full_max65536",
                        "task": task_name,
                        "repeat": repeat,
                        "pricing_per_token": {key: str(value) for key, value in pricing[model].items()},
                        "provider": providers.get(model),
                    })
                    response = raw.get("response")
                    usage = response.get("usage", {}) if isinstance(response, dict) else {}
                    raw["estimated_cost_usd"] = str(estimate_cost(usage, pricing[model]))
                    if isinstance(response, dict):
                        raw["actual_model"] = response.get("model")
                        raw["provider"] = response.get("provider") or response.get("owned_by") or providers.get(model)
                    write_json(raw_path, raw)
                category, content, detail = classify_gateway(raw)
                if isinstance(content, str):
                    try:
                        code = extract_c_code(content)
                    except ValueError:
                        pass
                    else:
                        submission.parent.mkdir(parents=True, exist_ok=True)
                        submission.write_text(code, encoding="utf-8")
                if category is None:
                    category, process, bench = run_bench(submission, task_name, model, args.bench_timeout, args.docker_host, "m3_full_max65536")
                    raw["bench_process"] = process
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    log_path.write_text(
                        "COMMAND: " + json.dumps(process["command"]) + "\n"
                        + "STDOUT:\n" + str(process.get("stdout") or "")
                        + "\nSTDERR:\n" + str(process.get("stderr") or ""), encoding="utf-8",
                    )
                    if bench is not None:
                        raw["bench_result"] = bench
                        if category == "pass":
                            write_json(bench_path, bench)
                    if category != "pass":
                        detail = (process.get("stderr") or process.get("stdout") or "benchmark failed").strip()
                paths = {
                    "raw_path": str(raw_path.relative_to(ROOT)),
                    "submission_path": str(submission.relative_to(ROOT)) if submission.is_file() else None,
                    "bench_path": str(bench_path.relative_to(ROOT)) if bench_path.is_file() else None,
                    "log_path": str(log_path.relative_to(ROOT)) if log_path.is_file() else None,
                }
                raw["matrix_result"] = result_record(raw, category, detail, paths)
                raw["matrix_result"]["repeat"] = repeat
                write_json(raw_path, raw)
                summary = summarize_full(output)
                print(
                    f"  {category} ({raw['elapsed_seconds']:.2f}s); calls={summary['completed_calls']}/120 "
                    f"tokens={summary['total_tokens']} cost=${summary['estimated_cost_usd']:.6f}", flush=True,
                )
                if summary["status"] == "paused":
                    print("PAUSED: " + "; ".join(summary["pause_reasons"]), flush=True)
                    return summary
    return summarize_full(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway", default="http://127.0.0.1:3425")
    parser.add_argument("--output", default=str(ROOT / "results" / "m3" / "pilot"))
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--bench-timeout", type=float, default=300.0)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--docker-host", default="unix:///Users/airbate/.colima/default/docker.sock")
    parser.add_argument("--run-label", default="m3_pilot")
    parser.add_argument("--full-matrix", action="store_true", help="run the approved 10 task x 4 model x 3 repeat M3 matrix")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if args.timeout <= 0 or args.bench_timeout <= 0 or args.max_tokens <= 0:
        parser.error("timeouts and max tokens must be positive")
    return args


def main() -> int:
    args = parse_args()
    if args.full_matrix:
        if args.summarize_only:
            summarize_full(Path(args.output).resolve())
        else:
            run_full(args)
    elif args.summarize_only:
        summarize(Path(args.output).resolve(), args.run_label)
    else:
        run_pilot(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
