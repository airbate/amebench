from __future__ import annotations

import json

import pytest
import yaml

from tools.eval_matrix_m3 import (
    FULL_TASKS,
    MODEL_OPTIONS,
    MODELS,
    ROOT,
    TASKS,
    build_prompt,
    classify_gateway,
    extract_c_code,
    full_paths,
    summarize,
    summarize_full,
)


def test_m3_prompt_has_public_contract_and_abi_only():
    task = yaml.safe_load((ROOT / "amebench" / "tasks" / "fused_swiglu_mlp.yaml").read_text())
    prompt = build_prompt(task, "typedef struct {} AmebenchTensor;")
    assert "name: fused_swiglu_mlp" in prompt
    assert "precision_lock" in prompt
    assert "amebench_kernel" in prompt
    assert "AmebenchTensor" in prompt
    assert "hidden_tests" not in prompt
    assert "precision_test" not in prompt
    assert "5101" not in prompt
    assert "scalar.c" not in prompt


def test_m3_extracts_plain_or_fenced_c_and_rejects_ambiguity():
    code = 'void amebench_kernel(const AmebenchTensor *in, AmebenchTensor *out) {}\n'
    assert extract_c_code(code) == code
    assert extract_c_code("```c\n" + code + "```") == code
    with pytest.raises(ValueError, match="at most one"):
        extract_c_code("```c\n" + code + "```\n```c\n" + code + "```")
    with pytest.raises(ValueError, match="does not define"):
        extract_c_code("int main(void) { return 0; }")


def test_m3_truncation_is_error_not_compile_or_numeric_fail():
    raw = {
        "response": {
            "choices": [{"finish_reason": "length", "message": {"content": "void amebench_kernel("}}],
        }
    }
    category, content, detail = classify_gateway(raw)
    assert category == "token_truncation"
    assert content == "void amebench_kernel("
    assert detail == "finish_reason=length"


def test_m3_gateway_token_exhaustion_is_not_numeric_fail():
    raw = {
        "transport_error": "HTTP Error 502: Bad Gateway",
        "response_text": '{"error":{"message":"empty reply — cut at its length; the whole output spent on reasoning"}}',
    }
    category, content, detail = classify_gateway(raw)
    assert category == "token_truncation"
    assert content is None
    assert "HTTP Error 502" in detail


def test_m3_gateway_timeout_is_timeout_error():
    category, _, detail = classify_gateway({"transport_error": "TimeoutError: timed out"})
    assert category == "timeout"
    assert "TimeoutError" in detail


def test_m3_fixed_scope_and_minimax_options():
    assert len(MODELS) == 4
    assert TASKS == [
        "fused_swiglu_mlp", "moe_noaux_router",
        "flash_attention_causal_gqa_online", "paged_gqa_decode",
    ]
    assert MODEL_OPTIONS["fireworks-nexus/minimax-m4"] == {"reasoning_effort": "low"}
    assert len(FULL_TASKS) == 10 and len(set(FULL_TASKS)) == 10


def test_m3_summary_preserves_error_categories_and_guardrail(tmp_path):
    from tools.eval_matrix import slug, write_json

    for index, model in enumerate(MODELS):
        for task in TASKS:
            category = "gateway_error" if index == 0 else "pass"
            raw = {
                "requested_model": model,
                "task": task,
                "matrix_result": {
                    "model": model,
                    "task": task,
                    "category": category,
                    "prompt_tokens": 100,
                    "completion_tokens": 200,
                    "total_tokens": 300,
                    "gateway_elapsed_seconds": 1.0,
                    "bench_elapsed_seconds": None,
                    "estimated_cost_usd": 0.001,
                },
            }
            write_json(tmp_path / "raw" / f"{slug(model)}__{task}.json", raw)
    summary = summarize(tmp_path)
    assert summary["calls"] == 16
    assert summary["categories"]["gateway_error"] == 4
    assert summary["categories"]["pass"] == 12
    assert summary["error_rate"] == 0.25
    assert summary["status"] == "pilot_complete_full_not_authorized"
    assert summary["full_projection"]["calls"] == 120
    assert summary["full_projection"]["total_tokens"] == 36000
    assert not summary["guardrails"]["full_authorized"]
    assert json.loads((tmp_path / "pilot_summary.json").read_text())["total_tokens"] == 4800


def test_m3_full_paths_and_immediate_error_guardrail(tmp_path):
    from tools.eval_matrix import write_json

    raw_path, submission, bench, log = full_paths(tmp_path / "full", MODELS[0], FULL_TASKS[0], 3)
    assert raw_path.name == "repeat_3.json"
    assert submission.name == "repeat_3.c"
    assert bench.name == "repeat_3.json"
    assert log.name == "repeat_3.log"
    raw = {
        "requested_model": MODELS[0],
        "request": {"max_tokens": 65536, "temperature": 0},
        "matrix_result": {
            "model": MODELS[0], "task": FULL_TASKS[0], "category": "token_truncation",
            "outcome_class": "error", "prompt_tokens": 0, "completion_tokens": 0,
            "total_tokens": 0, "estimated_cost_usd": 0.0,
            "gateway_elapsed_seconds": 1.0, "bench_elapsed_seconds": None,
            "cycles": None, "instret": None,
        },
    }
    write_json(raw_path, raw)
    summary = summarize_full(tmp_path / "full")
    assert summary["completed_calls"] == 1
    assert summary["status"] == "paused"
    assert summary["error_rate"] == 1.0
    assert summary["protocol"]["by_model"][MODELS[0]]["max_tokens"] == 65536
    assert summary["performance"][0]["cycles_median"] is None
    assert json.loads((tmp_path / "full_summary.json").read_text())["categories"]["token_truncation"] == 1
