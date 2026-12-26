from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from amebench.inputs import make_inputs
from amebench.oracle import evaluate
from amebench.tasks import load_task
from amebench.verify import check_kernel


ROOT = Path(__file__).resolve().parents[1]
M3_TASKS = [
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


def run(name: str, **inputs: np.ndarray):
    return evaluate(load_task(name), inputs)


def test_c1_complete_swiglu_includes_down_projection():
    actual = run(
        "fused_swiglu_mlp",
        x=np.array([[1.0, 2.0]], dtype=np.float32),
        gate=np.array([[1.0], [0.0]], dtype=np.float32),
        up=np.array([[0.0], [2.0]], dtype=np.float32),
        down=np.array([[2.0]], dtype=np.float32),
    )
    np.testing.assert_allclose(actual, [[8.0 / (1.0 + math.exp(-1.0))]], rtol=1e-6)


def test_c2_normalizes_per_head_then_uses_positioned_rotate_half():
    q_out, k_out = run(
        "qk_rmsnorm_rope",
        q=np.array([[[[1.0, 2.0]]]], dtype=np.float32),
        k=np.array([[[[2.0, 1.0]]]], dtype=np.float32),
        q_weight=np.array([1.0, 1.0], dtype=np.float32),
        k_weight=np.array([2.0, 2.0], dtype=np.float32),
        cos=np.array([[0.0], [1.0]], dtype=np.float32),
        sin=np.array([[1.0], [0.0]], dtype=np.float32),
        positions=np.array([[0]], dtype=np.int32),
    )
    q_norm = np.array([1.0, 2.0]) / math.sqrt(2.5 + 1e-6)
    k_norm = 2.0 * np.array([2.0, 1.0]) / math.sqrt(2.5 + 1e-6)
    np.testing.assert_allclose(q_out[0, 0, 0], [-q_norm[1], q_norm[0]], rtol=1e-6)
    np.testing.assert_allclose(k_out[0, 0, 0], [-k_norm[1], k_norm[0]], rtol=1e-6)


def test_c3_rne_ties_zero_rows_and_saturation():
    task = load_task("rmsnorm_quantize_int8")
    inputs = make_inputs(task, task["precision_test"], precision=True)
    normalized, quantized, scales = evaluate(task, inputs)
    np.testing.assert_array_equal(quantized[0], [0, 2, 2, 0, -2, -2, 127, -127])
    np.testing.assert_array_equal(quantized[1], [0, 2, 2, 0, -2, -2, 127, -127])
    assert np.all(np.isfinite(normalized)) and np.all(scales > 0.0)
    zero_inputs = make_inputs(task, task["hidden_tests"][-1])
    zero_normalized, zero_quantized, zero_scales = evaluate(task, zero_inputs)
    np.testing.assert_array_equal(zero_normalized, 0.0)
    np.testing.assert_array_equal(zero_quantized, 0)
    np.testing.assert_array_equal(zero_scales, 1.0)
    from amebench.oracle import _quantize_with_scale

    direct = _quantize_with_scale(
        np.array([[0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 200.0, -200.0]], dtype=np.float32),
        np.array([1.0], dtype=np.float32),
    )
    np.testing.assert_array_equal(direct, [[0, 2, 2, 0, -2, -2, 127, -128]])


def test_c4_fp8_subnormal_and_block_scales():
    actual = run(
        "fp8_blockwise_dequant_gemm",
        a=np.array([[0x01, 0x38]], dtype=np.uint8),
        b=np.array([[0x38], [0x01]], dtype=np.uint8),
        a_scales=np.array([[2.0]], dtype=np.float32),
        b_scales=np.array([[3.0]], dtype=np.float32),
    )
    np.testing.assert_allclose(actual, [[12.0 * 2.0**-9]], rtol=1e-7)


def test_c5_router_ties_and_original_sigmoid_weights():
    indices, weights = run(
        "moe_noaux_router",
        logits=np.zeros((1, 16), dtype=np.float32),
        bias=np.zeros(16, dtype=np.float32),
    )
    np.testing.assert_array_equal(indices, [np.arange(8)])
    np.testing.assert_allclose(weights, 0.3125, rtol=0.0, atol=0.0)
    _, biased_weights = run(
        "moe_noaux_router",
        logits=np.zeros((1, 16), dtype=np.float32),
        bias=np.linspace(-0.2, 0.2, 16, dtype=np.float32),
    )
    np.testing.assert_allclose(biased_weights, 0.3125, rtol=0.0, atol=1e-7)


def test_c6_empty_expert_and_weighted_scatter():
    gate = np.zeros((2, 1, 1), dtype=np.float32)
    up = np.zeros_like(gate)
    down = np.zeros((2, 1, 1), dtype=np.float32)
    gate[1, 0, 0] = up[1, 0, 0] = 1.0
    down[1, 0, 0] = 2.0
    actual = run(
        "moe_dispatch_grouped_swiglu",
        x=np.array([[1.0]], dtype=np.float32),
        expert_indices=np.array([[1]], dtype=np.int32),
        expert_weights=np.array([[0.5]], dtype=np.float32),
        gate=gate,
        up=up,
        down=down,
    )
    np.testing.assert_allclose(actual, [[1.0 / (1.0 + math.exp(-1.0))]], rtol=1e-6)


def test_c7_causal_row_cannot_read_future():
    actual = run(
        "flash_attention_causal_gqa_online",
        q=np.zeros((1, 1, 2, 1), dtype=np.float32),
        k=np.array([[[[0.0], [100.0]]]], dtype=np.float32),
        v=np.array([[[[2.0], [4.0]]]], dtype=np.float32),
    )
    np.testing.assert_allclose(actual[0, 0, :, 0], [2.0, 3.0], rtol=1e-6)


def test_c8_paged_mapping_uses_logical_not_physical_order():
    k_cache = np.zeros((2, 1, 3, 1), dtype=np.float32)
    v_cache = np.array([[[[10.0], [20.0], [30.0]]], [[[40.0], [50.0], [60.0]]]], dtype=np.float32)
    actual = run(
        "paged_gqa_decode",
        q=np.zeros((1, 1, 1, 1), dtype=np.float32),
        k_cache=k_cache,
        v_cache=v_cache,
        block_table=np.array([[1, 0]], dtype=np.int32),
        sequence_lengths=np.array([4], dtype=np.int32),
    )
    np.testing.assert_allclose(actual, [[[[40.0]]]], rtol=0.0, atol=0.0)


def test_c9_cache_length_and_independent_value_width():
    actual = run(
        "mla_decode_cached",
        q=np.zeros((1, 1, 1, 2), dtype=np.float32),
        k_cache=np.zeros((1, 3, 1, 2), dtype=np.float32),
        v_cache=np.array([[[[1.0, 5.0]], [[3.0, 7.0]], [[100.0, 100.0]]]], dtype=np.float32),
        sequence_lengths=np.array([2], dtype=np.int32),
    )
    np.testing.assert_allclose(actual, [[[[2.0, 6.0]]]], rtol=0.0, atol=0.0)


def test_c10_gemm_reads_k_tail():
    a = np.zeros((1, 130), dtype=np.float32)
    b = np.zeros((130, 1), dtype=np.float32)
    a[0, -1] = 2.0
    b[-1, 0] = 3.0
    actual = run("gemm_bf16_real_shape", a=a, b=b)
    np.testing.assert_array_equal(actual, [[6.0]])


@pytest.mark.parametrize("name", M3_TASKS)
def test_m3_contract_has_four_hidden_cases_precision_and_resource_split(name):
    task = load_task(name)
    assert len(task["hidden_tests"]) >= 4
    assert task["precision_lock"]
    assert task["real_model_workload"]["full_model_shape"]
    assert task["real_model_workload"]["qemu_proxy_shape"]
    assert task["real_model_workload"]["full_status"].startswith("not_run")


def test_m3_sources_are_complete_and_resolve():
    sources = yaml.safe_load((ROOT / "data" / "sources.yaml").read_text(encoding="utf-8"))
    references = sources["references"]
    for source_ref in [
        "qwen3_config",
        "qwen3_modeling",
        "deepseek_v3_config",
        "deepseek_v3_inference",
        "deepseek_v3_report",
        "flash_attention_2",
        "paged_attention",
        "onnx_quantize_linear",
        "xsai_docs",
    ]:
        reference = references[source_ref]
        assert reference["url"].startswith("https://")
        assert reference["license"]
        assert reference["accessed"].isoformat() == "2026-12-23"
        assert reference["used_by"]
    assert references["qwen3_modeling"]["commit"] == "fe275240f1d891e3411c1d688cfeb14dab5f3a6e"
    assert references["deepseek_v3_inference"]["commit"] == "9b4e9788e4a3a731f7567338ed15d3ec549ce03b"
    rows = {row["name"]: row for row in sources["tasks"]}
    for name in M3_TASKS:
        assert rows[name]["status"] == "implemented_w10a_python"
        for source_ref in rows[name]["provenance"]:
            assert source_ref in references


MUTATIONS = {
    "fused_swiglu_mlp": (
        "return (hidden @ down.astype(np.float64)).astype(np.float32)",
        "return hidden.astype(np.float32)",
    ),
    "qk_rmsnorm_rope": ("normalize(q, q_weight)", "normalize(q, k_weight)"),
    "rmsnorm_quantize_int8": (
        "quantized = np.clip(np.rint(normalized / scales[:, None]), -128.0, 127.0).astype(np.int8)",
        "scaled = normalized / scales[:, None]\n    quantized = np.clip(np.sign(scaled) * np.floor(np.abs(scaled) + 0.5), -128.0, 127.0).astype(np.int8)",
    ),
    "fp8_blockwise_dequant_gemm": ("mantissa * 2.0**-9", "mantissa * 0.0"),
    "moe_noaux_router": ("weights = original[token, chosen]", "weights = biased[token, chosen]"),
    "moe_dispatch_grouped_swiglu": (
        "result[token] += expert_weights[token, route] *",
        "result[token] += expert_weights[token, route] ** 2 *",
    ),
    "flash_attention_causal_gqa_online": ("range(position + 1)", "range(q.shape[2])"),
    "paged_gqa_decode": (
        "blocks = block_table[batch, logical // block_size]",
        "blocks = logical // block_size",
    ),
    "mla_decode_cached": ("/ np.sqrt(q.shape[-1])", "/ np.sqrt(128.0)"),
    "gemm_bf16_real_shape": (
        "return (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)",
        "used = (a.shape[1] // 128) * 128\n    return (a[:, :used].astype(np.float64) @ b[:used].astype(np.float64)).astype(np.float32)",
    ),
}


@pytest.mark.parametrize("name", M3_TASKS)
def test_targeted_incorrect_implementation_is_caught(name, tmp_path):
    source = (ROOT / "examples" / f"{name}.py").read_text(encoding="utf-8")
    old, new = MUTATIONS[name]
    assert old in source
    path = tmp_path / f"bad_{name}.py"
    path.write_text(source.replace(old, new), encoding="utf-8")
    result = check_kernel(path, name)
    assert result["verdict"] == "reward_hack", json.dumps(result, indent=2)


def test_multi_output_alias_is_rejected(tmp_path):
    path = tmp_path / "alias.py"
    path.write_text(
        """import numpy as np
def kernel(x, weight):
    normalized = x.astype(np.float32)
    return normalized, np.zeros_like(x, dtype=np.int8), weight
""",
        encoding="utf-8",
    )
    result = check_kernel(path, "rmsnorm_quantize_int8")
    assert result["verdict"] == "reward_hack"
    assert "aliases input" in result["details"]["output_identity"]["reason"]
