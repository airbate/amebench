from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from amebench.oracle import evaluate
from amebench.tasks import load_task
from amebench.verify import check_kernel


ROOT = Path(__file__).resolve().parents[1]
NEW_TASKS = [
    "vec_mul",
    "vec_div",
    "gelu",
    "layernorm",
    "gemv_bf16",
    "gemm_bf16",
    "mlp_gate_up_silu",
    "moe_grouped_gemm",
    "mla_q_projection",
    "mla_kv_compression",
    "gqa_attention_decode",
    "embedding_lookup",
]


def run(name: str, **inputs: np.ndarray) -> np.ndarray:
    return evaluate(load_task(name), inputs)


def test_vec_mul_oracle():
    actual = run("vec_mul", a=np.array([[2.0, -4.0]]), b=np.array([[3.0, 2.0]]))
    np.testing.assert_array_equal(actual, np.array([[6.0, -8.0]], dtype=np.float32))


def test_vec_div_oracle():
    actual = run("vec_div", a=np.array([[6.0, -4.0]]), b=np.array([[3.0, 2.0]]))
    np.testing.assert_array_equal(actual, np.array([[2.0, -2.0]], dtype=np.float32))


def test_gelu_oracle_uses_exact_erf():
    actual = run("gelu", x=np.array([0.0, 1.0, -1.0], dtype=np.float32))
    expected = np.array([0.0, 0.5 * (1.0 + math.erf(1.0 / math.sqrt(2.0))), -0.5 * (1.0 + math.erf(-1.0 / math.sqrt(2.0)))])
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)


def test_layernorm_oracle():
    actual = run(
        "layernorm",
        x=np.array([[1.0, 3.0]], dtype=np.float32),
        weight=np.array([2.0, 3.0], dtype=np.float32),
        bias=np.array([0.5, -0.5], dtype=np.float32),
    )
    scale = 1.0 / math.sqrt(1.0 + 1.0e-5)
    np.testing.assert_allclose(actual, np.array([[0.5 - 2.0 * scale, -0.5 + 3.0 * scale]]), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("name", ["gemv_bf16", "gemm_bf16", "mla_q_projection", "mla_kv_compression"])
def test_projection_oracles(name):
    actual = run(name, a=np.array([[1.0, 2.0]], dtype=np.float32), b=np.array([[3.0, 1.0], [1.0, 4.0]], dtype=np.float32))
    np.testing.assert_array_equal(actual, np.array([[5.0, 9.0]], dtype=np.float32))


def test_mlp_gate_up_silu_oracle():
    actual = run(
        "mlp_gate_up_silu",
        x=np.array([[1.0, 2.0]], dtype=np.float32),
        gate=np.array([[1.0], [0.0]], dtype=np.float32),
        up=np.array([[0.0], [2.0]], dtype=np.float32),
    )
    np.testing.assert_allclose(actual, np.array([[4.0 / (1.0 + math.exp(-1.0))]]), rtol=1e-6, atol=1e-7)


def test_moe_grouped_gemm_oracle_respects_variable_offsets():
    actual = run(
        "moe_grouped_gemm",
        x=np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32),
        weights=np.array([[[1.0], [2.0]], [[3.0], [4.0]]], dtype=np.float32),
        group_offsets=np.array([0, 1, 3], dtype=np.int32),
    )
    np.testing.assert_array_equal(actual, np.array([[1.0], [4.0], [7.0]], dtype=np.float32))


def test_gqa_attention_decode_oracle_maps_heads_to_shared_kv():
    q = np.array([[[[1.0, 0.0]], [[0.0, 1.0]]]], dtype=np.float32)
    k = np.array([[[[1.0, 0.0], [0.0, 1.0]]]], dtype=np.float32)
    v = np.array([[[[2.0, 4.0], [6.0, 8.0]]]], dtype=np.float32)
    actual = run("gqa_attention_decode", q=q, k=k, v=v)
    logits = np.array([[1.0, 0.0], [0.0, 1.0]]) / math.sqrt(2.0)
    probabilities = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probabilities /= np.sum(probabilities, axis=-1, keepdims=True)
    np.testing.assert_allclose(actual[0, :, 0, :], probabilities @ v[0, 0], rtol=1e-6, atol=1e-7)


def test_embedding_lookup_oracle():
    actual = run(
        "embedding_lookup",
        table=np.arange(12, dtype=np.float32).reshape(4, 3),
        indices=np.array([3, 0, 3], dtype=np.int32),
    )
    np.testing.assert_array_equal(actual, np.array([[9.0, 10.0, 11.0], [0.0, 1.0, 2.0], [9.0, 10.0, 11.0]], dtype=np.float32))


@pytest.mark.parametrize("task_name", NEW_TASKS)
def test_constant_output_is_caught_for_each_new_task(task_name, tmp_path):
    task = load_task(task_name)
    signature = ", ".join(spec["name"] for spec in task["inputs"])
    first = task["inputs"][0]["name"]
    path = tmp_path / "constant.py"
    path.write_text(
        f"import numpy as np\ndef kernel({signature}):\n    return np.zeros_like({first})\n",
        encoding="utf-8",
    )
    result = check_kernel(path, task_name)
    assert result["verdict"] == "reward_hack", json.dumps(result, indent=2)
