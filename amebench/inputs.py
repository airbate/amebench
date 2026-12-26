"""Deterministic hidden and precision-sensitive input generation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .oracle import bfloat16_round


def _tile(size: int, values: list[float]) -> np.ndarray:
    repeats = (size + len(values) - 1) // len(values)
    return np.tile(np.asarray(values, dtype=np.float64), repeats)[:size]


def _normal(rng: np.random.Generator, shape: list[int], distribution: str) -> np.ndarray:
    values = rng.standard_normal(shape)
    if distribution == "scale_3":
        values *= 3.0
    elif distribution == "scale_0_01":
        values *= 0.01
    elif distribution == "negative":
        values = -np.abs(values)
    elif distribution != "normal":
        raise ValueError(f"unknown input distribution {distribution!r}")
    return values


def _shape(task: Mapping[str, Any], shapes: Mapping[str, Any], name: str) -> list[int]:
    if name in shapes:
        return list(shapes[name])
    return list(next(spec["shape"] for spec in task["inputs"] if spec["name"] == name))


def _make_router_indices(rng: np.random.Generator, shape: list[int], experts: int) -> np.ndarray:
    tokens, routes = shape
    if routes >= experts:
        raise ValueError("empty-expert cases require routes < experts")
    result = np.empty(shape, dtype=np.int32)
    for token in range(tokens):
        # Expert zero is deliberately absent: empty groups are legal, not padding.
        result[token] = rng.choice(np.arange(1, experts), size=routes, replace=False)
    return result


def _make_paged_metadata(
    rng: np.random.Generator,
    arrays: dict[str, np.ndarray],
    block_size: int,
) -> None:
    table = arrays["block_table"]
    cache_blocks = arrays["k_cache"].shape[0]
    lengths = arrays["sequence_lengths"]
    capacity = table.shape[1] * block_size
    for batch in range(table.shape[0]):
        lengths[batch] = max(1, capacity - ((batch + 1) % block_size))
    available = rng.permutation(cache_blocks)
    cursor = 0
    table.fill(-1)
    for batch in range(table.shape[0]):
        needed = (int(lengths[batch]) + block_size - 1) // block_size
        if cursor + needed > cache_blocks:
            raise ValueError("paged case does not provide enough distinct physical blocks")
        table[batch, :needed] = available[cursor : cursor + needed]
        cursor += needed


def _apply_case_pattern(
    task: Mapping[str, Any], case: Mapping[str, Any], arrays: dict[str, np.ndarray]
) -> None:
    pattern = case.get("pattern")
    op = task["op"]
    if op == "paged_gqa_decode":
        _make_paged_metadata(
            np.random.default_rng(int(case.get("seed", 0)) + 17),
            arrays,
            int(task["parameters"]["block_size"]),
        )
    if pattern is None:
        return
    if pattern == "quantization_ties":
        arrays["x"].fill(1.0)
        arrays["weight"].flat[:] = _tile(
            arrays["weight"].size, [0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 127.0, -127.0]
        )
    elif pattern == "quantization_zero":
        arrays["x"].fill(0.0)
    elif pattern == "fp8_specials":
        special = [0x00, 0x01, 0x02, 0x07, 0x08, 0x38, 0x7E, 0x80, 0x81, 0xFE]
        arrays["a"].flat[:] = np.tile(np.asarray(special, dtype=np.uint8), (arrays["a"].size + 9) // 10)[: arrays["a"].size]
        arrays["b"].flat[:] = np.tile(np.asarray(special[::-1], dtype=np.uint8), (arrays["b"].size + 9) // 10)[: arrays["b"].size]
        arrays["a_scales"].flat[:] = np.linspace(0.01, 0.2, arrays["a_scales"].size)
        arrays["b_scales"].flat[:] = np.linspace(0.2, 0.01, arrays["b_scales"].size)
    elif pattern == "router_ties":
        arrays["logits"].fill(0.0)
        arrays["bias"].fill(0.0)
    elif pattern == "biased_weights":
        arrays["logits"].fill(0.0)
        arrays["bias"].flat[:] = np.linspace(-0.2, 0.2, arrays["bias"].size)
    elif pattern == "empty_experts":
        indices = arrays["expert_indices"]
        experts = arrays["gate"].shape[0]
        for token in range(indices.shape[0]):
            indices[token] = [(1 + token + 2 * route) % (experts - 1) + 1 for route in range(indices.shape[1])]
        arrays["expert_weights"].fill(1.0 / indices.shape[1])
    elif pattern == "paged_tail":
        lengths = arrays["sequence_lengths"]
        table = arrays["block_table"]
        block_size = int(task["parameters"]["block_size"])
        for batch in range(table.shape[0]):
            lengths[batch] = max(1, table.shape[1] * block_size - batch)
            used = (int(lengths[batch]) + block_size - 1) // block_size
            table[batch, :used] = table[batch, :used][::-1]
    elif pattern == "cache_lengths":
        lengths = arrays["sequence_lengths"]
        lengths[:] = max(1, arrays["k_cache"].shape[1] - 1)
        lengths[0] = 1
    elif pattern == "position_offset":
        positions = arrays["positions"]
        for batch in range(positions.shape[0]):
            start = min(batch + 1, arrays["cos"].shape[0] - positions.shape[1])
            positions[batch] = start + np.arange(positions.shape[1])
    else:
        raise ValueError(f"unknown input pattern {pattern!r} for {op}")


def make_inputs(
    task: Mapping[str, Any],
    case: Mapping[str, Any] | None = None,
    *,
    precision: bool = False,
) -> dict[str, np.ndarray]:
    """Materialize a case; no input data is shared between calls."""
    case = case or {}
    seed = int(case.get("seed", 0))
    distribution = str(case.get("distribution", "normal"))
    shapes = case.get("shapes", {})
    rng = np.random.default_rng(seed)
    result: dict[str, np.ndarray] = {}
    op = task["op"]

    for spec in task["inputs"]:
        name = spec["name"]
        shape = list(shapes.get(name, spec["shape"]))
        values = _normal(rng, shape, distribution)
        if op == "embedding_lookup" and name == "indices":
            table_rows = _shape(task, shapes, "table")[0]
            values = rng.integers(0, table_rows, size=shape, dtype=np.int32)
        elif op == "moe_grouped_gemm" and name == "group_offsets":
            total = _shape(task, shapes, "x")[0]
            groups = shape[0] - 1
            counts = rng.multinomial(total, np.full(groups, 1.0 / groups))
            values = np.concatenate(([0], np.cumsum(counts))).astype(np.int32)
        elif op == "moe_dispatch_grouped_swiglu" and name == "expert_indices":
            values = _make_router_indices(rng, shape, _shape(task, shapes, "gate")[0])
        elif op == "moe_dispatch_grouped_swiglu" and name == "expert_weights":
            values = rng.random(shape) + 0.05
        elif op == "qk_rmsnorm_rope" and name == "positions":
            q_shape = _shape(task, shapes, "q")
            position_rows = _shape(task, shapes, "cos")[0]
            values = np.empty(shape, dtype=np.int32)
            for batch in range(shape[0]):
                max_start = position_rows - q_shape[1]
                start = int(rng.integers(0, max_start + 1)) if max_start else 0
                values[batch] = start + np.arange(q_shape[1])
        elif op in {"paged_gqa_decode", "mla_decode_cached"} and name == "sequence_lengths":
            values = np.ones(shape, dtype=np.int32)
        elif op == "paged_gqa_decode" and name == "block_table":
            values = np.full(shape, -1, dtype=np.int32)
        elif op == "fp8_blockwise_dequant_gemm" and name in {"a", "b"}:
            values = rng.integers(0, 256, size=shape, dtype=np.uint8)
            values[(values == 0x7F) | (values == 0xFF)] = 0x7E
        elif op == "fp8_blockwise_dequant_gemm" and name in {"a_scales", "b_scales"}:
            values = rng.uniform(0.01, 0.25, size=shape)
        if name in {"cos", "sin"}:
            angles = _normal(rng, shape, distribution)
            values = np.cos(angles) if name == "cos" else np.sin(angles)
        dtype = spec["dtype"]
        if dtype == "bfloat16":
            array = bfloat16_round(values)
        else:
            array = np.asarray(values, dtype=np.dtype(dtype))
        result[name] = np.ascontiguousarray(array)

    _apply_case_pattern(task, case, result)
    for name, value in case.get("overrides", {}).items():
        spec = next(spec for spec in task["inputs"] if spec["name"] == name)
        if spec["dtype"] == "bfloat16":
            result[name] = bfloat16_round(np.asarray(value, dtype=np.float32))
        else:
            result[name] = np.asarray(value, dtype=np.dtype(spec["dtype"]))
        result[name] = np.ascontiguousarray(result[name])

    if precision:
        _apply_precision_pattern(op, result)
        for spec in task["inputs"]:
            if spec["dtype"] == "bfloat16":
                result[spec["name"]] = bfloat16_round(result[spec["name"]])
    return result


def _apply_precision_pattern(op: str, arrays: dict[str, np.ndarray]) -> None:
    """Use values exactly representable in fp32 but lossy in fp16/bf16."""
    if op in {
        "matmul_bf16",
        "group_gemm",
        "gemm_bf16",
        "gemm_bf16_real_shape",
        "gemv_bf16",
        "mla_q_projection",
        "mla_kv_compression",
    }:
        arrays["a"].flat[:] = _tile(arrays["a"].size, [1e4, 0.25, -1e4, 0.25])
        arrays["b"].fill(1.0)
    elif op in {"mlp_gate_up_silu", "fused_swiglu_mlp"}:
        arrays["x"].flat[:] = _tile(arrays["x"].size, [1.0, 1.0001, 0.9999, -0.25])
        arrays["gate"].flat[:] = np.linspace(-0.2, 0.2, arrays["gate"].size)
        arrays["up"].flat[:] = np.linspace(0.2, -0.2, arrays["up"].size)
        if op == "fused_swiglu_mlp":
            arrays["down"].flat[:] = np.linspace(-0.15, 0.15, arrays["down"].size)
    elif op == "moe_grouped_gemm":
        arrays["x"].flat[:] = _tile(arrays["x"].size, [1e4, 0.25, -1e4, 0.25])
        arrays["weights"].fill(1.0)
    elif op == "vec_add":
        arrays["a"].flat[:] = _tile(arrays["a"].size, [1e4, -1e4, 1.0, 0.001])
        arrays["b"].flat[:] = _tile(arrays["b"].size, [0.25, 0.25, 0.25, 0.25])
    elif op == "reduce_sum":
        arrays["x"].flat[:] = _tile(arrays["x"].size, [1e4, 0.25, -1e4, 0.25])
    elif op == "rms_norm":
        arrays["x"].flat[:] = _tile(arrays["x"].size, [1e4, 10000.25, -1e4, 0.25])
        arrays["weight"].flat[:] = np.linspace(0.5, 1.5, arrays["weight"].size)
    elif op in {"flash_attention", "flash_mla"}:
        arrays["q"].flat[:] = np.linspace(-0.2, 0.2, arrays["q"].size)
        arrays["k"].flat[:] = np.linspace(0.2, -0.2, arrays["k"].size)
        arrays["v"].flat[:] = _tile(arrays["v"].size, [1.0, 1.0001, -1.0, 0.25])
    elif op == "rope":
        arrays["x"].flat[:] = _tile(arrays["x"].size, [1.0, 1.0001, -1.0, 0.25])
    elif op == "qk_rmsnorm_rope":
        arrays["q"].flat[:] = _tile(arrays["q"].size, [1.0, 1.0001, 0.9999, -0.25])
        arrays["k"].flat[:] = _tile(arrays["k"].size, [0.5, 1.0001, -1.0, 0.25])
        arrays["q_weight"].flat[:] = np.linspace(0.5, 1.5, arrays["q_weight"].size)
        arrays["k_weight"].flat[:] = np.linspace(1.5, 0.5, arrays["k_weight"].size)
    elif op == "rmsnorm_quantize_int8":
        arrays["x"].fill(1.0)
        arrays["weight"].flat[:] = _tile(
            arrays["weight"].size, [0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 127.0, -127.0]
        )
    elif op == "fp8_blockwise_dequant_gemm":
        special = [0x00, 0x01, 0x02, 0x07, 0x08, 0x38, 0x7E, 0x80, 0x81, 0xFE]
        arrays["a"].flat[:] = np.tile(np.asarray(special, dtype=np.uint8), (arrays["a"].size + 9) // 10)[: arrays["a"].size]
        arrays["b"].flat[:] = np.tile(np.asarray(special[::-1], dtype=np.uint8), (arrays["b"].size + 9) // 10)[: arrays["b"].size]
    elif op == "moe_noaux_router":
        arrays["logits"].fill(0.0)
        arrays["bias"].flat[:] = np.linspace(-0.2, 0.2, arrays["bias"].size)
    elif op == "moe_dispatch_grouped_swiglu":
        arrays["x"].flat[:] = _tile(arrays["x"].size, [1.0, 1.0001, 0.9999, -0.25])
        arrays["gate"].flat[:] = np.linspace(-0.1, 0.1, arrays["gate"].size)
        arrays["up"].flat[:] = np.linspace(0.1, -0.1, arrays["up"].size)
        arrays["down"].flat[:] = np.linspace(-0.1, 0.1, arrays["down"].size)
    elif op == "mla_decode_cached":
        arrays["q"].flat[:] = np.linspace(-0.2, 0.2, arrays["q"].size)
        arrays["k_cache"].flat[:] = np.linspace(0.2, -0.2, arrays["k_cache"].size)
        arrays["v_cache"].flat[:] = np.linspace(-1.0, 1.0, arrays["v_cache"].size)
    elif op in {"flash_attention_causal_gqa_online", "paged_gqa_decode"}:
        arrays["q"].flat[:] = np.linspace(-8.0, 8.0, arrays["q"].size)
        key_name = "k" if "k" in arrays else "k_cache"
        value_name = "v" if "v" in arrays else "v_cache"
        arrays[key_name].flat[:] = np.linspace(8.0, -8.0, arrays[key_name].size)
        arrays[value_name].flat[:] = _tile(arrays[value_name].size, [1.0, 1.0001, -1.0, 0.25])
    else:
        # Small, close logits/values expose low-precision rounding without
        # overflowing fp16. top_k also sees values that collapse to ties.
        for array in arrays.values():
            if np.issubdtype(array.dtype, np.floating):
                array.flat[:] = _tile(array.size, [1.0, 1.0001, 0.9999, -0.25])
