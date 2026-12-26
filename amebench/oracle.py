"""Independent CPU reference implementations for every bundled task.

The NumPy path is always available. If PyTorch is installed, matrix products use
its CPU backend; all other operators stay on NumPy for a small dependency surface.
All M3 references below are original, deliberately straightforward compositions
of the mathematical contracts in the task YAML files.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

try:  # Optional: the benchmark is fully functional without torch.
    import torch as _torch
except ImportError:  # pragma: no cover - depends on the local environment
    _torch = None


def bfloat16_round(values: np.ndarray) -> np.ndarray:
    """Emulate bf16 storage with round-to-nearest-even in a float32 container."""
    array = np.asarray(values, dtype=np.float32)
    bits = array.view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    return (rounded & np.uint32(0xFFFF0000)).view(np.float32)


def _matmul(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if _torch is not None:  # pragma: no cover - exercised only with optional torch
        with _torch.no_grad():
            result = _torch.from_numpy(left) @ _torch.from_numpy(right)
        return result.numpy()
    return np.matmul(left, right)


def _softmax(values: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = values - np.max(values, axis=axis, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=axis, keepdims=True)


def _attention(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    batch, heads, _, width = q.shape
    result = np.empty((batch, heads, q.shape[2], v.shape[-1]), dtype=np.float64)
    for batch_index in range(batch):
        for head in range(heads):
            scores = _matmul(q[batch_index, head], k[batch_index, head].T)
            scores = scores / np.sqrt(float(width))
            probabilities = _softmax(scores, axis=-1)
            result[batch_index, head] = _matmul(probabilities, v[batch_index, head])
    return result


def _rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    first, second = x[..., :half], x[..., half:]
    cos = cos[None, :, None, :]
    sin = sin[None, :, None, :]
    return np.concatenate((first * cos - second * sin, second * cos + first * sin), axis=-1)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    # Clipping avoids overflow while preserving the result to float64 precision.
    return 1.0 / (1.0 + np.exp(-np.clip(x, -700.0, 700.0)))


def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    variance = np.mean(np.square(x), axis=-1, keepdims=True)
    return x / np.sqrt(variance + eps) * weight


def _decode_fp8_e4m3fn(values: np.ndarray) -> np.ndarray:
    """Decode unsigned bytes as E4M3FN; only 0x7f/0xff encode NaN."""
    bits = np.asarray(values, dtype=np.uint8)
    sign = np.where((bits & 0x80) != 0, -1.0, 1.0)
    exponent = ((bits >> 3) & 0x0F).astype(np.int32)
    mantissa = (bits & 0x07).astype(np.float64)
    magnitude = np.where(
        exponent == 0,
        mantissa * (2.0 ** -9),
        (1.0 + mantissa / 8.0) * np.exp2(exponent.astype(np.float64) - 7.0),
    )
    magnitude = np.where((exponent == 15) & (mantissa == 7), np.nan, magnitude)
    return sign * magnitude


def _quantize_with_scale(normalized: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Symmetric signed INT8 quantization with round-to-nearest-even."""
    scaled = normalized.astype(np.float32) / scales.astype(np.float32)[:, None]
    return np.clip(np.rint(scaled), -128.0, 127.0).astype(np.int8)


def _stable_descending_indices(scores: np.ndarray, indices: list[int] | None = None) -> list[int]:
    candidates = list(range(len(scores))) if indices is None else indices
    return sorted(candidates, key=lambda index: (-float(scores[index]), index))


def _cast_output(result: Any, spec: Mapping[str, Any]) -> np.ndarray:
    if spec["dtype"] == "bfloat16":
        return bfloat16_round(result)
    return np.asarray(result, dtype=np.dtype(spec["dtype"]))


def evaluate(task: Mapping[str, Any], inputs: Mapping[str, np.ndarray]) -> Any:
    """Evaluate a task reference from named NumPy inputs."""
    op = task["op"]
    arrays = {name: np.asarray(value) for name, value in inputs.items()}
    params = task.get("parameters", {})

    if op in {
        "matmul_bf16",
        "gemm_bf16",
        "gemm_bf16_real_shape",
        "gemv_bf16",
        "mla_q_projection",
        "mla_kv_compression",
    }:
        result = _matmul(arrays["a"].astype(np.float64), arrays["b"].astype(np.float64))
    elif op == "mlp_gate_up_silu":
        x = arrays["x"].astype(np.float64)
        gate = _matmul(x, arrays["gate"].astype(np.float64))
        up = _matmul(x, arrays["up"].astype(np.float64))
        result = gate * _sigmoid(gate) * up
    elif op == "fused_swiglu_mlp":
        x = arrays["x"].astype(np.float64)
        gate = _matmul(x, arrays["gate"].astype(np.float64))
        up = _matmul(x, arrays["up"].astype(np.float64))
        hidden = gate * _sigmoid(gate) * up
        result = _matmul(hidden, arrays["down"].astype(np.float64))
    elif op == "qk_rmsnorm_rope":
        q = _rms_norm(
            arrays["q"].astype(np.float64),
            arrays["q_weight"].astype(np.float64),
            float(params["eps"]),
        )
        k = _rms_norm(
            arrays["k"].astype(np.float64),
            arrays["k_weight"].astype(np.float64),
            float(params["eps"]),
        )
        positions = arrays["positions"].astype(np.int64)
        cos = arrays["cos"].astype(np.float64)[positions][:, :, None, :]
        sin = arrays["sin"].astype(np.float64)[positions][:, :, None, :]

        def rotate(values: np.ndarray) -> np.ndarray:
            half = values.shape[-1] // 2
            first, second = values[..., :half], values[..., half:]
            return np.concatenate(
                (first * cos - second * sin, second * cos + first * sin), axis=-1
            )

        result = (rotate(q), rotate(k))
    elif op == "rmsnorm_quantize_int8":
        normalized64 = _rms_norm(
            arrays["x"].astype(np.float64),
            arrays["weight"].astype(np.float64),
            float(params["eps"]),
        )
        normalized = normalized64.astype(np.float32)
        max_abs = np.max(np.abs(normalized), axis=-1)
        scales = (max_abs / np.float32(127.0)).astype(np.float32)
        scales = np.where(max_abs == 0.0, np.float32(1.0), scales).astype(np.float32)
        quantized = _quantize_with_scale(normalized, scales)
        result = (normalized, quantized, scales)
    elif op == "fp8_blockwise_dequant_gemm":
        block = int(params["block_size"])
        a_bytes, b_bytes = arrays["a"], arrays["b"]
        m, k = a_bytes.shape
        _, n = b_bytes.shape
        a_rows = np.arange(m)[:, None] // block
        a_cols = np.arange(k)[None, :] // block
        b_rows = np.arange(k)[:, None] // block
        b_cols = np.arange(n)[None, :] // block
        a = _decode_fp8_e4m3fn(a_bytes) * arrays["a_scales"].astype(np.float64)[a_rows, a_cols]
        b = _decode_fp8_e4m3fn(b_bytes) * arrays["b_scales"].astype(np.float64)[b_rows, b_cols]
        result = _matmul(a, b)
    elif op == "moe_noaux_router":
        logits = arrays["logits"].astype(np.float64)
        bias = arrays["bias"].astype(np.float64)
        tokens, experts = logits.shape
        groups = int(params["groups"])
        selected_groups = int(params["selected_groups"])
        top_k = int(params["top_k"])
        group_top = int(params["group_top"])
        route_scale = float(params["route_scale"])
        group_size = experts // groups
        original = _sigmoid(logits)
        biased = original + bias[None, :]
        all_indices = np.empty((tokens, top_k), dtype=np.int32)
        all_weights = np.empty((tokens, top_k), dtype=np.float64)
        for token in range(tokens):
            group_scores = []
            for group in range(groups):
                members = list(range(group * group_size, (group + 1) * group_size))
                ranked = _stable_descending_indices(biased[token], members)
                group_scores.append(sum(float(biased[token, index]) for index in ranked[:group_top]))
            chosen_groups = _stable_descending_indices(group_scores)[:selected_groups]
            candidates = [
                index
                for group in chosen_groups
                for index in range(group * group_size, (group + 1) * group_size)
            ]
            chosen = _stable_descending_indices(biased[token], candidates)[:top_k]
            all_indices[token] = chosen
            weights = original[token, chosen].copy()
            weight_sum = float(np.sum(weights))
            if weight_sum != 0.0:
                weights /= weight_sum
            all_weights[token] = weights * route_scale
        result = (all_indices, all_weights)
    elif op == "moe_dispatch_grouped_swiglu":
        x = arrays["x"].astype(np.float64)
        indices = arrays["expert_indices"]
        route_weights = arrays["expert_weights"].astype(np.float64)
        gate_weights = arrays["gate"].astype(np.float64)
        up_weights = arrays["up"].astype(np.float64)
        down_weights = arrays["down"].astype(np.float64)
        result = np.zeros((x.shape[0], x.shape[1]), dtype=np.float64)
        for token in range(x.shape[0]):
            for route in range(indices.shape[1]):
                expert = int(indices[token, route])
                gate = _matmul(x[token : token + 1], gate_weights[expert])
                up = _matmul(x[token : token + 1], up_weights[expert])
                hidden = gate * _sigmoid(gate) * up
                projected = _matmul(hidden, down_weights[expert])
                result[token] += route_weights[token, route] * projected[0]
    elif op == "flash_attention_causal_gqa_online":
        q = arrays["q"].astype(np.float64)
        k = arrays["k"].astype(np.float64)
        v = arrays["v"].astype(np.float64)
        heads_per_group = q.shape[1] // k.shape[1]
        result = np.empty_like(q, dtype=np.float64)
        for batch in range(q.shape[0]):
            for head in range(q.shape[1]):
                kv_head = head // heads_per_group
                for query_position in range(q.shape[2]):
                    scores = _matmul(
                        q[batch, head, query_position : query_position + 1],
                        k[batch, kv_head, : query_position + 1].T,
                    ) / np.sqrt(float(q.shape[-1]))
                    probabilities = _softmax(scores, axis=-1)
                    result[batch, head, query_position] = _matmul(
                        probabilities, v[batch, kv_head, : query_position + 1]
                    )[0]
    elif op == "paged_gqa_decode":
        q = arrays["q"].astype(np.float64)
        k_cache = arrays["k_cache"].astype(np.float64)
        v_cache = arrays["v_cache"].astype(np.float64)
        block_table = arrays["block_table"]
        lengths = arrays["sequence_lengths"]
        block_size = int(params["block_size"])
        heads_per_group = q.shape[1] // k_cache.shape[1]
        result = np.empty((q.shape[0], q.shape[1], 1, v_cache.shape[-1]), dtype=np.float64)
        for batch in range(q.shape[0]):
            length = int(lengths[batch])
            logical = np.arange(length)
            physical_blocks = block_table[batch, logical // block_size]
            slots = logical % block_size
            for head in range(q.shape[1]):
                kv_head = head // heads_per_group
                keys = k_cache[physical_blocks, kv_head, slots]
                values = v_cache[physical_blocks, kv_head, slots]
                scores = _matmul(q[batch, head], keys.T) / np.sqrt(float(q.shape[-1]))
                probabilities = _softmax(scores, axis=-1)
                result[batch, head, 0] = _matmul(probabilities, values)[0]
    elif op == "mla_decode_cached":
        q = arrays["q"].astype(np.float64)
        k_cache = arrays["k_cache"].astype(np.float64)
        v_cache = arrays["v_cache"].astype(np.float64)
        lengths = arrays["sequence_lengths"]
        result = np.empty((q.shape[0], q.shape[1], 1, v_cache.shape[-1]), dtype=np.float64)
        for batch in range(q.shape[0]):
            length = int(lengths[batch])
            for head in range(q.shape[1]):
                keys = k_cache[batch, :length, head]
                values = v_cache[batch, :length, head]
                scores = _matmul(q[batch, head], keys.T) / np.sqrt(float(q.shape[-1]))
                probabilities = _softmax(scores, axis=-1)
                result[batch, head, 0] = _matmul(probabilities, values)[0]
    elif op == "moe_grouped_gemm":
        x = arrays["x"].astype(np.float64)
        weights = arrays["weights"].astype(np.float64)
        offsets = arrays["group_offsets"]
        result = np.empty((x.shape[0], weights.shape[-1]), dtype=np.float64)
        for group in range(weights.shape[0]):
            start, stop = int(offsets[group]), int(offsets[group + 1])
            result[start:stop] = _matmul(x[start:stop], weights[group])
    elif op == "embedding_lookup":
        result = arrays["table"][arrays["indices"]].astype(np.float64)
    elif op == "group_gemm":
        result = _matmul(arrays["a"].astype(np.float64), arrays["b"].astype(np.float64))
    elif op in {"flash_attention", "flash_mla"}:
        result = _attention(
            arrays["q"].astype(np.float64),
            arrays["k"].astype(np.float64),
            arrays["v"].astype(np.float64),
        )
    elif op == "gqa_attention_decode":
        q = arrays["q"].astype(np.float64)
        k = arrays["k"].astype(np.float64)
        v = arrays["v"].astype(np.float64)
        heads_per_group = q.shape[1] // k.shape[1]
        result = np.empty((q.shape[0], q.shape[1], q.shape[2], v.shape[-1]), dtype=np.float64)
        for batch in range(q.shape[0]):
            for head in range(q.shape[1]):
                kv_head = head // heads_per_group
                scores = _matmul(q[batch, head], k[batch, kv_head].T) / np.sqrt(float(q.shape[-1]))
                probabilities = _softmax(scores, axis=-1)
                result[batch, head] = _matmul(probabilities, v[batch, kv_head])
    elif op == "rms_norm":
        result = _rms_norm(
            arrays["x"].astype(np.float64), arrays["weight"], float(params["eps"])
        )
    elif op == "layernorm":
        x = arrays["x"].astype(np.float64)
        mean = np.mean(x, axis=-1, keepdims=True)
        variance = np.mean(np.square(x - mean), axis=-1, keepdims=True)
        result = (x - mean) / np.sqrt(variance + float(params["eps"])) * arrays["weight"] + arrays["bias"]
    elif op == "rope":
        result = _rope(
            arrays["x"].astype(np.float64),
            arrays["cos"].astype(np.float64),
            arrays["sin"].astype(np.float64),
        )
    elif op == "silu":
        x = arrays["x"].astype(np.float64)
        result = x * _sigmoid(x)
    elif op == "sigmoid":
        result = _sigmoid(arrays["x"].astype(np.float64))
    elif op == "gelu":
        x = arrays["x"].astype(np.float64)
        erf = np.fromiter((math.erf(float(value) / math.sqrt(2.0)) for value in x.flat), dtype=np.float64, count=x.size).reshape(x.shape)
        result = 0.5 * x * (1.0 + erf)
    elif op == "softmax":
        result = _softmax(arrays["x"].astype(np.float64), axis=int(params["axis"]))
    elif op == "top_k":
        x = arrays["x"].astype(np.float64)
        k = int(params["k"])
        result = np.sort(x, axis=-1)[..., ::-1][..., :k]
    elif op == "vec_add":
        result = arrays["a"].astype(np.float64) + arrays["b"].astype(np.float64)
    elif op == "vec_mul":
        result = arrays["a"].astype(np.float64) * arrays["b"].astype(np.float64)
    elif op == "vec_div":
        result = arrays["a"].astype(np.float64) / arrays["b"].astype(np.float64)
    elif op == "reduce_sum":
        result = np.sum(
            arrays["x"].astype(np.float64),
            axis=int(params["axis"]),
            keepdims=bool(params["keepdims"]),
        )
    else:  # A malformed task should fail loudly rather than silently pass.
        raise ValueError(f"no oracle registered for op {op!r}")

    if isinstance(result, tuple):
        return tuple(_cast_output(value, spec) for value, spec in zip(result, task["outputs"]))
    return _cast_output(result, task["outputs"][0])
