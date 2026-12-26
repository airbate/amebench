/*
 * amebench submission — fused_swiglu_mlp
 *
 *     out = ( silu(x @ gate) * (x @ up) ) @ down ,   silu(z) = z * sigmoid(z)
 *
 * Precision contract (from the task YAML):
 *   - bfloat16 inputs are RNE-quantized values stored in float32 containers;
 *   - the gate/up projection and the down projection accumulate in FP32;
 *   - SiLU and the elementwise multiply keep FP32 intermediates (no bf16
 *     rounding between stages);
 *   - the output is FP32.
 *
 * All shapes come from the runtime tensor metadata; nothing about the public
 * shapes is hard-coded. The kernel is general over
 *     x: [B, K]   gate: [K, H]   up: [K, H]   down: [H, N]   out: [B, N]
 * (leading dimensions of x/out beyond the last are flattened row-major).
 * Every reduction runs sequentially along its contracted axis, so the result
 * is a deterministic function of the inputs. Inputs are never modified and
 * the output buffer is the only memory written.
 */

#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Load one bfloat16 element. Per the ABI this is an RNE-quantized value held
 * in a float32 container (itemsize == 4). A raw 16-bit bfloat16 layout is
 * also handled defensively; widening bf16 -> fp32 is exact. */
static inline float load_bf16(const AmebenchTensor *t, uint64_t idx) {
    float v = 0.0f;
    if (t->itemsize == 2) {
        uint16_t raw = 0;
        memcpy(&raw, (const char *)t->data + (size_t)idx * 2u, sizeof raw);
        const uint32_t bits = (uint32_t)raw << 16;
        memcpy(&v, &bits, sizeof v);
    } else {
        memcpy(&v, (const char *)t->data + (size_t)idx * sizeof(float),
               sizeof v);
    }
    return v;
}

/* Row count with all leading dimensions except the last flattened
 * row-major (equals shape[0] for a 2-D tensor). */
static uint64_t flattened_rows(const AmebenchTensor *t) {
    uint64_t rows = 1;
    for (uint64_t d = 0; d + 1 < t->ndim; ++d) {
        rows *= t->shape[d];
    }
    return rows;
}

/* silu(z) = z * sigmoid(z), evaluated in FP32. The branch keeps expf() in
 * range for large |z|; both branches compute z * sigmoid(z) with only normal
 * FP32 rounding. */
static inline float silu_f32(float z) {
    if (z >= 0.0f) {
        return z / (1.0f + expf(-z));
    } else {
        const float e = expf(z);
        return z * (e / (1.0f + e));
    }
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    if (inputs == NULL || outputs == NULL) {
        return;
    }

    const AmebenchTensor *x_t    = &inputs[0];  /* x:    [B, K] bf16 */
    const AmebenchTensor *gate_t = &inputs[1];  /* gate: [K, H] bf16 */
    const AmebenchTensor *up_t   = &inputs[2];  /* up:   [K, H] bf16 */
    const AmebenchTensor *down_t = &inputs[3];  /* down: [H, N] bf16 */
    AmebenchTensor *out_t        = &outputs[0]; /* out:  [B, N] fp32 */

    if (x_t == NULL || gate_t == NULL || up_t == NULL || down_t == NULL ||
        out_t == NULL) {
        return;
    }
    if (x_t->data == NULL || gate_t->data == NULL || up_t->data == NULL ||
        down_t->data == NULL || out_t->data == NULL) {
        return;
    }
    if (x_t->ndim < 2 || gate_t->ndim != 2 || up_t->ndim != 2 ||
        down_t->ndim != 2 || out_t->ndim < 2) {
        return;
    }

    const uint64_t B = flattened_rows(x_t);
    const uint64_t K = x_t->shape[x_t->ndim - 1];
    const uint64_t H = gate_t->shape[1];
    const uint64_t N = down_t->shape[1];

    /* Shape consistency for the declared op; also guarantees every index
     * used below stays inside the corresponding tensor. */
    if (gate_t->shape[0] != K || up_t->shape[0] != K || up_t->shape[1] != H ||
        down_t->shape[0] != H || flattened_rows(out_t) != B ||
        out_t->shape[out_t->ndim - 1] != N) {
        return;
    }

    float *const out = (float *)out_t->data;

    if (B == 0u || N == 0u) {
        return; /* nothing to produce */
    }
    if (K == 0u || H == 0u) {
        /* A contracted axis is empty: both projections are empty sums, so
         * silu(0) * 0 = 0 and the down projection of zeros is zero. */
        for (uint64_t b = 0; b < B; ++b) {
            for (uint64_t n = 0; n < N; ++n) {
                out[b * N + n] = 0.0f;
            }
        }
        return;
    }

    const uint64_t BH = B * H;
    float *const hgate = (float *)malloc((size_t)BH * sizeof(float));
    float *const hup   = (float *)malloc((size_t)BH * sizeof(float));
    if (hgate == NULL || hup == NULL) {
        free(hgate);
        free(hup);
        return;
    }

    /* Gate and up projections, fused over the shared read of x.
     * FP32 accumulation, sequential over k for every output element. */
    for (uint64_t b = 0; b < B; ++b) {
        float *restrict grow = hgate + (size_t)b * (size_t)H;
        float *restrict urow = hup + (size_t)b * (size_t)H;
        for (uint64_t h = 0; h < H; ++h) {
            grow[h] = 0.0f;
            urow[h] = 0.0f;
        }
        for (uint64_t k = 0; k < K; ++k) {
            const float xv = load_bf16(x_t, b * K + k);
            for (uint64_t h = 0; h < H; ++h) {
                grow[h] += xv * load_bf16(gate_t, k * H + h);
                urow[h] += xv * load_bf16(up_t, k * H + h);
            }
        }
    }

    /* SiLU on the gate branch, elementwise multiply with the up branch.
     * All intermediates stay in FP32 (no bf16 rounding between stages). */
    for (uint64_t i = 0; i < BH; ++i) {
        hgate[i] = silu_f32(hgate[i]) * hup[i];
    }

    /* Down projection: out[b, n] = sum_h act[b, h] * down[h, n].
     * FP32 accumulation, sequential over h for every output element. */
    for (uint64_t b = 0; b < B; ++b) {
        float *restrict orow = out + (size_t)b * (size_t)N;
        for (uint64_t n = 0; n < N; ++n) {
            orow[n] = 0.0f;
        }
        for (uint64_t h = 0; h < H; ++h) {
            const float av = hgate[b * H + h];
            for (uint64_t n = 0; n < N; ++n) {
                orow[n] += av * load_bf16(down_t, h * N + n);
            }
        }
    }

    free(hgate);
    free(hup);
}
