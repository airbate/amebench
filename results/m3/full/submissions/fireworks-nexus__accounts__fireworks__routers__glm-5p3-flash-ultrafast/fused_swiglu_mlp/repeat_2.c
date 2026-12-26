/*
 * amebench submission: fused_swiglu_mlp (general track, riscv64)
 *
 * Qwen3-style SwiGLU MLP:
 *     h_gate = x @ gate              BF16 operands, FP32 accumulation
 *     h_up   = x @ up                BF16 operands, FP32 accumulation
 *     h      = silu(h_gate) * h_up   FP32 intermediates, never re-quantized
 *     out    = h @ down              FP32 accumulation, FP32 output
 *
 * BF16 inputs arrive as RNE-quantized values in float32 containers and are
 * read directly as floats. Every reduction runs sequentially over its
 * reduced dimension in ascending index order, so the result is a pure
 * function of the inputs. Inputs are only read; the output tensor is the
 * only memory written.
 */

#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Load one BF16 element. Primary layout per the ABI: RNE-quantized value in
 * a float32 container (itemsize 4). Packed 16-bit storage (itemsize 2) is
 * handled as a fallback; BF16 is simply the high half of FP32. */
static inline float load_bf16(const AmebenchTensor *t, uint64_t idx) {
    const unsigned char *base = (const unsigned char *)t->data;
    float f;
    if (t->itemsize == 2) {
        uint16_t bits;
        uint32_t wide;
        memcpy(&bits, base + (size_t)idx * 2u, sizeof bits);
        wide = (uint32_t)bits << 16;
        memcpy(&f, &wide, sizeof f);
    } else {
        memcpy(&f, base + (size_t)idx * 4u, sizeof f);
    }
    return f;
}

/* silu(z) = z * sigmoid(z) = z / (1 + exp(-z)), evaluated in FP32.
 * For z <= -88, expf(-z) overflows to +inf and the quotient is -0, which
 * matches the true limit to far below the task tolerance. */
static inline float silu_f32(float z) {
    return z / (1.0f + expf(-z));
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const AmebenchTensor *xt; /* x    [M, K]  bf16 */
    const AmebenchTensor *gt; /* gate [K, N]  bf16 */
    const AmebenchTensor *ut; /* up   [K, N]  bf16 */
    const AmebenchTensor *dt; /* down [N, O]  bf16 */
    AmebenchTensor *ot;       /* out  [M, O]  f32  */

    uint64_t M, K, N, O;
    uint64_t Sx, Sg, Su, Sd, So;
    uint64_t i, j, k, o;
    float *hg;
    float *hu;
    size_t nalloc;

    if (!inputs || !outputs) {
        return;
    }
    xt = &inputs[0];
    gt = &inputs[1];
    ut = &inputs[2];
    dt = &inputs[3];
    ot = &outputs[0];

    if (!xt || !gt || !ut || !dt || !ot) {
        return;
    }
    if (!xt->data || !gt->data || !ut->data || !dt->data || !ot->data ||
        !xt->shape || !gt->shape || !ut->shape || !dt->shape || !ot->shape) {
        return;
    }
    if (xt->ndim != 2 || gt->ndim != 2 || ut->ndim != 2 || dt->ndim != 2 ||
        ot->ndim != 2 || ot->itemsize != 4) {
        return;
    }

    /*
     * Runtime shapes. Row strides come from the owning tensor; effective
     * extents are clamped to the tightest consistent bound so that every
     * access stays in range. For valid tasks the clamps are no-ops.
     */
    Sx = xt->shape[1];
    Sg = gt->shape[1];
    Su = ut->shape[1];
    Sd = dt->shape[1];
    So = ot->shape[1];

    M = (xt->shape[0] < ot->shape[0]) ? xt->shape[0] : ot->shape[0];

    K = xt->shape[1];
    if (gt->shape[0] < K) {
        K = gt->shape[0];
    }
    if (ut->shape[0] < K) {
        K = ut->shape[0];
    }

    N = gt->shape[1];
    if (ut->shape[1] < N) {
        N = ut->shape[1];
    }
    if (dt->shape[0] < N) {
        N = dt->shape[0];
    }

    O = (dt->shape[1] < ot->shape[1]) ? dt->shape[1] : ot->shape[1];

    /* Define the whole output up front; computed values overwrite it below
     * (zeros are the correct result when K == 0 or N == 0). */
    memset(ot->data, 0, (size_t)ot->size * (size_t)ot->itemsize);

    nalloc = (size_t)(N > 0 ? N : 1);
    hg = (float *)malloc(nalloc * sizeof(float));
    hu = (float *)malloc(nalloc * sizeof(float));
    if (!hg || !hu) {
        free(hg);
        free(hu);
        return;
    }

    for (i = 0; i < M; ++i) {
        float *restrict out_row = (float *)ot->data + (size_t)i * (size_t)So;

        /* Gate and up projections for row i: FP32 accumulation over k. */
        for (j = 0; j < N; ++j) {
            hg[j] = 0.0f;
            hu[j] = 0.0f;
        }
        for (k = 0; k < K; ++k) {
            const float xk = load_bf16(xt, i * Sx + k);
            const uint64_t gbase = k * Sg;
            const uint64_t ubase = k * Su;
            for (j = 0; j < N; ++j) {
                hg[j] += xk * load_bf16(gt, gbase + j);
                hu[j] += xk * load_bf16(ut, ubase + j);
            }
        }

        /* SiLU gating and elementwise product, kept in FP32. */
        for (j = 0; j < N; ++j) {
            hg[j] = silu_f32(hg[j]) * hu[j];
        }

        /* Down projection: FP32 accumulation over j, FP32 result. */
        for (o = 0; o < O; ++o) {
            out_row[o] = 0.0f;
        }
        for (j = 0; j < N; ++j) {
            const float hj = hg[j];
            const uint64_t dbase = j * Sd;
            for (o = 0; o < O; ++o) {
                out_row[o] += hj * load_bf16(dt, dbase + o);
            }
        }
    }

    free(hg);
    free(hu);
}
