#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/*
 * moe_dispatch_grouped_swiglu
 *
 * Semantics (all shapes taken from the runtime descriptors):
 *   T = x.shape[0]              tokens
 *   D = x.shape[1]              model width
 *   R = expert_indices.shape[1] routes per token
 *   E = gate.shape[0]           experts
 *   F = gate.shape[2]           FFN width (gate/up are [E, D, F], down is [E, F, D])
 *
 * For each token t and each route r, in that fixed order:
 *   e = expert_indices[t][r], w = expert_weights[t][r]
 *   g[j] = sum_k x[t][k] * gate[e][k][j]   (FP32 GEMM over BF16 operands)
 *   u[j] = sum_k x[t][k] * up[e][k][j]     (FP32 GEMM over BF16 operands)
 *   h[j] = silu(g[j]) * u[j]               (FP32)
 *   y[m] = sum_j h[j] * down[e][j][m]      (FP32 GEMM over BF16 operands)
 *   out[t][m] += w * y[m]                  (single weight multiply, FP32 accumulate)
 *
 * Experts that receive no tokens (empty groups, e.g. expert zero in the
 * designated cases) simply never execute; the token-major walk below is well
 * defined for arbitrary expert occupancy. All accumulation is FP32 in
 * ascending index order, and the scatter order is token-then-route for
 * deterministic FP32 accumulation.
 */

/* BF16 elements arrive as RNE-quantized values in float32 containers
 * (itemsize == 4). A packed 16-bit layout is widened for robustness. */
static float load_bf16(const AmebenchTensor *t, uint64_t i)
{
    if (t->itemsize == 4) {
        const float *p = (const float *)t->data;
        return p[i];
    } else {
        const uint16_t *p = (const uint16_t *)t->data;
        uint32_t bits = (uint32_t)p[i] << 16;
        float f;
        memcpy(&f, &bits, sizeof(f));
        return f;
    }
}

/* silu(v) = v * sigmoid(v), computed in FP32. The expf(-v) formulation stays
 * finite for large |v| (decays to 0 for very negative v, to v for large v). */
static float silu_f32(float v)
{
    return v / (1.0f + expf(-v));
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *xt;
    const AmebenchTensor *ind;
    const AmebenchTensor *wgt;
    const AmebenchTensor *gate;
    const AmebenchTensor *up;
    const AmebenchTensor *down;
    AmebenchTensor *out;
    float *outp;
    const int32_t *indp;
    const float *wgtp;
    float *scratch, *gacc, *uacc, *xrow;
    uint64_t T, D, R, E, F, i, t, r, k, j, m;

    if (!inputs || !outputs)
        return;

    xt = &inputs[0];   /* x:              [T, D]    bfloat16 */
    ind = &inputs[1];  /* expert_indices: [T, R]    int32     */
    wgt = &inputs[2];  /* expert_weights: [T, R]    float32   */
    gate = &inputs[3]; /* gate:           [E, D, F] bfloat16 */
    up = &inputs[4];   /* up:             [E, D, F] bfloat16 */
    down = &inputs[5]; /* down:           [E, F, D] bfloat16 */
    out = &outputs[0]; /* out:            [T, D]    float32   */

    if (!xt || !ind || !wgt || !gate || !up || !down || !out)
        return;
    if (!xt->data || !ind->data || !wgt->data || !gate->data ||
        !up->data || !down->data || !out->data)
        return;
    if (xt->ndim < 2 || ind->ndim < 2 || gate->ndim < 3 || up->ndim < 3 ||
        down->ndim < 3 || out->ndim < 2)
        return;

    T = xt->shape[0];
    D = xt->shape[1];
    R = ind->shape[1];
    E = gate->shape[0];
    F = gate->shape[2];

    /* Shape consistency for the declared contract. */
    if (ind->shape[0] != T || wgt->shape[0] != T || wgt->shape[1] != R ||
        up->shape[0] != E || up->shape[1] != D || up->shape[2] != F ||
        down->shape[0] != E || down->shape[1] != F || down->shape[2] != D ||
        out->shape[0] != T || out->shape[1] != D)
        return;

    outp = (float *)out->data;
    indp = (const int32_t *)ind->data;
    wgtp = (const float *)wgt->data;

    /* Output starts at zero; route contributions scatter-accumulate below. */
    for (i = 0; i < T * D; ++i)
        outp[i] = 0.0f;

    if (T == 0 || D == 0 || R == 0 || E == 0 || F == 0)
        return;

    scratch = (float *)malloc((size_t)(2 * F + D) * sizeof(float));
    if (!scratch)
        return;
    gacc = scratch;       /* F floats: gate GEMM accumulator, reused as h */
    uacc = scratch + F;   /* F floats: up GEMM accumulator                */
    xrow = scratch + 2 * F; /* D floats: current token row in FP32        */

    for (t = 0; t < T; ++t) {
        for (k = 0; k < D; ++k)
            xrow[k] = load_bf16(xt, t * D + k);

        /* Fixed scatter order: token-major, then route. */
        for (r = 0; r < R; ++r) {
            const int64_t e64 = (int64_t)indp[t * R + r];
            const float w = wgtp[t * R + r];
            uint64_t ei, gBase, dBase;
            float *orow;

            /* Empty/invalid route slot: contributes nothing. */
            if (e64 < 0 || (uint64_t)e64 >= E)
                continue;

            ei = (uint64_t)e64;
            gBase = ei * D * F; /* gate[e], up[e]: row-major [D, F] */
            dBase = ei * F * D; /* down[e]:        row-major [F, D] */

            /* gate/up FP32 GEMMs; accumulate over k in ascending order. */
            for (j = 0; j < F; ++j) {
                gacc[j] = 0.0f;
                uacc[j] = 0.0f;
            }
            for (k = 0; k < D; ++k) {
                const float xk = xrow[k];
                const uint64_t row = gBase + k * F;
                for (j = 0; j < F; ++j) {
                    gacc[j] += xk * load_bf16(gate, row + j);
                    uacc[j] += xk * load_bf16(up, row + j);
                }
            }

            /* FP32 SiLU then elementwise multiply; gacc becomes h. */
            for (j = 0; j < F; ++j)
                gacc[j] = silu_f32(gacc[j]) * uacc[j];

            /* down FP32 GEMM, weighted scatter-accumulate into token row. */
            orow = outp + t * D;
            for (m = 0; m < D; ++m) {
                float s = 0.0f;
                for (j = 0; j < F; ++j)
                    s += gacc[j] * load_bf16(down, dBase + j * D + m);
                orow[m] += w * s;
            }
        }
    }

    free(scratch);
}
