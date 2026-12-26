/*
 * amebench submission: moe_dispatch_grouped_swiglu
 *
 * Irregular token-to-expert dispatch, per-expert SwiGLU MLP, and weighted
 * scatter accumulation:
 *
 *   out[t, :] = sum_r w[t, r] * MLP_{e(t, r)}(x[t, :])
 *
 * with e(t, r) = expert_indices[t, r], w(t, r) = expert_weights[t, r], and
 * per selected expert (all operands are BF16 values held in f32 containers,
 * all arithmetic in FP32):
 *
 *   h1 = x @ gate[e]              (FP32 GEMM)
 *   h2 = silu(h1) * (x @ up[e])   (FP32 SiLU / elementwise mul)
 *   y  = h2 @ down[e]             (FP32 GEMM)
 *
 * The route weight is applied exactly once to y and scattered back into the
 * original token row in FP32, accumulating in a fixed token-then-route
 * order for determinism. Experts that receive no tokens (e.g. expert zero
 * in designated cases) are simply never touched; routes with out-of-range
 * expert ids contribute nothing. All dimensions are taken from the runtime
 * tensor shapes.
 */

#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/* FP32 SiLU: v * sigmoid(v). The quotient form saturates cleanly for large
 * |v| (expf(-v) overflows to +inf, and v/inf correctly gives -0 for v<<0). */
static float ame_silu_f32(float v)
{
    return v / (1.0f + expf(-v));
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *xt = &inputs[0]; /* x:       [T, H]    bf16 in f32 */
    const AmebenchTensor *kt = &inputs[1]; /* indices: [T, K]    int32       */
    const AmebenchTensor *wt = &inputs[2]; /* weights: [T, K]    float32     */
    const AmebenchTensor *gt = &inputs[3]; /* gate:    [E, H, I] bf16 in f32 */
    const AmebenchTensor *ut = &inputs[4]; /* up:      [E, H, I] bf16 in f32 */
    const AmebenchTensor *dt = &inputs[5]; /* down:    [E, I, H] bf16 in f32 */
    AmebenchTensor       *ot = &outputs[0];/* out:     [T, H]    float32     */

    if (!xt || !kt || !wt || !gt || !ut || !dt || !ot)
        return;
    if (!xt->data || !kt->data || !wt->data || !gt->data ||
        !ut->data || !dt->data || !ot->data)
        return;

    float *out = (float *)ot->data;

    /* The destination is a pure accumulation buffer: zero it first. */
    for (uint64_t i = 0; i < ot->size; ++i)
        out[i] = 0.0f;

    /* ---------------- runtime dimensions (no hard-coded shapes) -------- */
    const uint64_t H = (xt->ndim >= 1) ? xt->shape[xt->ndim - 1] : 0;
    uint64_t       T = (H > 0) ? (xt->size / H) : 0;

    uint64_t K = 0;
    if (kt->ndim >= 2)
        K = kt->shape[kt->ndim - 1];
    else if (kt->ndim == 1)
        K = 1;

    if (K == 0) {
        T = 0;
    } else {
        const uint64_t krows = kt->size / K;
        const uint64_t wrows = wt->size / K;
        if (krows < T) T = krows;
        if (wrows < T) T = wrows;
    }

    const uint64_t E = (gt->ndim >= 1) ? gt->shape[0] : 0;
    const uint64_t I = (gt->ndim >= 2) ? gt->shape[gt->ndim - 1] : 0;
    const uint64_t gstep = (E > 0) ? (gt->size / E) : 0; /* H*I elems/expert */
    const uint64_t dstep = (E > 0) ? (dt->size / E) : 0; /* I*H elems/expert */

    if (T == 0 || H == 0 || E == 0 || I == 0)
        return;

    const float       *x    = (const float *)xt->data;
    const int32_t     *ix   = (const int32_t *)kt->data;
    const float       *rwt  = (const float *)wt->data;
    const float       *gate = (const float *)gt->data;
    const float       *up   = (const float *)ut->data;
    const float       *down = (const float *)dt->data;

    /* Scratch: gate projection (I), up projection (I), expert output (H). */
    float stack_scratch[3 * 256];
    float *scratch = stack_scratch;
    if (2 * I + H > 3 * 256) {
        scratch = (float *)malloc((size_t)(2 * I + H) * sizeof(float));
        if (!scratch)
            return; /* out is already zeroed; out-of-memory fallback */
    }

    float *restrict h1 = scratch;         /* gate projection, I elems */
    float *restrict u1 = scratch + I;     /* up projection,   I elems */
    float *restrict y1 = scratch + 2 * I; /* expert output,   H elems */

    for (uint64_t t = 0; t < T; ++t) {
        float *restrict orow = out + t * H;
        const float *restrict xrow = x + t * H;

        /* Fixed accumulation order: token outer, route inner. */
        for (uint64_t r = 0; r < K; ++r) {
            const int32_t e32 = ix[t * K + r];
            if (e32 < 0)
                continue; /* dropped route: contributes nothing */
            const uint64_t e = (uint64_t)e32;
            if (e >= E)
                continue; /* out-of-range guard */

            const float wr = rwt[t * K + r];
            const float *restrict ge = gate + e * gstep;
            const float *restrict ue = up   + e * gstep;
            const float *restrict de = down + e * dstep;

            /* FP32 GEMMs: h1 = x @ gate[e], u1 = x @ up[e].
             * Reduction over j in ascending order. */
            for (uint64_t i = 0; i < I; ++i) {
                h1[i] = 0.0f;
                u1[i] = 0.0f;
            }
            for (uint64_t j = 0; j < H; ++j) {
                const float xv = xrow[j];
                const float *restrict grow = ge + j * I;
                const float *restrict urow = ue + j * I;
                for (uint64_t i = 0; i < I; ++i) {
                    h1[i] += xv * grow[i];
                    u1[i] += xv * urow[i];
                }
            }

            /* FP32 SwiGLU: silu(h1) * u1. */
            for (uint64_t i = 0; i < I; ++i)
                h1[i] = ame_silu_f32(h1[i]) * u1[i];

            /* FP32 GEMM: y = h1 @ down[e]; reduction over i ascending. */
            for (uint64_t h = 0; h < H; ++h)
                y1[h] = 0.0f;
            for (uint64_t i = 0; i < I; ++i) {
                const float a = h1[i];
                const float *restrict drow = de + i * H;
                for (uint64_t h = 0; h < H; ++h)
                    y1[h] += a * drow[h];
            }

            /* Multiply once by the route weight, FP32 scatter-add. */
            for (uint64_t h = 0; h < H; ++h)
                orow[h] += wr * y1[h];
        }
    }

    if (scratch != stack_scratch)
        free(scratch);
}
