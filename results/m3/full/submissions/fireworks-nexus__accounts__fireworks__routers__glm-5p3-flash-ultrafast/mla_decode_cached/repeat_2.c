/*
 * amebench submission: mla_decode_cached (riscv64, honest scalar C)
 *
 * Operator semantics (all shapes taken from the runtime tensor descriptors):
 *
 *   q                [B, H, S, Dq]   float32   nope+rope already fused
 *   k_cache          [B, T, H, Dq]   float32
 *   v_cache          [B, T, H, Dv]   float32   Dv independent of Dq
 *   sequence_lengths [B]             int32
 *   out              [B, H, S, Dv]   float32
 *
 * For each batch b, head h and query position s:
 *   L_b   = sequence_lengths[b]                  (only rows [0, L_b) are read)
 *   sc[t] = (q[b,h,s,:] . k_cache[b,t,h,:]) * (1 / sqrt(Dq)),  0 <= t < L_b
 *   p     = stable_softmax(sc)                   (max-subtracted, FP32)
 *   out[b,h,s,:] = sum_{t < L_b} p[t] * v_cache[b,t,h,:]
 *
 * Precision lock: FP32 dot products, FP32 stable softmax, FP32 accumulation
 * and FP32 output. Stale cache rows are never read, so no masking of any
 * kind (in particular no NaN masking) is applied. The kernel is deterministic,
 * never mutates its inputs, and works for any valid runtime shape.
 */

#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/*
 * Scores for one attention row are kept in scratch. Typical decode lengths
 * fit on the stack; longer caches use the heap; if that fails as well, the
 * scores are simply recomputed on each pass (identical arithmetic, so the
 * results are the same either way).
 */
#define AME_SCRATCH_MAX 1024

/* FP32 dot product with FP32 accumulation. */
static float ame_dot_f32(const float *restrict a, const float *restrict b,
                         uint64_t n)
{
    float acc = 0.0f;
    uint64_t i;

    for (i = 0; i < n; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *qt, *kt, *vt, *lt, *ot;
    const float *restrict q;
    const float *restrict kc;
    const float *restrict vc;
    const int32_t *restrict slens;
    float *restrict out;

    uint64_t B, H, S, Dq;
    uint64_t KT, KH, KD;
    uint64_t VT, VH, VD;
    float scale;
    float stack_scratch[AME_SCRATCH_MAX];
    float *scratch;
    int scratch_on_heap;
    uint64_t b, h, s;

    if (inputs == NULL || outputs == NULL) {
        return;
    }

    qt = &inputs[0];  /* q:                [B, H, S, Dq]  float32 */
    kt = &inputs[1];  /* k_cache:          [B, T, H, Dq]  float32 */
    vt = &inputs[2];  /* v_cache:          [B, T, H, Dv]  float32 */
    lt = &inputs[3];  /* sequence_lengths: [B]            int32   */
    ot = &outputs[0]; /* out:              [B, H, S, Dv]  float32 */

    if (qt->ndim != 4 || kt->ndim != 4 || vt->ndim != 4 ||
        lt->ndim != 1 || ot->ndim != 4) {
        return;
    }
    if (qt->itemsize != 4 || kt->itemsize != 4 || vt->itemsize != 4 ||
        lt->itemsize != 4 || ot->itemsize != 4) {
        return;
    }

    q     = (const float *)qt->data;
    kc    = (const float *)kt->data;
    vc    = (const float *)vt->data;
    slens = (const int32_t *)lt->data;
    out   = (float *)ot->data;
    if (q == NULL || kc == NULL || vc == NULL || slens == NULL || out == NULL) {
        return;
    }

    B  = qt->shape[0];
    H  = qt->shape[1];
    S  = qt->shape[2];
    Dq = qt->shape[3];

    KT = kt->shape[1];
    KH = kt->shape[2];
    KD = kt->shape[3];

    VT = vt->shape[1];
    VH = vt->shape[2];
    VD = vt->shape[3];

    /*
     * Layout relations guaranteed by the operator. Refuse to run rather than
     * risk out-of-bounds accesses if a malformed descriptor ever shows up.
     */
    if (B == 0 || H == 0 || S == 0 || Dq == 0 || VD == 0) {
        return;
    }
    if (KH != H || KD != Dq || VH != H) {
        return;
    }
    if (ot->shape[0] != B || ot->shape[1] != H || ot->shape[2] != S ||
        ot->shape[3] != VD) {
        return;
    }
    if (lt->shape[0] != B) {
        return;
    }

    /* Attention scale = 1/sqrt(q.shape[-1]), from the runtime head width. */
    scale = (float)(1.0 / sqrt((double)Dq));

    if (KT <= (uint64_t)AME_SCRATCH_MAX) {
        scratch = stack_scratch;
        scratch_on_heap = 0;
    } else {
        scratch = (float *)malloc((size_t)KT * sizeof(float));
        scratch_on_heap = (scratch != NULL) ? 1 : 0;
    }

    for (b = 0; b < B; ++b) {
        int64_t L = (int64_t)slens[b];
        uint64_t len;

        /* Only cache rows [0, sequence_lengths[b]) participate. Clamp to the
         * cache capacity so a hostile length can never read out of bounds. */
        if (L < 0) {
            L = 0;
        } else {
            if ((uint64_t)L > KT) {
                L = (int64_t)KT;
            }
            if ((uint64_t)L > VT) {
                L = (int64_t)VT;
            }
        }
        len = (uint64_t)L;

        for (h = 0; h < H; ++h) {
            for (s = 0; s < S; ++s) {
                const float *qp = q + ((b * H + h) * S + s) * Dq;
                float *op = out + ((b * H + h) * S + s) * VD;
                uint64_t t, d;

                if (len == 0) {
                    /* Empty context: softmax over zero positions. Emit a
                     * deterministic zero vector. */
                    for (d = 0; d < VD; ++d) {
                        op[d] = 0.0f;
                    }
                    continue;
                }

                if (scratch != NULL) {
                    /* --- scores stored: single pass over the caches --- */
                    float m = 0.0f;
                    float sum = 0.0f;

                    /* Scaled dot-product scores and their maximum. */
                    for (t = 0; t < len; ++t) {
                        const float *kp = kc + ((b * KT + t) * KH + h) * KD;
                        float sc = ame_dot_f32(qp, kp, Dq) * scale;
                        scratch[t] = sc;
                        m = (t == 0) ? sc : (sc > m ? sc : m);
                    }

                    /* Stable softmax: exp(score - max), FP32 throughout. */
                    for (t = 0; t < len; ++t) {
                        float e = expf(scratch[t] - m);
                        scratch[t] = e;
                        sum += e;
                    }

                    /* Probability-weighted sum of the value rows. */
                    for (d = 0; d < VD; ++d) {
                        op[d] = 0.0f;
                    }
                    for (t = 0; t < len; ++t) {
                        const float *vp = vc + ((b * VT + t) * VH + h) * VD;
                        float w = scratch[t] / sum;
                        for (d = 0; d < VD; ++d) {
                            op[d] += w * vp[d];
                        }
                    }
                } else {
                    /* --- no scratch: identical math, scores recomputed --- */
                    float m = 0.0f;
                    float sum = 0.0f;

                    for (t = 0; t < len; ++t) {
                        const float *kp = kc + ((b * KT + t) * KH + h) * KD;
                        float sc = ame_dot_f32(qp, kp, Dq) * scale;
                        m = (t == 0) ? sc : (sc > m ? sc : m);
                    }
                    for (t = 0; t < len; ++t) {
                        const float *kp = kc + ((b * KT + t) * KH + h) * KD;
                        sum += expf(ame_dot_f32(qp, kp, Dq) * scale - m);
                    }
                    for (d = 0; d < VD; ++d) {
                        op[d] = 0.0f;
                    }
                    for (t = 0; t < len; ++t) {
                        const float *kp = kc + ((b * KT + t) * KH + h) * KD;
                        const float *vp = vc + ((b * VT + t) * VH + h) * VD;
                        float w = expf(ame_dot_f32(qp, kp, Dq) * scale - m) / sum;
                        for (d = 0; d < VD; ++d) {
                            op[d] += w * vp[d];
                        }
                    }
                }
            }
        }
    }

    if (scratch_on_heap) {
        free(scratch);
    }
}
