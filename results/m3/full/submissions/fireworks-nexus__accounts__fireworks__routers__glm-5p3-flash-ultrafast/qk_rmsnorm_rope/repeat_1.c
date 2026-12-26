/*
 * amebench submission — qk_rmsnorm_rope (riscv64, scalar C)
 *
 * Semantics (per the task precision lock):
 *   1. Q/K activations and the separate norm weights are BF16, delivered as
 *      RNE-quantized values in float32 containers; they are read directly
 *      as floats.
 *   2. Each head reduces exactly head_dim elements in FP32:
 *          ms  = (sum_i x_i^2) / head_dim
 *          inv = 1 / sqrt(ms + eps)          with eps = 1e-6
 *          y_i = x_i * inv * w_i             (FP32 intermediate, no requant)
 *   3. RoPE uses FP32 cos/sin tables indexed by positions[b][s] (a pure row
 *      index into the tables, not a cache address) and rotate-half pairs
 *      (i, i + D/2):
 *          out[i]       = y_i       * cos[p][i] - y_{i+D/2} * sin[p][i]
 *          out[i + D/2] = y_{i+D/2} * cos[p][i] + y_i       * sin[p][i]
 *   4. Q and K are emitted in FP32.
 *
 * All dimensions come from the runtime tensor metadata; nothing about the
 * public shapes is hard-coded. Inputs are never written; outputs never
 * alias inputs.
 */

#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#define AME_QK_RMSNORM_EPS 1.0e-6f

/*
 * Streaming core shared by Q and K.
 *
 *   x, out : [B, S, H, D]    (x: bf16-in-fp32, out: fp32)
 *   w      : [D]             (bf16-in-fp32)
 *   pos    : [B, pos_stride] int32 row indices into the cos/sin tables
 *   ctab,
 *   stab   : [P, tab_cols]   fp32 tables, tab_cols == D/2 for valid inputs
 */
static void ame_rmsnorm_rope_stream(const float *restrict x,
                                    const float *restrict w,
                                    const int32_t *restrict pos,
                                    const float *restrict ctab,
                                    const float *restrict stab,
                                    float *restrict out,
                                    uint64_t B,
                                    uint64_t S,
                                    uint64_t H,
                                    uint64_t D,
                                    uint64_t pos_stride,
                                    uint64_t tab_cols)
{
    const uint64_t half = D >> 1;   /* rotate-half pair offset        */
    const uint64_t frame = H * D;   /* elements per (batch, seq) step */
    const float d = (float)D;

    if (D == 0) {
        return;
    }

    for (uint64_t b = 0; b < B; ++b) {
        for (uint64_t s = 0; s < S; ++s) {
            const uint64_t base = (b * S + s) * frame;
            const int32_t p = pos[b * pos_stride + s];
            const float *crow = ctab + (uint64_t)p * tab_cols;
            const float *srow = stab + (uint64_t)p * tab_cols;
            const float *xb = x + base;
            float *ob = out + base;

            for (uint64_t h = 0; h < H; ++h) {
                const float *src = xb + h * D;
                float *dst = ob + h * D;
                float ss = 0.0f;
                float inv_rms;

                /* FP32 reduction over exactly head_dim elements. */
                for (uint64_t i = 0; i < D; ++i) {
                    const float v = src[i];
                    ss += v * v;
                }
                inv_rms = 1.0f / sqrtf(ss / d + AME_QK_RMSNORM_EPS);

                /* Weighted RMSNorm; intermediate stays in FP32. */
                for (uint64_t i = 0; i < D; ++i) {
                    dst[i] = src[i] * inv_rms * w[i];
                }

                /* Position-indexed rotate-half RoPE on (i, i + D/2) pairs.
                 * Each pair is read before it is written, so doing this
                 * in place on the output buffer is safe. */
                for (uint64_t j = 0; j < half; ++j) {
                    const float c = crow[j];
                    const float sn = srow[j];
                    const float x1 = dst[j];
                    const float x2 = dst[j + half];
                    dst[j] = x1 * c - x2 * sn;
                    dst[j + half] = x2 * c + x1 * sn;
                }
            }
        }
    }
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *q_t;
    const AmebenchTensor *k_t;
    const AmebenchTensor *qw_t;
    const AmebenchTensor *kw_t;
    const AmebenchTensor *cos_t;
    const AmebenchTensor *sin_t;
    const AmebenchTensor *pos_t;
    AmebenchTensor *qo_t;
    AmebenchTensor *ko_t;

    if (inputs == NULL || outputs == NULL) {
        return;
    }

    /* YAML input order: q, k, q_weight, k_weight, cos, sin, positions. */
    q_t = &inputs[0];
    k_t = &inputs[1];
    qw_t = &inputs[2];
    kw_t = &inputs[3];
    cos_t = &inputs[4];
    sin_t = &inputs[5];
    pos_t = &inputs[6];

    /* YAML output order: q_out, k_out. */
    qo_t = &outputs[0];
    ko_t = &outputs[1];

    if (q_t->ndim < 4 || k_t->ndim < 4 || pos_t->ndim < 2 ||
        cos_t->ndim < 2 || sin_t->ndim < 2 || q_t->data == NULL ||
        k_t->data == NULL || qw_t->data == NULL || kw_t->data == NULL ||
        cos_t->data == NULL || sin_t->data == NULL || pos_t->data == NULL ||
        qo_t->data == NULL || ko_t->data == NULL) {
        return;
    }

    {
        /* BF16 payloads live in float32 containers: read them as floats. */
        const float *q = (const float *)q_t->data;
        const float *k = (const float *)k_t->data;
        const float *qw = (const float *)qw_t->data;
        const float *kw = (const float *)kw_t->data;
        const float *ctab = (const float *)cos_t->data;
        const float *stab = (const float *)sin_t->data;
        const int32_t *pos = (const int32_t *)pos_t->data;
        float *q_out = (float *)qo_t->data;
        float *k_out = (float *)ko_t->data;

        /* Runtime shapes: q [B,S,Hq,Dq], k [B,S,Hk,Dk], positions [B,S],
         * cos/sin [P,D/2]. */
        const uint64_t B = q_t->shape[0];
        const uint64_t Sq = q_t->shape[1];
        const uint64_t Sk = k_t->shape[1];
        const uint64_t Hq = q_t->shape[2];
        const uint64_t Hk = k_t->shape[2];
        const uint64_t Dq = q_t->shape[3];
        const uint64_t Dk = k_t->shape[3];
        const uint64_t pos_stride = pos_t->shape[1];
        const uint64_t tab_cols = cos_t->shape[1];

        ame_rmsnorm_rope_stream(q, qw, pos, ctab, stab, q_out, B, Sq, Hq, Dq,
                                pos_stride, tab_cols);
        ame_rmsnorm_rope_stream(k, kw, pos, ctab, stab, k_out, B, Sk, Hk, Dk,
                                pos_stride, tab_cols);
    }
}
