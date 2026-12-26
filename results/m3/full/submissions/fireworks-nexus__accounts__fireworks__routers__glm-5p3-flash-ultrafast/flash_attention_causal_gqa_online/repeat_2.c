#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/*
 * Causal grouped-query attention with online (streaming) softmax, FP32 throughout.
 *
 *   q   : [B, H,  Sq, D] float32
 *   k   : [B, Hkv, Skv, D] float32
 *   v   : [B, Hkv, Skv, D] float32
 *   out : [B, H,  Sq, D] float32
 *
 * Query row i attends only to keys 0..i (clipped to the KV length).
 * KV head for query head h is h / (H / Hkv). Scale is 1/sqrt(head_dim).
 *
 * The softmax is computed with the stable online-softmax recurrence: for each
 * block of keys we track the running max m, running denominator l, and the
 * unnormalized accumulator acc; whenever the max improves, l and acc are
 * rescaled by exp(m_old - m_new). exp() arguments are therefore always <= 0,
 * so no overflow is possible, and the running rescale keeps partial results
 * consistent. Every causal row has at least its diagonal key, so l > 0.
 */

#define KV_BLOCK 16

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *qt = &inputs[0];
    const AmebenchTensor *kt = &inputs[1];
    const AmebenchTensor *vt = &inputs[2];
    AmebenchTensor *ot = &outputs[0];

    const float *q = (const float *)qt->data;
    const float *k = (const float *)kt->data;
    const float *v = (const float *)vt->data;
    float *out = (float *)ot->data;

    const uint64_t B   = qt->shape[0];
    const uint64_t H   = qt->shape[1];
    const uint64_t Sq  = qt->shape[2];
    const uint64_t D   = qt->shape[3];
    const uint64_t Hkv = kt->shape[1];
    const uint64_t Skv = kt->shape[2];

    const uint64_t group = (Hkv != 0) ? (H / Hkv) : 1;
    const float scale = 1.0f / sqrtf((float)D);

    float *acc = (float *)malloc((size_t)D * sizeof(float));
    if (acc == NULL) {
        return;
    }

    for (uint64_t b = 0; b < B; ++b) {
        for (uint64_t h = 0; h < H; ++h) {
            const uint64_t hkv = h / group;
            const float *khead = k + (size_t)(b * Hkv + hkv) * (size_t)(Skv * D);
            const float *vhead = v + (size_t)(b * Hkv + hkv) * (size_t)(Skv * D);

            for (uint64_t i = 0; i < Sq; ++i) {
                const float *qrow =
                    q + ((size_t)(b * H + h) * (size_t)Sq + (size_t)i) * (size_t)D;
                float *orow =
                    out + ((size_t)(b * H + h) * (size_t)Sq + (size_t)i) * (size_t)D;

                /* Causal bound: keys 0 .. i, clipped by the KV length. */
                uint64_t nkeys = i + 1u;
                if (nkeys > Skv) {
                    nkeys = Skv;
                }

                float m_run = -INFINITY;
                float l_run = 0.0f;
                for (uint64_t d = 0; d < D; ++d) {
                    acc[d] = 0.0f;
                }

                for (uint64_t j0 = 0; j0 < nkeys; j0 += KV_BLOCK) {
                    uint64_t j1 = j0 + KV_BLOCK;
                    if (j1 > nkeys) {
                        j1 = nkeys;
                    }
                    const uint64_t nblk = j1 - j0;

                    /* Block scores: scale * <q_i, k_j>, FP32 dot products. */
                    float s[KV_BLOCK];
                    float m_blk = -INFINITY;
                    for (uint64_t jj = 0; jj < nblk; ++jj) {
                        const float *krow = khead + (size_t)(j0 + jj) * (size_t)D;
                        float dot = 0.0f;
                        for (uint64_t d = 0; d < D; ++d) {
                            dot += qrow[d] * krow[d];
                        }
                        dot *= scale;
                        s[jj] = dot;
                        if (dot > m_blk) {
                            m_blk = dot;
                        }
                    }

                    /* Online softmax state update with running rescale. */
                    const float m_new = (m_run > m_blk) ? m_run : m_blk;
                    const float corr = (m_run == -INFINITY)
                                           ? 0.0f
                                           : expf(m_run - m_new);

                    float p[KV_BLOCK];
                    float psum = 0.0f;
                    for (uint64_t jj = 0; jj < nblk; ++jj) {
                        p[jj] = expf(s[jj] - m_new);
                        psum += p[jj];
                    }

                    l_run = l_run * corr + psum;
                    if (corr != 1.0f) {
                        for (uint64_t d = 0; d < D; ++d) {
                            acc[d] *= corr;
                        }
                    }

                    /* acc += p^T * V for this block (FP32 accumulation). */
                    for (uint64_t jj = 0; jj < nblk; ++jj) {
                        const float *vrow = vhead + (size_t)(j0 + jj) * (size_t)D;
                        const float pw = p[jj];
                        for (uint64_t d = 0; d < D; ++d) {
                            acc[d] += pw * vrow[d];
                        }
                    }

                    m_run = m_new;
                }

                /* Normalize; every causal row has >= 1 key so l_run > 0. */
                for (uint64_t d = 0; d < D; ++d) {
                    orow[d] = acc[d] / l_run;
                }
            }
        }
    }

    free(acc);
}
