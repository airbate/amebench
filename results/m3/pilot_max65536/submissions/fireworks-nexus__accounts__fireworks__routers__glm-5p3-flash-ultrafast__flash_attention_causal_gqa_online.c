#include "amebench_abi.h"
#include <math.h>

/*
 * Causal grouped-query attention with online (streaming) softmax.
 *
 * q: [B, Hq, Sq, D]  fp32
 * k: [B, Hkv, Skv, D] fp32
 * v: [B, Hkv, Skv, D] fp32
 * out: [B, Hq, Sq, D] fp32
 *
 * KV head for query head h is h / (Hq / Hkv). Query row i attends to
 * keys 0..min(i, Skv-1). Scores, running max, running sum, rescaling
 * factors, and the V accumulator are all maintained in FP32.
 */
void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const float *q = (const float *)inputs[0].data;
    const float *k = (const float *)inputs[1].data;
    const float *v = (const float *)inputs[2].data;
    float       *o = (float *)outputs[0].data;

    const uint64_t B   = inputs[0].shape[0];
    const uint64_t Hq  = inputs[0].shape[1];
    const uint64_t Sq  = inputs[0].shape[2];
    const uint64_t D   = inputs[0].shape[3];
    const uint64_t Hkv = inputs[1].shape[1];
    const uint64_t Skv = inputs[1].shape[2];

    const float scale = 1.0f / sqrtf((float)D);
    const uint64_t group = (Hkv != 0) ? (Hq / Hkv) : 1;

    for (uint64_t b = 0; b < B; ++b) {
        for (uint64_t h = 0; h < Hq; ++h) {
            const uint64_t kvh = h / group;

            const float *qhead = q + (b * Hq + h) * Sq * D;
            const float *khead = k + (b * Hkv + kvh) * Skv * D;
            const float *vhead = v + (b * Hkv + kvh) * Skv * D;
            float       *ohead = o + (b * Hq + h) * Sq * D;

            for (uint64_t i = 0; i < Sq; ++i) {
                const float *qrow = qhead + i * D;
                float       *orow = ohead + i * D;

                /* Causal bound: keys 0..i, clipped to available keys. */
                uint64_t jend = i + 1;
                if (jend > Skv) jend = Skv;

                /* Running softmax state; accumulator lives in the output row. */
                float m = -INFINITY;
                float l = 0.0f;
                for (uint64_t d = 0; d < D; ++d) orow[d] = 0.0f;

                for (uint64_t j = 0; j < jend; ++j) {
                    const float *krow = khead + j * D;
                    const float *vrow = vhead + j * D;

                    /* FP32 dot product Q·K */
                    float s = 0.0f;
                    for (uint64_t d = 0; d < D; ++d)
                        s += qrow[d] * krow[d];
                    s *= scale;

                    /* Online softmax update with running rescale. */
                    const float m_new = (s > m) ? s : m;
                    const float p    = expf(s - m_new);
                    const float corr = (m == -INFINITY) ? 0.0f
                                                        : expf(m - m_new);

                    l = l * corr + p;
                    for (uint64_t d = 0; d < D; ++d)
                        orow[d] = orow[d] * corr + p * vrow[d];

                    m = m_new;
                }

                /* Normalize by the running sum. Every causal row has at
                 * least its diagonal key, so l > 0 for valid inputs. */
                const float inv_l = 1.0f / l;
                for (uint64_t d = 0; d < D; ++d)
                    orow[d] *= inv_l;
            }
        }
    }
}
