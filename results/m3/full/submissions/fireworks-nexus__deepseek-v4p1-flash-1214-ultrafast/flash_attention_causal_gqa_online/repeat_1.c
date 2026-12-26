#include "amebench_abi.h"
#include <math.h>

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const float *q = (const float *)inputs[0].data;
    const float *k = (const float *)inputs[1].data;
    const float *v = (const float *)inputs[2].data;
    float *out = (float *)outputs[0].data;

    const uint64_t B = inputs[0].shape[0];
    const uint64_t H = inputs[0].shape[1];
    const uint64_t S = inputs[0].shape[2];
    const uint64_t D = inputs[0].shape[3];
    const uint64_t Hkv = inputs[1].shape[1];

    const uint64_t group = H / Hkv;
    const float scale = 1.0f / sqrtf((float)D);

    for (uint64_t b = 0; b < B; ++b) {
        for (uint64_t h = 0; h < H; ++h) {
            const uint64_t kvh = h / group;
            const uint64_t q_base = ((b * H + h) * S) * D;
            const uint64_t kv_base = ((b * Hkv + kvh) * S) * D;

            for (uint64_t i = 0; i < S; ++i) {
                const float *qrow = q + q_base + i * D;
                float *orow = out + q_base + i * D;

                const float *krow0 = k + kv_base;
                const float *vrow0 = v + kv_base;

                float dot0 = 0.0f;
                for (uint64_t d = 0; d < D; ++d) {
                    dot0 += qrow[d] * krow0[d];
                }

                float m = dot0 * scale;
                float l = 1.0f;

                for (uint64_t d = 0; d < D; ++d) {
                    orow[d] = vrow0[d];
                }

                for (uint64_t j = 1; j <= i; ++j) {
                    const float *krow = k + kv_base + j * D;
                    const float *vrow = v + kv_base + j * D;

                    float dot = 0.0f;
                    for (uint64_t d = 0; d < D; ++d) {
                        dot += qrow[d] * krow[d];
                    }

                    const float score = dot * scale;

                    if (score > m) {
                        const float alpha = expf(m - score);
                        l = l * alpha + 1.0f;
                        for (uint64_t d = 0; d < D; ++d) {
                            orow[d] = orow[d] * alpha + vrow[d];
                        }
                        m = score;
                    } else {
                        const float beta = expf(score - m);
                        l += beta;
                        for (uint64_t d = 0; d < D; ++d) {
                            orow[d] += beta * vrow[d];
                        }
                    }
                }

                const float inv_l = 1.0f / l;
                for (uint64_t d = 0; d < D; ++d) {
                    orow[d] *= inv_l;
                }
            }
        }
    }
}
