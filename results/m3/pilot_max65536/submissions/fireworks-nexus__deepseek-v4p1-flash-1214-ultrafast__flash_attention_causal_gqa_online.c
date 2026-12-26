#include "amebench_abi.h"
#include <math.h>
#include <stdint.h>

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

    const uint64_t B = qt->shape[0];
    const uint64_t H = qt->shape[1];
    const uint64_t Sq = qt->shape[2];
    const uint64_t D = qt->shape[3];

    const uint64_t Hkv = kt->shape[1];
    const uint64_t Sk = kt->shape[2];

    const uint64_t group = H / Hkv;
    const float scale = 1.0f / sqrtf((float)D);

    for (uint64_t b = 0; b < B; ++b) {
        for (uint64_t h = 0; h < H; ++h) {
            const uint64_t kvh = h / group;

            for (uint64_t i = 0; i < Sq; ++i) {
                const uint64_t q_index = (((b * H + h) * Sq + i) * D);
                const float *qrow = q + q_index;
                float *orow = out + q_index;

                const uint64_t kv_base = ((b * Hkv + kvh) * Sk);
                const uint64_t k0_index = (kv_base * D);
                const float *k0 = k + k0_index;
                const float *v0 = v + k0_index;

                float dot = 0.0f;
                for (uint64_t d = 0; d < D; ++d) {
                    dot += qrow[d] * k0[d];
                }

                float m = dot * scale;
                float l = 1.0f;

                for (uint64_t d = 0; d < D; ++d) {
                    orow[d] = v0[d];
                }

                for (uint64_t j = 1; j <= i && j < Sk; ++j) {
                    const uint64_t kj_index = ((kv_base + j) * D);
                    const float *kj = k + kj_index;
                    const float *vj = v + kj_index;

                    dot = 0.0f;
                    for (uint64_t d = 0; d < D; ++d) {
                        dot += qrow[d] * kj[d];
                    }

                    const float score = dot * scale;

                    if (score > m) {
                        const float alpha = expf(m - score);
                        l = l * alpha + 1.0f;
                        for (uint64_t d = 0; d < D; ++d) {
                            orow[d] = orow[d] * alpha + vj[d];
                        }
                        m = score;
                    } else {
                        const float p = expf(score - m);
                        l += p;
                        for (uint64_t d = 0; d < D; ++d) {
                            orow[d] += p * vj[d];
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
