#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include "amebench_abi.h"

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const float *q = (const float *)inputs[0].data;
    const float *k = (const float *)inputs[1].data;
    const float *v = (const float *)inputs[2].data;
    float *out = (float *)outputs[0].data;

    const uint64_t B = inputs[0].shape[0];
    const uint64_t H = inputs[0].shape[1];
    const uint64_t T = inputs[0].shape[2];
    const uint64_t D = inputs[0].shape[3];

    const uint64_t Hkv = inputs[1].shape[1];
    const uint64_t S = inputs[1].shape[2];

    if (B == 0 || H == 0 || T == 0 || D == 0 || Hkv == 0 || S == 0) {
        return;
    }

    const uint64_t group = H / Hkv;
    const float scale = 1.0f / sqrtf((float)D);

    for (uint64_t b = 0; b < B; ++b) {
        for (uint64_t h = 0; h < H; ++h) {
            const uint64_t kvh = h / group;

            for (uint64_t i = 0; i < T; ++i) {
                const uint64_t q_base = (((b * H + h) * T + i) * D);
                const float *qrow = q + q_base;
                float *orow = out + q_base;

                uint64_t limit = i + 1;
                if (limit > S) {
                    limit = S;
                }

                if (limit == 0) {
                    for (uint64_t d = 0; d < D; ++d) {
                        orow[d] = NAN;
                    }
                    continue;
                }

                const uint64_t kv_base0 = (((b * Hkv + kvh) * S + 0) * D);
                const float *krow0 = k + kv_base0;
                const float *vrow0 = v + kv_base0;

                float score0 = 0.0f;
                for (uint64_t d = 0; d < D; ++d) {
                    score0 += qrow[d] * krow0[d];
                }
                score0 *= scale;

                float m = score0;
                float l = 1.0f;
                float acc[D];

                for (uint64_t d = 0; d < D; ++d) {
                    acc[d] = vrow0[d];
                }

                for (uint64_t j = 1; j < limit; ++j) {
                    const uint64_t kv_base = (((b * Hkv + kvh) * S + j) * D);
                    const float *krow = k + kv_base;
                    const float *vrow = v + kv_base;

                    float score = 0.0f;
                    for (uint64_t d = 0; d < D; ++d) {
                        score += qrow[d] * krow[d];
                    }
                    score *= scale;

                    if (score > m) {
                        const float alpha = expf(m - score);
                        l = l * alpha + 1.0f;
                        for (uint64_t d = 0; d < D; ++d) {
                            acc[d] = acc[d] * alpha + vrow[d];
                        }
                        m = score;
                    } else {
                        const float p = expf(score - m);
                        l += p;
                        for (uint64_t d = 0; d < D; ++d) {
                            acc[d] += p * vrow[d];
                        }
                    }
                }

                const float inv_l = 1.0f / l;
                for (uint64_t d = 0; d < D; ++d) {
                    orow[d] = acc[d] * inv_l;
                }
            }
        }
    }
}
