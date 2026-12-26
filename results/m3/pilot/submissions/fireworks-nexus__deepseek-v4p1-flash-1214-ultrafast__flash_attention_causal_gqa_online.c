#include "amebench_abi.h"
#include <math.h>
#include <stdlib.h>

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const float *q = (const float *)inputs[0].data;
    const float *k = (const float *)inputs[1].data;
    const float *v = (const float *)inputs[2].data;
    float *out = (float *)outputs[0].data;

    const uint64_t B = inputs[0].shape[0];
    const uint64_t H = inputs[0].shape[1];
    const uint64_t Lq = inputs[0].shape[2];
    const uint64_t D = inputs[0].shape[3];
    const uint64_t Hkv = inputs[1].shape[1];
    const uint64_t Lk = inputs[1].shape[2];

    if (D == 0 || Hkv == 0 || H < Hkv) {
        return;
    }

    const uint64_t group = H / Hkv;
    const float scale = 1.0f / sqrtf((float)D);

    float *acc = (float *)malloc((size_t)D * sizeof(float));
    if (acc == NULL) {
        return;
    }

    for (uint64_t b = 0; b < B; ++b) {
        for (uint64_t h = 0; h < H; ++h) {
            const uint64_t kvh = h / group;
            const float *kbase = k + ((b * Hkv + kvh) * Lk) * D;
            const float *vbase = v + ((b * Hkv + kvh) * Lk) * D;

            for (uint64_t i = 0; i < Lq; ++i) {
                const float *qrow = q + (((b * H + h) * Lq + i) * D);
                float *orow = out + (((b * H + h) * Lq + i) * D);

                for (uint64_t d = 0; d < D; ++d) {
                    acc[d] = 0.0f;
                }

                float m = -INFINITY;
                float l = 0.0f;

                uint64_t limit = i + 1;
                if (limit > Lk) {
                    limit = Lk;
                }

                for (uint64_t j = 0; j < limit; ++j) {
                    const float *krow = kbase + j * D;
                    const float *vrow = vbase + j * D;

                    float dot = 0.0f;
                    for (uint64_t d = 0; d < D; ++d) {
                        dot += qrow[d] * krow[d];
                    }

                    const float score = dot * scale;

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

    free(acc);
}
