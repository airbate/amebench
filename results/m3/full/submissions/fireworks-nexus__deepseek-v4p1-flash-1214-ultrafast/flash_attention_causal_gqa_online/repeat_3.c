#include "amebench_abi.h"
#include <math.h>

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const float *q = (const float *)inputs[0].data;
    const float *k = (const float *)inputs[1].data;
    const float *v = (const float *)inputs[2].data;
    float *out = (float *)outputs[0].data;

    const uint64_t B = inputs[0].shape[0];
    const uint64_t H = inputs[0].shape[1];
    const uint64_t Q = inputs[0].shape[2];
    const uint64_t D = inputs[0].shape[3];
    const uint64_t Hkv = inputs[1].shape[1];
    const uint64_t K = inputs[1].shape[2];

    if (B == 0 || H == 0 || Q == 0 || D == 0 || Hkv == 0 || K == 0) {
        return;
    }

    const uint64_t group = H / Hkv;
    if (group == 0) {
        return;
    }

    const float scale = 1.0f / sqrtf((float)D);

    for (uint64_t b = 0; b < B; ++b) {
        for (uint64_t h = 0; h < H; ++h) {
            const uint64_t kvh = h / group;
            const uint64_t q_base = (b * H + h) * Q * D;
            const uint64_t kv_base = (b * Hkv + kvh) * K * D;

            for (uint64_t i = 0; i < Q; ++i) {
                const uint64_t q_off = q_base + i * D;
                const uint64_t out_off = q_off;
                const uint64_t limit = (i < K) ? i : (K - 1);

                const uint64_t k0_off = kv_base;
                float dot = 0.0f;
                for (uint64_t d = 0; d < D; ++d) {
                    dot += q[q_off + d] * k[k0_off + d];
                }

                float m = dot * scale;
                float l = 1.0f;

                for (uint64_t d = 0; d < D; ++d) {
                    out[out_off + d] = v[k0_off + d];
                }

                for (uint64_t j = 1; j <= limit; ++j) {
                    const uint64_t kj_off = kv_base + j * D;
                    dot = 0.0f;
                    for (uint64_t d = 0; d < D; ++d) {
                        dot += q[q_off + d] * k[kj_off + d];
                    }

                    const float score = dot * scale;

                    if (score > m) {
                        const float alpha = expf(m - score);
                        l = l * alpha + 1.0f;
                        for (uint64_t d = 0; d < D; ++d) {
                            out[out_off + d] =
                                out[out_off + d] * alpha + v[kj_off + d];
                        }
                        m = score;
                    } else {
                        const float p = expf(score - m);
                        l += p;
                        for (uint64_t d = 0; d < D; ++d) {
                            out[out_off + d] += p * v[kj_off + d];
                        }
                    }
                }

                const float inv_l = 1.0f / l;
                for (uint64_t d = 0; d < D; ++d) {
                    out[out_off + d] *= inv_l;
                }
            }
        }
    }
}
