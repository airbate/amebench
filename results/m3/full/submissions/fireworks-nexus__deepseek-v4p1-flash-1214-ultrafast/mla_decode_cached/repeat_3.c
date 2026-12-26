#include "amebench_abi.h"
#include <math.h>
#include <stdint.h>

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const float *q = (const float *)inputs[0].data;
    const float *k_cache = (const float *)inputs[1].data;
    const float *v_cache = (const float *)inputs[2].data;
    const int32_t *sequence_lengths = (const int32_t *)inputs[3].data;
    float *out = (float *)outputs[0].data;

    const uint64_t B = inputs[0].shape[0];
    const uint64_t H = inputs[0].shape[1];
    const uint64_t Q = inputs[0].shape[2];
    const uint64_t Dqk = inputs[0].shape[3];
    const uint64_t S = inputs[1].shape[1];
    const uint64_t Dv = inputs[2].shape[3];

    const float scale = (Dqk > 0) ? (1.0f / sqrtf((float)Dqk)) : 0.0f;

    for (uint64_t b = 0; b < B; ++b) {
        const int32_t sl = sequence_lengths[b];
        uint64_t len = (sl > 0) ? (uint64_t)sl : 0;
        if (len > S) {
            len = S;
        }

        for (uint64_t h = 0; h < H; ++h) {
            for (uint64_t qi = 0; qi < Q; ++qi) {
                const uint64_t out_base = (((b * H + h) * Q + qi) * Dv);

                if (len == 0) {
                    for (uint64_t d = 0; d < Dv; ++d) {
                        out[out_base + d] = 0.0f;
                    }
                    continue;
                }

                const uint64_t q_base = (((b * H + h) * Q + qi) * Dqk);

                float max_score = 0.0f;
                for (uint64_t t = 0; t < len; ++t) {
                    const uint64_t k_base = (((b * S + t) * H + h) * Dqk);
                    float dot = 0.0f;
                    for (uint64_t d = 0; d < Dqk; ++d) {
                        dot += q[q_base + d] * k_cache[k_base + d];
                    }
                    const float score = dot * scale;
                    if (t == 0 || score > max_score) {
                        max_score = score;
                    }
                }

                for (uint64_t d = 0; d < Dv; ++d) {
                    out[out_base + d] = 0.0f;
                }

                float sum_exp = 0.0f;
                for (uint64_t t = 0; t < len; ++t) {
                    const uint64_t k_base = (((b * S + t) * H + h) * Dqk);
                    float dot = 0.0f;
                    for (uint64_t d = 0; d < Dqk; ++d) {
                        dot += q[q_base + d] * k_cache[k_base + d];
                    }

                    const float score = dot * scale;
                    const float w = expf(score - max_score);
                    sum_exp += w;

                    const uint64_t v_base = (((b * S + t) * H + h) * Dv);
                    for (uint64_t d = 0; d < Dv; ++d) {
                        out[out_base + d] += w * v_cache[v_base + d];
                    }
                }

                if (sum_exp > 0.0f) {
                    const float inv_sum = 1.0f / sum_exp;
                    for (uint64_t d = 0; d < Dv; ++d) {
                        out[out_base + d] *= inv_sum;
                    }
                } else {
                    for (uint64_t d = 0; d < Dv; ++d) {
                        out[out_base + d] = 0.0f;
                    }
                }
            }
        }
    }
}
