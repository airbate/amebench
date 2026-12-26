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
    const uint64_t Hq = inputs[0].shape[1];
    const uint64_t Sq = inputs[0].shape[2];
    const uint64_t Dqk = inputs[0].shape[3];

    const uint64_t L = inputs[1].shape[1];
    const uint64_t Hkv = inputs[1].shape[2];

    const uint64_t Dv = inputs[2].shape[3];

    const float scale = (Dqk > 0) ? (1.0f / sqrtf((float)Dqk)) : 0.0f;

    for (uint64_t b = 0; b < B; ++b) {
        int32_t raw_len = sequence_lengths[b];
        uint64_t len = (raw_len > 0) ? (uint64_t)raw_len : 0;
        if (len > L) {
            len = L;
        }

        for (uint64_t h = 0; h < Hq; ++h) {
            uint64_t kvh;
            if (Hkv == Hq) {
                kvh = h;
            } else if (Hkv == 1) {
                kvh = 0;
            } else if (Hkv > 0 && (Hq % Hkv) == 0) {
                kvh = h / (Hq / Hkv);
            } else if (Hkv > 0) {
                kvh = h % Hkv;
            } else {
                kvh = 0;
            }

            for (uint64_t s = 0; s < Sq; ++s) {
                const uint64_t q_base =
                    (((uint64_t)b * Hq + h) * Sq + s) * Dqk;
                const float *q_vec = q + q_base;

                const uint64_t out_base =
                    (((uint64_t)b * Hq + h) * Sq + s) * Dv;
                float *out_vec = out + out_base;

                if (len == 0 || Hkv == 0) {
                    for (uint64_t dv = 0; dv < Dv; ++dv) {
                        out_vec[dv] = 0.0f;
                    }
                    continue;
                }

                float max_score = -INFINITY;

                for (uint64_t t = 0; t < len; ++t) {
                    const uint64_t k_base =
                        (((uint64_t)b * L + t) * Hkv + kvh) * Dqk;
                    const float *k_vec = k_cache + k_base;

                    float dot = 0.0f;
                    for (uint64_t d = 0; d < Dqk; ++d) {
                        dot += q_vec[d] * k_vec[d];
                    }

                    const float score = dot * scale;
                    if (score > max_score) {
                        max_score = score;
                    }
                }

                float sum = 0.0f;
                for (uint64_t dv = 0; dv < Dv; ++dv) {
                    out_vec[dv] = 0.0f;
                }

                for (uint64_t t = 0; t < len; ++t) {
                    const uint64_t k_base =
                        (((uint64_t)b * L + t) * Hkv + kvh) * Dqk;
                    const float *k_vec = k_cache + k_base;

                    float dot = 0.0f;
                    for (uint64_t d = 0; d < Dqk; ++d) {
                        dot += q_vec[d] * k_vec[d];
                    }

                    const float score = dot * scale;
                    const float weight = expf(score - max_score);
                    sum += weight;

                    const uint64_t v_base =
                        (((uint64_t)b * L + t) * Hkv + kvh) * Dv;
                    const float *v_vec = v_cache + v_base;

                    for (uint64_t dv = 0; dv < Dv; ++dv) {
                        out_vec[dv] += weight * v_vec[dv];
                    }
                }

                const float inv_sum = 1.0f / sum;
                for (uint64_t dv = 0; dv < Dv; ++dv) {
                    out_vec[dv] *= inv_sum;
                }
            }
        }
    }
}
