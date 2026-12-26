#include "amebench_abi.h"
#include <stdint.h>
#include <math.h>
#include <stdlib.h>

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

    const float scale = 1.0f / sqrtf((float)Dqk);

    float *weights = NULL;
    if (S > 0) {
        weights = (float *)malloc((size_t)S * sizeof(float));
    }

    for (uint64_t b = 0; b < B; ++b) {
        int32_t len_i = sequence_lengths[b];
        uint64_t len = 0;
        if (len_i > 0) {
            len = (uint64_t)len_i;
            if (len > S) {
                len = S;
            }
        }

        for (uint64_t h = 0; h < H; ++h) {
            for (uint64_t qi = 0; qi < Q; ++qi) {
                const uint64_t out_base = ((b * H + h) * Q + qi) * Dv;

                if (len == 0) {
                    for (uint64_t d = 0; d < Dv; ++d) {
                        out[out_base + d] = 0.0f;
                    }
                    continue;
                }

                const float *qp = q + ((b * H + h) * Q + qi) * Dqk;
                float max_logit = 0.0f;

                if (weights != NULL) {
                    for (uint64_t t = 0; t < len; ++t) {
                        const float *kp = k_cache + ((b * S + t) * H + h) * Dqk;
                        float dot = 0.0f;
                        for (uint64_t d = 0; d < Dqk; ++d) {
                            dot += qp[d] * kp[d];
                        }
                        const float logit = dot * scale;
                        weights[t] = logit;
                        if (t == 0 || logit > max_logit) {
                            max_logit = logit;
                        }
                    }

                    float sum = 0.0f;
                    for (uint64_t t = 0; t < len; ++t) {
                        const float w = expf(weights[t] - max_logit);
                        weights[t] = w;
                        sum += w;
                    }

                    for (uint64_t d = 0; d < Dv; ++d) {
                        float acc = 0.0f;
                        for (uint64_t t = 0; t < len; ++t) {
                            const float *vp = v_cache + ((b * S + t) * H + h) * Dv;
                            acc += weights[t] * vp[d];
                        }
                        out[out_base + d] = acc / sum;
                    }
                } else {
                    for (uint64_t t = 0; t < len; ++t) {
                        const float *kp = k_cache + ((b * S + t) * H + h) * Dqk;
                        float dot = 0.0f;
                        for (uint64_t d = 0; d < Dqk; ++d) {
                            dot += qp[d] * kp[d];
                        }
                        const float logit = dot * scale;
                        if (t == 0 || logit > max_logit) {
                            max_logit = logit;
                        }
                    }

                    float sum = 0.0f;
                    for (uint64_t t = 0; t < len; ++t) {
                        const float *kp = k_cache + ((b * S + t) * H + h) * Dqk;
                        float dot = 0.0f;
                        for (uint64_t d = 0; d < Dqk; ++d) {
                            dot += qp[d] * kp[d];
                        }
                        sum += expf(dot * scale - max_logit);
                    }

                    for (uint64_t d = 0; d < Dv; ++d) {
                        float acc = 0.0f;
                        for (uint64_t t = 0; t < len; ++t) {
                            const float *kp = k_cache + ((b * S + t) * H + h) * Dqk;
                            float dot = 0.0f;
                            for (uint64_t dd = 0; dd < Dqk; ++dd) {
                                dot += qp[dd] * kp[dd];
                            }
                            const float w = expf(dot * scale - max_logit);
                            const float *vp = v_cache + ((b * S + t) * H + h) * Dv;
                            acc += w * vp[d];
                        }
                        out[out_base + d] = acc / sum;
                    }
                }
            }
        }
    }

    if (weights != NULL) {
        free(weights);
    }
}
