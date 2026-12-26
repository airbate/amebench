#include "amebench_abi.h"
#include <math.h>
#include <stdlib.h>

static inline float amebench_silu(float x) {
    return x / (1.0f + expf(-x));
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const float *x = (const float *)inputs[0].data;
    const float *gate = (const float *)inputs[1].data;
    const float *up = (const float *)inputs[2].data;
    const float *down = (const float *)inputs[3].data;
    float *out = (float *)outputs[0].data;

    const uint64_t M = inputs[0].shape[0];
    const uint64_t K = inputs[0].shape[1];
    const uint64_t N = inputs[1].shape[1];
    const uint64_t O = inputs[3].shape[1];

    if (M == 0 || O == 0) {
        return;
    }

    if (N == 0) {
        for (uint64_t m = 0; m < M; ++m) {
            for (uint64_t o = 0; o < O; ++o) {
                out[m * O + o] = 0.0f;
            }
        }
        return;
    }

    float *hidden = (float *)malloc((size_t)N * sizeof(float));

    if (hidden != NULL) {
        for (uint64_t m = 0; m < M; ++m) {
            const float *xrow = x + m * K;

            for (uint64_t n = 0; n < N; ++n) {
                float gsum = 0.0f;
                float usum = 0.0f;

                for (uint64_t k = 0; k < K; ++k) {
                    const float xv = xrow[k];
                    gsum += xv * gate[k * N + n];
                    usum += xv * up[k * N + n];
                }

                hidden[n] = amebench_silu(gsum) * usum;
            }

            float *orow = out + m * O;
            for (uint64_t o = 0; o < O; ++o) {
                float sum = 0.0f;
                for (uint64_t n = 0; n < N; ++n) {
                    sum += hidden[n] * down[n * O + o];
                }
                orow[o] = sum;
            }
        }

        free(hidden);
    } else {
        for (uint64_t m = 0; m < M; ++m) {
            const float *xrow = x + m * K;
            float *orow = out + m * O;

            for (uint64_t o = 0; o < O; ++o) {
                float sum = 0.0f;

                for (uint64_t n = 0; n < N; ++n) {
                    float gsum = 0.0f;
                    float usum = 0.0f;

                    for (uint64_t k = 0; k < K; ++k) {
                        const float xv = xrow[k];
                        gsum += xv * gate[k * N + n];
                        usum += xv * up[k * N + n];
                    }

                    const float h = amebench_silu(gsum) * usum;
                    sum += h * down[n * O + o];
                }

                orow[o] = sum;
            }
        }
    }
}
