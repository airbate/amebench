#include "amebench_abi.h"
#include <math.h>
#include <stdlib.h>
#include <stdint.h>

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const float *x = (const float *)inputs[0].data;
    const float *gate = (const float *)inputs[1].data;
    const float *up = (const float *)inputs[2].data;
    const float *down = (const float *)inputs[3].data;
    float *out = (float *)outputs[0].data;

    uint64_t K = inputs[0].shape[inputs[0].ndim - 1];
    if (K == 0) {
        for (uint64_t i = 0; i < outputs[0].size; ++i) {
            out[i] = 0.0f;
        }
        return;
    }

    uint64_t M = inputs[0].size / K;
    uint64_t N = inputs[1].shape[inputs[1].ndim - 1];
    uint64_t O = inputs[3].shape[inputs[3].ndim - 1];

    if (M == 0 || O == 0) {
        return;
    }

    if (N == 0) {
        uint64_t total = M * O;
        for (uint64_t i = 0; i < total; ++i) {
            out[i] = 0.0f;
        }
        return;
    }

    float *h = (float *)malloc((size_t)N * sizeof(float));

    if (h != NULL) {
        for (uint64_t m = 0; m < M; ++m) {
            const float *xrow = x + m * K;

            for (uint64_t n = 0; n < N; ++n) {
                float gacc = 0.0f;
                float uacc = 0.0f;

                for (uint64_t k = 0; k < K; ++k) {
                    float xv = xrow[k];
                    gacc += xv * gate[k * N + n];
                    uacc += xv * up[k * N + n];
                }

                float silu = gacc / (1.0f + expf(-gacc));
                h[n] = silu * uacc;
            }

            float *orow = out + m * O;
            for (uint64_t o = 0; o < O; ++o) {
                float acc = 0.0f;
                for (uint64_t n = 0; n < N; ++n) {
                    acc += h[n] * down[n * O + o];
                }
                orow[o] = acc;
            }
        }

        free(h);
    } else {
        for (uint64_t m = 0; m < M; ++m) {
            const float *xrow = x + m * K;
            float *orow = out + m * O;

            for (uint64_t o = 0; o < O; ++o) {
                float acc = 0.0f;

                for (uint64_t n = 0; n < N; ++n) {
                    float gacc = 0.0f;
                    float uacc = 0.0f;

                    for (uint64_t k = 0; k < K; ++k) {
                        float xv = xrow[k];
                        gacc += xv * gate[k * N + n];
                        uacc += xv * up[k * N + n];
                    }

                    float silu = gacc / (1.0f + expf(-gacc));
                    float hv = silu * uacc;
                    acc += hv * down[n * O + o];
                }

                orow[o] = acc;
            }
        }
    }
}
