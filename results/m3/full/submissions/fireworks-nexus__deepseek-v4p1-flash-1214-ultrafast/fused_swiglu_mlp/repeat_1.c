#include "amebench_abi.h"
#include <math.h>
#include <stdlib.h>

static inline float silu_f32(float v) {
    if (v >= 0.0f) {
        float e = expf(-v);
        return v / (1.0f + e);
    } else {
        float e = expf(v);
        return (v * e) / (1.0f + e);
    }
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const float *x = (const float *)inputs[0].data;
    const float *gate = (const float *)inputs[1].data;
    const float *up = (const float *)inputs[2].data;
    const float *down = (const float *)inputs[3].data;
    float *out = (float *)outputs[0].data;

    const size_t M = (size_t)inputs[0].shape[0];
    const size_t K = (size_t)inputs[0].shape[1];
    const size_t N = (size_t)inputs[1].shape[1];
    const size_t O = (size_t)outputs[0].shape[1];

    if (M == 0 || O == 0) {
        return;
    }

    if (N == 0) {
        for (size_t m = 0; m < M; ++m) {
            for (size_t o = 0; o < O; ++o) {
                out[m * O + o] = 0.0f;
            }
        }
        return;
    }

    float *h = (float *)malloc(N * sizeof(float));

    if (h != NULL) {
        for (size_t m = 0; m < M; ++m) {
            const float *xm = x + m * K;

            for (size_t n = 0; n < N; ++n) {
                float g = 0.0f;
                float u = 0.0f;

                for (size_t k = 0; k < K; ++k) {
                    const float xv = xm[k];
                    g += xv * gate[k * N + n];
                    u += xv * up[k * N + n];
                }

                h[n] = silu_f32(g) * u;
            }

            float *om = out + m * O;
            for (size_t o = 0; o < O; ++o) {
                float acc = 0.0f;
                for (size_t n = 0; n < N; ++n) {
                    acc += h[n] * down[n * O + o];
                }
                om[o] = acc;
            }
        }

        free(h);
    } else {
        for (size_t m = 0; m < M; ++m) {
            const float *xm = x + m * K;
            float *om = out + m * O;

            for (size_t o = 0; o < O; ++o) {
                float acc = 0.0f;

                for (size_t n = 0; n < N; ++n) {
                    float g = 0.0f;
                    float u = 0.0f;

                    for (size_t k = 0; k < K; ++k) {
                        const float xv = xm[k];
                        g += xv * gate[k * N + n];
                        u += xv * up[k * N + n];
                    }

                    acc += (silu_f32(g) * u) * down[n * O + o];
                }

                om[o] = acc;
            }
        }
    }
}
