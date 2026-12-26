#include "amebench_abi.h"
#include <math.h>
#include <stddef.h>
#include <stdlib.h>

static inline float amebench_silu_mul(float g, float u) {
    float s = g / (1.0f + expf(-g));
    return s * u;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const AmebenchTensor *x_t = &inputs[0];
    const AmebenchTensor *gate_t = &inputs[1];
    const AmebenchTensor *up_t = &inputs[2];
    const AmebenchTensor *down_t = &inputs[3];
    AmebenchTensor *out_t = &outputs[0];

    const float *x = (const float *)x_t->data;
    const float *gate = (const float *)gate_t->data;
    const float *up = (const float *)up_t->data;
    const float *down = (const float *)down_t->data;
    float *out = (float *)out_t->data;

    const size_t M = (size_t)x_t->shape[0];
    const size_t K = (size_t)x_t->shape[1];
    const size_t N = (size_t)gate_t->shape[1];
    const size_t O = (size_t)down_t->shape[1];

    if (M == 0 || O == 0) {
        return;
    }

    if (K == 0 || N == 0) {
        for (size_t m = 0; m < M; ++m) {
            float *orow = out + m * O;
            for (size_t o = 0; o < O; ++o) {
                orow[o] = 0.0f;
            }
        }
        return;
    }

    float *hidden = (float *)malloc(N * sizeof(float));
    if (hidden == NULL) {
        for (size_t m = 0; m < M; ++m) {
            const float *xrow = x + m * K;
            float *orow = out + m * O;
            for (size_t o = 0; o < O; ++o) {
                float acc = 0.0f;
                for (size_t n = 0; n < N; ++n) {
                    float g = 0.0f;
                    float u = 0.0f;
                    for (size_t k = 0; k < K; ++k) {
                        const float xv = xrow[k];
                        g += xv * gate[k * N + n];
                        u += xv * up[k * N + n];
                    }
                    acc += amebench_silu_mul(g, u) * down[n * O + o];
                }
                orow[o] = acc;
            }
        }
        return;
    }

    for (size_t m = 0; m < M; ++m) {
        const float *xrow = x + m * K;

        for (size_t n = 0; n < N; ++n) {
            float g = 0.0f;
            float u = 0.0f;
            for (size_t k = 0; k < K; ++k) {
                const float xv = xrow[k];
                g += xv * gate[k * N + n];
                u += xv * up[k * N + n];
            }
            hidden[n] = amebench_silu_mul(g, u);
        }

        float *orow = out + m * O;
        for (size_t o = 0; o < O; ++o) {
            float acc = 0.0f;
            for (size_t n = 0; n < N; ++n) {
                acc += hidden[n] * down[n * O + o];
            }
            orow[o] = acc;
        }
    }

    free(hidden);
}
