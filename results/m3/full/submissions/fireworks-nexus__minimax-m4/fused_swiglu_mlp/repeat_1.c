#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#define AMEBENCH_HIDDEN_BLOCK 64u

static inline float amebench_silu(float v)
{
    if (v >= 0.0f) {
        return v / (1.0f + expf(-v));
    } else {
        const float e = expf(v);
        return v * (e / (1.0f + e));
    }
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *x_t;
    const AmebenchTensor *gate_t;
    const AmebenchTensor *up_t;
    const AmebenchTensor *down_t;
    const AmebenchTensor *out_t;
    const float *x;
    const float *gate;
    const float *up;
    const float *down;
    float *out;
    size_t M;
    size_t K;
    size_t N;
    size_t P;

    if (inputs == NULL || outputs == NULL) {
        return;
    }

    x_t = &inputs[0];
    gate_t = &inputs[1];
    up_t = &inputs[2];
    down_t = &inputs[3];
    out_t = &outputs[0];

    if (x_t->ndim != 2 || gate_t->ndim != 2 || up_t->ndim != 2 ||
        down_t->ndim != 2 || out_t->ndim != 2) {
        return;
    }

    if (x_t->shape == NULL || gate_t->shape == NULL || up_t->shape == NULL ||
        down_t->shape == NULL || out_t->shape == NULL) {
        return;
    }

    M = (size_t)x_t->shape[0];
    K = (size_t)x_t->shape[1];
    N = (size_t)gate_t->shape[1];
    P = (size_t)down_t->shape[1];

    if (gate_t->shape[0] != (uint64_t)K ||
        up_t->shape[0] != (uint64_t)K ||
        up_t->shape[1] != (uint64_t)N ||
        down_t->shape[0] != (uint64_t)N ||
        out_t->shape[0] != (uint64_t)M ||
        out_t->shape[1] != (uint64_t)P) {
        return;
    }

    if (M == 0 || P == 0) {
        return;
    }

    if (N == 0) {
        out = (float *)out_t->data;
        if (out == NULL) {
            return;
        }
        for (size_t m = 0; m < M; ++m) {
            float *out_row = out + m * P;
            for (size_t p = 0; p < P; ++p) {
                out_row[p] = 0.0f;
            }
        }
        return;
    }

    if (K != 0 &&
        (x_t->data == NULL || gate_t->data == NULL || up_t->data == NULL)) {
        return;
    }
    if (down_t->data == NULL || out_t->data == NULL) {
        return;
    }

    x = (const float *)x_t->data;
    gate = (const float *)gate_t->data;
    up = (const float *)up_t->data;
    down = (const float *)down_t->data;
    out = (float *)out_t->data;

    for (size_t m = 0; m < M; ++m) {
        const float *x_row = x;
        float *out_row = out + m * P;

        if (K != 0) {
            x_row = x + m * K;
        }

        for (size_t p = 0; p < P; ++p) {
            out_row[p] = 0.0f;
        }

        for (size_t n0 = 0; n0 < N;) {
            size_t nb = N - n0;
            float gate_acc[AMEBENCH_HIDDEN_BLOCK];
            float up_acc[AMEBENCH_HIDDEN_BLOCK];

            if (nb > AMEBENCH_HIDDEN_BLOCK) {
                nb = AMEBENCH_HIDDEN_BLOCK;
            }

            for (size_t j = 0; j < nb; ++j) {
                gate_acc[j] = 0.0f;
                up_acc[j] = 0.0f;
            }

            for (size_t k = 0; k < K; ++k) {
                const float xv = x_row[k];
                const float *gate_row = gate + k * N + n0;
                const float *up_row = up + k * N + n0;

                for (size_t j = 0; j < nb; ++j) {
                    gate_acc[j] += xv * gate_row[j];
                    up_acc[j] += xv * up_row[j];
                }
            }

            for (size_t j = 0; j < nb; ++j) {
                const size_t n = n0 + j;
                const float hidden =
                    amebench_silu(gate_acc[j]) * up_acc[j];
                const float *down_row = down + n * P;

                for (size_t p = 0; p < P; ++p) {
                    out_row[p] += hidden * down_row[p];
                }
            }

            n0 += nb;
        }
    }
}
