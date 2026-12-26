#include "amebench_abi.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#define AME_TILE 32

static inline float ame_silu_f32(float v)
{
    if (v >= 0.0f) {
        const float e = expf(-v);
        return v / (1.0f + e);
    } else {
        const float e = expf(v);
        return (v * e) / (1.0f + e);
    }
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    if (inputs == NULL || outputs == NULL) {
        return;
    }

    const AmebenchTensor *x_t = &inputs[0];
    const AmebenchTensor *gate_t = &inputs[1];
    const AmebenchTensor *up_t = &inputs[2];
    const AmebenchTensor *down_t = &inputs[3];
    const AmebenchTensor *out_t = &outputs[0];

    if (x_t->ndim == 0 || gate_t->ndim != 2 || up_t->ndim != 2 ||
        down_t->ndim != 2 || x_t->shape == NULL || gate_t->shape == NULL ||
        up_t->shape == NULL || down_t->shape == NULL) {
        return;
    }

    const size_t K = (size_t)x_t->shape[x_t->ndim - 1];
    const size_t N = (size_t)gate_t->shape[1];
    const size_t P = (size_t)down_t->shape[1];

    if (gate_t->shape[0] != (uint64_t)K ||
        up_t->shape[0] != (uint64_t)K ||
        up_t->shape[1] != (uint64_t)N ||
        down_t->shape[0] != (uint64_t)N) {
        return;
    }

    size_t M = 1;
    for (uint64_t i = 0; i + 1 < x_t->ndim; ++i) {
        M *= (size_t)x_t->shape[i];
    }

    if (M == 0 || P == 0) {
        return;
    }

    const float *x = (const float *)x_t->data;
    const float *gate = (const float *)gate_t->data;
    const float *up = (const float *)up_t->data;
    const float *down = (const float *)down_t->data;
    float *out = (float *)out_t->data;

    if (out == NULL) {
        return;
    }

    for (size_t m = 0; m < M; ++m) {
        const float *x_row = x + m * K;
        float *out_row = out + m * P;

        for (size_t p = 0; p < P; ++p) {
            out_row[p] = 0.0f;
        }

        for (size_t n0 = 0; n0 < N; n0 += AME_TILE) {
            size_t nb = N - n0;
            if (nb > AME_TILE) {
                nb = AME_TILE;
            }

            float gate_acc[AME_TILE];
            float up_acc[AME_TILE];

            for (size_t i = 0; i < nb; ++i) {
                gate_acc[i] = 0.0f;
                up_acc[i] = 0.0f;
            }

            for (size_t k = 0; k < K; ++k) {
                const float xv = x_row[k];
                const float *gate_row = gate + k * N + n0;
                const float *up_row = up + k * N + n0;

                for (size_t i = 0; i < nb; ++i) {
                    gate_acc[i] += xv * gate_row[i];
                    up_acc[i] += xv * up_row[i];
                }
            }

            for (size_t i = 0; i < nb; ++i) {
                const float hidden = ame_silu_f32(gate_acc[i]) * up_acc[i];
                const float *down_row = down + (n0 + i) * P;

                for (size_t p = 0; p < P; ++p) {
                    out_row[p] += hidden * down_row[p];
                }
            }
        }
    }
}
