#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

static inline float amebench_silu_f32(float value)
{
    if (value == -INFINITY) {
        return 0.0f;
    }

    if (value < 0.0f) {
        const float e = expf(value);
        return (value * e) / (1.0f + e);
    }

    return value / (1.0f + expf(-value));
}

static inline float amebench_hidden_value(const float *x_row,
                                          const float *gate_data,
                                          const float *up_data,
                                          size_t k_dim,
                                          size_t n_dim,
                                          size_t n)
{
    float gate_acc = 0.0f;
    float up_acc = 0.0f;

    for (size_t k = 0; k < k_dim; ++k) {
        const float xv = x_row[k];
        gate_acc += xv * gate_data[k * n_dim + n];
        up_acc += xv * up_data[k * n_dim + n];
    }

    return amebench_silu_f32(gate_acc) * up_acc;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *x;
    const AmebenchTensor *gate;
    const AmebenchTensor *up;
    const AmebenchTensor *down;
    AmebenchTensor *out;
    const float *x_data;
    const float *gate_data;
    const float *up_data;
    const float *down_data;
    float *out_data;
    size_t m_dim;
    size_t k_dim;
    size_t n_dim;
    size_t o_dim;
    float *work = NULL;

    if (inputs == NULL || outputs == NULL) {
        return;
    }

    x = &inputs[0];
    gate = &inputs[1];
    up = &inputs[2];
    down = &inputs[3];
    out = &outputs[0];

    if (x->ndim != 2 || gate->ndim != 2 || up->ndim != 2 ||
        down->ndim != 2 || out->ndim != 2) {
        return;
    }

    if (x->shape == NULL || gate->shape == NULL || up->shape == NULL ||
        down->shape == NULL || out->shape == NULL) {
        return;
    }

    if (x->shape[0] > (uint64_t)SIZE_MAX ||
        x->shape[1] > (uint64_t)SIZE_MAX ||
        gate->shape[1] > (uint64_t)SIZE_MAX ||
        down->shape[1] > (uint64_t)SIZE_MAX) {
        return;
    }

    m_dim = (size_t)x->shape[0];
    k_dim = (size_t)x->shape[1];
    n_dim = (size_t)gate->shape[1];
    o_dim = (size_t)down->shape[1];

    if (gate->shape[0] != x->shape[1] ||
        up->shape[0] != x->shape[1] ||
        up->shape[1] != gate->shape[1] ||
        down->shape[0] != gate->shape[1] ||
        out->shape[0] != x->shape[0] ||
        out->shape[1] != down->shape[1]) {
        return;
    }

    if (m_dim == 0 || o_dim == 0) {
        return;
    }

    out_data = (float *)out->data;
    if (out_data == NULL) {
        return;
    }

    if (k_dim == 0 || n_dim == 0) {
        for (size_t m = 0; m < m_dim; ++m) {
            float *out_row = out_data + m * o_dim;
            for (size_t o = 0; o < o_dim; ++o) {
                out_row[o] = 0.0f;
            }
        }
        return;
    }

    x_data = (const float *)x->data;
    gate_data = (const float *)gate->data;
    up_data = (const float *)up->data;
    down_data = (const float *)down->data;

    if (x_data == NULL || gate_data == NULL || up_data == NULL ||
        down_data == NULL) {
        return;
    }

    if (n_dim <= SIZE_MAX / sizeof(float) / 2) {
        work = (float *)malloc(n_dim * 2 * sizeof(float));
    }

    if (work == NULL) {
        for (size_t m = 0; m < m_dim; ++m) {
            const float *x_row = x_data + m * k_dim;
            float *out_row = out_data + m * o_dim;

            for (size_t o = 0; o < o_dim; ++o) {
                float acc = 0.0f;
                for (size_t n = 0; n < n_dim; ++n) {
                    const float hidden =
                        amebench_hidden_value(x_row, gate_data, up_data,
                                              k_dim, n_dim, n);
                    acc += hidden * down_data[n * o_dim + o];
                }
                out_row[o] = acc;
            }
        }
        return;
    }

    {
        float *gate_acc = work;
        float *up_acc = work + n_dim;

        for (size_t m = 0; m < m_dim; ++m) {
            const float *x_row = x_data + m * k_dim;
            float *out_row = out_data + m * o_dim;

            for (size_t n = 0; n < n_dim; ++n) {
                gate_acc[n] = 0.0f;
                up_acc[n] = 0.0f;
            }

            for (size_t k = 0; k < k_dim; ++k) {
                const float xv = x_row[k];
                const float *gate_row = gate_data + k * n_dim;
                const float *up_row = up_data + k * n_dim;

                for (size_t n = 0; n < n_dim; ++n) {
                    gate_acc[n] += xv * gate_row[n];
                    up_acc[n] += xv * up_row[n];
                }
            }

            for (size_t n = 0; n < n_dim; ++n) {
                gate_acc[n] = amebench_silu_f32(gate_acc[n]) * up_acc[n];
            }

            for (size_t o = 0; o < o_dim; ++o) {
                out_row[o] = 0.0f;
            }

            for (size_t n = 0; n < n_dim; ++n) {
                const float hidden = gate_acc[n];
                const float *down_row = down_data + n * o_dim;

                for (size_t o = 0; o < o_dim; ++o) {
                    out_row[o] += hidden * down_row[o];
                }
            }
        }
    }

    free(work);
}
