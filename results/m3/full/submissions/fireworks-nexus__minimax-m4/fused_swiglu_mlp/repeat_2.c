#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

enum { LOCAL_INTERMEDIATE = 64 };

static inline float silu_f32(float value)
{
    return value / (1.0f + expf(-value));
}

static void fused_swiglu_mlp_direct(
    const float *x,
    const float *gate,
    const float *up,
    const float *down,
    float *out,
    size_t rows,
    size_t in_dim,
    size_t inter_dim,
    size_t out_dim)
{
    for (size_t row = 0; row < rows; ++row) {
        float *out_row = out + row * out_dim;
        for (size_t col = 0; col < out_dim; ++col)
            out_row[col] = 0.0f;

        const float *x_row = NULL;
        if (in_dim != 0)
            x_row = x + row * in_dim;

        for (size_t j = 0; j < inter_dim; ++j) {
            float gate_acc = 0.0f;
            float up_acc = 0.0f;

            for (size_t k = 0; k < in_dim; ++k) {
                const float xv = x_row[k];
                gate_acc = fmaf(xv, gate[k * inter_dim + j], gate_acc);
                up_acc = fmaf(xv, up[k * inter_dim + j], up_acc);
            }

            const float hidden = silu_f32(gate_acc) * up_acc;
            const float *down_row = down + j * out_dim;

            for (size_t col = 0; col < out_dim; ++col)
                out_row[col] = fmaf(hidden, down_row[col], out_row[col]);
        }
    }
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    if (inputs == NULL || outputs == NULL)
        return;

    const AmebenchTensor *x_tensor = &inputs[0];
    const AmebenchTensor *gate_tensor = &inputs[1];
    const AmebenchTensor *up_tensor = &inputs[2];
    const AmebenchTensor *down_tensor = &inputs[3];
    const AmebenchTensor *out_tensor = &outputs[0];

    if (x_tensor->ndim != 2 || gate_tensor->ndim != 2 ||
        up_tensor->ndim != 2 || down_tensor->ndim != 2 ||
        out_tensor->ndim != 2)
        return;

    if (x_tensor->shape == NULL || gate_tensor->shape == NULL ||
        up_tensor->shape == NULL || down_tensor->shape == NULL ||
        out_tensor->shape == NULL)
        return;

    const uint64_t rows64 = x_tensor->shape[0];
    const uint64_t in_dim64 = x_tensor->shape[1];
    const uint64_t inter_dim64 = gate_tensor->shape[1];
    const uint64_t out_dim64 = down_tensor->shape[1];

    if (gate_tensor->shape[0] != in_dim64 ||
        up_tensor->shape[0] != in_dim64 ||
        up_tensor->shape[1] != inter_dim64 ||
        down_tensor->shape[0] != inter_dim64 ||
        out_tensor->shape[0] != rows64 ||
        out_tensor->shape[1] != out_dim64)
        return;

    const size_t rows = (size_t)rows64;
    const size_t in_dim = (size_t)in_dim64;
    const size_t inter_dim = (size_t)inter_dim64;
    const size_t out_dim = (size_t)out_dim64;

    if (rows == 0 || out_dim == 0)
        return;

    const float *x = (const float *)x_tensor->data;
    const float *gate = (const float *)gate_tensor->data;
    const float *up = (const float *)up_tensor->data;
    const float *down = (const float *)down_tensor->data;
    float *out = (float *)out_tensor->data;

    if (out == NULL)
        return;
    if (in_dim != 0 && x == NULL)
        return;
    if (in_dim != 0 && inter_dim != 0 && (gate == NULL || up == NULL))
        return;
    if (inter_dim != 0 && down == NULL)
        return;

    if (inter_dim == 0) {
        for (size_t row = 0; row < rows; ++row) {
            float *out_row = out + row * out_dim;
            for (size_t col = 0; col < out_dim; ++col)
                out_row[col] = 0.0f;
        }
        return;
    }

    float local_buffer[2 * LOCAL_INTERMEDIATE];
    float *buffer = local_buffer;
    float *heap_buffer = NULL;

    if (inter_dim > (size_t)LOCAL_INTERMEDIATE) {
        const size_t max_inter_dim =
            ((size_t)-1) / sizeof(float) / 2;

        if (inter_dim <= max_inter_dim) {
            heap_buffer = (float *)malloc(2 * inter_dim * sizeof(float));
            if (heap_buffer != NULL)
                buffer = heap_buffer;
        }
    }

    if (inter_dim > (size_t)LOCAL_INTERMEDIATE && heap_buffer == NULL) {
        fused_swiglu_mlp_direct(
            x, gate, up, down, out, rows, in_dim, inter_dim, out_dim);
        return;
    }

    for (size_t row = 0; row < rows; ++row) {
        float *out_row = out + row * out_dim;
        float *gate_acc = buffer;
        float *up_acc = buffer + inter_dim;

        for (size_t col = 0; col < out_dim; ++col)
            out_row[col] = 0.0f;

        for (size_t j = 0; j < inter_dim; ++j) {
            gate_acc[j] = 0.0f;
            up_acc[j] = 0.0f;
        }

        const float *x_row = NULL;
        if (in_dim != 0)
            x_row = x + row * in_dim;

        for (size_t k = 0; k < in_dim; ++k) {
            const float xv = x_row[k];
            const float *gate_row = gate + k * inter_dim;
            const float *up_row = up + k * inter_dim;

            for (size_t j = 0; j < inter_dim; ++j) {
                gate_acc[j] = fmaf(xv, gate_row[j], gate_acc[j]);
                up_acc[j] = fmaf(xv, up_row[j], up_acc[j]);
            }
        }

        for (size_t j = 0; j < inter_dim; ++j) {
            const float hidden = silu_f32(gate_acc[j]) * up_acc[j];
            const float *down_row = down + j * out_dim;

            for (size_t col = 0; col < out_dim; ++col)
                out_row[col] = fmaf(hidden, down_row[col], out_row[col]);
        }
    }

    free(heap_buffer);
}
