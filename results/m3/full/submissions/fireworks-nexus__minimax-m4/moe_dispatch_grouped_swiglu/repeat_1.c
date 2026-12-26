#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

static inline float silu_f32(float value)
{
    return value / (1.0f + expf(-value));
}

static int checked_mul_size(size_t a, size_t b, size_t *result)
{
    if (a != 0 && b > SIZE_MAX / a) {
        return 0;
    }
    *result = a * b;
    return 1;
}

static void route_without_scratch(
    const float *x,
    const float *gate_expert,
    const float *up_expert,
    const float *down_expert,
    float *out,
    size_t hidden_size,
    size_t intermediate_size,
    float route_weight)
{
    for (size_t d = 0; d < hidden_size; ++d) {
        float down_acc = 0.0f;

        for (size_t i = 0; i < intermediate_size; ++i) {
            float gate_acc = 0.0f;
            float up_acc = 0.0f;

            for (size_t j = 0; j < hidden_size; ++j) {
                const float x_value = x[j];
                gate_acc += x_value * gate_expert[j * intermediate_size + i];
                up_acc += x_value * up_expert[j * intermediate_size + i];
            }

            const float hidden_value = silu_f32(gate_acc) * up_acc;
            down_acc += hidden_value * down_expert[i * hidden_size + d];
        }

        out[d] += route_weight * down_acc;
    }
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    if (inputs == NULL || outputs == NULL) {
        return;
    }

    const AmebenchTensor *x_tensor = &inputs[0];
    const AmebenchTensor *index_tensor = &inputs[1];
    const AmebenchTensor *weight_tensor = &inputs[2];
    const AmebenchTensor *gate_tensor = &inputs[3];
    const AmebenchTensor *up_tensor = &inputs[4];
    const AmebenchTensor *down_tensor = &inputs[5];
    const AmebenchTensor *out_tensor = &outputs[0];

    if (x_tensor->shape == NULL || index_tensor->shape == NULL ||
        weight_tensor->shape == NULL || gate_tensor->shape == NULL ||
        up_tensor->shape == NULL || down_tensor->shape == NULL ||
        out_tensor->shape == NULL) {
        return;
    }

    if (x_tensor->ndim != 2 || index_tensor->ndim != 2 ||
        weight_tensor->ndim != 2 || gate_tensor->ndim != 3 ||
        up_tensor->ndim != 3 || down_tensor->ndim != 3 ||
        out_tensor->ndim != 2) {
        return;
    }

    const size_t token_count = (size_t)x_tensor->shape[0];
    const size_t hidden_size = (size_t)x_tensor->shape[1];
    const size_t route_count = (size_t)index_tensor->shape[1];
    const size_t expert_count = (size_t)gate_tensor->shape[0];
    const size_t intermediate_size = (size_t)gate_tensor->shape[2];

    if (index_tensor->shape[0] != x_tensor->shape[0] ||
        weight_tensor->shape[0] != x_tensor->shape[0] ||
        weight_tensor->shape[1] != index_tensor->shape[1] ||
        gate_tensor->shape[1] != x_tensor->shape[1] ||
        up_tensor->shape[0] != gate_tensor->shape[0] ||
        up_tensor->shape[1] != gate_tensor->shape[1] ||
        up_tensor->shape[2] != gate_tensor->shape[2] ||
        down_tensor->shape[0] != gate_tensor->shape[0] ||
        down_tensor->shape[1] != gate_tensor->shape[2] ||
        down_tensor->shape[2] != x_tensor->shape[1] ||
        out_tensor->shape[0] != x_tensor->shape[0] ||
        out_tensor->shape[1] != x_tensor->shape[1]) {
        return;
    }

    size_t token_hidden_size;
    size_t token_route_size;
    size_t expert_gate_size;
    size_t expert_down_size;
    size_t gate_stride;
    size_t down_stride;
    size_t expert_hidden_size;
    size_t expert_intermediate_size;

    if (!checked_mul_size(token_count, hidden_size, &token_hidden_size) ||
        x_tensor->size < (uint64_t)token_hidden_size ||
        out_tensor->size < (uint64_t)token_hidden_size) {
        return;
    }

    if (!checked_mul_size(token_count, route_count, &token_route_size) ||
        index_tensor->size < (uint64_t)token_route_size ||
        weight_tensor->size < (uint64_t)token_route_size) {
        return;
    }

    if (!checked_mul_size(expert_count, hidden_size, &expert_hidden_size) ||
        !checked_mul_size(expert_hidden_size, intermediate_size,
                          &expert_gate_size) ||
        gate_tensor->size < (uint64_t)expert_gate_size ||
        up_tensor->size < (uint64_t)expert_gate_size) {
        return;
    }

    if (!checked_mul_size(expert_count, intermediate_size,
                          &expert_intermediate_size) ||
        !checked_mul_size(expert_intermediate_size, hidden_size,
                          &expert_down_size) ||
        down_tensor->size < (uint64_t)expert_down_size) {
        return;
    }

    if (!checked_mul_size(hidden_size, intermediate_size, &gate_stride) ||
        !checked_mul_size(intermediate_size, hidden_size, &down_stride)) {
        return;
    }

    const float *x = (const float *)x_tensor->data;
    const int32_t *expert_indices = (const int32_t *)index_tensor->data;
    const float *expert_weights = (const float *)weight_tensor->data;
    const float *gate = (const float *)gate_tensor->data;
    const float *up = (const float *)up_tensor->data;
    const float *down = (const float *)down_tensor->data;
    float *out = (float *)out_tensor->data;

    if (token_hidden_size != 0 && out == NULL) {
        return;
    }

    for (size_t i = 0; i < token_hidden_size; ++i) {
        out[i] = 0.0f;
    }

    if (token_count == 0 || hidden_size == 0 || route_count == 0 ||
        intermediate_size == 0 || expert_count == 0) {
        return;
    }

    if (x == NULL || expert_indices == NULL || expert_weights == NULL ||
        gate == NULL || up == NULL || down == NULL || out == NULL) {
        return;
    }

    enum { STACK_SCRATCH_FLOATS = 256 };

    float stack_scratch[STACK_SCRATCH_FLOATS];
    float *scratch = stack_scratch;
    float *heap_scratch = NULL;
    int scratch_ok = 1;

    if (intermediate_size > (SIZE_MAX - hidden_size) / 2) {
        scratch_ok = 0;
    } else {
        const size_t scratch_size = 2 * intermediate_size + hidden_size;

        if (scratch_size > STACK_SCRATCH_FLOATS) {
            if (scratch_size > SIZE_MAX / sizeof(float)) {
                scratch_ok = 0;
            } else {
                heap_scratch = (float *)malloc(scratch_size * sizeof(float));
                if (heap_scratch == NULL) {
                    scratch_ok = 0;
                } else {
                    scratch = heap_scratch;
                }
            }
        }
    }

    for (size_t t = 0; t < token_count; ++t) {
        const float *x_row = x + t * hidden_size;
        const int32_t *index_row = expert_indices + t * route_count;
        const float *weight_row = expert_weights + t * route_count;
        float *out_row = out + t * hidden_size;

        for (size_t k = 0; k < route_count; ++k) {
            const int32_t expert_index = index_row[k];

            if (expert_index < 0 || (size_t)expert_index >= expert_count) {
                continue;
            }

            const size_t expert = (size_t)expert_index;
            const float route_weight = weight_row[k];
            const float *gate_expert = gate + expert * gate_stride;
            const float *up_expert = up + expert * gate_stride;
            const float *down_expert = down + expert * down_stride;

            if (!scratch_ok) {
                route_without_scratch(
                    x_row, gate_expert, up_expert, down_expert, out_row,
                    hidden_size, intermediate_size, route_weight);
                continue;
            }

            float *gate_acc = scratch;
            float *up_acc = scratch + intermediate_size;
            float *route_out = scratch + 2 * intermediate_size;

            for (size_t i = 0; i < intermediate_size; ++i) {
                gate_acc[i] = 0.0f;
                up_acc[i] = 0.0f;
            }

            for (size_t j = 0; j < hidden_size; ++j) {
                const float x_value = x_row[j];
                const float *gate_row = gate_expert + j * intermediate_size;
                const float *up_row = up_expert + j * intermediate_size;

                for (size_t i = 0; i < intermediate_size; ++i) {
                    gate_acc[i] += x_value * gate_row[i];
                    up_acc[i] += x_value * up_row[i];
                }
            }

            for (size_t i = 0; i < intermediate_size; ++i) {
                gate_acc[i] = silu_f32(gate_acc[i]) * up_acc[i];
            }

            for (size_t d = 0; d < hidden_size; ++d) {
                route_out[d] = 0.0f;
            }

            for (size_t i = 0; i < intermediate_size; ++i) {
                const float hidden_value = gate_acc[i];
                const float *down_row = down_expert + i * hidden_size;

                for (size_t d = 0; d < hidden_size; ++d) {
                    route_out[d] += hidden_value * down_row[d];
                }
            }

            for (size_t d = 0; d < hidden_size; ++d) {
                out_row[d] += route_weight * route_out[d];
            }
        }
    }

    free(heap_scratch);
}
