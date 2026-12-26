#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

static inline float ame_silu_f32(float value)
{
    return value / (1.0f + expf(-value));
}

static inline float ame_swiglu_value(
    const float *x_row,
    const float *gate_expert,
    const float *up_expert,
    size_t hidden_size,
    size_t intermediate_size,
    size_t intermediate_index)
{
    float gate_sum = 0.0f;
    float up_sum = 0.0f;

    for (size_t h = 0; h < hidden_size; ++h) {
        const size_t offset = h * intermediate_size + intermediate_index;
        const float x_value = x_row[h];
        gate_sum += x_value * gate_expert[offset];
        up_sum += x_value * up_expert[offset];
    }

    return ame_silu_f32(gate_sum) * up_sum;
}

static inline void ame_apply_route(
    const float *x_row,
    const float *gate_expert,
    const float *up_expert,
    const float *down_expert,
    size_t hidden_size,
    size_t intermediate_size,
    float route_weight,
    float *out_row,
    float *hidden_values)
{
    if (hidden_values != NULL) {
        for (size_t i = 0; i < intermediate_size; ++i) {
            hidden_values[i] = ame_swiglu_value(
                x_row, gate_expert, up_expert,
                hidden_size, intermediate_size, i);
        }

        for (size_t h = 0; h < hidden_size; ++h) {
            float down_sum = 0.0f;
            for (size_t i = 0; i < intermediate_size; ++i) {
                down_sum += hidden_values[i] *
                            down_expert[i * hidden_size + h];
            }
            const float contribution = route_weight * down_sum;
            out_row[h] += contribution;
        }
    } else {
        for (size_t h = 0; h < hidden_size; ++h) {
            float down_sum = 0.0f;
            for (size_t i = 0; i < intermediate_size; ++i) {
                const float hidden_value = ame_swiglu_value(
                    x_row, gate_expert, up_expert,
                    hidden_size, intermediate_size, i);
                down_sum += hidden_value *
                            down_expert[i * hidden_size + h];
            }
            const float contribution = route_weight * down_sum;
            out_row[h] += contribution;
        }
    }
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    if (outputs == NULL) {
        return;
    }

    AmebenchTensor *out_tensor = &outputs[0];
    float *out = (float *)out_tensor->data;

    if (out != NULL) {
        for (uint64_t i = 0; i < out_tensor->size; ++i) {
            out[i] = 0.0f;
        }
    }

    if (inputs == NULL || out == NULL) {
        return;
    }

    const AmebenchTensor *x_tensor = &inputs[0];
    const AmebenchTensor *index_tensor = &inputs[1];
    const AmebenchTensor *weight_tensor = &inputs[2];
    const AmebenchTensor *gate_tensor = &inputs[3];
    const AmebenchTensor *up_tensor = &inputs[4];
    const AmebenchTensor *down_tensor = &inputs[5];

    if (x_tensor->ndim != 2 ||
        index_tensor->ndim != 2 ||
        weight_tensor->ndim != 2 ||
        gate_tensor->ndim != 3 ||
        up_tensor->ndim != 3 ||
        down_tensor->ndim != 3 ||
        out_tensor->ndim != 2 ||
        x_tensor->shape == NULL ||
        index_tensor->shape == NULL ||
        weight_tensor->shape == NULL ||
        gate_tensor->shape == NULL ||
        up_tensor->shape == NULL ||
        down_tensor->shape == NULL ||
        out_tensor->shape == NULL) {
        return;
    }

    const uint64_t token_count = x_tensor->shape[0];
    const uint64_t hidden_size = x_tensor->shape[1];
    const uint64_t route_count = index_tensor->shape[1];
    const uint64_t expert_count = gate_tensor->shape[0];
    const uint64_t intermediate_size = gate_tensor->shape[2];

    if (index_tensor->shape[0] != token_count ||
        weight_tensor->shape[0] != token_count ||
        weight_tensor->shape[1] != route_count ||
        gate_tensor->shape[1] != hidden_size ||
        up_tensor->shape[0] != expert_count ||
        up_tensor->shape[1] != hidden_size ||
        up_tensor->shape[2] != intermediate_size ||
        down_tensor->shape[0] != expert_count ||
        down_tensor->shape[1] != intermediate_size ||
        down_tensor->shape[2] != hidden_size ||
        out_tensor->shape[0] != token_count ||
        out_tensor->shape[1] != hidden_size) {
        return;
    }

    if (hidden_size != 0 && token_count > UINT64_MAX / hidden_size) {
        return;
    }
    if (out_tensor->size != token_count * hidden_size) {
        return;
    }

    if (token_count > SIZE_MAX ||
        hidden_size > SIZE_MAX ||
        route_count > SIZE_MAX ||
        expert_count > SIZE_MAX ||
        intermediate_size > SIZE_MAX) {
        return;
    }

    const size_t n_tokens = (size_t)token_count;
    const size_t n_hidden = (size_t)hidden_size;
    const size_t n_routes = (size_t)route_count;
    const size_t n_experts = (size_t)expert_count;
    const size_t n_intermediate = (size_t)intermediate_size;

    if (n_tokens == 0 || n_hidden == 0 || n_routes == 0 || n_experts == 0) {
        return;
    }

    const int32_t *indices = (const int32_t *)index_tensor->data;
    const float *weights = (const float *)weight_tensor->data;

    if (indices == NULL || weights == NULL) {
        return;
    }

    if (n_intermediate == 0) {
        for (size_t t = 0; t < n_tokens; ++t) {
            const int32_t *index_row = indices + t * n_routes;
            const float *weight_row = weights + t * n_routes;
            float *out_row = out + t * n_hidden;

            for (size_t r = 0; r < n_routes; ++r) {
                const int32_t expert = index_row[r];
                if (expert < 0 || (size_t)expert >= n_experts) {
                    continue;
                }

                const float route_weight = weight_row[r];
                for (size_t h = 0; h < n_hidden; ++h) {
                    const float contribution = route_weight * 0.0f;
                    out_row[h] += contribution;
                }
            }
        }
        return;
    }

    const float *x = (const float *)x_tensor->data;
    const float *gate = (const float *)gate_tensor->data;
    const float *up = (const float *)up_tensor->data;
    const float *down = (const float *)down_tensor->data;

    if (x == NULL || gate == NULL || up == NULL || down == NULL) {
        return;
    }

    float *hidden_values = NULL;
    if (n_intermediate <= SIZE_MAX / sizeof(float)) {
        hidden_values = (float *)malloc(n_intermediate * sizeof(float));
    }

    for (size_t t = 0; t < n_tokens; ++t) {
        const float *x_row = x + t * n_hidden;
        const int32_t *index_row = indices + t * n_routes;
        const float *weight_row = weights + t * n_routes;
        float *out_row = out + t * n_hidden;

        for (size_t r = 0; r < n_routes; ++r) {
            const int32_t expert = index_row[r];
            if (expert < 0 || (size_t)expert >= n_experts) {
                continue;
            }

            const size_t expert_index = (size_t)expert;
            const float *gate_expert =
                gate + expert_index * n_hidden * n_intermediate;
            const float *up_expert =
                up + expert_index * n_hidden * n_intermediate;
            const float *down_expert =
                down + expert_index * n_intermediate * n_hidden;

            ame_apply_route(
                x_row,
                gate_expert,
                up_expert,
                down_expert,
                n_hidden,
                n_intermediate,
                weight_row[r],
                out_row,
                hidden_values);
        }
    }

    free(hidden_values);
}
