#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline float amebench_silu_f32(float value) {
    return value / (1.0f + expf(-value));
}

static void amebench_route_no_work(
    const float *x,
    size_t hidden,
    size_t intermediate,
    const float *gate_expert,
    const float *up_expert,
    const float *down_expert,
    float *out,
    float route_weight) {
    size_t h;

    for (h = 0; h < hidden; ++h) {
        float down_acc = 0.0f;
        size_t i;

        for (i = 0; i < intermediate; ++i) {
            float gate_acc = 0.0f;
            float up_acc = 0.0f;
            size_t k;

            for (k = 0; k < hidden; ++k) {
                const float x_value = x[k];
                gate_acc += x_value * gate_expert[k * intermediate + i];
                up_acc += x_value * up_expert[k * intermediate + i];
            }

            down_acc += amebench_silu_f32(gate_acc) * up_acc *
                        down_expert[i * hidden + h];
        }

        out[h] += route_weight * down_acc;
    }
}

static void amebench_route_with_work(
    const float *x,
    size_t hidden,
    size_t intermediate,
    const float *gate_expert,
    const float *up_expert,
    const float *down_expert,
    float *gate_acc,
    float *up_acc,
    float *down_acc,
    float *out,
    float route_weight) {
    size_t h;
    size_t i;

    memset(gate_acc, 0, intermediate * sizeof(float));
    memset(up_acc, 0, intermediate * sizeof(float));

    for (h = 0; h < hidden; ++h) {
        const float x_value = x[h];
        const float *gate_row = gate_expert + h * intermediate;
        const float *up_row = up_expert + h * intermediate;

        for (i = 0; i < intermediate; ++i) {
            gate_acc[i] += x_value * gate_row[i];
            up_acc[i] += x_value * up_row[i];
        }
    }

    for (i = 0; i < intermediate; ++i) {
        gate_acc[i] = amebench_silu_f32(gate_acc[i]) * up_acc[i];
    }

    memset(down_acc, 0, hidden * sizeof(float));

    for (i = 0; i < intermediate; ++i) {
        const float activation = gate_acc[i];
        const float *down_row = down_expert + i * hidden;

        for (h = 0; h < hidden; ++h) {
            down_acc[h] += activation * down_row[h];
        }
    }

    for (h = 0; h < hidden; ++h) {
        out[h] += route_weight * down_acc[h];
    }
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const AmebenchTensor *x_tensor;
    const AmebenchTensor *index_tensor;
    const AmebenchTensor *weight_tensor;
    const AmebenchTensor *gate_tensor;
    const AmebenchTensor *up_tensor;
    const AmebenchTensor *down_tensor;
    const AmebenchTensor *out_tensor;

    uint64_t token_count64;
    uint64_t hidden64;
    uint64_t route_count64;
    uint64_t expert_count64;
    uint64_t intermediate64;

    size_t token_count;
    size_t hidden;
    size_t route_count;
    size_t expert_count;
    size_t intermediate;
    size_t output_count;
    size_t expert_stride;

    const float *x;
    const int32_t *expert_indices;
    const float *expert_weights;
    const float *gate;
    const float *up;
    const float *down;
    float *out;

    float *work = NULL;
    float *gate_acc = NULL;
    float *up_acc = NULL;
    float *down_acc = NULL;

    size_t token;
    size_t route;

    if (inputs == NULL || outputs == NULL) {
        return;
    }

    x_tensor = &inputs[0];
    index_tensor = &inputs[1];
    weight_tensor = &inputs[2];
    gate_tensor = &inputs[3];
    up_tensor = &inputs[4];
    down_tensor = &inputs[5];
    out_tensor = &outputs[0];

    if (x_tensor->ndim != 2 || index_tensor->ndim != 2 ||
        weight_tensor->ndim != 2 || gate_tensor->ndim != 3 ||
        up_tensor->ndim != 3 || down_tensor->ndim != 3 ||
        out_tensor->ndim != 2) {
        return;
    }

    if (x_tensor->shape == NULL || index_tensor->shape == NULL ||
        weight_tensor->shape == NULL || gate_tensor->shape == NULL ||
        up_tensor->shape == NULL || down_tensor->shape == NULL ||
        out_tensor->shape == NULL) {
        return;
    }

    token_count64 = x_tensor->shape[0];
    hidden64 = x_tensor->shape[1];
    route_count64 = index_tensor->shape[1];
    expert_count64 = gate_tensor->shape[0];
    intermediate64 = gate_tensor->shape[2];

    if (index_tensor->shape[0] != token_count64 ||
        weight_tensor->shape[0] != token_count64 ||
        weight_tensor->shape[1] != route_count64 ||
        gate_tensor->shape[1] != hidden64 ||
        up_tensor->shape[0] != expert_count64 ||
        up_tensor->shape[1] != hidden64 ||
        up_tensor->shape[2] != intermediate64 ||
        down_tensor->shape[0] != expert_count64 ||
        down_tensor->shape[1] != intermediate64 ||
        down_tensor->shape[2] != hidden64 ||
        out_tensor->shape[0] != token_count64 ||
        out_tensor->shape[1] != hidden64) {
        return;
    }

    if (token_count64 > (uint64_t)SIZE_MAX ||
        hidden64 > (uint64_t)SIZE_MAX ||
        route_count64 > (uint64_t)SIZE_MAX ||
        expert_count64 > (uint64_t)SIZE_MAX ||
        intermediate64 > (uint64_t)SIZE_MAX) {
        return;
    }

    token_count = (size_t)token_count64;
    hidden = (size_t)hidden64;
    route_count = (size_t)route_count64;
    expert_count = (size_t)expert_count64;
    intermediate = (size_t)intermediate64;

    if (hidden != 0 && token_count > SIZE_MAX / hidden) {
        return;
    }
    if (route_count != 0 && token_count > SIZE_MAX / route_count) {
        return;
    }
    if (intermediate != 0 && hidden > SIZE_MAX / intermediate) {
        return;
    }

    output_count = token_count * hidden;
    expert_stride = hidden * intermediate;

    if (expert_stride != 0 && expert_count > SIZE_MAX / expert_stride) {
        return;
    }
    if (output_count > SIZE_MAX / sizeof(float)) {
        return;
    }

    out = (float *)out_tensor->data;
    if (output_count != 0) {
        if (out == NULL) {
            return;
        }
        memset(out, 0, output_count * sizeof(float));
    }

    if (token_count == 0 || hidden == 0 || route_count == 0 ||
        expert_count == 0) {
        return;
    }

    x = (const float *)x_tensor->data;
    expert_indices = (const int32_t *)index_tensor->data;
    expert_weights = (const float *)weight_tensor->data;

    if (x == NULL || expert_indices == NULL || expert_weights == NULL) {
        return;
    }

    if (intermediate == 0) {
        for (token = 0; token < token_count; ++token) {
            float *token_out = out + token * hidden;

            for (route = 0; route < route_count; ++route) {
                const int32_t expert_index =
                    expert_indices[token * route_count + route];
                size_t h;

                if (expert_index < 0 ||
                    (uint64_t)expert_index >= expert_count64) {
                    continue;
                }

                for (h = 0; h < hidden; ++h) {
                    token_out[h] +=
                        expert_weights[token * route_count + route] * 0.0f;
                }
            }
        }
        return;
    }

    gate = (const float *)gate_tensor->data;
    up = (const float *)up_tensor->data;
    down = (const float *)down_tensor->data;

    if (gate == NULL || up == NULL || down == NULL) {
        return;
    }

    if (intermediate <= (SIZE_MAX - hidden) / 2) {
        const size_t work_count = 2 * intermediate + hidden;

        if (work_count <= SIZE_MAX / sizeof(float)) {
            work = (float *)malloc(work_count * sizeof(float));
        }
    }

    if (work != NULL) {
        gate_acc = work;
        up_acc = work + intermediate;
        down_acc = work + 2 * intermediate;
    }

    for (token = 0; token < token_count; ++token) {
        const float *token_x = x + token * hidden;
        float *token_out = out + token * hidden;

        for (route = 0; route < route_count; ++route) {
            const int32_t expert_index =
                expert_indices[token * route_count + route];
            const float route_weight =
                expert_weights[token * route_count + route];
            size_t expert;
            const float *gate_expert;
            const float *up_expert;
            const float *down_expert;

            if (expert_index < 0 ||
                (uint64_t)expert_index >= expert_count64) {
                continue;
            }

            expert = (size_t)(uint32_t)expert_index;
            gate_expert = gate + expert * expert_stride;
            up_expert = up + expert * expert_stride;
            down_expert = down + expert * expert_stride;

            if (work != NULL) {
                amebench_route_with_work(
                    token_x, hidden, intermediate, gate_expert, up_expert,
                    down_expert, gate_acc, up_acc, down_acc, token_out,
                    route_weight);
            } else {
                amebench_route_no_work(
                    token_x, hidden, intermediate, gate_expert, up_expert,
                    down_expert, token_out, route_weight);
            }
        }
    }

    free(work);
}
