#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static float sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    {
        float e = expf(x);
        return e / (1.0f + e);
    }
}

static void scalar_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const float *x = (const float *)inputs[0].data;
    const int32_t *indices = (const int32_t *)inputs[1].data;
    const float *route_weights = (const float *)inputs[2].data;
    const float *gate = (const float *)inputs[3].data;
    const float *up = (const float *)inputs[4].data;
    const float *down = (const float *)inputs[5].data;
    float *out = (float *)outputs[0].data;
    uint64_t tokens = inputs[0].shape[0], k = inputs[0].shape[1];
    uint64_t routes = inputs[1].shape[1], hidden_size = inputs[3].shape[2];
    float *hidden = (float *)malloc((size_t)hidden_size * sizeof(float));
    uint64_t index, token, route, h, inner, column;
    if (!hidden) return;
    for (index = 0; index < outputs[0].size; ++index) out[index] = 0.0f;
    for (token = 0; token < tokens; ++token) {
        for (route = 0; route < routes; ++route) {
            uint64_t expert = (uint64_t)indices[token * routes + route];
            const float *expert_gate = gate + expert * k * hidden_size;
            const float *expert_up = up + expert * k * hidden_size;
            const float *expert_down = down + expert * hidden_size * k;
            for (h = 0; h < hidden_size; ++h) {
                float gate_sum = 0.0f, up_sum = 0.0f;
                for (inner = 0; inner < k; ++inner) {
                    float value = x[token * k + inner];
                    gate_sum += value * expert_gate[inner * hidden_size + h];
                    up_sum += value * expert_up[inner * hidden_size + h];
                }
                hidden[h] = gate_sum * sigmoid(gate_sum) * up_sum;
            }
            for (column = 0; column < k; ++column) {
                float sum = 0.0f;
                for (h = 0; h < hidden_size; ++h) sum += hidden[h] * expert_down[h * k + column];
                out[token * k + column] += route_weights[token * routes + route] * sum;
            }
        }
    }
    free(hidden);
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    scalar_kernel(inputs, outputs);
}

void amebench_baseline(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    scalar_kernel(inputs, outputs);
}
