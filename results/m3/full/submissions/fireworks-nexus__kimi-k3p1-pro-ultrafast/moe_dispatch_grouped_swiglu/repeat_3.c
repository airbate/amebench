#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const float *x = (const float *)inputs[0].data;
    const int32_t *expert_indices = (const int32_t *)inputs[1].data;
    const float *expert_weights = (const float *)inputs[2].data;
    const float *gate = (const float *)inputs[3].data;
    const float *up = (const float *)inputs[4].data;
    const float *down = (const float *)inputs[5].data;
    float *out = (float *)outputs[0].data;

    const uint64_t tokens = inputs[0].shape[0];
    const uint64_t input_dim = inputs[0].shape[1];
    const uint64_t routes = inputs[1].shape[1];
    const uint64_t experts = inputs[3].shape[0];
    const uint64_t hidden_dim = inputs[3].shape[2];
    const uint64_t output_dim = inputs[5].shape[2];

    for (uint64_t i = 0; i < tokens * output_dim; ++i) {
        out[i] = 0.0f;
    }

    if (hidden_dim == 0 || output_dim == 0) {
        return;
    }

    float *activation = (float *)malloc((size_t)hidden_dim * sizeof(float));
    if (activation == NULL) {
        return;
    }

    for (uint64_t token = 0; token < tokens; ++token) {
        const float *token_x = x + token * input_dim;

        for (uint64_t route = 0; route < routes; ++route) {
            const uint64_t route_index = token * routes + route;
            const int32_t expert_index = expert_indices[route_index];

            if (expert_index < 0 || (uint64_t)expert_index >= experts) {
                continue;
            }

            const uint64_t expert = (uint64_t)expert_index;
            const float *expert_gate = gate + expert * input_dim * hidden_dim;
            const float *expert_up = up + expert * input_dim * hidden_dim;
            const float *expert_down = down + expert * hidden_dim * output_dim;

            for (uint64_t h = 0; h < hidden_dim; ++h) {
                float gate_sum = 0.0f;
                float up_sum = 0.0f;

                for (uint64_t d = 0; d < input_dim; ++d) {
                    const float value = token_x[d];
                    gate_sum += value * expert_gate[d * hidden_dim + h];
                    up_sum += value * expert_up[d * hidden_dim + h];
                }

                const float silu = gate_sum / (1.0f + expf(-gate_sum));
                activation[h] = silu * up_sum;
            }

            const float route_weight = expert_weights[route_index];
            float *token_out = out + token * output_dim;

            for (uint64_t o = 0; o < output_dim; ++o) {
                float down_sum = 0.0f;

                for (uint64_t h = 0; h < hidden_dim; ++h) {
                    down_sum += activation[h] * expert_down[h * output_dim + o];
                }

                token_out[o] += route_weight * down_sum;
            }
        }
    }

    free(activation);
}
