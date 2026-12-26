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
    const float *gate = (const float *)inputs[1].data;
    const float *up = (const float *)inputs[2].data;
    const float *down = (const float *)inputs[3].data;
    float *out = (float *)outputs[0].data;
    uint64_t rows = inputs[0].shape[0], k = inputs[0].shape[1];
    uint64_t hidden_size = inputs[1].shape[1];
    float *hidden = (float *)malloc((size_t)hidden_size * sizeof(float));
    uint64_t row, h, col, inner;
    if (!hidden) return;
    for (row = 0; row < rows; ++row) {
        for (h = 0; h < hidden_size; ++h) {
            float gate_sum = 0.0f, up_sum = 0.0f;
            for (inner = 0; inner < k; ++inner) {
                float value = x[row * k + inner];
                gate_sum += value * gate[inner * hidden_size + h];
                up_sum += value * up[inner * hidden_size + h];
            }
            hidden[h] = gate_sum * sigmoid(gate_sum) * up_sum;
        }
        for (col = 0; col < k; ++col) {
            float sum = 0.0f;
            for (h = 0; h < hidden_size; ++h) sum += hidden[h] * down[h * k + col];
            out[row * k + col] = sum;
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
