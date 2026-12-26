#include "amebench_abi.h"

#include <stdint.h>

static void scalar_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const float *a = (const float *)inputs[0].data;
    const float *b = (const float *)inputs[1].data;
    float *out = (float *)outputs[0].data;
    uint64_t m = inputs[0].shape[0], k = inputs[0].shape[1], n = inputs[1].shape[1];
    uint64_t row, column, inner;
    for (row = 0; row < m; ++row) {
        for (column = 0; column < n; ++column) {
            float sum = 0.0f, compensation = 0.0f;
            for (inner = 0; inner < k; ++inner) {
                float product = a[row * k + inner] * b[inner * n + column];
                float corrected = product - compensation;
                float next = sum + corrected;
                compensation = (next - sum) - corrected;
                sum = next;
            }
            out[row * n + column] = sum;
        }
    }
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    scalar_kernel(inputs, outputs);
}

void amebench_baseline(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    scalar_kernel(inputs, outputs);
}
