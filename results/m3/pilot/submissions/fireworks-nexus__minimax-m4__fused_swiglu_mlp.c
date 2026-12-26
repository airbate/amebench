#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>

static inline float silu_fp32(float value)
{
    const float exponential = expf(-value);
    const float denominator = 1.0f + exponential;
    return value / denominator;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *x_tensor = &inputs[0];
    const AmebenchTensor *gate_tensor = &inputs[1];
    const AmebenchTensor *up_tensor = &inputs[2];
    const AmebenchTensor *down_tensor = &inputs[3];

    const size_t rows = (size_t)x_tensor->shape[0];
    const size_t input_cols = (size_t)x_tensor->shape[1];
    const size_t intermediate_cols = (size_t)gate_tensor->shape[1];
    const size_t output_cols = (size_t)down_tensor->shape[1];

    if (rows == 0 || output_cols == 0) {
        return;
    }

    const float *x = (const float *)x_tensor->data;
    const float *gate = (const float *)gate_tensor->data;
    const float *up = (const float *)up_tensor->data;
    const float *down = (const float *)down_tensor->data;
    float *out = (float *)outputs[0].data;

    for (size_t row = 0; row < rows; ++row) {
        const float *x_row = x + row * input_cols;
        float *out_row = out + row * output_cols;

        for (size_t col = 0; col < output_cols; ++col) {
            out_row[col] = 0.0f;
        }

        for (size_t intermediate = 0; intermediate < intermediate_cols;
             ++intermediate) {
            float gate_acc = 0.0f;
            float up_acc = 0.0f;

            for (size_t k = 0; k < input_cols; ++k) {
                const float x_value = x_row[k];
                const size_t weight_index = k * intermediate_cols + intermediate;

                gate_acc += x_value * gate[weight_index];
                up_acc += x_value * up[weight_index];
            }

            const float activated = silu_fp32(gate_acc);
            const float hidden = activated * up_acc;
            const float *down_row = down + intermediate * output_cols;

            for (size_t col = 0; col < output_cols; ++col) {
                out_row[col] += hidden * down_row[col];
            }
        }
    }
}
