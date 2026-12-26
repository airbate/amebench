#include "amebench_abi.h"

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const float *a = (const float *)inputs[0].data;
    const float *b = (const float *)inputs[1].data;
    float *out = (float *)outputs[0].data;

    const uint64_t m = inputs[0].shape[0];
    const uint64_t k = inputs[0].shape[1];
    const uint64_t n = inputs[1].shape[1];

    for (uint64_t i = 0; i < m; ++i) {
        const float *a_row = a + i * k;
        float *out_row = out + i * n;

        for (uint64_t j = 0; j < n; ++j) {
            float acc = 0.0f;

            for (uint64_t p = 0; p < k; ++p) {
                acc += a_row[p] * b[p * n + j];
            }

            out_row[j] = acc;
        }
    }
}
