#include "amebench_abi.h"

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const float *a = (const float *)inputs[0].data;
    const float *b = (const float *)inputs[1].data;
    float *out = (float *)outputs[0].data;

    const uint64_t M = inputs[0].shape[0];
    const uint64_t K = inputs[0].shape[1];
    const uint64_t N = inputs[1].shape[1];

    for (uint64_t i = 0; i < M; ++i) {
        float *out_row = out + i * N;
        for (uint64_t j = 0; j < N; ++j) {
            out_row[j] = 0.0f;
        }

        const float *a_row = a + i * K;
        for (uint64_t k = 0; k < K; ++k) {
            const float av = a_row[k];
            const float *b_row = b + k * N;
            for (uint64_t j = 0; j < N; ++j) {
                out_row[j] += av * b_row[j];
            }
        }
    }
}
