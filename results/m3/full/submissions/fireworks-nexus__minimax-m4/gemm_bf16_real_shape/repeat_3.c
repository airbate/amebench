#include "amebench_abi.h"

#include <stddef.h>

/*
 * The BF16 inputs arrive as RNE-quantized values in FP32 containers, so the
 * kernel consumes them directly.  Contraction is disabled so that every
 * product is rounded to FP32 before it is accumulated in FP32.
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *a_t = &inputs[0];
    const AmebenchTensor *b_t = &inputs[1];
    AmebenchTensor *out_t = &outputs[0];

    const size_t m = (size_t)a_t->shape[0];
    const size_t k_len = (size_t)a_t->shape[1];
    const size_t n = (size_t)b_t->shape[1];

    const float *restrict a = (const float *)a_t->data;
    const float *restrict b = (const float *)b_t->data;
    float *restrict out = (float *)out_t->data;

    for (size_t i = 0; i < m; ++i) {
        const float *restrict a_row = a + i * k_len;
        float *restrict out_row = out + i * n;

        for (size_t j = 0; j < n; ++j) {
            out_row[j] = 0.0f;
        }

        for (size_t k = 0; k < k_len; ++k) {
            const float a_ik = a_row[k];
            const float *restrict b_row = b + k * n;

            for (size_t j = 0; j < n; ++j) {
                out_row[j] += a_ik * b_row[j];
            }
        }
    }
}
