#include <math.h>
#include "amebench_abi.h"

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const AmebenchTensor *x = &inputs[0];
    const AmebenchTensor *gate = &inputs[1];
    const AmebenchTensor *up = &inputs[2];
    const AmebenchTensor *down = &inputs[3];
    AmebenchTensor *out = &outputs[0];

    const float *x_data = (const float *)x->data;
    const float *gate_data = (const float *)gate->data;
    const float *up_data = (const float *)up->data;
    const float *down_data = (const float *)down->data;
    float *out_data = (float *)out->data;

    uint64_t M = 1;
    if (x->ndim == 0) {
        M = 0;
    } else {
        for (uint64_t i = 0; i + 1 < x->ndim; ++i) {
            M *= x->shape[i];
        }
    }

    const uint64_t K = (x->ndim > 0) ? x->shape[x->ndim - 1] : 0;
    const uint64_t N = (gate->ndim > 0) ? gate->shape[gate->ndim - 1] : 0;
    const uint64_t O = (down->ndim > 0) ? down->shape[down->ndim - 1] : 0;

    for (uint64_t m = 0; m < M; ++m) {
        const float *x_row = x_data + m * K;
        float *out_row = out_data + m * O;

        for (uint64_t o = 0; o < O; ++o) {
            out_row[o] = 0.0f;
        }

        for (uint64_t n = 0; n < N; ++n) {
            float gate_acc = 0.0f;
            float up_acc = 0.0f;

            for (uint64_t k = 0; k < K; ++k) {
                const float xv = x_row[k];
                gate_acc += xv * gate_data[k * N + n];
                up_acc += xv * up_data[k * N + n];
            }

            const float sigmoid = 1.0f / (1.0f + expf(-gate_acc));
            const float silu = gate_acc * sigmoid;
            const float hidden = silu * up_acc;

            for (uint64_t o = 0; o < O; ++o) {
                out_row[o] += hidden * down_data[n * O + o];
            }
        }
    }
}
