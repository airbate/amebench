#include "amebench_abi.h"
#include <riscv_vector.h>

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const float *x = (const float *)inputs[0].data;
    float *out = (float *)outputs[0].data;
    uint64_t columns = inputs[0].shape[inputs[0].ndim - 1];
    uint64_t rows = inputs[0].size / columns;
    uint64_t row;
    for (row = 0; row < rows; ++row) {
        const float *row_data = x + row * columns;
        uint64_t remaining = columns;
        vfloat32m1_t sum = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vfloat32m1_t values = __riscv_vle32_v_f32m1(row_data, vl);
            sum = __riscv_vfredosum_vs_f32m1_f32m1(values, sum, vl);
            row_data += vl;
            remaining -= vl;
        }
        out[row] = __riscv_vfmv_f_s_f32m1_f32(sum);
    }
}
