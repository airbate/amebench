#include "amebench_abi.h"
#include <riscv_vector.h>

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const float *a = (const float *)inputs[0].data;
    const float *b = (const float *)inputs[1].data;
    float *out = (float *)outputs[0].data;
    uint64_t remaining = inputs[0].size;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vfloat32m1_t va = __riscv_vle32_v_f32m1(a, vl);
        vfloat32m1_t vb = __riscv_vle32_v_f32m1(b, vl);
        __riscv_vse32_v_f32m1(out, __riscv_vfadd_vv_f32m1(va, vb, vl), vl);
        a += vl;
        b += vl;
        out += vl;
        remaining -= vl;
    }
}
