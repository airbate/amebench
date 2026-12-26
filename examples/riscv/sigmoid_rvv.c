#include "amebench_abi.h"
#include <math.h>
#include <riscv_vector.h>

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const float *x = (const float *)inputs[0].data;
    float *out = (float *)outputs[0].data;
    uint64_t remaining = inputs[0].size;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vfloat32m1_t values = __riscv_vle32_v_f32m1(x, vl);
        vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vbool32_t nonnegative = __riscv_vmfge_vv_f32m1_b32(values, zero, vl);
        vfloat32m1_t magnitudes = __riscv_vfabs_v_f32m1(values, vl);
        vfloat32m1_t exponents = __riscv_vfneg_v_f32m1(magnitudes, vl);
        float exponent_lanes[vl];
        float exponential_lanes[vl];
        size_t lane;
        __riscv_vse32_v_f32m1(exponent_lanes, exponents, vl);
        for (lane = 0; lane < vl; ++lane) exponential_lanes[lane] = expf(exponent_lanes[lane]);
        vfloat32m1_t exponentials = __riscv_vle32_v_f32m1(exponential_lanes, vl);
        vfloat32m1_t one = __riscv_vfmv_v_f_f32m1(1.0f, vl);
        vfloat32m1_t denominators = __riscv_vfadd_vv_f32m1(one, exponentials, vl);
        vfloat32m1_t numerators = __riscv_vmerge_vvm_f32m1(exponentials, one, nonnegative, vl);
        __riscv_vse32_v_f32m1(out, __riscv_vfdiv_vv_f32m1(numerators, denominators, vl), vl);
        x += vl;
        out += vl;
        remaining -= vl;
    }
}
