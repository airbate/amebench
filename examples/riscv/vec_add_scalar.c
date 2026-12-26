#include "amebench_abi.h"

void amebench_baseline(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const float *a = (const float *)inputs[0].data;
    const float *b = (const float *)inputs[1].data;
    float *out = (float *)outputs[0].data;
    uint64_t index;
    for (index = 0; index < inputs[0].size; ++index) out[index] = a[index] + b[index];
}
