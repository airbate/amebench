#include "amebench_abi.h"
#include <math.h>

void amebench_baseline(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const float *x = (const float *)inputs[0].data;
    float *out = (float *)outputs[0].data;
    uint64_t index;
    for (index = 0; index < inputs[0].size; ++index) {
        float value = x[index];
        if (value >= 0.0f) {
            out[index] = 1.0f / (1.0f + expf(-value));
        } else {
            float exponential = expf(value);
            out[index] = exponential / (1.0f + exponential);
        }
    }
}
