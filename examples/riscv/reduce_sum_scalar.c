#include "amebench_abi.h"

void amebench_baseline(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const float *x = (const float *)inputs[0].data;
    float *out = (float *)outputs[0].data;
    uint64_t columns = inputs[0].shape[inputs[0].ndim - 1];
    uint64_t rows = inputs[0].size / columns;
    uint64_t row;
    for (row = 0; row < rows; ++row) {
        float sum = 0.0f;
        uint64_t column;
        for (column = 0; column < columns; ++column) sum += x[row * columns + column];
        out[row] = sum;
    }
}
