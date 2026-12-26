#include "amebench_abi.h"
#include <math.h>
#include <stdint.h>

static int8_t rne_to_int8(float v) {
    if (v >= 127.0f) {
        return (int8_t)127;
    }
    if (v <= -128.0f) {
        return (int8_t)-128;
    }

    float f = floorf(v);
    float diff = v - f;
    int i = (int)f;

    if (diff > 0.5f) {
        i += 1;
    } else if (diff == 0.5f) {
        if (i & 1) {
            i += 1;
        }
    }

    if (i > 127) {
        i = 127;
    } else if (i < -128) {
        i = -128;
    }
    return (int8_t)i;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const float *x = (const float *)inputs[0].data;
    const float *weight = (const float *)inputs[1].data;

    float *normalized = (float *)outputs[0].data;
    int8_t *quantized = (int8_t *)outputs[1].data;
    float *scales = (float *)outputs[2].data;

    const uint64_t D = inputs[1].size;
    if (D == 0) {
        return;
    }

    const uint64_t total = inputs[0].size;
    const uint64_t rows = total / D;

    for (uint64_t row = 0; row < rows; ++row) {
        const float *xr = x + row * D;
        float *nr = normalized + row * D;
        int8_t *qr = quantized + row * D;

        float sum_sq = 0.0f;
        for (uint64_t j = 0; j < D; ++j) {
            float v = xr[j];
            sum_sq += v * v;
        }

        float mean_sq = sum_sq / (float)D;
        float rms = sqrtf(mean_sq + 1.0e-6f);

        float max_abs = 0.0f;
        for (uint64_t j = 0; j < D; ++j) {
            float n = (xr[j] / rms) * weight[j];
            nr[j] = n;
            float a = fabsf(n);
            if (a > max_abs) {
                max_abs = a;
            }
        }

        float scale;
        if (max_abs == 0.0f) {
            scale = 1.0f;
        } else {
            scale = max_abs / 127.0f;
        }
        scales[row] = scale;

        for (uint64_t j = 0; j < D; ++j) {
            float q = nr[j] / scale;
            qr[j] = rne_to_int8(q);
        }
    }
}
