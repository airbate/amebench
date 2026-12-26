#include "amebench_abi.h"
#include <math.h>
#include <stdint.h>

static inline float f32_add(float a, float b) {
    volatile float r = a + b;
    return r;
}

static inline float f32_mul(float a, float b) {
    volatile float r = a * b;
    return r;
}

static inline float f32_div(float a, float b) {
    volatile float r = a / b;
    return r;
}

static inline float f32_sqrt(float a) {
    volatile float r = sqrtf(a);
    return r;
}

static inline int8_t quantize_rne_sat(float v) {
    if (v <= -128.0f) {
        return (int8_t)-128;
    }
    if (v >= 127.0f) {
        return (int8_t)127;
    }

    float fl = floorf(v);
    float frac = v - fl;
    int i = (int)fl;

    if (frac > 0.5f) {
        ++i;
    } else if (frac == 0.5f) {
        if ((i % 2) != 0) {
            ++i;
        }
    }

    if (i < -128) {
        i = -128;
    } else if (i > 127) {
        i = 127;
    }
    return (int8_t)i;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const AmebenchTensor *x_t = &inputs[0];
    const AmebenchTensor *w_t = &inputs[1];

    const float *x = (const float *)x_t->data;
    const float *w = (const float *)w_t->data;

    float *normalized = (float *)outputs[0].data;
    int8_t *quantized = (int8_t *)outputs[1].data;
    float *scales = (float *)outputs[2].data;

    uint64_t ndim = x_t->ndim;
    if (ndim == 0) {
        return;
    }

    uint64_t cols = x_t->shape[ndim - 1];
    uint64_t rows = 1;
    for (uint64_t d = 0; d + 1 < ndim; ++d) {
        rows *= x_t->shape[d];
    }

    if (cols == 0) {
        for (uint64_t r = 0; r < rows; ++r) {
            scales[r] = 1.0f;
        }
        return;
    }

    const float eps = 1.0e-6f;

    for (uint64_t r = 0; r < rows; ++r) {
        uint64_t base = r * cols;

        float sum_sq = 0.0f;
        for (uint64_t j = 0; j < cols; ++j) {
            float xv = x[base + j];
            float sq = f32_mul(xv, xv);
            sum_sq = f32_add(sum_sq, sq);
        }

        float mean_sq = f32_div(sum_sq, (float)cols);
        float variance = f32_add(mean_sq, eps);
        float rms = f32_sqrt(variance);

        float max_abs = 0.0f;
        for (uint64_t j = 0; j < cols; ++j) {
            float xv = x[base + j];
            float wv = w[j];
            float scaled = f32_div(xv, rms);
            float norm = f32_mul(scaled, wv);

            normalized[base + j] = norm;

            float a = fabsf(norm);
            if (a > max_abs) {
                max_abs = a;
            }
        }

        float scale;
        if (max_abs == 0.0f) {
            scale = 1.0f;
        } else {
            scale = f32_div(max_abs, 127.0f);
        }
        scales[r] = scale;

        for (uint64_t j = 0; j < cols; ++j) {
            float norm = normalized[base + j];
            float qf = f32_div(norm, scale);
            quantized[base + j] = quantize_rne_sat(qf);
        }
    }
}
