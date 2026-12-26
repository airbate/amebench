#include "amebench_abi.h"
#include <math.h>
#include <stdint.h>

static inline float bf16_round(float x) {
    union {
        float f;
        uint32_t u;
    } v;
    v.f = x;
    uint32_t u = v.u;
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return x;
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    u &= 0xFFFF0000u;
    v.u = u;
    return v.f;
}

static inline int8_t quantize_rne_sat(float v) {
    if (v >= 127.0f) {
        return (int8_t)127;
    }
    if (v <= -128.0f) {
        return (int8_t)-128;
    }

    int i = (int)v;
    float frac = v - (float)i;

    if (frac > 0.5f) {
        ++i;
    } else if (frac < -0.5f) {
        --i;
    } else if (frac == 0.5f || frac == -0.5f) {
        if ((i % 2) != 0) {
            if (frac > 0.0f) {
                ++i;
            } else {
                --i;
            }
        }
    }

    if (i > 127) {
        i = 127;
    }
    if (i < -128) {
        i = -128;
    }
    return (int8_t)i;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const AmebenchTensor *x_t = &inputs[0];
    const AmebenchTensor *w_t = &inputs[1];
    AmebenchTensor *norm_t = &outputs[0];
    AmebenchTensor *q_t = &outputs[1];
    AmebenchTensor *scale_t = &outputs[2];

    const float *x = (const float *)x_t->data;
    const float *w = (const float *)w_t->data;
    float *norm = (float *)norm_t->data;
    int8_t *q = (int8_t *)q_t->data;
    float *scales = (float *)scale_t->data;

    uint64_t cols = 1;
    if (x_t->ndim > 0) {
        cols = x_t->shape[x_t->ndim - 1];
    } else {
        cols = x_t->size;
    }

    if (cols == 0) {
        return;
    }

    uint64_t rows = x_t->size / cols;
    const float eps = 1.0e-6f;

    for (uint64_t r = 0; r < rows; ++r) {
        uint64_t base = r * cols;

        float sum = 0.0f;
        for (uint64_t c = 0; c < cols; ++c) {
            float xv = bf16_round(x[base + c]);
            volatile float sq = xv * xv;
            sum = sum + sq;
        }

        float mean = sum / (float)cols;
        float inv = 1.0f / sqrtf(mean + eps);

        float max_abs = 0.0f;
        for (uint64_t c = 0; c < cols; ++c) {
            float xv = bf16_round(x[base + c]);
            float wv = bf16_round(w[c]);
            float nv = (xv * inv) * wv;
            norm[base + c] = nv;

            float stored = norm[base + c];
            float av = fabsf(stored);
            if (av > max_abs) {
                max_abs = av;
            }
        }

        float scale = (max_abs == 0.0f) ? 1.0f : (max_abs / 127.0f);
        scales[r] = scale;

        for (uint64_t c = 0; c < cols; ++c) {
            float nv = norm[base + c];
            float ratio = nv / scale;
            q[base + c] = quantize_rne_sat(ratio);
        }
    }
}
