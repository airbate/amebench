#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void clear_f32_tensor(AmebenchTensor *tensor)
{
    if (tensor == NULL || tensor->data == NULL || tensor->size == 0) {
        return;
    }
    if (tensor->itemsize != sizeof(float)) {
        return;
    }
    if (tensor->size > (uint64_t)SIZE_MAX / sizeof(float)) {
        return;
    }
    memset(tensor->data, 0, (size_t)tensor->size * sizeof(float));
}

static inline float dot_f32(const float *a, const float *b, size_t n)
{
    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    float s4 = 0.0f;
    float s5 = 0.0f;
    float s6 = 0.0f;
    float s7 = 0.0f;
    size_t i = 0;

    while (n - i >= 8) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        s4 += a[i + 4] * b[i + 4];
        s5 += a[i + 5] * b[i + 5];
        s6 += a[i + 6] * b[i + 6];
        s7 += a[i + 7] * b[i + 7];
        i += 8;
    }

    while (i < n) {
        s0 += a[i] * b[i];
        ++i;
    }

    return (((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)));
}

static inline void axpy_f32(float *dst, const float *src, float alpha, size_t n)
{
    size_t i = 0;

    while (n - i >= 8) {
        dst[i] += alpha * src[i];
        dst[i + 1] += alpha * src[i + 1];
        dst[i + 2] += alpha * src[i + 2];
        dst[i + 3] += alpha * src[i + 3];
        dst[i + 4] += alpha * src[i + 4];
        dst[i + 5] += alpha * src[i + 5];
        dst[i + 6] += alpha * src[i + 6];
        dst[i + 7] += alpha * src[i + 7];
        i += 8;
    }

    while (i < n) {
        dst[i] += alpha * src[i];
        ++i;
    }
}

static void attend_buffered(const float *qrow,
                            const float *kbase,
                            const float *vbase,
                            float *outrow,
                            size_t length,
                            size_t kstride,
                            size_t vstride,
                            size_t qk_width,
                            size_t value_width,
                            float scale,
                            float *weights)
{
    float max_score = 0.0f;
    float denominator = 0.0f;
    size_t s;

    for (s = 0; s < length; ++s) {
        const float *krow = kbase + s * kstride;
        const float score = dot_f32(qrow, krow, qk_width) * scale;
        weights[s] = score;
        if (s == 0 || score > max_score) {
            max_score = score;
        }
    }

    for (s = 0; s < length; ++s) {
        const float weight = expf(weights[s] - max_score);
        weights[s] = weight;
        denominator += weight;
    }

    for (s = 0; s < length; ++s) {
        weights[s] /= denominator;
    }

    for (s = 0; s < length; ++s) {
        axpy_f32(outrow, vbase + s * vstride, weights[s], value_width);
    }
}

static void attend_unbuffered(const float *qrow,
                              const float *kbase,
                              const float *vbase,
                              float *outrow,
                              size_t length,
                              size_t kstride,
                              size_t vstride,
                              size_t qk_width,
                              size_t value_width,
                              float scale)
{
    float max_score = 0.0f;
    float denominator = 0.0f;
    size_t s;

    for (s = 0; s < length; ++s) {
        const float *krow = kbase + s * kstride;
        const float score = dot_f32(qrow, krow, qk_width) * scale;
        if (s == 0 || score > max_score) {
            max_score = score;
        }
    }

    for (s = 0; s < length; ++s) {
        const float *krow = kbase + s * kstride;
        const float score = dot_f32(qrow, krow, qk_width) * scale;
        denominator += expf(score - max_score);
    }

    for (s = 0; s < length; ++s) {
        const float *krow = kbase + s * kstride;
        const float score = dot_f32(qrow, krow, qk_width) * scale;
        const float weight = expf(score - max_score) / denominator;
        axpy_f32(outrow, vbase + s * vstride, weight, value_width);
    }
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *qt;
    const AmebenchTensor *kt;
    const AmebenchTensor *vt;
    const AmebenchTensor *lt;
    AmebenchTensor *ot;
    const float *q;
    const float *k;
    const float *v;
    const int32_t *lengths;
    float *out;
    uint64_t batch64;
    uint64_t heads64;
    uint64_t query64;
    uint64_t qk64;
    uint64_t sequence64;
    uint64_t value64;
    size_t batch;
    size_t heads;
    size_t query_count;
    size_t qk_width;
    size_t sequence_capacity;
    size_t value_width;
    size_t max_length = 0;
    size_t kstride;
    size_t vstride;
    size_t q_head_stride;
    size_t out_head_stride;
    size_t q_batch_stride;
    size_t out_batch_stride;
    size_t k_batch_stride;
    size_t v_batch_stride;
    float *weights = NULL;
    float scale;
    size_t b;

    if (outputs != NULL) {
        clear_f32_tensor(&outputs[0]);
    }
    if (inputs == NULL || outputs == NULL) {
        return;
    }

    qt = &inputs[0];
    kt = &inputs[1];
    vt = &inputs[2];
    lt = &inputs[3];
    ot = &outputs[0];

    if (qt->ndim != 4 || kt->ndim != 4 || vt->ndim != 4 ||
        ot->ndim != 4 || lt->ndim != 1) {
        return;
    }
    if (qt->shape == NULL || kt->shape == NULL || vt->shape == NULL ||
        ot->shape == NULL || lt->shape == NULL) {
        return;
    }
    if (qt->itemsize != sizeof(float) || kt->itemsize != sizeof(float) ||
        vt->itemsize != sizeof(float) || ot->itemsize != sizeof(float) ||
        lt->itemsize != sizeof(int32_t)) {
        return;
    }
    if (qt->data == NULL || kt->data == NULL || vt->data == NULL ||
        ot->data == NULL || lt->data == NULL) {
        return;
    }

    batch64 = qt->shape[0];
    heads64 = qt->shape[1];
    query64 = qt->shape[2];
    qk64 = qt->shape[3];
    sequence64 = kt->shape[1];
    value64 = vt->shape[3];

    if (kt->shape[0] != batch64 || vt->shape[0] != batch64 ||
        ot->shape[0] != batch64 || lt->shape[0] != batch64) {
        return;
    }
    if (kt->shape[2] != heads64 || vt->shape[2] != heads64 ||
        ot->shape[1] != heads64) {
        return;
    }
    if (vt->shape[1] != sequence64 || ot->shape[2] != query64) {
        return;
    }
    if (kt->shape[3] != qk64 || ot->shape[3] != value64) {
        return;
    }

    if (batch64 > (uint64_t)SIZE_MAX || heads64 > (uint64_t)SIZE_MAX ||
        query64 > (uint64_t)SIZE_MAX || qk64 > (uint64_t)SIZE_MAX ||
        sequence64 > (uint64_t)SIZE_MAX || value64 > (uint64_t)SIZE_MAX) {
        return;
    }

    batch = (size_t)batch64;
    heads = (size_t)heads64;
    query_count = (size_t)query64;
    qk_width = (size_t)qk64;
    sequence_capacity = (size_t)sequence64;
    value_width = (size_t)value64;

    q = (const float *)qt->data;
    k = (const float *)kt->data;
    v = (const float *)vt->data;
    lengths = (const int32_t *)lt->data;
    out = (float *)ot->data;

    for (b = 0; b < batch; ++b) {
        size_t length = 0;
        const int32_t raw_length = lengths[b];

        if (raw_length > 0) {
            length = (size_t)raw_length;
            if (length > sequence_capacity) {
                length = sequence_capacity;
            }
        }
        if (length > max_length) {
            max_length = length;
        }
    }

    if (max_length != 0 &&
        max_length <= SIZE_MAX / sizeof(float)) {
        weights = (float *)malloc(max_length * sizeof(float));
    }

    scale = 1.0f / sqrtf((float)qk_width);

    kstride = heads * qk_width;
    vstride = heads * value_width;
    q_head_stride = query_count * qk_width;
    out_head_stride = query_count * value_width;
    q_batch_stride = heads * q_head_stride;
    out_batch_stride = heads * out_head_stride;
    k_batch_stride = sequence_capacity * kstride;
    v_batch_stride = sequence_capacity * vstride;

    for (b = 0; b < batch; ++b) {
        size_t length = 0;
        const int32_t raw_length = lengths[b];
        const float *qbatch;
        const float *kbatch;
        const float *vbatch;
        float *obatch;
        size_t h;

        if (raw_length > 0) {
            length = (size_t)raw_length;
            if (length > sequence_capacity) {
                length = sequence_capacity;
            }
        }

        qbatch = q + b * q_batch_stride;
        kbatch = k + b * k_batch_stride;
        vbatch = v + b * v_batch_stride;
        obatch = out + b * out_batch_stride;

        for (h = 0; h < heads; ++h) {
            const float *qhead = qbatch + h * q_head_stride;
            const float *khead = kbatch + h * qk_width;
            const float *vhead = vbatch + h * value_width;
            float *ohead = obatch + h * out_head_stride;
            size_t qi;

            for (qi = 0; qi < query_count; ++qi) {
                const float *qrow = qhead + qi * qk_width;
                float *outrow = ohead + qi * value_width;

                if (length == 0) {
                    continue;
                }

                if (weights != NULL) {
                    attend_buffered(qrow, khead, vhead, outrow, length,
                                    kstride, vstride, qk_width, value_width,
                                    scale, weights);
                } else {
                    attend_unbuffered(qrow, khead, vhead, outrow, length,
                                      kstride, vstride, qk_width, value_width,
                                      scale);
                }
            }
        }
    }

    free(weights);
}
