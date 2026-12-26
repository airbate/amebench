#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

static inline float dot_f32(const float *a, const float *b, uint64_t n)
{
    float sum = 0.0f;
    for (uint64_t i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    if (inputs == NULL || outputs == NULL) {
        return;
    }

    const AmebenchTensor *qt = &inputs[0];
    const AmebenchTensor *kt = &inputs[1];
    const AmebenchTensor *vt = &inputs[2];
    const AmebenchTensor *ot = &outputs[0];

    if (qt->ndim != 4 || kt->ndim != 4 || vt->ndim != 4 || ot->ndim != 4) {
        return;
    }
    if (qt->shape == NULL || kt->shape == NULL || vt->shape == NULL ||
        ot->shape == NULL) {
        return;
    }

    const uint64_t qb = qt->shape[0];
    const uint64_t qh = qt->shape[1];
    const uint64_t qn = qt->shape[2];
    const uint64_t qd = qt->shape[3];

    const uint64_t kb = kt->shape[0];
    const uint64_t kh = kt->shape[1];
    const uint64_t kn = kt->shape[2];
    const uint64_t kd = kt->shape[3];

    const uint64_t vb = vt->shape[0];
    const uint64_t vh = vt->shape[1];
    const uint64_t vn = vt->shape[2];
    const uint64_t vd = vt->shape[3];

    if (kb != qb || vb != qb || kh != vh || kd != qd || vn != kn) {
        return;
    }
    if (ot->shape[0] != qb || ot->shape[1] != qh ||
        ot->shape[2] != qn || ot->shape[3] != vd) {
        return;
    }
    if (qb == 0 || qh == 0 || qn == 0 || kh == 0 || kn == 0 || qd == 0) {
        return;
    }
    if (qh % kh != 0) {
        return;
    }
    if (qt->data == NULL || kt->data == NULL || vt->data == NULL ||
        ot->data == NULL) {
        return;
    }

    const float *q = (const float *)qt->data;
    const float *k = (const float *)kt->data;
    const float *v = (const float *)vt->data;
    float *out = (float *)ot->data;

    const uint64_t group = qh / kh;
    const float scale = 1.0f / sqrtf((float)qd);

    for (uint64_t b = 0; b < qb; ++b) {
        for (uint64_t h = 0; h < qh; ++h) {
            const uint64_t kvh = h / group;

            const float *q_head = q + (((b * qh + h) * qn) * qd);
            const float *k_head = k + (((b * kh + kvh) * kn) * qd);
            const float *v_head = v + (((b * kh + kvh) * kn) * vd);
            float *o_head = out + (((b * qh + h) * qn) * vd);

            for (uint64_t i = 0; i < qn; ++i) {
                const float *q_row = q_head + i * qd;
                float *o_row = o_head + i * vd;

                const uint64_t limit = (i < kn) ? (i + 1) : kn;

                const float first_score =
                    dot_f32(q_row, k_head, qd) * scale;
                float running_max = first_score;
                float running_sum = 1.0f;

                const float *first_v = v_head;
                for (uint64_t d = 0; d < vd; ++d) {
                    o_row[d] = first_v[d];
                }

                for (uint64_t j = 1; j < limit; ++j) {
                    const float *k_row = k_head + j * qd;
                    const float *v_row = v_head + j * vd;
                    const float score = dot_f32(q_row, k_row, qd) * scale;

                    if (score > running_max) {
                        const float alpha = expf(running_max - score);
                        running_sum = running_sum * alpha + 1.0f;
                        for (uint64_t d = 0; d < vd; ++d) {
                            o_row[d] = o_row[d] * alpha + v_row[d];
                        }
                        running_max = score;
                    } else {
                        const float weight =
                            (score == running_max) ? 1.0f
                                                   : expf(score - running_max);
                        running_sum += weight;
                        for (uint64_t d = 0; d < vd; ++d) {
                            o_row[d] += weight * v_row[d];
                        }
                    }
                }

                for (uint64_t d = 0; d < vd; ++d) {
                    o_row[d] /= running_sum;
                }
            }
        }
    }
}
