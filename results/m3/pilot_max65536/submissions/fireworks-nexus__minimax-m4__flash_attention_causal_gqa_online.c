#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

static int valid_f32_rank4(const AmebenchTensor *tensor)
{
    return tensor != NULL &&
           tensor->shape != NULL &&
           tensor->ndim == 4 &&
           tensor->itemsize == (uint64_t)sizeof(float);
}

static inline float dot_f32(const float *a, const float *b, size_t n)
{
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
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
    AmebenchTensor *ot = &outputs[0];

    if (!valid_f32_rank4(qt) ||
        !valid_f32_rank4(kt) ||
        !valid_f32_rank4(vt) ||
        !valid_f32_rank4(ot)) {
        return;
    }

    const uint64_t *qs = qt->shape;
    const uint64_t *ks = kt->shape;
    const uint64_t *vs = vt->shape;
    const uint64_t *os = ot->shape;

    const size_t batch = (size_t)qs[0];
    const size_t heads = (size_t)qs[1];
    const size_t query_len = (size_t)qs[2];
    const size_t head_dim = (size_t)qs[3];
    const size_t kv_heads = (size_t)ks[1];
    const size_t key_len = (size_t)ks[2];
    const size_t value_dim = (size_t)os[3];

    if (batch == 0 || heads == 0 || query_len == 0 ||
        head_dim == 0 || kv_heads == 0 || key_len == 0 ||
        value_dim == 0) {
        return;
    }

    if (ks[0] != qs[0] ||
        ks[1] != vs[1] ||
        ks[2] != vs[2] ||
        ks[3] != qs[3] ||
        vs[0] != qs[0] ||
        vs[3] != os[3] ||
        os[0] != qs[0] ||
        os[1] != qs[1] ||
        os[2] != qs[2]) {
        return;
    }

    if (heads % kv_heads != 0) {
        return;
    }

    if (qt->data == NULL || kt->data == NULL ||
        vt->data == NULL || ot->data == NULL) {
        return;
    }

    const float *q = (const float *)qt->data;
    const float *k = (const float *)kt->data;
    const float *v = (const float *)vt->data;
    float *out = (float *)ot->data;

    const size_t group_size = heads / kv_heads;
    const float scale = 1.0f / sqrtf((float)head_dim);

    for (size_t b = 0; b < batch; ++b) {
        for (size_t head = 0; head < heads; ++head) {
            const size_t kv_head = head / group_size;
            const size_t q_head_index = (b * heads + head) * query_len;
            const size_t kv_head_index = (b * kv_heads + kv_head) * key_len;

            const float *q_head = q + q_head_index * head_dim;
            const float *k_head = k + kv_head_index * head_dim;
            const float *v_head = v + kv_head_index * value_dim;
            float *out_head = out + q_head_index * value_dim;

            for (size_t i = 0; i < query_len; ++i) {
                const float *q_row = q_head + i * head_dim;
                float *out_row = out_head + i * value_dim;

                float score = dot_f32(q_row, k_head, head_dim) * scale;
                float max_score = score;
                float denom = 1.0f;

                for (size_t x = 0; x < value_dim; ++x) {
                    out_row[x] = v_head[x];
                }

                const size_t limit = (i < key_len) ? (i + 1) : key_len;

                for (size_t j = 1; j < limit; ++j) {
                    const float *k_row = k_head + j * head_dim;
                    const float *v_row = v_head + j * value_dim;

                    score = dot_f32(q_row, k_row, head_dim) * scale;

                    if (score > max_score) {
                        const float rescale = expf(max_score - score);
                        denom = denom * rescale + 1.0f;
                        for (size_t x = 0; x < value_dim; ++x) {
                            out_row[x] = out_row[x] * rescale + v_row[x];
                        }
                        max_score = score;
                    } else {
                        const float weight =
                            (score == max_score) ? 1.0f : expf(score - max_score);
                        denom += weight;
                        for (size_t x = 0; x < value_dim; ++x) {
                            out_row[x] += weight * v_row[x];
                        }
                    }
                }

                for (size_t x = 0; x < value_dim; ++x) {
                    out_row[x] /= denom;
                }
            }
        }
    }
}
