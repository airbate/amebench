#include "amebench_abi.h"

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

static inline float dot_f32(const float *a, const float *b, size_t n)
{
    float acc = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

static inline int paged_location(const int32_t *table_row,
                                 size_t token,
                                 size_t block_size,
                                 size_t num_blocks,
                                 size_t *block,
                                 size_t *slot)
{
    const int32_t physical = table_row[token / block_size];
    if (physical < 0 || (size_t)physical >= num_blocks) {
        return 0;
    }
    *block = (size_t)physical;
    *slot = token % block_size;
    return 1;
}

static inline int score_token(const float *qrow,
                              const float *kcache,
                              const int32_t *table_row,
                              size_t token,
                              size_t kv_head,
                              size_t kv_heads,
                              size_t block_size,
                              size_t head_dim,
                              size_t num_blocks,
                              float scale,
                              float *score_out)
{
    size_t block;
    size_t slot;
    if (!paged_location(table_row, token, block_size, num_blocks, &block, &slot)) {
        return 0;
    }

    const float *krow =
        kcache + (((block * kv_heads + kv_head) * block_size + slot) * head_dim);
    *score_out = dot_f32(qrow, krow, head_dim) * scale;
    return 1;
}

static inline const float *value_row(const float *vcache,
                                     const int32_t *table_row,
                                     size_t token,
                                     size_t kv_head,
                                     size_t kv_heads,
                                     size_t block_size,
                                     size_t head_dim,
                                     size_t num_blocks)
{
    size_t block;
    size_t slot;
    if (!paged_location(table_row, token, block_size, num_blocks, &block, &slot)) {
        return NULL;
    }

    return vcache + (((block * kv_heads + kv_head) * block_size + slot) * head_dim);
}

static inline void zero_f32(float *values, size_t n)
{
    for (size_t i = 0; i < n; ++i) {
        values[i] = 0.0f;
    }
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    if (inputs == NULL || outputs == NULL) {
        return;
    }

    const AmebenchTensor *qt = &inputs[0];
    const AmebenchTensor *kt = &inputs[1];
    const AmebenchTensor *vt = &inputs[2];
    const AmebenchTensor *bt = &inputs[3];
    const AmebenchTensor *st = &inputs[4];
    const AmebenchTensor *ot = &outputs[0];

    if (qt->ndim != 4 || kt->ndim != 4 || vt->ndim != 4 ||
        bt->ndim != 2 || st->ndim != 1 || ot->ndim != 4) {
        return;
    }
    if (qt->shape == NULL || kt->shape == NULL || vt->shape == NULL ||
        bt->shape == NULL || st->shape == NULL || ot->shape == NULL) {
        return;
    }
    if (qt->itemsize != sizeof(float) || kt->itemsize != sizeof(float) ||
        vt->itemsize != sizeof(float) || ot->itemsize != sizeof(float) ||
        bt->itemsize != sizeof(int32_t) || st->itemsize != sizeof(int32_t)) {
        return;
    }

    if (kt->shape[0] != vt->shape[0] || kt->shape[1] != vt->shape[1] ||
        kt->shape[2] != vt->shape[2] || kt->shape[3] != vt->shape[3]) {
        return;
    }
    if (qt->shape[3] != kt->shape[3] || qt->shape[3] != vt->shape[3]) {
        return;
    }
    if (bt->shape[0] != qt->shape[0] || st->shape[0] != qt->shape[0]) {
        return;
    }
    if (ot->shape[0] != qt->shape[0] || ot->shape[1] != qt->shape[1] ||
        ot->shape[2] != qt->shape[2] || ot->shape[3] != qt->shape[3]) {
        return;
    }

    const size_t batch = (size_t)qt->shape[0];
    const size_t q_heads = (size_t)qt->shape[1];
    const size_t q_len = (size_t)qt->shape[2];
    const size_t head_dim = (size_t)qt->shape[3];
    const size_t num_blocks = (size_t)kt->shape[0];
    const size_t kv_heads = (size_t)kt->shape[1];
    const size_t block_size = (size_t)kt->shape[2];
    const size_t max_blocks = (size_t)bt->shape[1];

    if (batch == 0 || q_heads == 0 || q_len == 0 || head_dim == 0 ||
        block_size == 0 || kv_heads == 0) {
        return;
    }

    if (qt->data == NULL || ot->data == NULL || st->data == NULL) {
        return;
    }
    if (num_blocks != 0 && (kt->data == NULL || vt->data == NULL)) {
        return;
    }
    if (max_blocks != 0 && bt->data == NULL) {
        return;
    }

    const float *q = (const float *)qt->data;
    const float *kcache = (const float *)kt->data;
    const float *vcache = (const float *)vt->data;
    const int32_t *block_table = (const int32_t *)bt->data;
    const int32_t *sequence_lengths = (const int32_t *)st->data;
    float *out = (float *)ot->data;

    size_t capacity = max_blocks;
    if (capacity > SIZE_MAX / block_size) {
        capacity = SIZE_MAX;
    } else {
        capacity *= block_size;
    }

    size_t max_len = 0;
    for (size_t b = 0; b < batch; ++b) {
        const int32_t raw_len = sequence_lengths[b];
        size_t len = raw_len > 0 ? (size_t)raw_len : 0;
        if (len > capacity) {
            len = capacity;
        }
        if (len > max_len) {
            max_len = len;
        }
    }

    float local_scores[256];
    float *scores = local_scores;
    float *heap_scores = NULL;
    const size_t local_capacity = sizeof(local_scores) / sizeof(local_scores[0]);

    if (max_len > local_capacity) {
        scores = NULL;
        if (max_len <= SIZE_MAX / sizeof(float)) {
            heap_scores = (float *)malloc(max_len * sizeof(float));
            scores = heap_scores;
        }
    }

    const float scale = 1.0f / sqrtf((float)head_dim);

    for (size_t b = 0; b < batch; ++b) {
        const int32_t raw_len = sequence_lengths[b];
        size_t len = raw_len > 0 ? (size_t)raw_len : 0;
        if (len > capacity) {
            len = capacity;
        }

        const int32_t *table_row = block_table;
        if (max_blocks != 0) {
            table_row += b * max_blocks;
        }

        for (size_t h = 0; h < q_heads; ++h) {
            const size_t kv_head = (h * kv_heads) / q_heads;

            for (size_t qi = 0; qi < q_len; ++qi) {
                const size_t row_index =
                    (((b * q_heads + h) * q_len + qi) * head_dim);
                const float *qrow = q + row_index;
                float *orow = out + row_index;

                if (len == 0) {
                    zero_f32(orow, head_dim);
                    continue;
                }

                float max_score = -FLT_MAX;
                int have_valid = 0;

                if (scores != NULL) {
                    for (size_t j = 0; j < len; ++j) {
                        float score;
                        if (score_token(qrow, kcache, table_row, j, kv_head,
                                        kv_heads, block_size, head_dim,
                                        num_blocks, scale, &score)) {
                            scores[j] = score;
                            if (score > max_score) {
                                max_score = score;
                            }
                            have_valid = 1;
                        } else {
                            scores[j] = -INFINITY;
                        }
                    }
                } else {
                    for (size_t j = 0; j < len; ++j) {
                        float score;
                        if (score_token(qrow, kcache, table_row, j, kv_head,
                                        kv_heads, block_size, head_dim,
                                        num_blocks, scale, &score)) {
                            if (score > max_score) {
                                max_score = score;
                            }
                            have_valid = 1;
                        }
                    }
                }

                if (!have_valid) {
                    zero_f32(orow, head_dim);
                    continue;
                }

                if (scores != NULL) {
                    float denom = 0.0f;
                    for (size_t j = 0; j < len; ++j) {
                        if (scores[j] == -INFINITY) {
                            scores[j] = 0.0f;
                            continue;
                        }
                        const float weight = expf(scores[j] - max_score);
                        scores[j] = weight;
                        denom += weight;
                    }

                    if (denom == 0.0f) {
                        zero_f32(orow, head_dim);
                        continue;
                    }

                    for (size_t j = 0; j < len; ++j) {
                        scores[j] /= denom;
                    }

                    zero_f32(orow, head_dim);
                    for (size_t j = 0; j < len; ++j) {
                        const float weight = scores[j];
                        if (weight == 0.0f) {
                            continue;
                        }
                        const float *vrow = value_row(
                            vcache, table_row, j, kv_head, kv_heads, block_size,
                            head_dim, num_blocks);
                        if (vrow == NULL) {
                            continue;
                        }
                        for (size_t d = 0; d < head_dim; ++d) {
                            orow[d] += weight * vrow[d];
                        }
                    }
                } else {
                    float denom = 0.0f;
                    for (size_t j = 0; j < len; ++j) {
                        float score;
                        if (!score_token(qrow, kcache, table_row, j, kv_head,
                                         kv_heads, block_size, head_dim,
                                         num_blocks, scale, &score)) {
                            continue;
                        }
                        denom += expf(score - max_score);
                    }

                    if (denom == 0.0f) {
                        zero_f32(orow, head_dim);
                        continue;
                    }

                    zero_f32(orow, head_dim);
                    for (size_t j = 0; j < len; ++j) {
                        float score;
                        if (!score_token(qrow, kcache, table_row, j, kv_head,
                                         kv_heads, block_size, head_dim,
                                         num_blocks, scale, &score)) {
                            continue;
                        }
                        const float weight = expf(score - max_score) / denom;
                        const float *vrow = value_row(
                            vcache, table_row, j, kv_head, kv_heads, block_size,
                            head_dim, num_blocks);
                        if (vrow == NULL) {
                            continue;
                        }
                        for (size_t d = 0; d < head_dim; ++d) {
                            orow[d] += weight * vrow[d];
                        }
                    }
                }
            }
        }
    }

    free(heap_scores);
}
