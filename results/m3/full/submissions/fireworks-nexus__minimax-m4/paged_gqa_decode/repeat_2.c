#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

static inline float dot_f32(const float *a, const float *b, size_t n) {
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const AmebenchTensor *q_tensor = &inputs[0];
    const AmebenchTensor *k_tensor = &inputs[1];
    const AmebenchTensor *v_tensor = &inputs[2];
    const AmebenchTensor *table_tensor = &inputs[3];
    const AmebenchTensor *length_tensor = &inputs[4];
    AmebenchTensor *out_tensor = &outputs[0];

    float *out = (float *)out_tensor->data;
    const size_t out_count = (size_t)out_tensor->size;

    if (out != NULL) {
        for (size_t i = 0; i < out_count; ++i) {
            out[i] = 0.0f;
        }
    }

    if (out == NULL || out_count == 0) {
        return;
    }

    if (q_tensor->ndim != 4 || k_tensor->ndim != 4 ||
        v_tensor->ndim != 4 || table_tensor->ndim != 2 ||
        length_tensor->ndim != 1 || out_tensor->ndim != 4) {
        return;
    }

    if (q_tensor->itemsize != sizeof(float) ||
        k_tensor->itemsize != sizeof(float) ||
        v_tensor->itemsize != sizeof(float) ||
        table_tensor->itemsize != sizeof(int32_t) ||
        length_tensor->itemsize != sizeof(int32_t) ||
        out_tensor->itemsize != sizeof(float)) {
        return;
    }

    if (out_tensor->shape[0] != q_tensor->shape[0] ||
        out_tensor->shape[1] != q_tensor->shape[1] ||
        out_tensor->shape[2] != q_tensor->shape[2] ||
        out_tensor->shape[3] != q_tensor->shape[3]) {
        return;
    }

    const size_t batch = (size_t)q_tensor->shape[0];
    const size_t q_heads = (size_t)q_tensor->shape[1];
    const size_t q_len = (size_t)q_tensor->shape[2];
    const size_t head_dim = (size_t)q_tensor->shape[3];

    const size_t num_blocks = (size_t)k_tensor->shape[0];
    const size_t kv_heads = (size_t)k_tensor->shape[1];
    const size_t block_size = (size_t)k_tensor->shape[2];
    const size_t cache_head_dim = (size_t)k_tensor->shape[3];

    const size_t table_width = (size_t)table_tensor->shape[1];

    if ((size_t)table_tensor->shape[0] != batch ||
        (size_t)length_tensor->shape[0] != batch ||
        (size_t)v_tensor->shape[0] != num_blocks ||
        (size_t)v_tensor->shape[1] != kv_heads ||
        (size_t)v_tensor->shape[2] != block_size ||
        (size_t)v_tensor->shape[3] != cache_head_dim ||
        cache_head_dim != head_dim) {
        return;
    }

    if (q_heads == 0 || kv_heads == 0 || head_dim == 0 ||
        block_size == 0 || (q_heads % kv_heads) != 0) {
        return;
    }

    const size_t q_head_stride = q_len * head_dim;
    const size_t q_batch_stride = q_heads * q_head_stride;
    const size_t cache_head_stride = block_size * head_dim;
    const size_t cache_block_stride = kv_heads * cache_head_stride;
    const size_t table_batch_stride = table_width;
    const size_t group_size = q_heads / kv_heads;
    const size_t table_capacity = table_width * block_size;

    if (out_count < batch * q_batch_stride) {
        return;
    }

    const float *q = (const float *)q_tensor->data;
    const float *k_cache = (const float *)k_tensor->data;
    const float *v_cache = (const float *)v_tensor->data;
    const int32_t *block_table = (const int32_t *)table_tensor->data;
    const int32_t *sequence_lengths =
        (const int32_t *)length_tensor->data;

    const float scale = 1.0f / sqrtf((float)head_dim);

    for (size_t b = 0; b < batch; ++b) {
        size_t sequence_length = 0;
        if (sequence_lengths[b] > 0) {
            sequence_length = (size_t)sequence_lengths[b];
        }
        if (sequence_length > table_capacity) {
            sequence_length = table_capacity;
        }

        for (size_t h = 0; h < q_heads; ++h) {
            const size_t kv_head = h / group_size;

            for (size_t qi = 0; qi < q_len; ++qi) {
                const size_t vector_offset =
                    b * q_batch_stride + h * q_head_stride + qi * head_dim;
                const float *q_vec = q + vector_offset;
                float *out_vec = out + vector_offset;

                float max_score = -INFINITY;
                int have_token = 0;

                for (size_t token = 0; token < sequence_length; ++token) {
                    const size_t logical_block = token / block_size;
                    const size_t slot = token % block_size;
                    const int32_t physical_block =
                        block_table[b * table_batch_stride + logical_block];

                    if (physical_block < 0 ||
                        (size_t)physical_block >= num_blocks) {
                        continue;
                    }

                    const size_t cache_offset =
                        (size_t)physical_block * cache_block_stride +
                        kv_head * cache_head_stride + slot * head_dim;
                    const float *k_vec = k_cache + cache_offset;

                    const float score = dot_f32(q_vec, k_vec, head_dim) * scale;
                    if (!have_token || score > max_score) {
                        max_score = score;
                        have_token = 1;
                    }
                }

                if (!have_token) {
                    continue;
                }

                float denominator = 0.0f;

                for (size_t token = 0; token < sequence_length; ++token) {
                    const size_t logical_block = token / block_size;
                    const size_t slot = token % block_size;
                    const int32_t physical_block =
                        block_table[b * table_batch_stride + logical_block];

                    if (physical_block < 0 ||
                        (size_t)physical_block >= num_blocks) {
                        continue;
                    }

                    const size_t cache_offset =
                        (size_t)physical_block * cache_block_stride +
                        kv_head * cache_head_stride + slot * head_dim;
                    const float *k_vec = k_cache + cache_offset;
                    const float *v_vec = v_cache + cache_offset;

                    const float score = dot_f32(q_vec, k_vec, head_dim) * scale;
                    const float weight = expf(score - max_score);
                    denominator += weight;

                    for (size_t d = 0; d < head_dim; ++d) {
                        out_vec[d] += weight * v_vec[d];
                    }
                }

                if (denominator > 0.0f) {
                    for (size_t d = 0; d < head_dim; ++d) {
                        out_vec[d] /= denominator;
                    }
                } else {
                    for (size_t d = 0; d < head_dim; ++d) {
                        out_vec[d] = 0.0f;
                    }
                }
            }
        }
    }
}
