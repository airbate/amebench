#include "amebench_abi.h"

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

enum {
    ROUTER_GROUPS = 8,
    ROUTER_SELECTED_GROUPS = 4,
    ROUTER_TOP_K = 8,
    ROUTER_GROUP_TOP = 2
};

static const double ROUTER_ROUTE_SCALE = 2.5;

typedef struct {
    double score;
    int32_t index;
} ranked_item;

static inline int ranked_before(double a, int32_t ai, double b, int32_t bi)
{
    if (isnan(a)) {
        if (isnan(b)) {
            return ai < bi;
        }
        return 0;
    }
    if (isnan(b)) {
        return 1;
    }
    if (a > b) {
        return 1;
    }
    if (a < b) {
        return 0;
    }
    return ai < bi;
}

static inline int ranked_insert(ranked_item *items, int count, int capacity,
                                double score, int32_t index)
{
    int pos = 0;

    while (pos < count &&
           !ranked_before(score, index, items[pos].score, items[pos].index)) {
        ++pos;
    }

    if (pos >= capacity) {
        return count;
    }

    int new_count = count;
    if (new_count < capacity) {
        ++new_count;
    }

    for (int j = new_count - 1; j > pos; --j) {
        items[j] = items[j - 1];
    }

    items[pos].score = score;
    items[pos].index = index;
    return new_count;
}

static inline double sigmoid_f64(float x)
{
    const double v = (double)x;
    return 1.0 / (1.0 + exp(-v));
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    if (inputs == NULL || outputs == NULL) {
        return;
    }

    const AmebenchTensor *logits_tensor = &inputs[0];
    const AmebenchTensor *bias_tensor = &inputs[1];
    AmebenchTensor *index_tensor = &outputs[0];
    AmebenchTensor *weight_tensor = &outputs[1];

    if (logits_tensor->data == NULL || bias_tensor->data == NULL ||
        index_tensor->data == NULL || weight_tensor->data == NULL) {
        return;
    }

    if (logits_tensor->itemsize != (uint64_t)sizeof(float) ||
        bias_tensor->itemsize != (uint64_t)sizeof(float) ||
        index_tensor->itemsize != (uint64_t)sizeof(int32_t) ||
        weight_tensor->itemsize != (uint64_t)sizeof(float)) {
        return;
    }

    if (logits_tensor->ndim == 0 || logits_tensor->shape == NULL) {
        return;
    }

    const uint64_t expert_count_u64 =
        logits_tensor->shape[logits_tensor->ndim - 1];

    if (expert_count_u64 == 0 ||
        expert_count_u64 > (uint64_t)INT32_MAX ||
        expert_count_u64 > (uint64_t)SIZE_MAX) {
        return;
    }

    if (bias_tensor->size < expert_count_u64 ||
        logits_tensor->size > (uint64_t)SIZE_MAX ||
        index_tensor->size > (uint64_t)SIZE_MAX ||
        weight_tensor->size > (uint64_t)SIZE_MAX) {
        return;
    }

    const size_t expert_count = (size_t)expert_count_u64;
    size_t row_count = (size_t)(logits_tensor->size / expert_count_u64);
    const size_t index_rows =
        (size_t)(index_tensor->size / (uint64_t)ROUTER_TOP_K);
    const size_t weight_rows =
        (size_t)(weight_tensor->size / (uint64_t)ROUTER_TOP_K);

    if (row_count > index_rows) {
        row_count = index_rows;
    }
    if (row_count > weight_rows) {
        row_count = weight_rows;
    }
    if (row_count == 0) {
        return;
    }

    if (expert_count > ((size_t)-1) / (2 * sizeof(double))) {
        return;
    }

    double *work = (double *)malloc(2 * expert_count * sizeof(double));
    if (work == NULL) {
        return;
    }

    double *original = work;
    double *biased = work + expert_count;

    const float *logits = (const float *)logits_tensor->data;
    const float *bias = (const float *)bias_tensor->data;
    int32_t *out_indices = (int32_t *)index_tensor->data;
    float *out_weights = (float *)weight_tensor->data;

    size_t group_begin[ROUTER_GROUPS];
    size_t group_end[ROUTER_GROUPS];
    const size_t group_base = expert_count / ROUTER_GROUPS;
    const size_t group_extra = expert_count % ROUTER_GROUPS;
    size_t group_cursor = 0;

    for (int g = 0; g < ROUTER_GROUPS; ++g) {
        const size_t group_length =
            group_base + ((size_t)g < group_extra ? 1u : 0u);
        group_begin[g] = group_cursor;
        group_cursor += group_length;
        group_end[g] = group_cursor;
    }

    for (size_t row = 0; row < row_count; ++row) {
        const float *row_logits = logits + row * expert_count;
        int32_t *row_indices = out_indices + row * (size_t)ROUTER_TOP_K;
        float *row_weights = out_weights + row * (size_t)ROUTER_TOP_K;

        for (size_t e = 0; e < expert_count; ++e) {
            original[e] = sigmoid_f64(row_logits[e]);
        }

        for (size_t e = 0; e < expert_count; ++e) {
            biased[e] = original[e] + (double)bias[e];
        }

        ranked_item group_order[ROUTER_GROUPS];
        int group_order_count = 0;

        for (int g = 0; g < ROUTER_GROUPS; ++g) {
            ranked_item group_top[ROUTER_GROUP_TOP];
            int group_top_count = 0;

            for (size_t e = group_begin[g]; e < group_end[g]; ++e) {
                group_top_count = ranked_insert(
                    group_top, group_top_count, ROUTER_GROUP_TOP, biased[e],
                    (int32_t)e);
            }

            double group_score = 0.0;
            for (int j = 0; j < group_top_count; ++j) {
                group_score += group_top[j].score;
            }

            group_order_count = ranked_insert(
                group_order, group_order_count, ROUTER_GROUPS, group_score,
                (int32_t)g);
        }

        unsigned char selected_groups[ROUTER_GROUPS] = {0};
        for (int j = 0;
             j < ROUTER_SELECTED_GROUPS && j < group_order_count; ++j) {
            selected_groups[group_order[j].index] = 1;
        }

        ranked_item chosen[ROUTER_TOP_K];
        int chosen_count = 0;

        for (int g = 0; g < ROUTER_GROUPS; ++g) {
            if (!selected_groups[g]) {
                continue;
            }

            for (size_t e = group_begin[g]; e < group_end[g]; ++e) {
                chosen_count = ranked_insert(
                    chosen, chosen_count, ROUTER_TOP_K, biased[e],
                    (int32_t)e);
            }
        }

        double denominator = 0.0;
        for (int j = 0; j < chosen_count; ++j) {
            denominator += original[chosen[j].index];
        }

        for (int j = 0; j < ROUTER_TOP_K; ++j) {
            if (j >= chosen_count) {
                row_indices[j] = 0;
                row_weights[j] = 0.0f;
                continue;
            }

            const int32_t expert_index = chosen[j].index;
            row_indices[j] = expert_index;

            if (denominator == 0.0) {
                row_weights[j] = 0.0f;
            } else {
                const double normalized =
                    original[expert_index] / denominator;
                row_weights[j] =
                    (float)(normalized * ROUTER_ROUTE_SCALE);
            }
        }
    }

    free(work);
}
