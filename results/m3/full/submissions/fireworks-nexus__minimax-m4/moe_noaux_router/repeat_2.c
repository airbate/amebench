#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

enum {
    ROUTER_GROUPS = 8,
    ROUTER_SELECTED_GROUPS = 4,
    ROUTER_GROUP_TOP = 2
};

static const double ROUTER_ROUTE_SCALE = 2.5;

static inline int router_better(double lhs, size_t lhs_index,
                                double rhs, size_t rhs_index)
{
    const int lhs_nan = isnan(lhs);
    const int rhs_nan = isnan(rhs);

    if (lhs_nan || rhs_nan) {
        if (lhs_nan && rhs_nan) {
            return lhs_index < rhs_index;
        }
        return !lhs_nan;
    }

    if (lhs > rhs) {
        return 1;
    }
    if (lhs < rhs) {
        return 0;
    }
    return lhs_index < rhs_index;
}

static inline void router_insert_top(double value, size_t index,
                                     double *values, size_t *indices,
                                     size_t *count, size_t capacity)
{
    size_t position;

    if (capacity == 0) {
        return;
    }

    position = *count;
    if (position == capacity) {
        if (!router_better(value, index,
                           values[capacity - 1], indices[capacity - 1])) {
            return;
        }
        position = capacity - 1;
    } else {
        ++position;
        *count = position;
    }

    while (position > 0 &&
           router_better(value, index,
                         values[position - 1], indices[position - 1])) {
        values[position] = values[position - 1];
        indices[position] = indices[position - 1];
        --position;
    }

    values[position] = value;
    indices[position] = index;
}

static inline void router_group_range(size_t n_experts, size_t group,
                                      size_t *first, size_t *last)
{
    const size_t base = n_experts / (size_t)ROUTER_GROUPS;
    const size_t extra = n_experts % (size_t)ROUTER_GROUPS;
    const size_t begin = group * base + (group < extra ? group : extra);
    const size_t end = begin + base + (group < extra ? 1u : 0u);

    *first = begin;
    *last = end;
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *logits_tensor;
    const AmebenchTensor *bias_tensor;
    const AmebenchTensor *indices_tensor;
    const AmebenchTensor *weights_tensor;
    const float *logits;
    const float *bias;
    int32_t *expert_indices;
    float *expert_weights;
    uint64_t rows64;
    uint64_t experts64;
    uint64_t top_k64;
    size_t rows;
    size_t n_experts;
    size_t top_k;
    size_t selection_capacity;
    size_t allocation_capacity;
    double *scores = NULL;
    double *biased_scores = NULL;
    double *selected_values = NULL;
    size_t *selected_indices = NULL;
    size_t row;

    if (inputs == NULL || outputs == NULL) {
        return;
    }

    logits_tensor = &inputs[0];
    bias_tensor = &inputs[1];
    indices_tensor = &outputs[0];
    weights_tensor = &outputs[1];

    if (logits_tensor->ndim != 2 || bias_tensor->ndim != 1 ||
        indices_tensor->ndim != 2 || weights_tensor->ndim != 2 ||
        logits_tensor->shape == NULL || bias_tensor->shape == NULL ||
        indices_tensor->shape == NULL || weights_tensor->shape == NULL ||
        logits_tensor->data == NULL || bias_tensor->data == NULL ||
        indices_tensor->data == NULL || weights_tensor->data == NULL) {
        return;
    }

    rows64 = logits_tensor->shape[0];
    experts64 = logits_tensor->shape[1];
    top_k64 = indices_tensor->shape[1];

    if (bias_tensor->shape[0] != experts64 ||
        indices_tensor->shape[0] != rows64 ||
        weights_tensor->shape[0] != rows64 ||
        weights_tensor->shape[1] != top_k64) {
        return;
    }

    if (rows64 == 0 || experts64 == 0 || top_k64 == 0) {
        return;
    }

    if ((uint64_t)(size_t)rows64 != rows64 ||
        (uint64_t)(size_t)experts64 != experts64 ||
        (uint64_t)(size_t)top_k64 != top_k64) {
        return;
    }

    rows = (size_t)rows64;
    n_experts = (size_t)experts64;
    top_k = (size_t)top_k64;

    if (n_experts > SIZE_MAX / sizeof(double) ||
        rows > SIZE_MAX / n_experts ||
        rows > SIZE_MAX / top_k) {
        return;
    }

    selection_capacity = top_k < n_experts ? top_k : n_experts;
    allocation_capacity = selection_capacity == 0 ? 1 : selection_capacity;

    if (allocation_capacity > SIZE_MAX / sizeof(double) ||
        allocation_capacity > SIZE_MAX / sizeof(size_t)) {
        return;
    }

    logits = (const float *)logits_tensor->data;
    bias = (const float *)bias_tensor->data;
    expert_indices = (int32_t *)indices_tensor->data;
    expert_weights = (float *)weights_tensor->data;

    scores = (double *)malloc(n_experts * sizeof(double));
    biased_scores = (double *)malloc(n_experts * sizeof(double));
    selected_values = (double *)malloc(allocation_capacity * sizeof(double));
    selected_indices = (size_t *)malloc(allocation_capacity * sizeof(size_t));

    if (scores == NULL || biased_scores == NULL ||
        selected_values == NULL || selected_indices == NULL) {
        free(scores);
        free(biased_scores);
        free(selected_values);
        free(selected_indices);
        return;
    }

    for (row = 0; row < rows; ++row) {
        const float *row_logits = logits + row * n_experts;
        int32_t *row_indices = expert_indices + row * top_k;
        float *row_weights = expert_weights + row * top_k;
        double group_values[ROUTER_SELECTED_GROUPS];
        size_t group_indices[ROUTER_SELECTED_GROUPS];
        unsigned char selected_groups[ROUTER_GROUPS];
        size_t group_count = 0;
        size_t selected_count = 0;
        size_t expert;
        size_t group;
        size_t j;
        double denominator = 0.0;

        for (expert = 0; expert < n_experts; ++expert) {
            const double logit = (double)row_logits[expert];
            const double score = 1.0 / (1.0 + exp(-logit));

            scores[expert] = score;
            biased_scores[expert] = score + (double)bias[expert];
        }

        for (group = 0; group < (size_t)ROUTER_GROUPS; ++group) {
            double top_values[ROUTER_GROUP_TOP];
            size_t top_indices[ROUTER_GROUP_TOP];
            size_t top_count = 0;
            size_t first;
            size_t last;
            double group_score = 0.0;

            router_group_range(n_experts, group, &first, &last);

            for (expert = first; expert < last; ++expert) {
                router_insert_top(biased_scores[expert], expert,
                                  top_values, top_indices,
                                  &top_count, (size_t)ROUTER_GROUP_TOP);
            }

            for (j = 0; j < top_count; ++j) {
                group_score += top_values[j];
            }

            router_insert_top(group_score, group,
                              group_values, group_indices,
                              &group_count,
                              (size_t)ROUTER_SELECTED_GROUPS);
        }

        for (group = 0; group < (size_t)ROUTER_GROUPS; ++group) {
            selected_groups[group] = 0;
        }
        for (j = 0; j < group_count; ++j) {
            selected_groups[group_indices[j]] = 1;
        }

        for (group = 0; group < (size_t)ROUTER_GROUPS; ++group) {
            size_t first;
            size_t last;

            if (!selected_groups[group]) {
                continue;
            }

            router_group_range(n_experts, group, &first, &last);
            for (expert = first; expert < last; ++expert) {
                router_insert_top(biased_scores[expert], expert,
                                  selected_values, selected_indices,
                                  &selected_count, selection_capacity);
            }
        }

        for (j = 0; j < top_k; ++j) {
            row_indices[j] = 0;
            row_weights[j] = 0.0f;
        }

        for (j = 0; j < selected_count; ++j) {
            denominator += scores[selected_indices[j]];
        }

        for (j = 0; j < selected_count; ++j) {
            const size_t selected_expert = selected_indices[j];

            row_indices[j] = (int32_t)selected_expert;
            if (denominator == 0.0) {
                row_weights[j] = 0.0f;
            } else {
                const double normalized =
                    scores[selected_expert] / denominator;
                row_weights[j] =
                    (float)(normalized * ROUTER_ROUTE_SCALE);
            }
        }
    }

    free(scores);
    free(biased_scores);
    free(selected_values);
    free(selected_indices);
}
