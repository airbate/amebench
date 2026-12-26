#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#define ROUTER_GROUPS 8
#define ROUTER_SELECTED_GROUPS 4
#define ROUTER_GROUP_TOP 2
#define ROUTER_TOP_K 8
#define ROUTER_SCALE 2.5

static int score_precedes(double a, size_t a_index, double b, size_t b_index)
{
    int a_nan = isnan(a);
    int b_nan = isnan(b);

    if (a_nan || b_nan) {
        if (a_nan && b_nan) {
            return a_index < b_index;
        }
        return !a_nan;
    }

    if (a > b) {
        return 1;
    }
    if (a < b) {
        return 0;
    }
    return a_index < b_index;
}

static void group_range(size_t n_experts, size_t group, size_t *begin,
                        size_t *end)
{
    size_t base = n_experts / ROUTER_GROUPS;
    size_t remainder = n_experts % ROUTER_GROUPS;
    size_t extra = group < remainder ? group : remainder;

    *begin = group * base + extra;
    *end = *begin + base + (group < remainder ? 1 : 0);
}

static double group_top2_score(const double *scores, size_t begin, size_t end)
{
    double first = 0.0;
    double second = 0.0;
    size_t first_index = 0;
    size_t second_index = 0;
    int have_first = 0;
    int have_second = 0;

    for (size_t i = begin; i < end; ++i) {
        double value = scores[i];

        if (!have_first || score_precedes(value, i, first, first_index)) {
            if (have_first) {
                second = first;
                second_index = first_index;
                have_second = 1;
            }
            first = value;
            first_index = i;
            have_first = 1;
        } else if (!have_second ||
                   score_precedes(value, i, second, second_index)) {
            second = value;
            second_index = i;
            have_second = 1;
        }
    }

    if (!have_first) {
        return -INFINITY;
    }
    if (!have_second) {
        return first;
    }
    return first + second;
}

static void *router_alloc(size_t count, size_t element_size)
{
    if (count == 0 || element_size == 0) {
        return NULL;
    }
    if (count > ((size_t)-1) / element_size) {
        return NULL;
    }
    return malloc(count * element_size);
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const AmebenchTensor *logits_tensor;
    const AmebenchTensor *bias_tensor;
    const float *logits;
    const float *bias;
    int32_t *expert_indices;
    float *expert_weights;
    uint64_t expert_count64;
    uint64_t row_count64;
    size_t n_experts;
    size_t n_rows;
    size_t top_k;
    double *sigmoid_scores = NULL;
    double *biased_scores = NULL;
    double *chosen_scores = NULL;
    double *chosen_sigmoid = NULL;
    size_t *chosen_indices = NULL;

    if (inputs == NULL || outputs == NULL) {
        return;
    }

    logits_tensor = &inputs[0];
    bias_tensor = &inputs[1];

    if (logits_tensor->ndim == 0 || logits_tensor->shape == NULL) {
        return;
    }

    expert_count64 = logits_tensor->shape[logits_tensor->ndim - 1];
    if (expert_count64 == 0 ||
        expert_count64 > (uint64_t)(size_t)-1) {
        return;
    }

    n_experts = (size_t)expert_count64;
    row_count64 = logits_tensor->size / expert_count64;
    if (row_count64 == 0 || row_count64 > (uint64_t)(size_t)-1) {
        return;
    }
    n_rows = (size_t)row_count64;

    if (bias_tensor->size < expert_count64) {
        return;
    }

    top_k = ROUTER_TOP_K;
    if (outputs[0].ndim != 0 && outputs[0].shape != NULL) {
        uint64_t output_width =
            outputs[0].shape[outputs[0].ndim - 1];
        if (output_width > (uint64_t)(size_t)-1) {
            return;
        }
        top_k = (size_t)output_width;
    }

    if (top_k == 0 || logits_tensor->data == NULL ||
        bias_tensor->data == NULL || outputs[0].data == NULL ||
        outputs[1].data == NULL) {
        return;
    }

    sigmoid_scores = router_alloc(n_experts, sizeof(*sigmoid_scores));
    biased_scores = router_alloc(n_experts, sizeof(*biased_scores));
    chosen_scores = router_alloc(top_k, sizeof(*chosen_scores));
    chosen_sigmoid = router_alloc(top_k, sizeof(*chosen_sigmoid));
    chosen_indices = router_alloc(top_k, sizeof(*chosen_indices));

    if (sigmoid_scores == NULL || biased_scores == NULL ||
        chosen_scores == NULL || chosen_sigmoid == NULL ||
        chosen_indices == NULL) {
        free(sigmoid_scores);
        free(biased_scores);
        free(chosen_scores);
        free(chosen_sigmoid);
        free(chosen_indices);
        return;
    }

    logits = (const float *)logits_tensor->data;
    bias = (const float *)bias_tensor->data;
    expert_indices = (int32_t *)outputs[0].data;
    expert_weights = (float *)outputs[1].data;

    for (size_t row = 0; row < n_rows; ++row) {
        const float *row_logits = logits + row * n_experts;
        int32_t *row_indices = expert_indices + row * top_k;
        float *row_weights = expert_weights + row * top_k;
        double group_scores[ROUTER_GROUPS];
        unsigned char selected_groups[ROUTER_GROUPS];
        size_t chosen_count = 0;
        double denominator = 0.0;

        for (size_t e = 0; e < n_experts; ++e) {
            double x = (double)row_logits[e];
            double score = 1.0 / (1.0 + exp(-x));

            sigmoid_scores[e] = score;
            biased_scores[e] = score + (double)bias[e];
        }

        for (size_t g = 0; g < ROUTER_GROUPS; ++g) {
            size_t begin;
            size_t end;

            group_range(n_experts, g, &begin, &end);
            group_scores[g] = group_top2_score(biased_scores, begin, end);
            selected_groups[g] = 0;
        }

        for (size_t pick = 0; pick < ROUTER_SELECTED_GROUPS; ++pick) {
            size_t best_group = 0;
            int have_best = 0;

            for (size_t g = 0; g < ROUTER_GROUPS; ++g) {
                if (selected_groups[g]) {
                    continue;
                }
                if (!have_best ||
                    score_precedes(group_scores[g], g,
                                   group_scores[best_group], best_group)) {
                    best_group = g;
                    have_best = 1;
                }
            }

            if (!have_best) {
                break;
            }
            selected_groups[best_group] = 1;
        }

        for (size_t g = 0; g < ROUTER_GROUPS; ++g) {
            size_t begin;
            size_t end;

            if (!selected_groups[g]) {
                continue;
            }

            group_range(n_experts, g, &begin, &end);
            for (size_t e = begin; e < end; ++e) {
                double value = biased_scores[e];
                size_t position;

                if (chosen_count < top_k) {
                    position = chosen_count;
                } else if (score_precedes(value, e,
                                          chosen_scores[chosen_count - 1],
                                          chosen_indices[chosen_count - 1])) {
                    position = top_k - 1;
                } else {
                    continue;
                }

                while (position > 0 &&
                       score_precedes(value, e,
                                      chosen_scores[position - 1],
                                      chosen_indices[position - 1])) {
                    chosen_scores[position] = chosen_scores[position - 1];
                    chosen_sigmoid[position] = chosen_sigmoid[position - 1];
                    chosen_indices[position] = chosen_indices[position - 1];
                    --position;
                }

                chosen_scores[position] = value;
                chosen_sigmoid[position] = sigmoid_scores[e];
                chosen_indices[position] = e;

                if (chosen_count < top_k) {
                    ++chosen_count;
                }
            }
        }

        for (size_t i = 0; i < chosen_count; ++i) {
            denominator += chosen_sigmoid[i];
        }

        for (size_t i = 0; i < top_k; ++i) {
            if (i < chosen_count) {
                row_indices[i] = (int32_t)chosen_indices[i];
                if (denominator == 0.0) {
                    row_weights[i] = 0.0f;
                } else {
                    row_weights[i] =
                        (float)((chosen_sigmoid[i] / denominator) *
                                ROUTER_SCALE);
                }
            } else {
                row_indices[i] = 0;
                row_weights[i] = 0.0f;
            }
        }
    }

    free(sigmoid_scores);
    free(biased_scores);
    free(chosen_scores);
    free(chosen_sigmoid);
    free(chosen_indices);
}
