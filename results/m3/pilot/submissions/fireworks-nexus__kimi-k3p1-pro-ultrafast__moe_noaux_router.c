#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>

static double sigmoid_fp64(double x)
{
    if (x >= 0.0) {
        const double z = exp(-x);
        return 1.0 / (1.0 + z);
    } else {
        const double z = exp(x);
        return z / (1.0 + z);
    }
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    enum {
        GROUPS = 8,
        SELECTED_GROUPS = 4,
        GROUP_TOP = 2
    };
    const double route_scale = 2.5;

    const float *logits = (const float *)inputs[0].data;
    const float *bias = (const float *)inputs[1].data;
    int32_t *out_indices = (int32_t *)outputs[0].data;
    float *out_weights = (float *)outputs[1].data;

    const size_t tokens = (size_t)inputs[0].shape[0];
    const size_t experts = (size_t)inputs[0].shape[1];
    const size_t top_k = (size_t)outputs[0].shape[1];

    if (experts == 0 || experts % GROUPS != 0 || top_k > experts) {
        return;
    }

    const size_t group_size = experts / GROUPS;
    if (group_size < GROUP_TOP || SELECTED_GROUPS > GROUPS) {
        return;
    }

    double *scores = (double *)malloc(experts * sizeof(*scores));
    double *biased = (double *)malloc(experts * sizeof(*biased));
    unsigned char *expert_used =
        (unsigned char *)malloc(experts * sizeof(*expert_used));

    if (scores == NULL || biased == NULL || expert_used == NULL) {
        free(scores);
        free(biased);
        free(expert_used);
        return;
    }

    for (size_t t = 0; t < tokens; ++t) {
        double group_scores[GROUPS];
        unsigned char group_selected[GROUPS];
        const size_t row = t * experts;

        for (size_t e = 0; e < experts; ++e) {
            scores[e] = sigmoid_fp64((double)logits[row + e]);
            biased[e] = scores[e] + (double)bias[e];
            expert_used[e] = 0;
        }

        for (size_t g = 0; g < GROUPS; ++g) {
            double largest = -INFINITY;
            double second = -INFINITY;
            const size_t begin = g * group_size;
            const size_t end = begin + group_size;

            for (size_t e = begin; e < end; ++e) {
                const double value = biased[e];
                if (value > largest) {
                    second = largest;
                    largest = value;
                } else if (value > second) {
                    second = value;
                }
            }
            group_scores[g] = largest + second;
            group_selected[g] = 0;
        }

        for (size_t s = 0; s < SELECTED_GROUPS; ++s) {
            size_t best_group = GROUPS;
            double best_score = 0.0;

            for (size_t g = 0; g < GROUPS; ++g) {
                if (group_selected[g]) {
                    continue;
                }
                if (best_group == GROUPS ||
                    group_scores[g] > best_score) {
                    best_group = g;
                    best_score = group_scores[g];
                }
            }
            group_selected[best_group] = 1;
        }

        double weight_sum = 0.0;
        for (size_t k = 0; k < top_k; ++k) {
            size_t best_expert = experts;
            double best_score = 0.0;

            for (size_t e = 0; e < experts; ++e) {
                const size_t g = e / group_size;
                if (!group_selected[g] || expert_used[e]) {
                    continue;
                }
                /* Ascending traversal plus strict comparison preserves the
                   lowest expert index when biased scores are equal. */
                if (best_expert == experts || biased[e] > best_score) {
                    best_expert = e;
                    best_score = biased[e];
                }
            }

            expert_used[best_expert] = 1;
            out_indices[t * top_k + k] = (int32_t)best_expert;
            weight_sum += scores[best_expert];
        }

        if (weight_sum != 0.0) {
            for (size_t k = 0; k < top_k; ++k) {
                const size_t e =
                    (size_t)out_indices[t * top_k + k];
                const double weight =
                    (scores[e] / weight_sum) * route_scale;
                out_weights[t * top_k + k] = (float)weight;
            }
        } else {
            for (size_t k = 0; k < top_k; ++k) {
                out_weights[t * top_k + k] = 0.0f;
            }
        }
    }

    free(scores);
    free(biased);
    free(expert_used);
}
