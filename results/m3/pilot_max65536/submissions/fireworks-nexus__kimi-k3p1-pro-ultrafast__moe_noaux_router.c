#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#define ROUTER_GROUPS 8u
#define ROUTER_SELECTED_GROUPS 4u
#define ROUTER_GROUP_TOP 2u
#define ROUTER_ROUTE_SCALE 2.5

static double router_sigmoid(double x)
{
    if (x >= 0.0) {
        double z = exp(-x);
        return 1.0 / (1.0 + z);
    } else {
        double z = exp(x);
        return z / (1.0 + z);
    }
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs)
{
    const float *logits = (const float *)inputs[0].data;
    const float *bias = (const float *)inputs[1].data;
    int32_t *expert_indices = (int32_t *)outputs[0].data;
    float *expert_weights = (float *)outputs[1].data;

    const uint64_t n_tokens = inputs[0].shape[0];
    const uint64_t n_experts = inputs[0].shape[1];
    const uint64_t top_k = outputs[0].shape[1];
    const uint64_t group_size = n_experts / ROUTER_GROUPS;

    if (n_tokens == 0 || n_experts == 0 || top_k == 0)
        return;
    if (n_experts % ROUTER_GROUPS != 0 || group_size < ROUTER_GROUP_TOP)
        return;
    if (top_k > (uint64_t)ROUTER_SELECTED_GROUPS * group_size)
        return;

    double *scores = (double *)malloc((size_t)n_experts * sizeof(double));
    double *biased = (double *)malloc((size_t)n_experts * sizeof(double));
    unsigned char *used =
        (unsigned char *)malloc((size_t)n_experts * sizeof(unsigned char));

    if (scores == NULL || biased == NULL || used == NULL) {
        free(scores);
        free(biased);
        free(used);
        return;
    }

    for (uint64_t token = 0; token < n_tokens; ++token) {
        const float *token_logits = logits + token * n_experts;
        double group_scores[ROUTER_GROUPS];
        unsigned char group_selected[ROUTER_GROUPS];

        for (uint64_t expert = 0; expert < n_experts; ++expert) {
            double score = router_sigmoid((double)token_logits[expert]);
            scores[expert] = score;
            biased[expert] = score + (double)bias[expert];
            used[expert] = 0;
        }

        for (uint64_t group = 0; group < ROUTER_GROUPS; ++group) {
            const uint64_t base = group * group_size;
            uint64_t first = base;
            uint64_t second = base + 1;

            if (biased[second] > biased[first]) {
                uint64_t tmp = first;
                first = second;
                second = tmp;
            }

            for (uint64_t j = 2; j < group_size; ++j) {
                const uint64_t expert = base + j;
                if (biased[expert] > biased[first] ||
                    (biased[expert] == biased[first] && expert < first)) {
                    second = first;
                    first = expert;
                } else if (biased[expert] > biased[second] ||
                           (biased[expert] == biased[second] &&
                            expert < second)) {
                    second = expert;
                }
            }

            group_scores[group] = biased[first] + biased[second];
            group_selected[group] = 0;
        }

        for (uint64_t selected = 0; selected < ROUTER_SELECTED_GROUPS;
             ++selected) {
            uint64_t best_group = ROUTER_GROUPS;

            for (uint64_t group = 0; group < ROUTER_GROUPS; ++group) {
                if (group_selected[group])
                    continue;

                if (best_group == ROUTER_GROUPS ||
                    group_scores[group] > group_scores[best_group] ||
                    (group_scores[group] == group_scores[best_group] &&
                     group < best_group)) {
                    best_group = group;
                }
            }

            group_selected[best_group] = 1;
        }

        int32_t *token_indices = expert_indices + token * top_k;
        float *token_weights = expert_weights + token * top_k;
        double weight_sum = 0.0;

        for (uint64_t k = 0; k < top_k; ++k) {
            uint64_t best_expert = n_experts;

            for (uint64_t expert = 0; expert < n_experts; ++expert) {
                if (used[expert] ||
                    !group_selected[expert / group_size])
                    continue;

                if (best_expert == n_experts ||
                    biased[expert] > biased[best_expert] ||
                    (biased[expert] == biased[best_expert] &&
                     expert < best_expert)) {
                    best_expert = expert;
                }
            }

            used[best_expert] = 1;
            token_indices[k] = (int32_t)best_expert;
            weight_sum += scores[best_expert];
        }

        if (weight_sum != 0.0) {
            for (uint64_t k = 0; k < top_k; ++k) {
                const uint64_t expert = (uint64_t)token_indices[k];
                token_weights[k] = (float)(
                    scores[expert] / weight_sum * ROUTER_ROUTE_SCALE);
            }
        } else {
            for (uint64_t k = 0; k < top_k; ++k)
                token_weights[k] = 0.0f;
        }
    }

    free(scores);
    free(biased);
    free(used);
}
