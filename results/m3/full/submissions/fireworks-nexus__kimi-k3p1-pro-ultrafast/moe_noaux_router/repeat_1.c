#include "amebench_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#define MOE_GROUPS 8u
#define MOE_SELECTED_GROUPS 4u
#define MOE_GROUP_TOP 2u
#define MOE_ROUTE_SCALE 2.5

static double moe_sigmoid(double x)
{
    if (x >= 0.0) {
        return 1.0 / (1.0 + exp(-x));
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

    const size_t tokens = (size_t)inputs[0].shape[0];
    const size_t experts = (size_t)inputs[0].shape[1];
    const size_t top_k = (size_t)outputs[0].shape[1];
    const size_t group_size = experts / MOE_GROUPS;

    double *scores = (double *)malloc(experts * sizeof(double));
    double *biased = (double *)malloc(experts * sizeof(double));
    double *group_scores = (double *)malloc(MOE_GROUPS * sizeof(double));
    unsigned char *group_selected =
        (unsigned char *)malloc(MOE_GROUPS * sizeof(unsigned char));
    unsigned char *expert_selected =
        (unsigned char *)malloc(experts * sizeof(unsigned char));

    if (scores == NULL || biased == NULL || group_scores == NULL ||
        group_selected == NULL || expert_selected == NULL) {
        free(scores);
        free(biased);
        free(group_scores);
        free(group_selected);
        free(expert_selected);
        return;
    }

    for (size_t t = 0; t < tokens; ++t) {
        const float *row = logits + t * experts;

        for (size_t e = 0; e < experts; ++e) {
            scores[e] = moe_sigmoid((double)row[e]);
            biased[e] = scores[e] + (double)bias[e];
        }

        for (size_t g = 0; g < MOE_GROUPS; ++g) {
            const size_t begin = g * group_size;
            double largest = -INFINITY;
            double second = -INFINITY;

            for (size_t j = 0; j < group_size; ++j) {
                const double value = biased[begin + j];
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

        for (size_t s = 0; s < MOE_SELECTED_GROUPS; ++s) {
            size_t best = MOE_GROUPS;
            for (size_t g = 0; g < MOE_GROUPS; ++g) {
                if (group_selected[g]) {
                    continue;
                }
                if (best == MOE_GROUPS ||
                    group_scores[g] > group_scores[best] ||
                    (group_scores[g] == group_scores[best] && g < best)) {
                    best = g;
                }
            }
            group_selected[best] = 1;
        }

        for (size_t e = 0; e < experts; ++e) {
            expert_selected[e] = 0;
        }

        double weight_sum = 0.0;
        for (size_t k = 0; k < top_k; ++k) {
            size_t best = experts;
            for (size_t e = 0; e < experts; ++e) {
                if (expert_selected[e] || !group_selected[e / group_size]) {
                    continue;
                }
                if (best == experts || biased[e] > biased[best] ||
                    (biased[e] == biased[best] && e < best)) {
                    best = e;
                }
            }

            expert_selected[best] = 1;
            expert_indices[t * top_k + k] = (int32_t)best;
            weight_sum += scores[best];
        }

        if (weight_sum == 0.0) {
            for (size_t k = 0; k < top_k; ++k) {
                expert_weights[t * top_k + k] = 0.0f;
            }
        } else {
            for (size_t k = 0; k < top_k; ++k) {
                const size_t e =
                    (size_t)expert_indices[t * top_k + k];
                expert_weights[t * top_k + k] =
                    (float)((scores[e] / weight_sum) * MOE_ROUTE_SCALE);
            }
        }
    }

    free(scores);
    free(biased);
    free(group_scores);
    free(group_selected);
    free(expert_selected);
}
