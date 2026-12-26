#include "amebench_abi.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static float sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    {
        float e = expf(x);
        return e / (1.0f + e);
    }
}

static void scalar_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    const float *logits = (const float *)inputs[0].data;
    const float *bias = (const float *)inputs[1].data;
    int32_t *indices = (int32_t *)outputs[0].data;
    float *weights = (float *)outputs[1].data;
    uint64_t tokens = inputs[0].shape[0], experts = inputs[0].shape[1];
    uint64_t group_size = experts / 8;
    float *original = (float *)malloc((size_t)experts * sizeof(float));
    float *biased = (float *)malloc((size_t)experts * sizeof(float));
    uint64_t token;
    if (!original || !biased) {
        free(original);
        free(biased);
        return;
    }
    for (token = 0; token < tokens; ++token) {
        float group_scores[8];
        int selected_groups[8] = {0};
        int selected_experts[8] = {0};
        uint64_t expert, group, step;
        float weight_sum = 0.0f;
        for (expert = 0; expert < experts; ++expert) {
            original[expert] = sigmoid(logits[token * experts + expert]);
            biased[expert] = original[expert] + bias[expert];
        }
        for (group = 0; group < 8; ++group) {
            uint64_t first = group * group_size, second = first + 1;
            uint64_t member;
            if (biased[second] > biased[first]) {
                uint64_t swap = first;
                first = second;
                second = swap;
            }
            for (member = group * group_size + 2; member < (group + 1) * group_size; ++member) {
                if (biased[member] > biased[first]) {
                    second = first;
                    first = member;
                } else if (biased[member] > biased[second]) {
                    second = member;
                }
            }
            group_scores[group] = biased[first] + biased[second];
        }
        for (step = 0; step < 4; ++step) {
            uint64_t best = 8;
            for (group = 0; group < 8; ++group) {
                if (!selected_groups[group] &&
                    (best == 8 || group_scores[group] > group_scores[best])) best = group;
            }
            selected_groups[best] = 1;
        }
        for (step = 0; step < 8; ++step) {
            uint64_t best = experts;
            for (expert = 0; expert < experts; ++expert) {
                int already_selected = 0;
                uint64_t prior;
                for (prior = 0; prior < step; ++prior) {
                    if (selected_experts[prior] == (int)expert) already_selected = 1;
                }
                if (!already_selected && selected_groups[expert / group_size] &&
                    (best == experts || biased[expert] > biased[best])) best = expert;
            }
            selected_experts[step] = (int)best;
            indices[token * 8 + step] = (int32_t)best;
            weight_sum += original[best];
        }
        for (step = 0; step < 8; ++step) {
            float value = original[selected_experts[step]];
            weights[token * 8 + step] = weight_sum == 0.0f ? 0.0f : value / weight_sum * 2.5f;
        }
    }
    free(original);
    free(biased);
}

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    scalar_kernel(inputs, outputs);
}

void amebench_baseline(const AmebenchTensor *inputs, AmebenchTensor *outputs) {
    scalar_kernel(inputs, outputs);
}
