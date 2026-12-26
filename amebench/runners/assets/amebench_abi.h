#ifndef AMEBENCH_ABI_H
#define AMEBENCH_ABI_H

#include <stdint.h>

/*
 * Stable C ABI for benchmark submissions. Arrays are contiguous and use the
 * dtype declared by the task YAML. bfloat16 is represented by quantized values
 * in float32 containers, matching the Python oracle. Inputs must not be mutated.
 */
typedef struct {
    void *data;
    uint64_t ndim;
    uint64_t size;      /* Number of elements, not bytes. */
    uint64_t itemsize;  /* Bytes per element. */
    uint64_t *shape;
} AmebenchTensor;

void amebench_kernel(const AmebenchTensor *inputs, AmebenchTensor *outputs);

/* Optional separate baseline source file may define this function. */
void amebench_baseline(const AmebenchTensor *inputs, AmebenchTensor *outputs);

#endif
