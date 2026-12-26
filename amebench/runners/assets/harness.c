#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "amebench_abi.h"

#define MAGIC "AMEBEN01"
#define MAGIC_SIZE 8

void amebench_baseline(const AmebenchTensor *inputs, AmebenchTensor *outputs) __attribute__((weak));

static uint64_t parse_positive(const char *text, const char *name);

typedef struct {
    uint64_t cycles;
    uint64_t instret;
} Measurement;

static uint64_t read_cycles(void) {
    uint64_t value;
    __asm__ volatile("rdcycle %0" : "=r"(value));
    return value;
}

static uint64_t read_instret(void) {
    uint64_t value;
    __asm__ volatile("rdinstret %0" : "=r"(value));
    return value;
}

static int read_exact(FILE *file, void *buffer, size_t size) {
    if (size == 0) return 1;
    if (fread(buffer, 1, size, file) != size) {
        fprintf(stderr, "short or unreadable input file\n");
        return 0;
    }
    return 1;
}

static int load_tensors(
    const char *path,
    AmebenchTensor **inputs_out,
    AmebenchTensor **outputs_out,
    uint32_t *input_count_out,
    uint32_t *output_count_out
) {
    FILE *file = fopen(path, "rb");
    char magic[MAGIC_SIZE];
    uint32_t counts[2];
    AmebenchTensor *tensors = NULL;
    uint32_t input_count, output_count, total = 0, index;
    int ok = 0;

    if (!file) {
        fprintf(stderr, "cannot open input %s: %s\n", path, strerror(errno));
        return 0;
    }
    if (!read_exact(file, magic, MAGIC_SIZE) || memcmp(magic, MAGIC, MAGIC_SIZE) != 0 ||
        !read_exact(file, counts, sizeof(counts))) {
        fprintf(stderr, "invalid amebench input header\n");
        goto done;
    }
    input_count = counts[0];
    output_count = counts[1];
    total = input_count + output_count;
    if (input_count == 0 || output_count == 0 || total < input_count) {
        fprintf(stderr, "invalid tensor counts\n");
        goto done;
    }
    tensors = calloc(total, sizeof(*tensors));
    if (!tensors) goto done;

    for (index = 0; index < total; ++index) {
        uint64_t descriptor[3];
        uint64_t dimension;
        if (!read_exact(file, descriptor, sizeof(descriptor))) goto done;
        tensors[index].ndim = descriptor[0];
        tensors[index].size = descriptor[1];
        tensors[index].itemsize = descriptor[2];
        if (tensors[index].itemsize == 0 ||
            (tensors[index].size != 0 && tensors[index].itemsize > SIZE_MAX / tensors[index].size)) {
            fprintf(stderr, "invalid tensor size\n");
            goto done;
        }
        if (tensors[index].ndim > 0) {
            if (tensors[index].ndim > SIZE_MAX / sizeof(uint64_t)) goto done;
            tensors[index].shape = calloc(tensors[index].ndim, sizeof(uint64_t));
            if (!tensors[index].shape) goto done;
            for (dimension = 0; dimension < tensors[index].ndim; ++dimension) {
                if (!read_exact(file, &tensors[index].shape[dimension], sizeof(uint64_t))) goto done;
            }
        }
        tensors[index].data = calloc(tensors[index].size ? tensors[index].size : 1, tensors[index].itemsize);
        if (!tensors[index].data) goto done;
    }
    for (index = 0; index < input_count; ++index) {
        if (!read_exact(file, tensors[index].data, tensors[index].size * tensors[index].itemsize)) goto done;
    }
    *inputs_out = tensors;
    *outputs_out = tensors + input_count;
    *input_count_out = input_count;
    *output_count_out = output_count;
    tensors = NULL;
    ok = 1;

done:
    if (tensors) {
        for (index = 0; index < total; ++index) {
            free(tensors[index].shape);
            free(tensors[index].data);
        }
        free(tensors);
    }
    fclose(file);
    return ok;
}

static int write_outputs(const char *path, AmebenchTensor *outputs, uint32_t count) {
    FILE *file = fopen(path, "wb");
    uint32_t index;
    int ok = 1;
    if (!file) {
        fprintf(stderr, "cannot open output %s: %s\n", path, strerror(errno));
        return 0;
    }
    for (index = 0; index < count; ++index) {
        size_t size = outputs[index].size * outputs[index].itemsize;
        if (size && fwrite(outputs[index].data, 1, size, file) != size) {
            fprintf(stderr, "failed to write output\n");
            ok = 0;
            break;
        }
    }
    if (fclose(file) != 0) ok = 0;
    return ok;
}

static Measurement measure(
    void (*function)(const AmebenchTensor *, AmebenchTensor *),
    const AmebenchTensor *inputs,
    AmebenchTensor *outputs,
    uint64_t iterations,
    uint64_t repeats
) {
    Measurement best = {UINT64_MAX, 0};
    uint64_t repeat, iteration;
    function(inputs, outputs); /* Warm up instruction/data paths. */
    for (repeat = 0; repeat < repeats; ++repeat) {
        uint64_t start_cycles, start_instret, cycles, instret;
        __asm__ volatile("fence" ::: "memory");
        start_instret = read_instret();
        start_cycles = read_cycles();
        for (iteration = 0; iteration < iterations; ++iteration) function(inputs, outputs);
        __asm__ volatile("fence" ::: "memory");
        cycles = (read_cycles() - start_cycles + iterations / 2) / iterations;
        instret = (read_instret() - start_instret + iterations / 2) / iterations;
        if (cycles < best.cycles) {
            best.cycles = cycles;
            best.instret = instret;
        }
    }
    return best;
}

static uint64_t measure_once(
    void (*function)(const AmebenchTensor *, AmebenchTensor *),
    const AmebenchTensor *inputs,
    AmebenchTensor *outputs,
    uint64_t inner_calls,
    uint64_t *instret_out
) {
    uint64_t start_cycles, start_instret, end_cycles, end_instret, iteration;
    __asm__ volatile("fence" ::: "memory");
    start_cycles = read_cycles();
    start_instret = read_instret();
    for (iteration = 0; iteration < inner_calls; ++iteration) function(inputs, outputs);
    __asm__ volatile("fence" ::: "memory");
    end_cycles = read_cycles();
    end_instret = read_instret();
    *instret_out = end_instret - start_instret;
    return end_cycles - start_cycles;
}

static void print_u64_array(const char *name, const uint64_t *values, uint64_t count) {
    uint64_t index;
    printf("\"%s\":[", name);
    for (index = 0; index < count; ++index) {
        if (index) putchar(',');
        printf("%" PRIu64, values[index]);
    }
    putchar(']');
}

/*
 * m3_perf_v1 harness mode:
 *   harness perf INPUT OUTPUT WARMUP PAIRS INNER_CALLS WITH_BASELINE
 *
 * Warmup runs are untimed. Then PAIRS interleaved pairs are measured; even
 * pair indices run candidate then baseline, odd pair indices run baseline
 * then candidate. The first pair is discarded and the remaining PAIRS-1
 * samples are emitted raw so the Python side can compute medians and noise.
 * A separate process invocation is used for each process-level repeat.
 */
static int run_perf(int argc, char **argv) {
    AmebenchTensor *inputs = NULL, *outputs = NULL;
    uint32_t input_count = 0, output_count = 0, index;
    uint64_t warmup, pairs, inner_calls, kept, pair, warmup_index;
    uint64_t *candidate_cycles = NULL, *baseline_cycles = NULL;
    uint64_t *candidate_instret = NULL, *baseline_instret = NULL;
    unsigned char *input_snapshot = NULL;
    size_t snapshot_size = 0, snapshot_offset = 0;
    int with_baseline, unchanged = 1;

    (void)argc;
    warmup = parse_positive(argv[4], "warmup");
    pairs = parse_positive(argv[5], "pairs");
    inner_calls = parse_positive(argv[6], "inner_calls");
    with_baseline = atoi(argv[7]);
    if (pairs < 2) {
        fprintf(stderr, "pairs must be at least 2 so the first pair can be discarded\n");
        return 2;
    }
    if (!with_baseline || !amebench_baseline) {
        fprintf(stderr, "perf mode requires a baseline (amebench_baseline)\n");
        return 1;
    }
    if (!load_tensors(argv[2], &inputs, &outputs, &input_count, &output_count)) return 1;

    for (index = 0; index < input_count; ++index) {
        size_t bytes = inputs[index].size * inputs[index].itemsize;
        if (bytes && SIZE_MAX - snapshot_size < bytes) {
            fprintf(stderr, "input snapshot size overflow\n");
            return 1;
        }
        snapshot_size += bytes;
    }
    input_snapshot = malloc(snapshot_size ? snapshot_size : 1);
    if (!input_snapshot) {
        fprintf(stderr, "cannot allocate input snapshot\n");
        return 1;
    }
    for (index = 0; index < input_count; ++index) {
        size_t bytes = inputs[index].size * inputs[index].itemsize;
        if (bytes) memcpy(input_snapshot + snapshot_offset, inputs[index].data, bytes);
        snapshot_offset += bytes;
    }

    kept = pairs - 1;
    candidate_cycles = calloc(kept, sizeof(uint64_t));
    baseline_cycles = calloc(kept, sizeof(uint64_t));
    candidate_instret = calloc(kept, sizeof(uint64_t));
    baseline_instret = calloc(kept, sizeof(uint64_t));
    if (!candidate_cycles || !baseline_cycles || !candidate_instret || !baseline_instret) {
        fprintf(stderr, "cannot allocate measurement buffers\n");
        return 1;
    }

    for (warmup_index = 0; warmup_index < warmup; ++warmup_index) {
        amebench_kernel(inputs, outputs);
        amebench_baseline(inputs, outputs);
    }

    for (pair = 0; pair < pairs; ++pair) {
        uint64_t candidate_cycle, baseline_cycle, candidate_instruction, baseline_instruction;
        if (pair % 2 == 0) {
            candidate_cycle = measure_once(amebench_kernel, inputs, outputs, inner_calls, &candidate_instruction);
            baseline_cycle = measure_once(amebench_baseline, inputs, outputs, inner_calls, &baseline_instruction);
        } else {
            baseline_cycle = measure_once(amebench_baseline, inputs, outputs, inner_calls, &baseline_instruction);
            candidate_cycle = measure_once(amebench_kernel, inputs, outputs, inner_calls, &candidate_instruction);
        }
        if (pair == 0) continue; /* Discard the first pair. */
        candidate_cycles[pair - 1] = candidate_cycle;
        baseline_cycles[pair - 1] = baseline_cycle;
        candidate_instret[pair - 1] = candidate_instruction;
        baseline_instret[pair - 1] = baseline_instruction;
    }

    snapshot_offset = 0;
    for (index = 0; index < input_count; ++index) {
        size_t bytes = inputs[index].size * inputs[index].itemsize;
        if (bytes && memcmp(input_snapshot + snapshot_offset, inputs[index].data, bytes) != 0) unchanged = 0;
        snapshot_offset += bytes;
    }
    if (!unchanged) {
        fprintf(stderr, "kernel or baseline mutated input tensors\n");
        return 1;
    }

    /* Ensure OUTPUT holds candidate output regardless of which ran last. */
    amebench_kernel(inputs, outputs);
    if (!write_outputs(argv[3], outputs, output_count)) return 1;

    printf("{\"mode\":\"m3_perf_v1\",\"warmup\":%" PRIu64 ",\"pairs_total\":%" PRIu64
           ",\"pairs_discarded\":1,\"pairs_kept\":%" PRIu64 ",\"inner_calls\":%" PRIu64 ",",
           warmup, pairs, kept, inner_calls);
    print_u64_array("candidate_cycles", candidate_cycles, kept);
    putchar(',');
    print_u64_array("baseline_cycles", baseline_cycles, kept);
    putchar(',');
    print_u64_array("candidate_instret", candidate_instret, kept);
    putchar(',');
    print_u64_array("baseline_instret", baseline_instret, kept);
    printf("}\n");

    free(candidate_cycles);
    free(baseline_cycles);
    free(candidate_instret);
    free(baseline_instret);
    free(input_snapshot);
    for (index = 0; index < input_count + output_count; ++index) {
        free(inputs[index].shape);
        free(inputs[index].data);
    }
    free(inputs);
    return 0;
}

static uint64_t parse_positive(const char *text, const char *name) {
    char *end = NULL;
    unsigned long long value;
    errno = 0;
    value = strtoull(text, &end, 10);
    if (errno || !end || *end || value == 0) {
        fprintf(stderr, "%s must be a positive integer\n", name);
        exit(2);
    }
    return (uint64_t)value;
}

int main(int argc, char **argv) {
    AmebenchTensor *inputs = NULL, *outputs = NULL;
    uint32_t input_count = 0, output_count = 0, index;
    uint64_t iterations, repeats;
    Measurement kernel, baseline = {0, 0};
    int with_baseline;

    if (argc == 8 && strcmp(argv[1], "perf") == 0) return run_perf(argc, argv);
    if (argc != 6) {
        fprintf(stderr, "usage: harness INPUT OUTPUT ITERATIONS REPEATS WITH_BASELINE\n");
        fprintf(stderr, "       harness perf INPUT OUTPUT WARMUP PAIRS INNER_CALLS WITH_BASELINE\n");
        return 2;
    }
    iterations = parse_positive(argv[3], "iterations");
    repeats = parse_positive(argv[4], "repeats");
    with_baseline = atoi(argv[5]);
    if (!load_tensors(argv[1], &inputs, &outputs, &input_count, &output_count)) return 1;
    if (with_baseline && !amebench_baseline) {
        fprintf(stderr, "baseline requested but amebench_baseline is not defined\n");
        return 1;
    }

    kernel = measure(amebench_kernel, inputs, outputs, iterations, repeats);
    if (!write_outputs(argv[2], outputs, output_count)) return 1;
    if (with_baseline) baseline = measure(amebench_baseline, inputs, outputs, iterations, repeats);

    printf("{\"cycles\":%" PRIu64 ",\"instret\":%" PRIu64, kernel.cycles, kernel.instret);
    if (with_baseline) {
        printf(",\"baseline_cycles\":%" PRIu64 ",\"baseline_instret\":%" PRIu64,
               baseline.cycles, baseline.instret);
    } else {
        printf(",\"baseline_cycles\":null,\"baseline_instret\":null");
    }
    printf("}\n");

    for (index = 0; index < input_count + output_count; ++index) {
        free(inputs[index].shape);
        free(inputs[index].data);
    }
    free(inputs);
    return 0;
}
