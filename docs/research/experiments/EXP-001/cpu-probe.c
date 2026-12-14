#define _GNU_SOURCE
#include <errno.h>
#include <inttypes.h>
#include <omp.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

static void *allocate(size_t bytes) {
    void *p = NULL;
    if (posix_memalign(&p, 4096, bytes) != 0) {
        fprintf(stderr, "cannot allocate %zu bytes\n", bytes);
        exit(1);
    }
    return p;
}

static uint64_t next_random(uint64_t *state) {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    return *state;
}

// Each record occupies one cache line. The shuffled links form one cycle.
static void latency(size_t bytes) {
    size_t count = bytes / 64;
    uint32_t *links = allocate(bytes);
    uint32_t *order = allocate(count * sizeof(*order));
    uint64_t random = 0xcab29ea51;
    for (size_t i = 0; i < count; ++i) order[i] = (uint32_t)i;
    for (size_t i = count - 1; i > 0; --i) {
        size_t j = next_random(&random) % (i + 1);
        uint32_t a = order[i];
        order[i] = order[j];
        order[j] = a;
    }
    for (size_t i = 0; i < count; ++i) {
        links[16 * order[i]] = order[(i + 1) % count];
    }
    uint32_t p = order[0];
    for (size_t i = 0; i < count; ++i) p = links[16 * p];
    const size_t step = 65536;
    size_t accesses = 0;
    int cpu_start = sched_getcpu();
    double start = now(), elapsed;
    do {
        for (size_t i = 0; i < step; ++i) p = links[16 * p];
        accesses += step;
        elapsed = now() - start;
    } while (elapsed < 0.09);
    printf("{\"test\":\"latency\",\"bytes\":%zu,\"accesses\":%zu,"
           "\"ns_per_access\":%.4f,\"seconds\":%.6f,\"cpu_start\":%d,"
           "\"cpu_end\":%d,\"checksum\":%" PRIu32 "}\n",
           bytes, accesses, elapsed * 1e9 / accesses, elapsed, cpu_start, sched_getcpu(), p);
    free(order);
    free(links);
}

static void bandwidth(const char *mode, size_t bytes, double minimum) {
    enum { READ, COPY, TRIAD } test;
    if (!strcmp(mode, "read")) test = READ;
    else if (!strcmp(mode, "copy")) test = COPY;
    else if (!strcmp(mode, "triad")) test = TRIAD;
    else exit(2);
    const size_t length = bytes / sizeof(uint64_t);
    uint64_t *a = allocate(bytes);
    uint64_t *b = test == READ ? NULL : allocate(bytes);
    uint64_t *c = test == TRIAD ? allocate(bytes) : NULL;
    uint64_t checksum = 0, observed = 0;
    double start = 0.0, elapsed = 0.0;
    size_t passes = 0;
    int active = 1, threads = 0;

    #pragma omp parallel reduction(+:checksum) reduction(|:observed)
    {
        size_t worker = (size_t)omp_get_thread_num();
        size_t workers = (size_t)omp_get_num_threads();
        size_t first = (length * worker / workers) & ~(size_t)7;
        size_t end = worker + 1 == workers ? length : (length * (worker + 1) / workers) & ~(size_t)7;
        int cpu = sched_getcpu();
        if (cpu >= 0 && cpu < 64) observed |= UINT64_C(1) << cpu;
        for (size_t i = first; i < end; ++i) {
            a[i] = (uint64_t)i + 1;
            if (b) b[i] = 0;
            if (c) c[i] = (uint64_t)i + 3;
        }
        #pragma omp barrier
        #pragma omp single
        {
            start = now();
            threads = omp_get_num_threads();
        }
        while (active) {
            if (test == READ) {
                uint64_t sum = 0;
                for (size_t i = first; i < end; ++i) sum += a[i];
                checksum += sum;
            } else if (test == COPY) {
                memcpy(b + first, a + first, (end - first) * sizeof(*b));
            } else {
                for (size_t i = first; i < end; ++i) b[i] = a[i] + 3 * c[i];
            }
            // Keep every memory scan and store in successive passes.
            __asm__ volatile("" ::: "memory");
            #pragma omp barrier
            #pragma omp single
            {
                ++passes;
                elapsed = now() - start;
                active = elapsed < minimum;
            }
        }
        if (b && first < end) checksum += b[first] + b[end - 1];
        cpu = sched_getcpu();
        if (cpu >= 0 && cpu < 64) observed |= UINT64_C(1) << cpu;
    }
    unsigned arrays = (unsigned)test + 1;
    double bandwidth = (double)bytes * arrays * passes / elapsed / 1e9;
    printf("{\"test\":\"%s\",\"array_bytes\":%zu,\"passes\":%zu,"
           "\"gb_s\":%.4f,\"seconds\":%.6f,\"threads\":%d,"
           "\"active_cpu_bits\":%" PRIu64 ",\"checksum\":%" PRIu64 "}\n",
           mode, bytes, passes, bandwidth, elapsed, threads, observed, checksum);
    if (test == READ && checksum != (uint64_t)length * (length + 1) / 2 * passes) {
        fprintf(stderr, "read checksum mismatch\n");
        exit(1);
    }
    free(c);
    free(b);
    free(a);
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    size_t kib = (size_t)strtoul(argv[2], NULL, 10);
    if (kib < 4 || kib > 128 * 1024) return 2;
    if (!strcmp(argv[1], "latency")) {
        latency(kib * 1024);
    } else {
        double seconds = argc == 4 ? strtod(argv[3], NULL) : 0.7;
        if (seconds < 0.05 || seconds > 10) return 2;
        bandwidth(argv[1], kib * 1024, seconds);
    }
    return 0;
}
