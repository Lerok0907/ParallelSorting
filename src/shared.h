#ifndef SORT_SHARED_H
#define SORT_SHARED_H
#include "common.h"

typedef struct {
    int n, p, s, *a, *tmp;
    int *starts, *counts, *out, *runs;
    uint64_t *samples, *cuts;
} Sort;

static void sort_block(Sort *v, int id) {
    int lo = boundary(v->n, v->p, id);
    int m = boundary(v->n, v->p, id+1) - lo;
    merge_sort(v->a+lo, v->tmp+lo, m);
    if (v->p > 1) sample(v->a+lo, m, lo, v->s, v->samples + id*v->s);
}

static void divide_block(Sort *v, int id) {
    int lo = boundary(v->n, v->p, id);
    int m = boundary(v->n, v->p, id+1) - lo;
    partition(v->a+lo, m, lo, v->p, v->cuts, v->starts+id*v->p, v->counts+id*v->p);
}

// Сумма длин префиксов из всех блоков даёт смещение диапазона id.
static void copy_bucket(Sort *v, int id) {
    int p = v->p;
    int *runs = v->runs + id*(p+1);
    int offset = 0;
    for (int j = 0; j < p; ++j) offset += v->starts[j*p+id];
    v->out[id] = offset;
    runs[0] = 0;
    for (int j = 0; j < p; ++j) {
        int from = boundary(v->n, p, j) + v->starts[j*p+id];
        int count = v->counts[j*p+id];
        memcpy(v->tmp + offset + runs[j], v->a+from, (size_t)count*sizeof(int));
        runs[j+1] = runs[j] + count;
    }
}

static void finish_bucket(Sort *v, int id) {
    int off = v->out[id];
    merge_runs(v->tmp+off, v->a+off, v->runs+id*(v->p+1), v->p);
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9*t.tv_nsec;
}

static int run_threads(Sort *v);

static int thread_main(int argc, char **argv, const char *name) {
    int input = argc == 4 && !strcmp(argv[3], "--stdin");
    if (argc != 3 && !input) {
        fprintf(stderr, "Usage: %s N P [--stdin]\n", argv[0]);
        return 1;
    }
    int n = number(argv[1], 0, INT_MAX), p = number(argv[2], 1, 512);
    Sort v = {.n=n, .p=p, .s=sample_size(n, p)};
    v.a = array(n, sizeof(int));
    v.tmp = array(n, sizeof(int));
    v.starts = array(p*p, sizeof(int));
    v.counts = array(p*p, sizeof(int));
    v.out = array(p, sizeof(int));
    v.runs = array(p*(p+1), sizeof(int));
    v.samples = array(p*v.s, sizeof(uint64_t));
    v.cuts = array(p, sizeof(uint64_t));
    if (input) {
        if (!read_data(v.a, n)) { fprintf(stderr, "Invalid int32 input\n"); return 1; }
    } else for (int i = 0; i < n; ++i) v.a[i] = value_at(i);
    Fingerprint before = fingerprint(v.a, n);
    double start = now();
    int actual = run_threads(&v);
    double elapsed = now() - start;
    int *result = v.a;
    if (p > 1) {
        result = v.tmp;
        for (int step = 1; step < p; step *= 2) result = result == v.tmp ? v.a : v.tmp;
    }
    int ok = actual == p && check(result, n, before);
    printf("RESULT {\"impl\":\"%s\",\"n\":%d,\"p\":%d,\"nodes\":1,"
           "\"total_s\":%.9f,\"ok\":%d}\n", name, n, actual, elapsed, ok);
    if (input && ok) dump(result, n);
    free(v.a); free(v.tmp); free(v.starts); free(v.counts); free(v.out);
    free(v.runs); free(v.samples); free(v.cuts);
    return ok ? 0 : 2;
}
#endif
