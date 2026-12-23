#ifndef SORT_COMMON_H
#define SORT_COMMON_H

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

_Static_assert(INT_MAX == INT32_MAX && INT_MIN == INT32_MIN, "32-bit int required");

static inline int number(const char *s, int low, int high) {
    char *end;
    errno = 0;
    long x = strtol(s, &end, 10);
    if (!*s || *end || errno || x < low || x > high) {
        fprintf(stderr, "Expected integer in [%d, %d], got '%s'\n", low, high, s);
        exit(1);
    }
    return (int)x;
}

static inline void *array(size_t n, size_t width) {
    // Ненулевой адрес нужен и для пустых сообщений MPI.
    void *ptr = calloc(n ? n : 1, width);
    if (!ptr) {
        perror("calloc");
#ifdef USE_MPI
        MPI_Abort(MPI_COMM_WORLD, 2);
#endif
        exit(2);
    }
    return ptr;
}

static inline int boundary(int n, int p, int i) {
    return (n / p) * i + (i < n % p ? i : n % p);
}

// Значение зависит только от глобального индекса. Блоки можно создавать независимо.
static inline int value_at(int i) {
    uint32_t x = (uint32_t)i + 12345u;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    x ^= x >> 16;
    return (int)(x & 0x3fffffffu) - 536870912;
}

static inline int read_data(int *a, int n) {
    char token[64];
    for (int i = 0; i < n; ++i) {
        if (scanf("%63s", token) != 1) return 0;
        char *end;
        errno = 0;
        long v = strtol(token, &end, 10);
        if (errno || *end || v < INT_MIN || v > INT_MAX) return 0;
        a[i] = (int)v;
    }
    return scanf("%63s", token) == EOF;
}

typedef struct { uint64_t sum, squares; } Fingerprint;

static inline Fingerprint fingerprint(const int *a, int n) {
    Fingerprint f = {0, 0};
    for (int i = 0; i < n; ++i) {
        uint64_t x = (uint32_t)a[i];
        f.sum += x;
        f.squares += x*x;
    }
    return f;
}

static inline int check(const int *a, int n, Fingerprint before) {
    for (int i = 1; i < n; ++i) if (a[i] < a[i-1]) return 0;
    Fingerprint after = fingerprint(a, n);
    return before.sum == after.sum && before.squares == after.squares;
}

static inline void dump(const int *a, int n) {
    printf("DATA");
    for (int i = 0; i < n; ++i) printf(" %d", a[i]);
    putchar('\n');
}

static inline void merge(const int *a, int m, const int *b, int n, int *out) {
    int i = 0, j = 0, k = 0;
    while (i < m && j < n) out[k++] = a[i] <= b[j] ? a[i++] : b[j++];
    if (i < m) memcpy(out + k, a + i, (size_t)(m-i)*sizeof(int));
    if (j < n) memcpy(out + k, b + j, (size_t)(n-j)*sizeof(int));
}

static inline void merge_sort(int *a, int *tmp, int n) {
    if (n <= 32) {
        for (int i = 1; i < n; ++i) {
            int v = a[i], j = i;
            while (j && a[j-1] > v) { a[j] = a[j-1]; --j; }
            a[j] = v;
        }
        return;
    }
    int m = n/2;
    merge_sort(a, tmp, m);
    merge_sort(a+m, tmp+m, n-m);
    if (a[m-1] <= a[m]) return;
    merge(a, m, a+m, n-m, tmp);
    memcpy(a, tmp, (size_t)n*sizeof(int));
}

// К равным значениям приписываем уникальную позицию после локальной сортировки.
// Для обмена передаём только int, полные ключи нужны лишь для образцов и поиска.
static inline uint64_t key(int value, int pos) {
    return ((uint64_t)((uint32_t)value ^ 0x80000000u) << 32) | (uint32_t)pos;
}

static inline int sample_size(int n, int p) {
    int block = n / p;
    return block < 1 ? 1 : (block < 4*p ? block : 4*p);
}

static inline void sample(const int *a, int m, int offset, int s, uint64_t *out) {
    for (int k = 0; k < s; ++k) {
        int i = (int)((2LL*k+1)*m / (2*s));
        out[k] = m ? key(a[i], offset+i) : UINT64_MAX;
    }
}

static inline int compare_keys(const void *x, const void *y) {
    uint64_t a = *(const uint64_t *)x, b = *(const uint64_t *)y;
    return (a > b) - (a < b);
}

static inline void splitters(uint64_t *samples, int n, int p, int s, uint64_t *cuts) {
    qsort(samples, (size_t)p*s, sizeof(uint64_t), compare_keys);
    int valid = (p < n ? p : n) * s;
    for (int k = 1; k < p; ++k)
        cuts[k-1] = samples[(int)((int64_t)k*valid/p)];
}

static inline void partition(const int *a, int m, int offset, int p,
                             const uint64_t *cuts, int *starts, int *counts) {
    int left = 0;
    for (int k = 0; k < p; ++k) {
        starts[k] = left;
        int right = m;
        if (k == p-1) left = m;
        while (left < right) {
            int mid = left + (right-left)/2;
            if (key(a[mid], offset+mid) < cuts[k]) left = mid+1;
            else right = mid;
        }
        counts[k] = left - starts[k];
    }
}

// off[0..p] содержит границы p отсортированных серий, включая конец.
// Для нечётного числа серий правая половина последней пары может быть пустой.
static inline int *merge_runs(int *a, int *tmp, const int *off, int p) {
    for (int step = 1; step < p; step *= 2) {
        for (int i = 0; i < p; i += 2*step) {
            int lo = off[i], mid = off[i+step < p ? i+step : p];
            int hi = off[i+2*step < p ? i+2*step : p];
            merge(a+lo, mid-lo, a+mid, hi-mid, tmp+lo);
        }
        int *swap = a; a = tmp; tmp = swap;
    }
    return a;
}
#endif
