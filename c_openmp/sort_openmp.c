// Параллельная сортировка слиянием: C + OpenMP (задачи)
// Сборка:  gcc -std=c99 -O3 -fopenmp sort_openmp.c -o sort_openmp
// Запуск:  ./sort_openmp <N> <число_потоков>
//
// Схема: рекурсивная сортировка слиянием; пока подмассив больше порога
// TASK_CUTOFF, две половины сортируются параллельно как OpenMP-задачи,
// затем taskwait и слияние. Для малых подмассивов - последовательная сортировка.

#define _POSIX_C_SOURCE 200112L
#define _GNU_SOURCE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <omp.h>

#define INSERTION_THRESHOLD 32
#define TASK_CUTOFF (1 << 16)    // ниже этого размера задачи не создаются
#define SEED 12345ULL

static uint64_t rng_state;
static inline uint32_t next_rand(void) {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return (uint32_t)((rng_state * 2685821657736338717ULL) >> 33) % 1000000000u;
}

static void insertion_sort(int *a, int n) {
    for (int i = 1; i < n; i++) {
        int v = a[i], j = i - 1;
        while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; j--; }
        a[j + 1] = v;
    }
}

static void merge(const int *a, int na, const int *b, int nb, int *out) {
    int i = 0, j = 0, k = 0;
    while (i < na && j < nb) out[k++] = (a[i] <= b[j]) ? a[i++] : b[j++];
    while (i < na) out[k++] = a[i++];
    while (j < nb) out[k++] = b[j++];
}

// сортирует a[0..n), tmp - буфер того же размера
static void merge_sort(int *a, int *tmp, int n) {
    if (n <= INSERTION_THRESHOLD) { insertion_sort(a, n); return; }
    int mid = n / 2;

    if (n > TASK_CUTOFF) {
        #pragma omp task shared(a, tmp) firstprivate(mid, n)
        merge_sort(a, tmp, mid);
        #pragma omp task shared(a, tmp) firstprivate(mid, n)
        merge_sort(a + mid, tmp + mid, n - mid);
        #pragma omp taskwait
    } else {
        merge_sort(a, tmp, mid);
        merge_sort(a + mid, tmp + mid, n - mid);
    }

    merge(a, mid, a + mid, n - mid, tmp);
    memcpy(a, tmp, (size_t)n * sizeof(int));
}

int main(int argc, char **argv) {
    int N = (argc > 1) ? atoi(argv[1]) : 50000000;
    int P = (argc > 2) ? atoi(argv[2]) : 1;
    if (N < 1 || P < 1) {
        fprintf(stderr, "Использование: %s <N> <потоков>\n", argv[0]);
        return 1;
    }
    omp_set_num_threads(P);

    int *a = (int *)malloc((size_t)N * sizeof(int));
    int *tmp = (int *)malloc((size_t)N * sizeof(int));
    if (!a || !tmp) { fprintf(stderr, "Не хватает памяти\n"); return 1; }

    rng_state = SEED;
    unsigned long long checksum = 0;
    for (int i = 0; i < N; i++) { a[i] = (int)next_rand(); checksum += (unsigned)a[i]; }

    double t0 = omp_get_wtime();
    #pragma omp parallel
    {
        #pragma omp single
        merge_sort(a, tmp, N);
    }
    double t1 = omp_get_wtime();

    int ok = 1;
    unsigned long long check2 = 0;
    for (int i = 0; i < N; i++) {
        check2 += (unsigned)a[i];
        if (i > 0 && a[i - 1] > a[i]) ok = 0;
    }
    if (check2 != checksum) ok = 0;

    printf("--- C (OpenMP), сортировка слиянием (%d потоков) ---\n", P);
    printf("N = %d\n", N);
    printf("Корректность: %s\n", ok ? "OK" : "ОШИБКА");
    printf("Время выполнения: %.4f с\n", t1 - t0);

    free(a);
    free(tmp);
    return ok ? 0 : 2;
}
