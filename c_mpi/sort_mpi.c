// Параллельная сортировка слиянием: C + MPI
// Сборка:  mpicc -std=c99 -O3 sort_mpi.c -o sort_mpi
// Запуск:  mpirun -n <P> ./sort_mpi <N>
//
// Схема:
//   1. процесс 0 генерирует массив из N элементов;
//   2. MPI_Scatterv раздаёт процессам почти равные блоки (N не обязано делиться на P);
//   3. каждый процесс сортирует свой блок последовательной сортировкой слиянием;
//   4. древовидное слияние за ceil(log2 P) раундов: на шаге step процессы с
//      rank % (2*step) == step отправляют свои данные процессу rank - step,
//      а тот сливает их со своими. Итог оказывается на процессе 0.

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define INSERTION_THRESHOLD 32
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

static void merge_sort(int *a, int *tmp, int n) {
    if (n <= INSERTION_THRESHOLD) { insertion_sort(a, n); return; }
    int mid = n / 2;
    merge_sort(a, tmp, mid);
    merge_sort(a + mid, tmp + mid, n - mid);
    merge(a, mid, a + mid, n - mid, tmp);
    memcpy(a, tmp, (size_t)n * sizeof(int));
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int N = (argc > 1) ? atoi(argv[1]) : 50000000;
    if (N < size) {
        if (rank == 0) fprintf(stderr, "Нужно N >= числа процессов\n");
        MPI_Finalize();
        return 1;
    }

    // размеры и смещения блоков (остаток раздаётся первым процессам)
    int *counts = (int *)malloc(size * sizeof(int));
    int *displs = (int *)malloc(size * sizeof(int));
    for (int i = 0, d = 0; i < size; i++) {
        counts[i] = N / size + (i < N % size ? 1 : 0);
        displs[i] = d;
        d += counts[i];
    }

    int *data = NULL;                    // полный массив - только у процесса 0
    unsigned long long checksum = 0;
    if (rank == 0) {
        data = (int *)malloc((size_t)N * sizeof(int));
        rng_state = SEED;
        for (int i = 0; i < N; i++) { data[i] = (int)next_rand(); checksum += (unsigned)data[i]; }
    }

    int cur_len = counts[rank];
    int *cur = (int *)malloc((size_t)cur_len * sizeof(int));

    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    // 1) раздача данных
    MPI_Scatterv(data, counts, displs, MPI_INT, cur, cur_len, MPI_INT, 0, MPI_COMM_WORLD);
    double t_scatter = MPI_Wtime();

    // 2) локальная сортировка
    int *tmp = (int *)malloc((size_t)cur_len * sizeof(int));
    merge_sort(cur, tmp, cur_len);
    free(tmp);
    double t_sorted = MPI_Wtime();

    // 3) древовидное слияние
    for (int step = 1; step < size; step <<= 1) {
        if (rank % (2 * step) == 0) {
            int partner = rank + step;
            if (partner < size) {
                // партнёр накопил данные процессов partner .. min(partner+step, size)-1
                int last = (partner + step < size) ? partner + step : size;
                int plen = 0;
                for (int i = partner; i < last; i++) plen += counts[i];

                int *incoming = (int *)malloc((size_t)plen * sizeof(int));
                MPI_Recv(incoming, plen, MPI_INT, partner, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

                int *merged = (int *)malloc((size_t)(cur_len + plen) * sizeof(int));
                merge(cur, cur_len, incoming, plen, merged);
                free(cur);
                free(incoming);
                cur = merged;
                cur_len += plen;
            }
        } else {                          // rank % (2*step) == step: отдаём данные и выходим
            MPI_Send(cur, cur_len, MPI_INT, rank - step, 0, MPI_COMM_WORLD);
            break;
        }
    }
    double t_end = MPI_Wtime();

    // максимальное время локальной сортировки среди процессов
    double local_sort = t_sorted - t_scatter, max_sort = 0.0;
    MPI_Reduce(&local_sort, &max_sort, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        // проверка корректности: упорядоченность и сохранение суммы элементов
        int ok = (cur_len == N);
        unsigned long long check2 = 0;
        for (int i = 0; ok && i < N; i++) {
            check2 += (unsigned)cur[i];
            if (i > 0 && cur[i - 1] > cur[i]) ok = 0;
        }
        if (check2 != checksum) ok = 0;

        printf("--- C (MPI), сортировка слиянием ---\n");
        printf("N = %d, процессов: %d\n", N, size);
        printf("Корректность: %s\n", ok ? "OK" : "ОШИБКА");
        printf("Раздача данных: %.4f с\n", t_scatter - t_start);
        printf("Локальная сортировка (max): %.4f с\n", max_sort);
        printf("Время выполнения: %.4f с\n", t_end - t_start);
    }

    free(cur);
    free(data);
    free(counts);
    free(displs);
    MPI_Finalize();
    return 0;
}
