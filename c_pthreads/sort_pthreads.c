// Параллельная сортировка слиянием: C + POSIX threads
// Сборка:  gcc -std=c99 -O3 -pthread sort_pthreads.c -o sort_pthreads
// Запуск:  ./sort_pthreads <N> <число_потоков>
//
// Схема: массив делится на P блоков, каждый поток сортирует свой блок
// последовательной сортировкой слиянием, затем log2(P) раундов попарного
// слияния блоков (в каждом раунде слияния выполняют разные потоки).

#define _POSIX_C_SOURCE 200112L
#define _GNU_SOURCE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <pthread.h>
#include <time.h>

#define MAX_THREADS 512
#define INSERTION_THRESHOLD 32   
#define SEED 12345ULL

// генератор данных (xorshift64*, одинаковый для всех запусков)
static uint64_t rng_state;
static inline uint32_t next_rand(void) {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return (uint32_t)((rng_state * 2685821657736338717ULL) >> 33) % 1000000000u;
}

// последовательная сортировка слиянием 
static void insertion_sort(int *a, int n) {
    for (int i = 1; i < n; i++) {
        int v = a[i], j = i - 1;
        while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; j--; }
        a[j + 1] = v;
    }
}

// слияние двух отсортированных последовательностей a[0..na) и b[0..nb) в out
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
    merge_sort(a, tmp, mid);
    merge_sort(a + mid, tmp + mid, n - mid);
    merge(a, mid, a + mid, n - mid, tmp);
    memcpy(a, tmp, (size_t)n * sizeof(int));
}

// параллельная часть
static int N, P;
static int *buf[2];                       // два буфера: слияние идёт buf[s] -> buf[1-s]
static pthread_barrier_t barrier;

typedef struct { int id; } ThreadArg;

static void *worker(void *arg) {
    int id = ((ThreadArg *)arg)->id;

    // границы блоков: bounds[k]..bounds[k+1]; одинаковы во всех потоках
    int bounds[MAX_THREADS + 1];
    for (int k = 0; k <= P; k++) bounds[k] = (int)((long long)N * k / P);
    int m = P;                            // текущее число отсортированных сегментов

    // этап 1: локальная сортировка своего блока
    merge_sort(buf[0] + bounds[id], buf[1] + bounds[id], bounds[id + 1] - bounds[id]);
    pthread_barrier_wait(&barrier);

    // этап 2: раунды попарного слияния
    int s = 0;                            // в каком буфере лежат актуальные данные
    while (m > 1) {
        int pairs = m / 2;
        int *src = buf[s], *dst = buf[1 - s];
        if (id < pairs) {
            int lo = bounds[2 * id], mid = bounds[2 * id + 1], hi = bounds[2 * id + 2];
            merge(src + lo, mid - lo, src + mid, hi - mid, dst + lo);
        } else if (id == pairs && (m & 1)) {  // нечётный сегмент без пары - просто копируем
            int lo = bounds[m - 1], hi = bounds[m];
            memcpy(dst + lo, src + lo, (size_t)(hi - lo) * sizeof(int));
        }
        pthread_barrier_wait(&barrier);
        // все потоки одинаково пересчитывают границы сегментов
        int nm = 0;
        for (int k = 0; k + 1 <= m; k += 2) bounds[nm++] = bounds[k];
        bounds[nm] = bounds[m];
        m = nm;
        s = 1 - s;
    }
    return NULL;
}

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    N = (argc > 1) ? atoi(argv[1]) : 50000000;
    P = (argc > 2) ? atoi(argv[2]) : 1;
    if (N < 1 || P < 1 || P > MAX_THREADS || P > N) {
        fprintf(stderr, "Использование: %s <N> <потоков (1..%d)>\n", argv[0], MAX_THREADS);
        return 1;
    }

    buf[0] = (int *)malloc((size_t)N * sizeof(int));
    buf[1] = (int *)malloc((size_t)N * sizeof(int));
    if (!buf[0] || !buf[1]) { fprintf(stderr, "Не хватает памяти\n"); return 1; }

    rng_state = SEED;
    unsigned long long checksum = 0;
    for (int i = 0; i < N; i++) { buf[0][i] = (int)next_rand(); checksum += (unsigned)buf[0][i]; }

    pthread_t threads[MAX_THREADS];
    ThreadArg args[MAX_THREADS];
    pthread_barrier_init(&barrier, NULL, P);

    double t0 = now();
    for (int i = 0; i < P; i++) {
        args[i].id = i;
        pthread_create(&threads[i], NULL, worker, &args[i]);
    }
    for (int i = 0; i < P; i++) pthread_join(threads[i], NULL);
    double t1 = now();

    // после log2-раундов результат лежит в buf[rounds % 2]
    int rounds = 0;
    for (int m = P; m > 1; m = (m + 1) / 2) rounds++;
    int *res = buf[rounds % 2];

    // проверка корректности: упорядоченность и сохранение суммы элементов
    int ok = 1;
    unsigned long long check2 = 0;
    for (int i = 0; i < N; i++) {
        check2 += (unsigned)res[i];
        if (i > 0 && res[i - 1] > res[i]) ok = 0;
    }
    if (check2 != checksum) ok = 0;

    printf("--- C (pthreads), сортировка слиянием ---\n");
    printf("N = %d, потоков: %d\n", N, P);
    printf("Корректность: %s\n", ok ? "OK" : "ОШИБКА");
    printf("Время выполнения: %.4f с\n", t1 - t0);

    pthread_barrier_destroy(&barrier);
    free(buf[0]);
    free(buf[1]);
    return ok ? 0 : 2;
}
