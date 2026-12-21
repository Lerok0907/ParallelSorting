#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#include "shared.h"

// Циклический барьер POSIX на условной переменной работает и без pthread_barrier_t.
typedef struct {
    pthread_mutex_t lock;
    pthread_cond_t cv;
    int arrived, generation;
} Barrier;

typedef struct { Sort *v; Barrier *barrier; int id; } Arg;

static void require(int err) {
    if (err) {
        fprintf(stderr, "pthread: %s\n", strerror(err));
        exit(2);
    }
}

static void sync_team(Barrier *b, int p) {
    require(pthread_mutex_lock(&b->lock));
    int gen = b->generation;
    if (++b->arrived == p) {
        b->arrived = 0;
        ++b->generation;
        require(pthread_cond_broadcast(&b->cv));
    } else {
        while (b->generation == gen) require(pthread_cond_wait(&b->cv, &b->lock));
    }
    require(pthread_mutex_unlock(&b->lock));
}

static void *worker(void *data) {
    Arg *arg = data;
    Sort *v = arg->v;
    int id = arg->id, p = v->p;
    sort_block(v, id);
    if (p > 1) {
        sync_team(arg->barrier, p);
        if (!id) splitters(v->samples, v->n, p, v->s, v->cuts);
        sync_team(arg->barrier, p);
        divide_block(v, id);
        sync_team(arg->barrier, p);
        copy_bucket(v, id);
        sync_team(arg->barrier, p);
        finish_bucket(v, id);
    }
    return NULL;
}

static int run_threads(Sort *v) {
    Barrier barrier = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, 0, 0};
    pthread_t *threads = array(v->p, sizeof(pthread_t));
    Arg *args = array(v->p, sizeof(Arg));
    for (int i = 0; i < v->p; ++i) {
        args[i] = (Arg){v, &barrier, i};
        require(pthread_create(&threads[i], NULL, worker, &args[i]));
    }
    for (int i = 0; i < v->p; ++i) require(pthread_join(threads[i], NULL));
    require(pthread_cond_destroy(&barrier.cv));
    require(pthread_mutex_destroy(&barrier.lock));
    free(args); free(threads);
    return v->p;
}

int main(int argc, char **argv) {
    return thread_main(argc, argv, "pthreads");
}
