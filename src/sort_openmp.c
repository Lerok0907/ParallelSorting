#define _POSIX_C_SOURCE 200809L
#include <omp.h>
#include "shared.h"

static int run_threads(Sort *v) {
    int actual = 0;
    omp_set_dynamic(0);
    #pragma omp parallel num_threads(v->p) default(none) shared(v, actual)
    {
        #pragma omp single
        actual = omp_get_num_threads();

        if (actual == v->p) {
            int id = omp_get_thread_num();
            sort_block(v, id);
            if (v->p > 1) {
                #pragma omp barrier
                #pragma omp single
                splitters(v->samples, v->n, v->p, v->s, v->cuts);
                // В конце single уже есть барьер.
                divide_block(v, id);
                #pragma omp barrier
                copy_bucket(v, id);
                #pragma omp barrier
                finish_bucket(v, id);
            }
        }
    }
    return actual;
}

int main(int argc, char **argv) {
    return thread_main(argc, argv, "openmp");
}
