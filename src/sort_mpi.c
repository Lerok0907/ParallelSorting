#define _POSIX_C_SOURCE 200809L
#include <mpi.h>
#define USE_MPI
#include "common.h"

static int hosts(int rank, int p, char **names) {
    char name[MPI_MAX_PROCESSOR_NAME] = {0};
    int len;
    MPI_Get_processor_name(name, &len);
    *names = rank == 0 ? array(p, sizeof(name)) : NULL;
    MPI_Gather(name, sizeof(name), MPI_CHAR, *names, sizeof(name), MPI_CHAR, 0, MPI_COMM_WORLD);
    int nodes = 0;
    if (!rank) {
        for (int i = 0; i < p; ++i) {
            char *host = *names + i*sizeof(name);
            int j = 0;
            while (j < i && strcmp(host, *names+j*sizeof(name))) ++j;
            if (j == i) ++nodes;
        }
    }
    return nodes;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm comm = MPI_COMM_WORLD;
    int rank, p;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &p);
    int input = argc == 3 && !strcmp(argv[2], "--stdin");
    if (p > 4096 || (argc != 2 && !input)) {
        if (!rank) fprintf(stderr, "Usage: mpirun -n P (1..4096) %s N [--stdin]\n", argv[0]);
        MPI_Finalize();
        return 1;
    }
    int n = number(argv[1], 0, INT_MAX);
    int lo = boundary(n, p, rank), m = boundary(n, p, rank+1) - lo;
    int *a = array(m, sizeof(int)), *tmp = array(m, sizeof(int));
    int *counts = array(p, sizeof(int)), *offsets = array(p+1, sizeof(int));
    int *result = rank == 0 ? array(n, sizeof(int)) : NULL;
    int ok = 1;
    if (input) {
        if (!rank) ok = read_data(result, n);
        MPI_Bcast(&ok, 1, MPI_INT, 0, comm);
        if (!ok) {
            if (!rank) fprintf(stderr, "Invalid int32 input\n");
            MPI_Finalize();
            return 1;
        }
        for (int i = 0; i < p; ++i) {
            offsets[i] = boundary(n, p, i);
            counts[i] = boundary(n, p, i+1) - offsets[i];
        }
        MPI_Scatterv(result, counts, offsets, MPI_INT, a, m, MPI_INT, 0, comm);
    } else for (int i = 0; i < m; ++i) a[i] = value_at(lo+i);

    char *names;
    int nodes = hosts(rank, p, &names);
    Fingerprint f = fingerprint(a, m);
    uint64_t fp[2] = {f.sum, f.squares}, global[2] = {0};
    MPI_Reduce(fp, global, 2, MPI_UINT64_T, MPI_SUM, 0, comm);
    int s = sample_size(n, p);
    uint64_t *local = array(s, sizeof(uint64_t));
    uint64_t *samples = rank == 0 ? array(p*s, sizeof(uint64_t)) : NULL;
    uint64_t *cuts = array(p, sizeof(uint64_t));
    int *sendcnt = array(p, sizeof(int)), *sendoff = array(p, sizeof(int));
    int *recvcnt = array(p, sizeof(int)), *recvoff = array(p+1, sizeof(int));
    int *bucket = NULL, *scratch = NULL;
    MPI_Barrier(comm);
    double t0 = MPI_Wtime();
    merge_sort(a, tmp, m);
    double t1 = MPI_Wtime(), t2 = t1, t3 = t1;
    int *sorted = a, length = m;
    if (p > 1) {
        sample(a, m, lo, s, local);
        MPI_Gather(local, s, MPI_UINT64_T, samples, s, MPI_UINT64_T, 0, comm);
        if (!rank) splitters(samples, n, p, s, cuts);
        MPI_Bcast(cuts, p-1, MPI_UINT64_T, 0, comm);
        partition(a, m, lo, p, cuts, sendoff, sendcnt);
        t2 = MPI_Wtime();
        MPI_Alltoall(sendcnt, 1, MPI_INT, recvcnt, 1, MPI_INT, comm);
        for (int i = 0; i < p; ++i) recvoff[i+1] = recvoff[i] + recvcnt[i];
        length = recvoff[p];
        bucket = array(length, sizeof(int));
        MPI_Alltoallv(a, sendcnt, sendoff, MPI_INT, bucket, recvcnt, recvoff, MPI_INT, comm);
        t3 = MPI_Wtime();
        scratch = length <= m ? tmp : array(length, sizeof(int));
        sorted = merge_runs(bucket, scratch, recvoff, p);
    }
    double t4 = MPI_Wtime();
    int largest = m;
    if (p > 1) {
        MPI_Gather(&length, 1, MPI_INT, counts, 1, MPI_INT, 0, comm);
        if (!rank) {
            largest = 0;
            for (int i = 0; i < p; ++i) {
                offsets[i+1] = offsets[i] + counts[i];
                if (counts[i] > largest) largest = counts[i];
            }
            if (offsets[p] != n) MPI_Abort(comm, 2);
        }
        MPI_Gatherv(sorted, length, MPI_INT, result, counts, offsets, MPI_INT, 0, comm);
    }
    double t5 = MPI_Wtime();
    double timings[7] = {t5-t0, t4-t0, t1-t0, t2-t1, t3-t2, t4-t3, t5-t4};
    double max[7];
    MPI_Reduce(timings, max, 7, MPI_DOUBLE, MPI_MAX, 0, comm);
    if (!rank) {
        int *out = p == 1 ? sorted : result;
        ok = check(out, n, (Fingerprint){global[0], global[1]});
        printf("RESULT {\"impl\":\"mpi_c\",\"n\":%d,\"p\":%d,\"nodes\":%d,"
               "\"total_s\":%.9f,\"distributed_s\":%.9f,\"local_s\":%.9f,"
               "\"partition_s\":%.9f,\"exchange_s\":%.9f,\"finish_s\":%.9f,"
               "\"gather_s\":%.9f,\"largest\":%d,\"ok\":%d,\"hosts\":[",
               n,p,nodes,max[0],max[1],max[2],max[3],max[4],max[5],max[6],largest,ok);
        for (int i = 0; i < p; ++i)
            printf("%s\"%s\"", i ? "," : "", names+i*MPI_MAX_PROCESSOR_NAME);
        puts("]}");
        if (input) dump(out, n);
    }
    MPI_Bcast(&ok, 1, MPI_INT, 0, comm);
    if (scratch != tmp) free(scratch);
    free(bucket); free(a); free(tmp); free(result); free(names);
    free(sendcnt); free(sendoff); free(recvcnt); free(recvoff);
    free(counts); free(offsets); free(samples); free(local); free(cuts);
    MPI_Finalize();
    return ok ? 0 : 2;
}
