"""Sample sort. Один процесс mpi4py на ядро, все буферы данных — int32."""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

import json
import sys
import numpy as np


def generate(lo, m):
    x = np.arange(lo, lo + m, dtype=np.uint32) + np.uint32(12345)
    x = (x ^ (x >> 16)) * np.uint32(0x7feb352d)
    x = (x ^ (x >> 15)) * np.uint32(0x846ca68b)
    x ^= x >> 16
    return (x & 0x3fffffff).astype(np.int32) - 536870912


def fingerprint(a):
    x = a.view(np.uint32).astype(np.uint64)
    return np.array([x.sum(), np.square(x).sum()], dtype=np.uint64)


def samples(a, lo, s):
    if not len(a):
        return np.full(s, np.iinfo(np.uint64).max, dtype=np.uint64)
    i = (2*np.arange(s, dtype=np.int64)+1)*len(a)//(2*s)
    high = (a[i].view(np.uint32) ^ np.uint32(0x80000000)).astype(np.uint64)
    return (high << 32) | (lo+i).astype(np.uint64)


def partition(a, lo, cuts):
    # Равные ключи делим по позиции в последовательности локальных блоков.
    values = ((cuts >> 32).astype(np.uint32) ^ np.uint32(0x80000000)).view(np.int32)
    positions = (cuts & 0xffffffff).astype(np.int64)
    left = np.searchsorted(a, values, side="left")
    right = np.searchsorted(a, values, side="right")
    bounds = np.empty(len(cuts)+2, dtype=np.int32)
    bounds[0], bounds[-1] = 0, len(a)
    bounds[1:-1] = np.clip(positions-lo, left, right)
    return np.diff(bounds), bounds[:-1]


def displacements(counts):
    offsets = np.zeros_like(counts)
    offsets[1:] = np.cumsum(counts[:-1])
    return offsets


def main():
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank, p = comm.Get_rank(), comm.Get_size()
    use_stdin = sys.argv[2:] == ["--stdin"]
    try:
        n = int(sys.argv[1])
        if not (0 <= n <= 2147483647 and p <= 4096 and (len(sys.argv) == 2 or use_stdin)):
            raise ValueError()
    except (ValueError, IndexError):
        if not rank:
            print("Usage: mpirun -n P python3 src/sort_mpi.py N [--stdin]", file=sys.stderr)
        return 1

    counts = np.full(p, n//p, dtype=np.int32)
    counts[:n % p] += 1
    offsets = displacements(counts)
    lo, m = int(offsets[rank]), int(counts[rank])
    if use_stdin:
        data, valid = None, True
        if not rank:
            try:
                items = [int(x) for x in sys.stdin.buffer.read().split()]
                valid = len(items) == n and all(-2**31 <= x < 2**31 for x in items)
                if valid:
                    data = np.array(items, dtype=np.int32)
            except ValueError:
                valid = False
        if not comm.bcast(valid, root=0):
            if not rank:
                print("Invalid int32 input", file=sys.stderr)
            return 1
        a = np.empty(m, dtype=np.int32)
        comm.Scatterv([data, counts, offsets, MPI.INT] if not rank else None, a, root=0)
    else:
        a = generate(lo, m)

    hosts = comm.gather(MPI.Get_processor_name(), root=0)
    before = np.empty(2, dtype=np.uint64)
    comm.Reduce(fingerprint(a), before, op=MPI.SUM, root=0)
    s = max(1, min(n//p, 4*p))
    gathered = np.empty(p*s, dtype=np.uint64) if not rank else None
    cuts = np.empty(p-1, dtype=np.uint64)
    out = np.empty(n, dtype=np.int32) if not rank and p > 1 else None
    comm.Barrier()
    t0 = MPI.Wtime()
    a.sort(kind="stable")
    t1 = t2 = t3 = MPI.Wtime()
    bucket = a
    if p > 1:
        comm.Gather(samples(a, lo, s), gathered, root=0)
        if not rank:
            gathered.sort()
            cuts[:] = gathered[np.arange(1, p, dtype=np.int64)*(min(n, p)*s)//p]
        comm.Bcast(cuts, root=0)
        sendcnt, sendoff = partition(a, lo, cuts)
        t2 = MPI.Wtime()
        recvcnt = np.empty(p, dtype=np.int32)
        comm.Alltoall(sendcnt, recvcnt)
        recvoff = displacements(recvcnt)
        bucket = np.empty(int(recvcnt.sum()), dtype=np.int32)
        comm.Alltoallv([a, sendcnt, sendoff, MPI.INT], [bucket, recvcnt, recvoff, MPI.INT])
        t3 = MPI.Wtime()
        # Библиотечная сортировка диапазона без Python-цикла по его элементам.
        bucket.sort(kind="stable")
    t4 = MPI.Wtime()
    if p > 1:
        comm.Gather(np.array([len(bucket)], dtype=np.int32), counts, root=0)
        if not rank:
            if int(counts.sum()) != n:
                comm.Abort(2)
            offsets = displacements(counts)
        comm.Gatherv(bucket, [out, counts, offsets, MPI.INT] if not rank else None, root=0)
    else:
        out = bucket
    t5 = MPI.Wtime()
    times = np.array([t5-t0, t4-t0, t1-t0, t2-t1, t3-t2, t4-t3, t5-t4])
    maxima = np.empty_like(times)
    comm.Reduce(times, maxima, op=MPI.MAX, root=0)
    ok = None
    if not rank:
        ok = bool(len(out) == n and np.all(out[:-1] <= out[1:])
                  and np.array_equal(before, fingerprint(out)))
        keys = ("total_s", "distributed_s", "local_s", "partition_s",
                "exchange_s", "finish_s", "gather_s")
        record = dict(zip(keys, maxima.tolist()))
        record.update(impl="mpi_python", n=n, p=p, nodes=len(set(hosts)),
                      hosts=hosts, largest=int(counts.max()), ok=int(ok))
        print("RESULT", json.dumps(record, separators=(",", ":")))
        if use_stdin:
            print("DATA", *out)
    return 0 if comm.bcast(ok, root=0) else 2


if __name__ == "__main__":
    sys.exit(main())
