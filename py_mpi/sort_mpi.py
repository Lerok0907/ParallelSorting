"""Параллельная сортировка слиянием: Python + mpi4py + NumPy.

Запуск:  mpirun -n <P> python3 sort_mpi.py <N>

Схема та же, что в C-версии: Scatterv -> локальная сортировка ->
древовидное слияние (ceil(log2 P) раундов), итог на процессе 0.

Особенности Python-версии:
  * локальная сортировка - np.sort(kind="mergesort"): устойчивая сортировка
    слиянием, реализованная в C внутри NumPy (чистый Python-цикл
    на десятках миллионов элементов был бы на порядки медленнее);
  * слияние двух отсортированных массивов выполняется векторизованно:
    позиция элемента в результате = его индекс в своём массиве + число
    элементов другого массива, которые должны стоять перед ним (searchsorted).
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"



import sys
import numpy as np
from mpi4py import MPI

SEED = 12345


def merge_sorted(a, b):
    """Слияние двух отсортированных массивов (устойчивое: при равенстве элементы a идут первыми)."""
    out = np.empty(a.size + b.size, dtype=a.dtype)
    pos_a = np.searchsorted(b, a, side="left") + np.arange(a.size)
    pos_b = np.searchsorted(a, b, side="right") + np.arange(b.size)
    out[pos_a] = a
    out[pos_b] = b
    return out


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50_000_000
    if n < size:
        if rank == 0:
            sys.stderr.write("Нужно N >= числа процессов\n")
        return

    # размеры и смещения блоков (остаток раздаётся первым процессам)
    counts = np.array([n // size + (1 if i < n % size else 0) for i in range(size)], dtype=np.int32)
    displs = np.concatenate(([0], np.cumsum(counts)[:-1])).astype(np.int32)

    data = None
    checksum = 0
    if rank == 0:
        rng = np.random.RandomState(SEED)       # работает и в старых версиях NumPy
        data = rng.randint(0, 1000000000, size=n, dtype=np.int32)
        checksum = int(data.sum(dtype=np.int64))

    cur = np.empty(counts[rank], dtype=np.int32)

    comm.Barrier()
    t_start = MPI.Wtime()

    # 1) раздача данных
    comm.Scatterv([data, counts, displs, MPI.INT] if rank == 0 else None, cur, root=0)
    t_scatter = MPI.Wtime()

    # 2) локальная сортировка
    cur = np.sort(cur, kind="mergesort")
    t_sorted = MPI.Wtime()

    # 3) древовидное слияние
    step = 1
    while step < size:
        if rank % (2 * step) == 0:
            partner = rank + step
            if partner < size:
                last = min(partner + step, size)
                plen = int(counts[partner:last].sum())
                incoming = np.empty(plen, dtype=np.int32)
                comm.Recv([incoming, MPI.INT], source=partner, tag=0)
                cur = merge_sorted(cur, incoming)
        else:                             # rank % (2*step) == step: отдаём данные и выходим
            comm.Send([cur, MPI.INT], dest=rank - step, tag=0)
            break
        step <<= 1
    t_end = MPI.Wtime()

    local_sort = t_sorted - t_scatter
    max_sort = comm.reduce(local_sort, op=MPI.MAX, root=0)

    if rank == 0:
        ok = (cur.size == n) and bool(np.all(cur[:-1] <= cur[1:])) \
             and int(cur.sum(dtype=np.int64)) == checksum
        print("--- Python (mpi4py), сортировка слиянием ---")
        print(f"N = {n}, процессов: {size}")
        print(f"Корректность: {'OK' if ok else 'ОШИБКА'}")
        print(f"Раздача данных: {t_scatter - t_start:.4f} с")
        print(f"Локальная сортировка (max): {max_sort:.4f} с")
        print(f"Время выполнения: {t_end - t_start:.4f} с")


if __name__ == "__main__":
    main()
