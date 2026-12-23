"""Проверка функций выборки и разбиения из src/sort_mpi.py без запуска MPI."""
import sys, random
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root/'src'))
from sort_mpi import samples,partition,displacements,generate

def simulate(values,p):
    n=len(values)
    arr=np.array(values,dtype=np.int32)
    parts=list(np.array_split(arr,p))
    offsets=np.cumsum([0]+[len(a) for a in parts])[:-1]
    s=max(1,min(n//p,4*p))
    for block in parts:
        block.sort(kind='stable')
    selected=np.concatenate([samples(a,int(lo),s) for a,lo in zip(parts,offsets)])
    selected.sort()
    cuts=selected[np.arange(1,p,dtype=np.int64)*(min(n,p)*s)//p]
    incoming=[[] for _ in range(p)]
    for a,lo in zip(parts,offsets):
        counts,starts=partition(a,int(lo),cuts)
        assert np.array_equal(displacements(counts),starts)
        assert sum(counts)==len(a) and min(counts)>=0
        for j,(start,count) in enumerate(zip(starts,counts)):
            incoming[j].extend(a[start:start+count].tolist())
    for bucket in incoming:
        bucket.sort()
    actual=sum(incoming,[])
    if actual!=sorted(values):
        raise AssertionError((p,values[:15]))
    return incoming

def main():
    # Допустимые наборы из tests/run_tests.py
    cases = [
        (3, []), (1, [7]), (4, [9, -1]),
        (3, [0, -2**31, 2**31-1, 0, -2**31, 1, -1]),
        (5, [3, 5, 3, -2, 0, 3, 5, 5, -2, 1, 7]),
        (4, [42] * 1003),
        (3, list(range(-100, 101))), (5, list(range(210, -40, -1))),
        (3, [0] * 1000 + [-7, 42, -7, 0, 1]), (4, [-1, 1] * 257),
    ]
    rng = random.Random(2026)
    for n, p in [(31, 1), (32, 1), (33, 1), (97, 3), (1025, 2), (8191, 5), (65537, 4)]:
        cases.append((p, [rng.randrange(-2**31, 2**31) for _ in range(n)]))

    for p,values in cases:
        simulate(values,p)
    print(len(cases),'исходных массивов сверено с sorted()')
    demo=[5,-2,9,0,5,7,-8,1,3,5,-2]
    print('Пример',simulate(demo,3))
    rng=random.Random(2026)
    count=0
    for p in (1,2,3,4,5,6,8,15,20,25,30,48,49,56,64,72,80,96,97,112):
        for n in (0,1,p-1,p,p+1,2*p,5*p+17,1027):
            a=[rng.choice([-2**31,-8,-1,0,1,1,1,42,2**31-1]) for _ in range(n)]
            simulate(a,p)
            count+=1
        assert np.array_equal(np.concatenate([generate(j*128,128) for j in range(p)]),generate(0,p*128))
    print(count,'дополнительных массивов сверено с sorted()')
if __name__=='__main__':
    main()

