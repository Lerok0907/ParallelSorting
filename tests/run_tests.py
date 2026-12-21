"""Проверка всех четырёх программ. Выполнять из корня проекта через make test."""
import json
import os
import random
import shlex
import subprocess

mpi = os.getenv("MPIEXEC", "mpirun") + " -n {p}"
programs = {
    "pthreads": "./bin/sort_pthreads {n} {p}",
    "openmp": "./bin/sort_openmp {n} {p}",
    "mpi_c": mpi + " ./bin/sort_mpi {n}",
    "mpi_python": mpi + " python3 src/sort_mpi.py {n}",
}

# Пары (число исполнителей, массив).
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

# Неверное количество чисел, переполнение int32, буква, отрицательная длина.
invalid = [(2, "1"), (1, "2147483648"), (1, "a"), (1, "1 2"), (-1, "")]


def run(command, n, p, data):
    args = shlex.split(command.format(n=n, p=p)) + ["--stdin"]
    return subprocess.run(args, input=data + "\n", text=True, capture_output=True, timeout=90)


for name, command in programs.items():
    for p, values in cases:
        n = len(values)
        proc = run(command, n, p, " ".join(map(str, values)))
        if proc.returncode:
            raise RuntimeError(f"{name}, N={n}, P={p}\n{proc.stderr}")
        result, data = proc.stdout.splitlines()
        info = json.loads(result.removeprefix("RESULT "))
        if (info["impl"], info["n"], info["p"], info["ok"]) != (name, n, p, 1):
            raise AssertionError(result)
        if not data.startswith("DATA") or list(map(int, data.split()[1:])) != sorted(values):
            raise AssertionError(f"{name}, N={n}, P={p} — результат отличается от sorted()")
        if n > 1 and min(values) == max(values) and info.get("largest", 0) > 2 * n / p:
            raise AssertionError(f"{name} — одинаковые числа распределены неравномерно")

    for n, data in invalid:
        proc = run(command, n, 2, data)
        if proc.returncode <= 0 or "RESULT " in proc.stdout:
            raise AssertionError(f"{name} приняла ошибочный ввод N={n}, данные {data!r}")
    print(f"{name}: {len(cases)} массивов и {len(invalid)} ошибок ввода — OK", flush=True)
