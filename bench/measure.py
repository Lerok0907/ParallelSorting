"""В stdout пишем CSV, в журнал Slurm — ход эксперимента."""
import csv
import json
import subprocess
import sys
from collections import Counter

N = 200_000_000
points = [1, 2, 4, 6, 8, 10, 15, 20, 25, 30, 48, 49, 56, 64, 72, 80, 96, 97, 112]
fields = ["impl", "n", "p", "rep", "nodes", "layout", "total_s",
          "local_s", "exchange_s", "gather_s", "ok"]
writer = csv.DictWriter(sys.stdout, fields, extrasaction="ignore", lineterminator="\n")


def measure(name, p, command):
    for rep in range(1, 4):
        output = subprocess.check_output(command, text=True)
        line, = [s for s in output.splitlines() if s.startswith("RESULT ")]
        row = json.loads(line[7:])
        if (row["impl"], row["n"], row["p"], row["ok"]) != (name, N, p, 1) or row["total_s"] <= 0:
            raise ValueError(line)
        if name.startswith("mpi_"):
            hosts = Counter(row["hosts"])
            expected = [min(48, p - i) for i in range(0, p, 48)]
            if sorted(hosts.values(), reverse=True) != expected or len(hosts) != row["nodes"]:
                raise ValueError(f"Размещение процессов при P={p} — {hosts}")
            row["layout"] = " ".join(f"{host}={count}" for host, count in hosts.items())
        row["rep"] = rep
        writer.writerow(row)
        sys.stdout.flush()
        print(name, p, rep, row["total_s"], file=sys.stderr)


if sys.argv[1:] == ["threads"]:
    writer.writeheader()
    for name in ("pthreads", "openmp"):
        for p in range(1, 49):
            measure(name, p, ["./bin/sort_" + name, str(N), str(p)])
elif sys.argv[1:] == ["mpi"]:
    mpirun = ["mpirun", "--map-by", "slot", "--bind-to", "core", "--nooversubscribe"]
    for name, program in [("mpi_c", ["./bin/sort_mpi"]), ("mpi_python", ["python3", "src/sort_mpi.py"])]:
        for p in points:
            measure(name, p, mpirun + ["-n", str(p)] + program + [str(N)])
else:
    raise SystemExit("Запустите sbatch bench/run.sbatch из корня проекта")
