"""Печать таблицы и построение графиков по трём повторам каждой точки."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

source = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("bench/results.csv")
times = defaultdict(list)
with source.open() as f:
    for row in csv.DictReader(f):
        if row["ok"] != "1" or float(row["total_s"]) <= 0:
            raise ValueError(row)
        times[row["impl"], int(row["p"])].append(float(row["total_s"]))

if len(times) != 134 or any(len(t) != 3 for t in times.values()):
    raise ValueError("Ожидается 134 точки по 3 замера")

fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex="col", sharey="row", layout="constrained")
series = [
    ("pthreads", "C + pthreads", 0, "#205DA3", "o-"),
    ("openmp", "C + OpenMP", 0, "#BD4A12", "s--"),
    ("mpi_c", "C + MPI", 1, "#205DA3", "o-"),
    ("mpi_python", "Python + MPI", 1, "#BD4A12", "s--"),
]
print("Реализация    P     T, с       S       E")
for name, label, col, color, style in series:
    points = sorted(p for impl, p in times if impl == name)
    t = [median(times[name, p]) for p in points]
    baseline = median(times[name, 1])
    speed = [baseline / value for value in t]
    efficiency = [100 * s / p for s, p in zip(speed, points)]
    for p, value, s, e in zip(points, t, speed, efficiency):
        print(f"{name:11} {p:3} {value:9.5f} {s:7.2f} {e:6.1f}%")
    for ax, y in zip(axes[:, col], [speed, efficiency]):
        ax.plot(points, y, style, color=color, label=label, lw=1.8, ms=3.5)

for ax in axes.flat:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#DFE5EB")
    ax.set_ylim(bottom=0)
for ax in axes[0]:
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False)
for ax in axes[:, 1]:
    ax.axvspan(48.5, 96.5, color="#EEF3F8", zorder=-1)
mpi = axes[0, 1]
mpi.set_ylim(top=mpi.get_ylim()[1] * 1.09)
for x, label in [(24, "1 узел"), (72, "2 узла"), (105, "3 узла")]:
    mpi.text(x, 0.84, label, transform=mpi.get_xaxis_transform(), ha="center", color="#526579")
axes[0, 0].set_ylabel("Ускорение, раз")
axes[1, 0].set_ylabel("Эффективность, %")
axes[1, 0].set(xlabel="Число потоков", xticks=[1, 8, 16, 24, 32, 40, 48])
axes[1, 1].set(xlabel="Число процессов MPI", xticks=[1, 16, 30, 48, 64, 80, 96, 112])
fig.savefig(source.with_suffix(".png"), dpi=180)
