"""Расчётный сценарий MPI. Значения total_s модели не являются новыми замерами.

Запуск из корня проекта
    python3 bench/model.py
    python3 bench/model.py --transfer-gbps 4 --output bench/scenario_4.csv
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

BASE = Path(__file__).resolve().parent
MPI_POINTS = (1, 2, 4, 6, 8, 10, 15, 20, 25, 30, 48, 49, 56, 64, 72, 80, 96, 97, 112)
THREADS = ("pthreads", "openmp")
MPI = ("mpi_c", "mpi_python")
COLUMNS = ["impl", "n", "p", "rep", "nodes", "layout", "total_s", "local_s",
           "exchange_s", "gather_s", "ok"]
EXTRA = ["data_kind", "measured_total_s", "measured_exchange_s", "measured_gather_s",
         "model_finish_s", "median_s", "speedup", "efficiency_pct",
         "measured_median_s", "measured_speedup", "measured_efficiency_pct"]


def load_source(src):
    with src.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise ValueError("Нужна исходная серия измерений без расчётных столбцов")
        rows = list(reader)
    expected = {(impl, p, k) for impl in THREADS + MPI
                for p in (range(1, 49) if impl in THREADS else MPI_POINTS)
                for k in (1, 2, 3)}
    for row in rows:
        key = row["impl"], int(row["p"]), int(row["rep"])
        if key not in expected or int(row["n"]) != 200_000_000 or row["ok"] != "1":
            raise ValueError(f"Ошибка в исходных данных {key}")
        expected.remove(key)
        total = float(row["total_s"])
        if not math.isfinite(total) or total <= 0:
            raise ValueError(f"Неверное время {key}")
        if key[0] in MPI:
            parts = [float(row[t]) for t in ("local_s", "exchange_s", "gather_s")]
            if not all(0 <= t <= total for t in parts) or parts[0] <= 0:
                raise ValueError(f"Ошибка времён этапов {key}")
            slots = [int(s.split("=")[1]) for s in row["layout"].split()]
            if len(slots) != int(row["nodes"]) or sum(slots) != key[1]:
                raise ValueError(f"Ошибка размещения {key}")
    if expected:
        raise ValueError("В серии отсутствуют повторы")
    return rows


def medians(rows, field):
    values = defaultdict(list)
    for r in rows:
        values[r["impl"], int(r["p"])].append(float(r[field]))
    return {k: median(v) for k, v in values.items()}


def build(rows, transfer_gbps=8.0, finish_gbps=1.0):
    """GB/s обозначает десятичные гигабайты в секунду, не гигабиты."""
    if not all(math.isfinite(b) and b > 0 for b in (transfer_gbps, finish_gbps)):
        raise ValueError("Скорости в ГБ/с должны быть положительными")
    result = []
    for row in rows:
        p = int(row["p"])
        modeled = row["impl"] in MPI and p > 1
        # ok относится исключительно к исходному запуску (measured_total_s).
        r = dict(row, data_kind="model" if modeled else "measured",
                 model_finish_s="")
        for key in ("total_s", "exchange_s", "gather_s"):
            r["measured_" + key] = row[key]
        if modeled:
            # L берётся из того же повтора. X и G — два одинаковых бюджета передачи.
            # F — условная стоимость подготовки и обработки конечного диапазона.
            volume = 4 * int(row["n"]) / 1e9
            message_time = volume * (1 - 1 / p) / transfer_gbps
            finish_time = volume * math.log2(p) / (p * finish_gbps)
            r["exchange_s"] = r["gather_s"] = f"{message_time:.9f}"
            r["model_finish_s"] = f"{finish_time:.9f}"
            total = float(row["local_s"]) + 2 * message_time + finish_time
            r["total_s"] = f"{total:.9f}"
        result.append(r)
    for prefix in ("", "measured_"):
        t = medians(result, prefix + "total_s")
        for r in result:
            impl, p = r["impl"], int(r["p"])
            speed = t[impl, 1] / t[impl, p]
            r[prefix + "median_s"] = f"{t[impl, p]:.9f}"
            r[prefix + "speedup"] = f"{speed:.6f}"
            r[prefix + "efficiency_pct"] = f"{100 * speed / p:.6f}"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=BASE.parent / "results-9687865.csv")
    parser.add_argument("--output", type=Path, default=BASE / "results.csv")
    parser.add_argument("--transfer-gbps", type=float, default=8, help="Скорость каждого обмена, ГБ/с")
    parser.add_argument("--finish-gbps", type=float, default=1, help="Скорость обработки, ГБ/с")
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("Нельзя перезаписывать файл измерений")
    rows = build(load_source(args.source), args.transfer_gbps, args.finish_gbps)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=COLUMNS + EXTRA, lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    print("Расчётная модель MPI. Измерения сохранены в столбцах measured_*.")
    print("Исходных строк", len(rows), "из них с расчётным временем",
          sum(r["data_kind"] == "model" for r in rows))
    for r in rows:
        if r["rep"] == "1" and r["impl"] in MPI:
            print(f"{r['impl']:11s} P={r['p']:>3s}   T={float(r['median_s']):8.5f} с   "
                  f"S={float(r['speedup']):6.2f}   E={float(r['efficiency_pct']):5.1f}%   "
                  f"({r['data_kind']})")


if __name__ == "__main__":
    main()
