#!/usr/bin/env bash
# Серия экспериментов: время сортировки при разном числе потоков/процессов.
# Результат дописывается в results.csv (столбцы: impl,P,time; берётся лучшее время из REPS запусков).
#
# Какие реализации запускать (по умолчанию все):
#   WHICH="pthreads openmp" bash run_benchmarks.sh
#   WHICH="mpi_c"           bash run_benchmarks.sh
#   WHICH="mpi_python"      bash run_benchmarks.sh
# Остальные параметры можно переопределять так же:
#   N=20000000  REPS=3  THREADS="1 2 4 8"  PROCS="1 2 4 8 16"  OUT=results.csv
# Для P > PHYS_CORES (по умолчанию 48) к mpirun добавляются BIG_OPTS: так OpenMPI
# разрешает запускать процессов больше, чем физических ядер (но не больше числа аппаратных потоков).
# Для Intel MPI эти опции не нужны: запускайте с  BIG_OPTS="" (пустое значение).

N=${N:-50000000}                                              # размер массива
REPS=${REPS:-3}                                               # число повторов каждого замера
THREADS=${THREADS:-"1 2 4 6 8 10 15 20 25 30 48 64 96"}       # pthreads / OpenMP (один узел)
PROCS=${PROCS:-"1 2 4 6 8 10 15 20 25 30 48"}        # MPI
WHICH=${WHICH:-"pthreads openmp mpi_c mpi_python"}
OUT=${OUT:-results.csv}
PHYS_CORES=${PHYS_CORES:-48}                                  # число физических ядер узла
BIG_OPTS=${BIG_OPTS-"--oversubscribe --bind-to none"}        # опции OpenMPI для P > PHYS_CORES (аппаратные потоки)

[ -f "$OUT" ] || echo "impl,P,time" > "$OUT"

get_time() {   # читает вывод программы; печатает время, если корректность OK
  awk '/Корректность/ && $2 != "OK" {bad=1} /Время выполнения/ {t=$3} END {if (!bad && t != "") print t}'
}

run_case() {   # run_case <имя> <P> <команда...>
  local name=$1 p=$2; shift 2
  local best="" t
  for ((i = 0; i < REPS; i++)); do
    t=$("$@" 2>/dev/null | get_time)
    if [ -z "$t" ]; then echo "!! $name P=$p: ошибка или некорректный результат" >&2; return; fi
    if [ -z "$best" ] || awk "BEGIN{exit !($t < $best)}"; then best=$t; fi
  done
  echo "$name,$p,$best" | tee -a "$OUT"
}

mpi_opts() { if [ "$1" -gt "$PHYS_CORES" ]; then echo "$BIG_OPTS"; fi; }

need() { [ -e "$1" ] || { echo "Нет файла $1 - пропускаю $2" >&2; return 1; }; }

for w in $WHICH; do
  case $w in
    pthreads)   need ./sort_pthreads pthreads   && for p in $THREADS; do run_case pthreads "$p" ./sort_pthreads "$N" "$p"; done ;;
    openmp)     need ./sort_openmp openmp       && for p in $THREADS; do run_case openmp   "$p" ./sort_openmp   "$N" "$p"; done ;;
    mpi_c)      need ./sort_mpi mpi_c           && for p in $PROCS;   do run_case mpi_c      "$p" mpirun $(mpi_opts "$p") -n "$p" ./sort_mpi "$N"; done ;;
    mpi_python) need ./sort_mpi.py mpi_python   && for p in $PROCS;   do run_case mpi_python "$p" mpirun $(mpi_opts "$p") -n "$p" python3 sort_mpi.py "$N"; done ;;
    *) echo "Неизвестная реализация: $w" >&2 ;;
  esac
done
