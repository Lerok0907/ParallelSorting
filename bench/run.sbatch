#!/bin/bash -l
#SBATCH --job-name=sort
#SBATCH --partition=cascade
#SBATCH --nodes=3
#SBATCH --ntasks=112
#SBATCH --ntasks-per-node=48
#SBATCH --hint=nomultithread
#SBATCH --exclusive
#SBATCH --time=00:55:00

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module load compiler/gcc/11 mpi/openmpi/4.1.6/gcc/11 python/3.10
export PYTHONPATH="$PWD/.deps${PYTHONPATH:+:$PYTHONPATH}"
export OMPI_MCA_btl='^openib'
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_DYNAMIC=false OMP_PLACES=cores OMP_PROC_BIND=spread

make
out="results-${SLURM_JOB_ID}.csv"
srun -N1 -n1 --ntasks-per-node=1 -c48 --cpu-bind=cores python3 bench/measure.py threads > "$out"
python3 bench/measure.py mpi >> "$out"
echo "Результаты записаны в $out"
