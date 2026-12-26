#!/bin/bash
# One machine with four cores, four parts of the additional UflLib inputs. Submit with: sbatch --array=0-3 slurm_example.sh
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --cpus-per-task=4
#SBATCH --mem=13G
#SBATCH --time=06:00:00
set -eo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$SLURM_SUBMIT_DIR/.."
mkdir -p out_fup1
P=()
for C in 0 1 2 3; do
    python -B -u location_ufllib.py --slot $((4 * SLURM_ARRAY_TASK_ID + C)) --n-slots 16 --core $C --tl 300 --out-dir out_fup1 &
    P+=($!)
done
for p in "${P[@]}"; do wait "$p"; done
