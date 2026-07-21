#!/bin/bash
#SBATCH --qos=regular
#SBATCH --nodes=4
#SBATCH --constraint=cpu
#SBATCH --ntasks-per-node 1
#SBATCH --time=08:00:00
#SBATCH --job-name=vaska-conformers
#SBATCH --mail-user=nhadler@berkeley.edu
#SBATCH --mail-type=ALL
# NOTE: add `#SBATCH --account=<repo>` if your default allocation isn't set.
# Full CPU pipeline (CREST + GFN2-xTB opt + PRISM) across all nodes. Set MAX_CONFS=N to cap.

ulimit -s unlimited
export OMP_STACKSIZE=4G
export OMP_NUM_THREADS=32,1

# xtb / CREST environment
source /global/homes/n/nhadler/bin/xtb-dist/share/xtb/config_env.bash
export CRESTHOME=/global/homes/n/nhadler/bin
export PATH="${CRESTHOME}/:${PATH}"

cd "$SLURM_SUBMIT_DIR" || exit 1

export MAX_CONFS=${MAX_CONFS:-0}

# List all complexes; per-complex --skip-existing handles resume (and redoes UMA-era outputs).
/global/cfs/projectdirs/m636/nhadler/projects/Rh-AHO-Modeling/.venv/bin/python make_input.py --output input_all.txt

srun --no-kill --ntasks="$SLURM_NNODES" --wait=0 ./driver.sh input_all.txt

echo "Job completed."
