#!/bin/bash
# Per-node driver: splits the input list across nodes by line number and runs the conformer
# generator in parallel. Mirrors the NAH-Predict multinode driver but calls the NAH .venv python
# directly (it has crest's python deps: ase, molli, openbabel, fairchem, torch).
#
# Usage (under srun): driver.sh <input_file>
set -u

# Rh-AHO venv (fairchem 2.19, uma-s-1p2, prism-pruner, combine_templates deps).
PYTHON=/global/cfs/projectdirs/m636/nhadler/projects/Rh-AHO-Modeling/.venv/bin/python
SCRIPT="$(dirname "$0")/generate_conformers.py"

if [[ -z "${SLURM_NODEID:-}" ]]; then echo "need \$SLURM_NODEID set"; exit 1; fi
if [[ -z "${SLURM_NNODES:-}" ]]; then echo "need \$SLURM_NNODES set"; exit 1; fi

# Full pipeline (CREST + GFN2 + PRISM), all CPU. Each node takes lines where
# (lineno % NNODES == NODEID); 32 complexes in parallel, 4 threads each.
cat "$1" |
awk -v NNODE="$SLURM_NNODES" -v NODEID="$SLURM_NODEID" 'NR % NNODE == NODEID' |
parallel --jobs 32 "$PYTHON" "$SCRIPT" --input {} --phase all --skip-existing --nprocs 4 --max-confs "${MAX_CONFS:-0}"
