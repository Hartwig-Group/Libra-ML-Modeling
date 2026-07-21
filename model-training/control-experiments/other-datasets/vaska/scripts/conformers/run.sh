#!/bin/bash
# Full CPU pipeline (CREST GFN-FF -> GFN2-xTB opt -> bond-graph filter -> PRISM) for every complex,
# parallel across the node's cores. All CPU -- no GPU.
#
#   salloc -N 1 -C cpu -q interactive -t 04:00:00 -A m636
#   cd /pscratch/sd/n/nhadler/vaska/alternate-datasets/vaska/conformers
#   ./run.sh
#
# Resumable: --skip-existing skips complexes whose GFN2 result already exists, and REDOES any older
# UMA-era outputs (their energies.json lacks method=gfn2-xtb). Existing crest_conformers.xyz are
# reused, so CREST isn't repeated.
#
# Tunables (env): JOBS = parallel workers, THREADS = threads per worker (JOBS x THREADS ~ #cores);
#                 MAX_CONFS = optimise only N lowest-energy CREST conformers per complex (0 = all).
set -u
cd "$(dirname "$0")" || exit 1

RHV=/global/cfs/projectdirs/m636/nhadler/projects/Rh-AHO-Modeling/.venv/bin/python
JOBS=${JOBS:-32}
THREADS=${THREADS:-4}
MAX_CONFS=${MAX_CONFS:-0}

# crest / xtb environment (config_env.bash dereferences unset vars, so source with nounset off).
ulimit -s unlimited
export OMP_STACKSIZE=4G
export OMP_NUM_THREADS="${THREADS},1"
set +u
source /global/homes/n/nhadler/bin/xtb-dist/share/xtb/config_env.bash
set -u
export CRESTHOME=/global/homes/n/nhadler/bin
export PATH="${CRESTHOME}/:${PATH}"

"$RHV" make_input.py --output input_all.txt
N=$(wc -l < input_all.txt)
echo "=== Full pipeline on ${N} complexes (${JOBS} workers x ${THREADS} threads, max_confs=${MAX_CONFS}) ==="
parallel --jobs "$JOBS" \
    "$RHV" generate_conformers.py --input {} --phase all --skip-existing \
    --nprocs "$THREADS" --max-confs "$MAX_CONFS" \
    :::: input_all.txt
echo "=== Done. Outputs in coordinates_molSimplify_conformers/<key>/ (conformers.xyz, best_conformer.xyz) ==="
