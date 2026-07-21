"""Conformer generation for Vaska's-space molSimplify Ir complexes (CPU-only, GFN2-xTB).

Pipeline per complex (all CPU -- no GPU/UMA):
  1. CREST GFN-FF metadynamics to enumerate conformers. The metal coordination sphere is
     constrained with CREST's ``--cmetal`` (auto M-X bond constraints) -- no constraints file.
     ``--noreftopo`` disables the GFN-FF reference-topology bias.
  2. GFN2-xTB geometry optimisation (xtb ANCOPT) of every CREST conformer. Conformers whose
     post-opt bond graph differs from the input molSimplify geometry are dropped (unless
     --allow-bond-changes).
  3. PRISM rotation-corrected RMSD pruning.
  4. Sort by GFN2 energy -> ``conformers.xyz`` + ``best_conformer.xyz``.

Net charge is derived per complex from the ligand key (Ir(I) = +1, each X-type ligand = -1;
X-type set = halides, CN, OH, NO2, CCH). Spin singlet. Both can be overridden on the CLI.

Runs in the Rh-AHO venv (for the lightweight numpy-only ``combine_templates`` bond-graph helpers
and ``prism_pruner``); crest/xtb come from ``~/bin`` after sourcing the xtb env. No torch/fairchem
is imported. Embarrassingly parallel across complexes -- see run.sh / submit.sh.

CLI:
    python generate_conformers.py --input <molSimplify>/<key>.xyz        # full pipeline, one complex
    python generate_conformers.py --all --skip-existing --nprocs 4       # sweep (in-process, serial)
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from ase import Atoms
from ase.io import read, write

# --- Reuse the Rh-AHO bond-graph helpers + PRISM (numpy-only; no torch import). ---------------
RH_SCRIPTS = Path("/global/cfs/projectdirs/m636/nhadler/projects/Rh-AHO-Modeling/scripts")
sys.path.insert(0, str(RH_SCRIPTS))

from combine_templates import (  # noqa: E402
    _bond_edges,
    _detect_metal,
    _parse_xyz,
    diff_bond_graphs,
)

CREST_BIN = "crest"
XTB_BIN = "xtb"
HARTREE_TO_EV = 27.211386245988
METHOD = "gfn2-xtb"  # stamped in energies.json; --skip-existing only skips complexes with this method

GEOM_DIR = Path(
    "/pscratch/sd/n/nhadler/vaska/alternate-datasets/vaska/data/vaskas-space/data/coordinates_molSimplify"
)
OUT_BASE = GEOM_DIR.parent / "coordinates_molSimplify_conformers"

# X-type (anionic, -1) ligands. Everything else (incl. dft-sh) is a neutral L-donor.
ANIONIC_LIGANDS = {"fluoride", "chloride", "bromide", "iodide", "dft-cn", "dft-oh", "dft-no2", "dft-cch"}


def complex_charge(stem: str) -> int:
    """Net charge of a Vaska complex from its key: Ir(I)=+1 minus the number of X-type ligands.

    Key format: ``ir_tbp_1_<L1>_1_<L2>_1_<L3>_1_<L4>_1_smi1_1_s_1`` -> ligands at tokens 3,5,7,9.
    """
    t = stem.split("_")
    if len(t) < 10 or t[0] != "ir":
        raise ValueError(f"Unexpected complex key (cannot parse ligands): {stem}")
    ligands = (t[3], t[5], t[7], t[9])
    return 1 - sum(1 for x in ligands if x in ANIONIC_LIGANDS)


def run_crest(input_xyz: Path, crest_dir: Path, *, charge: int, nprocs: int, ewin: float) -> Path:
    """Run a CREST GFN-FF conformer search with the automatic metal constraint (--cmetal)."""
    crest_dir.mkdir(parents=True, exist_ok=True)
    input_abs = Path(input_xyz).resolve()
    args = [
        CREST_BIN, str(input_abs), "--gfnff", "--ewin", str(ewin), "--chrg", str(charge),
        "-T", str(nprocs), "--mquick",
        "--cmetal",  # auto-constrain detected metal-ligand bonds; no constraint file
        "--noreftopo", "--len", "x2.0",
    ]
    with open(crest_dir / "crest.out", "w") as out, open(crest_dir / "crest.err", "w") as err:
        subprocess.run(args, cwd=crest_dir, stdout=out, stderr=err)
    return crest_dir / "crest_conformers.xyz"


def optimize_gfn2(
    atoms: list[str], coords, *, charge: int, spin: int, nprocs: int, opt_level: str = "normal"
) -> tuple["object", float]:
    """Relax one structure with GFN2-xTB (ANCOPT). Returns (relaxed_coords (N,3), energy in eV)."""
    with tempfile.TemporaryDirectory(prefix="xtbopt_") as tmpdir:
        tmp = Path(tmpdir)
        write(tmp / "in.xyz", Atoms(symbols=atoms, positions=coords), format="xyz")
        uhf = max(0, spin - 1)  # xtb --uhf = number of unpaired electrons = (2S) = mult - 1
        args = [
            XTB_BIN, "in.xyz", "--gfn", "2", "--opt", opt_level,
            "--chrg", str(charge), "--uhf", str(uhf), "-P", str(nprocs),
        ]
        with open(tmp / "xtb.out", "w") as out:
            subprocess.run(args, cwd=tmp, stdout=out, stderr=subprocess.STDOUT)
        opt_xyz = tmp / "xtbopt.xyz"
        if not opt_xyz.exists():
            raise RuntimeError("xtb produced no xtbopt.xyz (optimisation failed)")
        relaxed = read(opt_xyz, format="xyz")
        # Energy: xtb writes "energy: <Eh> gnorm: ..." on the xtbopt.xyz comment line.
        comment = opt_xyz.read_text().splitlines()[1]
        m = re.search(r"energy:\s*(-?\d+\.\d+)", comment)
        if m is None:  # fallback: scrape the xtb log
            m = re.search(r"TOTAL ENERGY\s+(-?\d+\.\d+)", (tmp / "xtb.out").read_text())
        if m is None:
            raise RuntimeError("could not parse GFN2 energy")
        return relaxed.get_positions(), float(m.group(1)) * HARTREE_TO_EV


def optimize_conformers_gfn2(
    conformers_xyz: Path,
    *,
    ref_bonds: set,
    charge: int,
    spin: int,
    bond_tol: float,
    nprocs: int,
    opt_level: str,
    allow_bond_changes: bool,
    max_confs: int = 0,
) -> tuple[list[Atoms], list[float], dict[str, int]]:
    """GFN2-opt every CREST conformer, dropping ones whose bond graph drifts vs the input.

    CREST writes ``crest_conformers.xyz`` energy-sorted, so ``max_confs > 0`` optimises only the
    N lowest-energy conformers (a speedup when CREST emits a wide ensemble).
    """
    confs = read(conformers_xyz, index=":", format="xyz")
    if not isinstance(confs, list):
        confs = [confs]
    n_total = len(confs)
    if max_confs and len(confs) > max_confs:
        confs = confs[:max_confs]
    optimized: list[Atoms] = []
    energies: list[float] = []
    stats = {"input": n_total, "relaxed": len(confs), "opt_failed": 0, "bond_changed": 0, "kept": 0}
    for i, atoms in enumerate(confs):
        syms = atoms.get_chemical_symbols()
        coords = atoms.get_positions()
        try:
            relaxed_coords, energy = optimize_gfn2(
                syms, coords, charge=charge, spin=spin, nprocs=nprocs, opt_level=opt_level
            )
        except Exception as e:  # noqa: BLE001
            print(f"  conf {i:04d}: GFN2 opt failed ({str(e).splitlines()[0][:120]})", file=sys.stderr)
            stats["opt_failed"] += 1
            continue
        added, removed = diff_bond_graphs(syms, relaxed_coords, bonds_before=ref_bonds, bond_tol=bond_tol)
        if (added or removed) and not allow_bond_changes:
            print(f"  conf {i:04d}: bond graph changed (added={len(added)}, removed={len(removed)}) -- dropped",
                  file=sys.stderr)
            stats["bond_changed"] += 1
            continue
        optimized.append(Atoms(symbols=syms, positions=relaxed_coords))
        energies.append(energy)
        stats["kept"] += 1
    return optimized, energies, stats


def prune_with_prism(conformers: list[Atoms], xyz_path: Path) -> tuple[list[Atoms], list[int]]:
    """Run PRISM rotation-corrected RMSD pruning on a conformer ensemble."""
    from prism_pruner.conformer_ensemble import ConformerEnsemble
    from prism_pruner.pruner import prune

    ensemble = ConformerEnsemble.from_xyz(xyz_path)
    _, mask = prune(ensemble.coords, ensemble.atoms, rot_corr_rmsd_pruning=True)
    keep_idx = [i for i, k in enumerate(mask) if k]
    return [conformers[i] for i in keep_idx], keep_idx


def generate_conformers(
    input_xyz: Path,
    out_dir: Path,
    *,
    charge: int,
    spin: int,
    nprocs: int,
    ewin: float,
    bond_tol: float,
    opt_level: str,
    allow_bond_changes: bool,
    keep_scratch: bool,
    max_confs: int = 0,
    crest_only: bool = False,
    skip_crest: bool = False,
) -> dict:
    """Run the full conformer pipeline end-to-end on a single complex."""
    out_dir.mkdir(parents=True, exist_ok=True)
    crest_dir = out_dir / "crest"
    crest_xyz = crest_dir / "crest_conformers.xyz"

    # --- CREST phase ---
    if skip_crest:
        if not crest_xyz.exists():
            raise FileNotFoundError(f"skip_crest=True but {crest_xyz} not found")
    elif crest_xyz.exists():
        print(f"  CREST: reusing existing {crest_xyz.name}", file=sys.stderr)
    else:
        print(f"  CREST (GFN-FF, --cmetal, chrg={charge:+d})", file=sys.stderr)
        crest_xyz = run_crest(input_xyz, crest_dir, charge=charge, nprocs=nprocs, ewin=ewin)
        if not crest_xyz.exists():
            raise RuntimeError(f"CREST produced no conformers (see {crest_dir / 'crest.err'})")
    n_crest = len(read(crest_xyz, index=":", format="xyz"))
    print(f"  CREST: {n_crest} conformers", file=sys.stderr)
    if crest_only:
        return {"n_crest": n_crest, "phase": "crest_only", "crest_xyz": str(crest_xyz)}

    # Reference bond graph from the input molSimplify geometry.
    ref_atoms, ref_coords = _parse_xyz(input_xyz)
    _detect_metal(ref_atoms, require="Ir")  # sanity-check exactly one Ir
    ref_bonds = _bond_edges(ref_atoms, ref_coords, bond_tol=bond_tol)

    # --- GFN2 opt + bond-graph filter ---
    optimized, energies, opt_stats = optimize_conformers_gfn2(
        crest_xyz, ref_bonds=ref_bonds, charge=charge, spin=spin, bond_tol=bond_tol,
        nprocs=nprocs, opt_level=opt_level, allow_bond_changes=allow_bond_changes, max_confs=max_confs,
    )
    print(f"  GFN2-opt: kept {opt_stats['kept']}/{opt_stats['relaxed']} relaxed "
          f"(of {opt_stats['input']} CREST; failed={opt_stats['opt_failed']}, "
          f"bond_changed={opt_stats['bond_changed']})", file=sys.stderr)

    fallback = None
    if optimized:
        # Sort by GFN2 energy so PRISM keeps the lowest-energy representatives.
        order = sorted(range(len(energies)), key=lambda k: energies[k])
        optimized = [optimized[i] for i in order]
        energies = [energies[i] for i in order]
        opt_xyz = out_dir / "optimized.xyz"
        write(opt_xyz, optimized, format="xyz")
        # --- PRISM pruning ---
        pruned, kept_idx = prune_with_prism(optimized, opt_xyz)
        pruned_energies = [energies[i] for i in kept_idx]
        print(f"  PRISM kept {len(pruned)}/{len(optimized)}", file=sys.stderr)
    else:
        # Nothing survived GFN2 + bond-graph checks. Don't drop the datapoint: keep the original
        # molSimplify geometry as the (sole) conformer. Its energy is left null -- it's the
        # unrelaxed input, not a GFN2 minimum -- and the fallback is flagged in energies.json.
        print("  WARNING: all conformers failed GFN2/bond-graph -> keeping the original input geometry",
              file=sys.stderr)
        pruned = [read(input_xyz, format="xyz")]
        pruned_energies = [None]
        fallback = "original_geometry"

    # --- Save outputs (sorted by GFN2 energy; PRISM preserves order). ---
    write(out_dir / "conformers.xyz", pruned, format="xyz")
    best_path = out_dir / "best_conformer.xyz"
    write(best_path, pruned[0], format="xyz")
    individual = out_dir / "individual"
    shutil.rmtree(individual, ignore_errors=True)  # clear stale conformers (e.g. from a prior run)
    individual.mkdir(exist_ok=True)
    for i, atoms in enumerate(pruned):
        write(individual / f"conformer-{i + 1:04d}.xyz", atoms, format="xyz")
    (out_dir / "uma_optimized.xyz").unlink(missing_ok=True)  # remove stale UMA-era intermediate
    summary = {
        "method": METHOD,
        "fallback": fallback,  # None normally; "original_geometry" if all conformers failed checks
        "charge": charge,
        "spin": spin,
        "n_crest": n_crest,
        "n_relaxed": opt_stats["relaxed"],
        "n_opt_failed": opt_stats["opt_failed"],
        "n_bond_changed": opt_stats["bond_changed"],
        "n_pruned": len(pruned),
        "best_gfn2_eV": pruned_energies[0],
        "gfn2_energies_eV": pruned_energies,
        "best_xyz_path": str(best_path),
    }
    with open(out_dir / "energies.json", "w") as f:
        json.dump(summary, f, indent=2)

    if not keep_scratch:
        for child in crest_dir.iterdir():
            if child.name == "crest_conformers.xyz":
                continue
            shutil.rmtree(child, ignore_errors=True) if child.is_dir() else child.unlink(missing_ok=True)

    if fallback:
        print(f"  done: FALLBACK to original geometry (no GFN2 energy) -> {best_path}", file=sys.stderr)
    else:
        print(f"  done: {len(pruned)} ranked conformers, best GFN2 = {pruned_energies[0]:.6f} eV -> {best_path}",
              file=sys.stderr)
    return summary


def list_geoms(geom_dir: Path) -> list[Path]:
    """All molSimplify .xyz geometries."""
    return sorted(geom_dir.glob("*.xyz"))


def is_done(out_dir: Path, crest_only: bool) -> bool:
    """Whether a complex is already finished for the requested phase.

    For the full/opt phase a complex counts as done only if its result is GFN2 (so UMA-era
    outputs are NOT skipped -- they get regenerated).
    """
    if crest_only:
        return (out_dir / "crest" / "crest_conformers.xyz").exists()
    energies_json = out_dir / "energies.json"
    if not (out_dir / "best_conformer.xyz").exists() or not energies_json.exists():
        return False
    try:
        return json.loads(energies_json.read_text()).get("method") == METHOD
    except Exception:  # noqa: BLE001
        return False


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", help="Path to a single molSimplify .xyz.")
    src.add_argument("--all", action="store_true", help="Sweep every .xyz under --geom-dir (in-process).")
    p.add_argument("--geom-dir", default=str(GEOM_DIR), help="molSimplify geometry directory (for --all).")
    p.add_argument("--out-base", default=str(OUT_BASE), help="Output base dir (per-complex subdirs).")
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip complexes already finished for the phase (GFN2 result for opt/all).")
    p.add_argument("--charge", type=int, default=None, help="Override net charge (default: auto from ligand key).")
    p.add_argument("--spin", type=int, default=1, help="Spin multiplicity (default 1 = singlet).")
    p.add_argument("--nprocs", type=int, default=4, help="Threads for CREST and each xtb opt (-T / -P).")
    p.add_argument("--ewin", type=float, default=20.0, help="CREST energy window (kcal/mol).")
    p.add_argument("--bond-tol", type=float, default=0.4, help="Bond perception tolerance (Å).")
    p.add_argument("--opt-level", default="normal", help="xtb --opt level (crude/sloppy/loose/normal/tight/...).")
    p.add_argument("--max-confs", type=int, default=0,
                   help="Optimise only the N lowest-energy CREST conformers per complex (0 = all).")
    p.add_argument("--allow-bond-changes", action="store_true", help="Keep conformers whose bond graph drifts.")
    p.add_argument("--keep-scratch", action="store_true", help="Keep CREST scratch after the run.")
    p.add_argument("--phase", choices=["all", "crest", "opt"], default="all",
                   help="all: CREST+GFN2+PRISM. crest: stop after CREST. opt: GFN2+PRISM on existing CREST.")
    p.add_argument("--shard", default="0/1",
                   help="Process only shard I of N as 'I/N' (0-based), for splitting --all across processes.")
    return p.parse_args()


def _charge_for(stem: str, override: int | None) -> int:
    return override if override is not None else complex_charge(stem)


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    crest_only = args.phase == "crest"
    skip_crest = args.phase == "opt"
    out_base = Path(args.out_base)

    def kwargs_for(charge: int) -> dict:
        return dict(
            charge=charge, spin=args.spin, nprocs=args.nprocs, ewin=args.ewin, bond_tol=args.bond_tol,
            opt_level=args.opt_level, max_confs=args.max_confs, allow_bond_changes=args.allow_bond_changes,
            keep_scratch=args.keep_scratch, crest_only=crest_only, skip_crest=skip_crest,
        )

    # Single complex.
    if args.input:
        in_path = Path(args.input)
        out_dir = out_base / in_path.stem
        if args.skip_existing and is_done(out_dir, crest_only):
            print(f"{in_path.stem}: already done, skipping", file=sys.stderr)
            return
        charge = _charge_for(in_path.stem, args.charge)
        generate_conformers(in_path, out_dir, **kwargs_for(charge))
        return

    # In-process sweep.
    targets = list_geoms(Path(args.geom_dir))
    if not targets:
        sys.exit(f"no .xyz found under {args.geom_dir}")

    run = [t for t in targets if not (args.skip_existing and is_done(out_base / t.stem, crest_only))]
    shard_id, n_shards = (int(x) for x in args.shard.split("/"))
    if n_shards > 1:
        run = [t for idx, t in enumerate(run) if idx % n_shards == shard_id]
    print(f"sweeping {len(run)}/{len(targets)} complexes (phase={args.phase}, shard={args.shard})", file=sys.stderr)

    n_ok = n_fail = 0
    t0 = time.time()
    for i, xyz in enumerate(run, 1):
        charge = _charge_for(xyz.stem, args.charge)
        print(f"\n[{i}/{len(run)}] {xyz.stem} (chrg={charge:+d})", file=sys.stderr)
        try:
            generate_conformers(xyz, out_base / xyz.stem, **kwargs_for(charge))
            n_ok += 1
        except Exception as e:  # noqa: BLE001
            print(f"  FAIL: {str(e).splitlines()[0][:200]}", file=sys.stderr)
            n_fail += 1
    print(f"\nfinished in {(time.time() - t0) / 60:.1f} min: {n_ok} ok, {n_fail} failed", file=sys.stderr)


if __name__ == "__main__":
    main()
