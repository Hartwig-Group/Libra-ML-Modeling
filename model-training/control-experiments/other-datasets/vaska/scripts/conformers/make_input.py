#!/usr/bin/env python3
"""Write input.txt: one absolute .xyz path per line for every molSimplify Vaska geometry.

Usage:
    python make_input.py [--geom-dir DIR] [--output input.txt] [--only-missing]

``--only-missing`` skips complexes whose sorted_conformers.xyz already exists in the
coordinates_molSimplify_conformers/<stem>/ output directory.
"""

import argparse
from pathlib import Path

DEFAULT_GEOM_DIR = Path(
    "/pscratch/sd/n/nhadler/vaska/alternate-datasets/vaska/data/vaskas-space/data/coordinates_molSimplify"
)


def main():
    parser = argparse.ArgumentParser(description="Generate input.txt of molSimplify .xyz paths.")
    parser.add_argument("--geom-dir", type=Path, default=DEFAULT_GEOM_DIR)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "input.txt")
    parser.add_argument("--only-missing", action="store_true",
                        help="Skip complexes whose CREST ensemble (crest/crest_conformers.xyz) already exists.")
    args = parser.parse_args()

    out_base = args.geom_dir.parent / "coordinates_molSimplify_conformers"
    xyz_files = sorted(args.geom_dir.glob("*.xyz"))

    lines = []
    skipped = 0
    for f in xyz_files:
        if args.only_missing and (out_base / f.stem / "crest" / "crest_conformers.xyz").exists():
            skipped += 1
            continue
        lines.append(str(f.resolve()))

    args.output.write_text("\n".join(lines) + ("\n" if lines else ""))
    print(f"Wrote {len(lines)} paths to {args.output} (skipped {skipped} already-done, {len(xyz_files)} total).")


if __name__ == "__main__":
    main()
