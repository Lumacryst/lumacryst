#!/usr/bin/env bash
# The same kind of work from a terminal, with no window.
#
#     bash 07_command_line.sh [output-folder]
#
# Options are applied in the order they are written.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:-$here/output}"
mkdir -p "$out"

# a 2 x 2 x 1 supercell of a slab with more vacuum, as a POSCAR
lumacryst "$here/structures/Pt111_slab.vasp" --duplicate 2 2 1 --vacuum c 20 -o "$out/Pt111_2x2.vasp"

# the same steps printed as a Python script instead of being run
lumacryst "$here/structures/NaCl.cif" --duplicate 2 2 2 --rattle 0.02 --python > "$out/nacl_steps.py"

# convert every CIF in the folder to extended XYZ
lumacryst convert "$here"/structures/*.cif --to extxyz -d "$out/converted"

# are two files the same structure?
lumacryst compare "$here/structures/Pt111_slab.vasp" "$out/Pt111_2x2.vasp" || true

# a picture (needs the gui extra; add --pathtrace for the publication renderer)
lumacryst render "$here/structures/SrTiO3.cif" -o "$out/SrTiO3.png" --size 1200x900 || \
  echo "no picture: rendering needs a graphics adapter (try LUMACRYST_SAFE_MODE=1)"

echo "results are in $out"
