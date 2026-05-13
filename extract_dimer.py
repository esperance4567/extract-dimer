#!/usr/bin/env python3
"""
extract_dimer.py

Extract dimer pairs from a set of GROMACS .gro files and write them as
.pxyz files. Supports random and uniform-by-distance sampling.

Usage:
  Random:  python extract_dimer.py -r <gro_dir> <min_r> <max_r> [n_dimers]
  Uniform: python extract_dimer.py -u <gro_dir> <min_r> <max_r> <bin_width> [n_dimers]
  All distances in Å.
"""
import sys
from pathlib import Path
from itertools import cycle
from helper_dimer import pick_dimer, write_pxyz, parse_gro
import numpy as np

def gen_bins(min_r, max_r, bin_width):
    """
    Generate contiguous distance bins over [min_r, max_r].

    Parameters
    ----------
    min_r : float
        Lower bound of the range (nm).
    max_r : float
        Upper bound of the range (nm).
    bin_width : float
        Width of each bin (nm).

    Returns
    -------
    list of tuple
        List of (lo, hi) bin edges, each rounded to 5 decimal places.
    """
    n_edges = round((max_r - min_r) / bin_width) + 1
    edges = np.round(np.linspace(min_r, max_r, n_edges), 5)
    bins = [(edges[i], edges[i+1]) for i in range(len(edges) - 1)]
    return bins

def usage():
    """Print usage instructions and exit."""
    print("Usage:")
    print("  Random:  python extract_dimer.py -r <gro_dir> <min_r> <max_r> [n_dimers]")
    print("  Uniform: python extract_dimer.py -u <gro_dir> <min_r> <max_r> <bin_width> [n_dimers]")
    print("  All distances in Å")
    sys.exit(1)

# --- argument parsing ---
if len(sys.argv) < 5:
    usage()

sampling_flag = sys.argv[1]
if sampling_flag == "-r":
    if len(sys.argv) not in (5, 6):
        usage()
    gro_dir_arg      = sys.argv[2]
    min_r            = round(float(sys.argv[3]) / 10, 5)    # Å to nm
    max_r            = round(float(sys.argv[4]) / 10, 5)    # Å to nm
    bin_width        = None
    sampling_method  = "random"
    target_num_dimer = int(sys.argv[5]) if len(sys.argv) == 6 else None
elif sampling_flag == "-u":
    if len(sys.argv) not in (6, 7):
        usage()
    gro_dir_arg      = sys.argv[2]
    min_r            = round(float(sys.argv[3]) / 10, 5)    # Å to nm
    max_r            = round(float(sys.argv[4]) / 10, 5)    # Å to nm
    bin_width        = round(float(sys.argv[5]) / 10, 5)    # Å to nm
    sampling_method  = "uniform"
    target_num_dimer = int(sys.argv[6]) if len(sys.argv) == 7 else None
else:
    usage()

# --- directory checks ---
gro_dir  = Path(gro_dir_arg)
pxyz_dir = Path("pxyz_files")

if not gro_dir.exists():
    raise FileNotFoundError(f"Directory '{gro_dir}' does not exist.")
gro_paths = sorted(gro_dir.glob("*.gro"))
if not gro_paths:
    raise FileNotFoundError(f"Directory '{gro_dir}' contains no .gro files.")

if not pxyz_dir.exists():
    raise FileNotFoundError(f"Directory '{pxyz_dir}' does not exist.")
existing_pxyz = list(pxyz_dir.glob("*.pxyz"))
if existing_pxyz:
    raise FileExistsError(f"Directory '{pxyz_dir}' already contains {len(existing_pxyz)} .pxyz file(s). Clear it before running.")

# --- parameters ---
if target_num_dimer is None:
    target_num_dimer = len(gro_paths)
max_attempts_per_bin = len(gro_paths)

# --- pre-parse all gro files ---
print("Pre-parsing .gro files...")
parsed = {p: parse_gro(p) for p in gro_paths}
print(f"Parsed {len(parsed)} .gro files.")

# --- sampling ---
match sampling_method:
    case "random":
        # Cycle through .gro files indefinitely until target_num_dimer is reached.
        # Each file is attempted once per cycle; files that yield no valid dimer
        # in [min_r, max_r) are skipped and a warning is printed.
        count = 0
        for gro_path in cycle(gro_paths):
            mol_array, atomtype_array, coord_array = parsed[gro_path]
            try:
                mol_out, atoms_out, coords_out = pick_dimer(min_r, max_r, mol_array, atomtype_array, coord_array)
                with open(pxyz_dir / f"final{count:03d}.pxyz", "w") as f:
                    write_pxyz(mol_out, atoms_out, coords_out, file=f)
                print(f"selected from {gro_path}")
                count += 1
            except ValueError as e:
                print(e)
            if count == target_num_dimer:
                break

    case "uniform":
        # Divide [min_r, max_r) into equal-width bins and distribute
        # target_num_dimer evenly across them. Any remainder is distributed
        # randomly so the total count is exact.
        bins       = gen_bins(min_r, max_r, bin_width)
        n_bins     = len(bins)
        base       = target_num_dimer // n_bins
        remainder  = target_num_dimer % n_bins
        counts     = [base] * n_bins
        for i in np.random.choice(n_bins, remainder, replace=False):
            counts[i] += 1

        # Use a single shared cycle iterator across all bins so that .gro files
        # are visited in order regardless of bin boundaries. This ensures no
        # file is over-sampled relative to others.
        global_count = 0
        gro_cycle    = cycle(gro_paths)
        for (lo, hi), quota in zip(bins, counts):
            # Fill each bin until its quota is met. If a full pass through all
            # .gro files yields no valid dimer for this bin, raise an error
            # rather than looping indefinitely.
            bin_count = 0
            attempts  = 0
            while bin_count < quota:
                if attempts >= max_attempts_per_bin:
                    raise RuntimeError(
                        f"Could not fill bin [{lo*10:.5f}, {hi*10:.5f}) Å after {attempts} attempts. "
                        f"Consider widening the range or reducing target_num_dimer."
                    )
                gro_path = next(gro_cycle)
                mol_array, atomtype_array, coord_array = parsed[gro_path]
                try:
                    mol_out, atoms_out, coords_out = pick_dimer(lo, hi, mol_array, atomtype_array, coord_array)
                    with open(pxyz_dir / f"final{global_count:03d}.pxyz", "w") as f:
                        write_pxyz(mol_out, atoms_out, coords_out, file=f)
                    print(f"selected from {gro_path}")
                    bin_count    += 1
                    global_count += 1
                except ValueError as e:
                    print(e)
                attempts += 1

    case _:
        raise ValueError(f"Unknown sampling method '{sampling_method}'. Choose 'random' or 'uniform'.")
