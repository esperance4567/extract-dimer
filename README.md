# Dimer Extraction Manual

## Overview

This toolset extracts dimer pairs from GROMACS `.gro` files and writes them as `.pxyz files`. A dimer is defined as a pair of molecules where the minimum interatomic distance falls within a user-specified range. The first molecule in each `.gro` file is always used as the reference; a partner molecule is selected from the remaining molecules in the same file.

Two sampling strategies are supported:

- **Random**: dimers are drawn freely from any `.gro` file within the specified distance range
- **Uniform**: the distance range is divided into equal-width bins and dimers are drawn evenly across all bins, producing a flat distance distribution


## Files

| File | Description |
| --- | --- |
| `helper_dimer.py` | Core functions for parsing, distance calculation, dimer selection, and writing output |
| `extract_dimer.py` | Main script; handles user arguments, directory checks, pre-parsing, and sampling |

## Requirements

- Python 3.10+
- NumPy


## Directory Structure

Before running the script, your working directory must look like this:

```
project/
├── extract_dimer.py
├── helper_dimer.py
├── gro_files/          # input: must contain at least one .gro file
│   ├── frame001.gro
│   ├── frame002.gro
│   └── ...
└── pxyz_files/         # output: must exist and be empty before running
```

- `gro_files/` must exist and contain at least one `.gro` file
- `pxyz_files/` must exist and be empty — the script will not run if it already contains `.pxyz` files, to prevent accidental overwriting


## Usage

### Random Sampling

```bash
python extract_dimer.py -r <gro_dir> <min_r> <max_r> [n_dimers]
```

### Uniform Sampling

```bash
python extract_dimer.py -u <gro_dir> <min_r> <max_r> <bin_width> [n_dimers]
```

## Arguments

| Argument | Required | Description |
| --- | --- | --- |
| `-r` / `-u` | Yes | Sampling method: `-r` for random, `-u` for uniform |
| `<gro_dir>` | Yes | Path to directory containing `.gro` files |
| `<min_r>` | Yes | Minimum intermolecular distance in Å |
| `<max_r>` | Yes | Maximum intermolecular distance in Å |
| `<bin_width>` | Yes (uniform only) | Width of each distance bin in Å |
| `[n_dimers]` | No | Number of dimers to extract. Defaults to the number of `.gro` files |

**Note**: All distances are specified in Ångströms (Å). Internally, the script converts to nanometres (nm) since .gro files use nm.


## Examples

**Extract dimers with random sampling, distance range 6–12 Å:**

```bash
python extract_dimer.py -r gro_files 6.0 12.0
```

**Same as above, but extract exactly 500 dimers:**

```bash
python extract_dimer.py -r gro_files 6.0 12.0 500
```

**Extract dimers with uniform sampling, bin width 0.06 Å:**

```bash
python extract_dimer.py -u gro_files 6.0 12.0 0.06
```

**Uniform sampling, 1000 dimers, bin width 0.1 Å:**

```bash
python extract_dimer.py -u gro_files 6.0 12.0 0.1 1000
```

## Output

Each extracted dimer is written as a `.pxyz` file in `pxyz_files/`, named sequentially:

```
pxyz_files/
├── final000.pxyz
├── final001.pxyz
├── final002.pxyz
└── ...
```

Each `.pxyz` file has the following format:
```
<total number of atoms>
comment
<atom_type> <x> <y> <z> <residue_id> <mol_tag>
...
```

- Coordinates are in Å
- `mol_tag` defaults to `-9`
- Each file contains exactly 2 molecules (the reference and its partner)


## Sampling Methods in Detail

**Random (`-r`)**

The script cycles through the `.gro` files in sorted order. For each file, it attempts to find a molecule within `[min_r, max_r)` of the reference molecule. If one is found, a dimer is written. If not, the file is skipped and the next is tried. This continues until `n_dimers` dimers have been extracted.

The resulting distance distribution will reflect whatever distances are naturally present in your `.gro` files within the specified range — it will **not** be uniform.

**Uniform (`-u`)**

The range `[min_r, max_r)` is divided into equal-width bins of size `bin_width`. The total `n_dimers` is distributed evenly across bins. A single shared iterator cycles through the `.gro` files across all bins, so no file is over-sampled relative to others.

The resulting distance distribution will be approximately flat across the specified range, which is useful for training machine learning models or computing distance-dependent properties without distance bias.

**Choosing `bin_width`:** a smaller `bin_width` gives finer resolution but requires more `.gro` files to fill each bin. As a rule of thumb, `bin_width` should be small enough to resolve the features you care about, but not so small that individual bins cannot be filled.

## Error Messages

| Error | Cause | Solution |
| --- | --- | --- |
| `Directory 'gro_files' does not exist` | `gro_dir` path is wrong or missing | Check the path and create the directory |
| `Directory 'gro_files' contains no .gro files` | The directory is empty | Add `.gro` files to the directory |
| `Directory 'pxyz_files' does not exist` | Output directory is missing | Create `pxyz_files/` manually |
| `Directory 'pxyz_files' already contains N .pxyz files` | Previous run left files behind | Clear `pxyz_files/` before running |
| `Could not find dimer in range [lo, hi)` | No molecule in a `.gro` file falls in range | Normal during sampling; printed as a warning and the file is skipped |
| `Could not fill bin [lo, hi) after N attempts` | No `.gro` file can satisfy the bin range | Widen the range, increase bin width, or reduce `n_dimers` |

**Notes**

- The script pre-parses all `.gro` files at startup into memory before sampling begins. This avoids repeated disk reads and significantly speeds up extraction for large file sets.
- If `n_dimers` is larger than the number of `.gro` files, the script will cycle through files multiple times. The same file may contribute more than one dimer.
- For reproducibility, consider seeding Python's and NumPy's random number generators before running.
