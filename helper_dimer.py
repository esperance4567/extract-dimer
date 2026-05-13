#!/usr/bin/env python3
"""
helper_dimer.py

Helper functions for parsing GROMACS .gro files, selecting dimer pairs,
and writing output in .pxyz format.
"""
import sys
import numpy as np
import random

def parse_gro(filepath):
    """
    Parse a GROMACS .gro file and return molecular data as numpy arrays.

    Parameters
    ----------
    filepath : str or Path
        Path to the .gro file.

    Returns
    -------
    mol_array : ndarray, shape (n_molecules,)
        Residue ID string for each molecule.
    atomtype_array : ndarray of ndarray, shape (n_molecules,)
        Atom type strings for each molecule.
    coord_array : ndarray of ndarray, shape (n_molecules,)
        Coordinates (nm) for each molecule, shape (n_atoms, 3).
    """
    with open(filepath, 'r') as f:
        lines = f.readlines()
    mol_array      = []
    atomtype_array = []
    coord_array    = []
    current_res_id = None
    for line in lines[2:-1]:
        res_id    = line[0:10].strip()
        atom_type = line[10:15].strip()
        x         = float(line[20:28].strip())
        y         = float(line[28:36].strip())
        z         = float(line[36:44].strip())
        if res_id != current_res_id:
            mol_array.append(res_id)
            atomtype_array.append([])
            coord_array.append([])
            current_res_id = res_id
        atomtype_array[-1].append(atom_type)
        coord_array[-1].append((x, y, z))
    mol_array      = np.array(mol_array)
    atomtype_array = np.array([np.array(atoms) for atoms in atomtype_array], dtype=object)
    coord_array    = np.array([np.array(coords) for coords in coord_array], dtype=object)
    return mol_array, atomtype_array, coord_array

def write_pxyz(mol_array, atomtype_array, coord_array, mol_tag=-9, file=sys.stdout):
    """
    Write molecular data to a .pxyz formatted file.

    Coordinates are converted from nm (internal) to Å (output).

    Parameters
    ----------
    mol_array : ndarray
        Residue ID string for each molecule.
    atomtype_array : ndarray of ndarray
        Atom type strings for each molecule.
    coord_array : ndarray of ndarray
        Coordinates (nm) for each molecule, shape (n_atoms, 3).
    mol_tag : int, optional
        Integer tag appended to each atom line. Default is -9.
    file : file-like, optional
        Output file object. Default is stdout.
    """
    total_atoms = sum(len(atoms) for atoms in atomtype_array)
    print(total_atoms, file=file)
    print("comment", file=file)
    for mol, atoms, coords in zip(mol_array, atomtype_array, coord_array):
        for atom, (x, y, z) in zip(atoms, coords):
            print(f"{atom} {x*10:.5f} {y*10:.5f} {z*10:.5f} {mol} {mol_tag}", file=file)

def min_distance(coords_a, coords_b):
    """
    Compute the minimum pairwise distance between two sets of coordinates.

    Parameters
    ----------
    coords_a : array-like, shape (n_a, 3)
        Coordinates of the first molecule.
    coords_b : array-like, shape (n_b, 3)
        Coordinates of the second molecule.

    Returns
    -------
    float
        Minimum distance between any atom in coords_a and any atom in coords_b.
    """
    a = np.array(coords_a, dtype=np.float64)
    b = np.array(coords_b, dtype=np.float64)
    diff = a[:, np.newaxis, :] - b[np.newaxis, :, :]
    return np.sqrt((diff ** 2).sum(axis=-1)).min()

def pick_dimer(min, max, mol_array, atomtype_array, coord_array):
    """
    Select a random dimer pair where the intermolecular distance falls
    within [min, max).

    The first molecule (index 0) is always used as the reference. A random
    partner is chosen from all molecules whose minimum distance to the
    reference falls within the specified range.

    Parameters
    ----------
    min : float
        Minimum intermolecular distance (nm), inclusive.
    max : float
        Maximum intermolecular distance (nm), exclusive.
    mol_array : ndarray
        Residue ID string for each molecule.
    atomtype_array : ndarray of ndarray
        Atom type strings for each molecule.
    coord_array : ndarray of ndarray
        Coordinates (nm) for each molecule, shape (n_atoms, 3).

    Returns
    -------
    mol_array : ndarray, shape (2,)
        Residue IDs of the selected dimer pair.
    atomtype_array : ndarray, shape (2,)
        Atom types of the selected dimer pair.
    coord_array : ndarray, shape (2,)
        Coordinates of the selected dimer pair.

    Raises
    ------
    ValueError
        If no molecule falls within the specified distance range.
    """
    min_dist_list = []
    for i in range(1, len(mol_array)):
        dist = min_distance(coord_array[0], coord_array[i])
        if min <= dist < max:
            min_dist_list.append([i, dist])
    if not min_dist_list:
        raise ValueError(f"Could not find dimer in range [{min:.5f}, {max:.5f})")
    chosen = random.choice(min_dist_list)
    chosen_index, chosen_dist = chosen[0], chosen[1]
    print(f"chosen dimer: {mol_array[0]} - {mol_array[chosen_index]}, {chosen_dist*10:.5f} Å apart")
    mol_array      = mol_array[[0, chosen_index]]
    atomtype_array = atomtype_array[[0, chosen_index]]
    coord_array    = coord_array[[0, chosen_index]]
    return mol_array, atomtype_array, coord_array
