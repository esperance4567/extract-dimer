#!/usr/bin/env python3
import pytest
import numpy as np
from io import StringIO
from helper_dimer import parse_gro, min_distance, pick_dimer, write_pxyz

# ── fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def simple_gro(tmp_path):
    """Two molecules, 3 atoms each, at known positions."""
    content = (
        "title\n"
        "6\n"
        "    1MOL      A    1   0.000   0.000   0.000\n"
        "    1MOL      B    2   0.100   0.000   0.000\n"
        "    1MOL      C    3   0.200   0.000   0.000\n"
        "    2MOL      A    4   0.500   0.000   0.000\n"
        "    2MOL      B    5   0.600   0.000   0.000\n"
        "    2MOL      C    6   0.700   0.000   0.000\n"
        "   1.00000   1.00000   1.00000\n"
    )
    p = tmp_path / "simple.gro"
    p.write_text(content)
    return p

@pytest.fixture
def single_mol_gro(tmp_path):
    """Single molecule, 2 atoms."""
    content = (
        "title\n"
        "2\n"
        "    1MOL      A    1   0.100   0.000   0.000\n"
        "    1MOL      B    2   0.200   0.000   0.000\n"
        "   1.00000   1.00000   1.00000\n"
    )
    p = tmp_path / "single.gro"
    p.write_text(content)
    return p

@pytest.fixture
def parsed_simple(simple_gro):
    return parse_gro(simple_gro)

@pytest.fixture
def multi_mol_arrays():
    """5 molecules along the x-axis at known distances from mol 0."""
    n_mols = 5
    mol_array = np.array([f"{i+1}MOL" for i in range(n_mols)])
    atomtype_array = np.array([np.array(["A", "B"]) for _ in range(n_mols)], dtype=object)
    positions = [0.0, 0.3, 0.5, 0.7, 1.0]
    coord_array = np.array([
        np.array([[pos, 0.0, 0.0], [pos + 0.05, 0.0, 0.0]], dtype=np.float64)
        for pos in positions
    ], dtype=object)
    return mol_array, atomtype_array, coord_array

# ── parse_gro ─────────────────────────────────────────────────────────────────

class TestParseGro:
    def test_mol_count(self, parsed_simple):
        mol_array, _, _ = parsed_simple
        assert len(mol_array) == 2

    def test_mol_names(self, parsed_simple):
        mol_array, _, _ = parsed_simple
        assert list(mol_array) == ["1MOL", "2MOL"]

    def test_atom_count_per_mol(self, parsed_simple):
        _, atomtype_array, _ = parsed_simple
        assert len(atomtype_array[0]) == 3
        assert len(atomtype_array[1]) == 3

    def test_atom_types(self, parsed_simple):
        _, atomtype_array, _ = parsed_simple
        assert list(atomtype_array[0]) == ["A", "B", "C"]
        assert list(atomtype_array[1]) == ["A", "B", "C"]

    def test_coord_values(self, parsed_simple):
        _, _, coord_array = parsed_simple
        np.testing.assert_allclose(coord_array[0][0].astype(np.float64), [0.0, 0.0, 0.0])
        np.testing.assert_allclose(coord_array[1][0].astype(np.float64), [0.5, 0.0, 0.0])

    def test_coord_shape(self, parsed_simple):
        _, _, coord_array = parsed_simple
        assert coord_array[0].shape == (3, 3)
        assert coord_array[1].shape == (3, 3)

    def test_single_molecule(self, single_mol_gro):
        mol_array, atomtype_array, coord_array = parse_gro(single_mol_gro)
        assert len(mol_array) == 1
        assert len(atomtype_array[0]) == 2

# ── min_distance ──────────────────────────────────────────────────────────────

class TestMinDistance:
    def test_identical_single_atoms(self):
        a = np.array([[0.0, 0.0, 0.0]])
        b = np.array([[0.0, 0.0, 0.0]])
        assert min_distance(a, b) == pytest.approx(0.0)

    def test_known_distance(self):
        a = np.array([[0.0, 0.0, 0.0]])
        b = np.array([[3.0, 4.0, 0.0]])
        assert min_distance(a, b) == pytest.approx(5.0)

    def test_picks_minimum(self):
        a = np.array([[0.0, 0.0, 0.0]])
        b = np.array([[1.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
        assert min_distance(a, b) == pytest.approx(1.0)

    def test_symmetric(self):
        a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        b = np.array([[7.0, 8.0, 9.0]])
        assert min_distance(a, b) == pytest.approx(min_distance(b, a))

# ── pick_dimer ────────────────────────────────────────────────────────────────

class TestPickDimer:
    def test_returns_two_molecules(self, multi_mol_arrays):
        mol_array, atomtype_array, coord_array = multi_mol_arrays
        mol_out, atoms_out, coords_out = pick_dimer(0.25, 0.55, mol_array, atomtype_array, coord_array)
        assert len(mol_out) == 2
        assert len(atoms_out) == 2
        assert len(coords_out) == 2

    def test_first_mol_is_reference(self, multi_mol_arrays):
        mol_array, atomtype_array, coord_array = multi_mol_arrays
        mol_out, _, _ = pick_dimer(0.25, 0.55, mol_array, atomtype_array, coord_array)
        assert mol_out[0] == mol_array[0]

    def test_chosen_distance_in_range(self, multi_mol_arrays):
        mol_array, atomtype_array, coord_array = multi_mol_arrays
        lo, hi = 0.25, 0.55
        for _ in range(30):
            _, _, coords_out = pick_dimer(lo, hi, mol_array, atomtype_array, coord_array)
            dist = min_distance(coords_out[0], coords_out[1])
            assert lo <= dist < hi

    def test_raises_when_no_dimer_in_range(self, multi_mol_arrays):
        mol_array, atomtype_array, coord_array = multi_mol_arrays
        with pytest.raises(ValueError):
            pick_dimer(99.0, 100.0, mol_array, atomtype_array, coord_array)

    def test_error_message_contains_range(self, multi_mol_arrays):
        mol_array, atomtype_array, coord_array = multi_mol_arrays
        with pytest.raises(ValueError, match=r"99\.00000"):
            pick_dimer(99.0, 100.0, mol_array, atomtype_array, coord_array)

    def test_randomness(self, multi_mol_arrays):
        """Chosen partner should not always be the same molecule over many draws."""
        mol_array, atomtype_array, coord_array = multi_mol_arrays
        chosen = set()
        for _ in range(50):
            mol_out, _, _ = pick_dimer(0.0, 2.0, mol_array, atomtype_array, coord_array)
            chosen.add(mol_out[1])
        assert len(chosen) > 1

    def test_does_not_mutate_input(self, multi_mol_arrays):
        mol_array, atomtype_array, coord_array = multi_mol_arrays
        mol_before    = mol_array.copy()
        coords_before = [c.copy() for c in coord_array]
        pick_dimer(0.25, 0.55, mol_array, atomtype_array, coord_array)
        np.testing.assert_array_equal(mol_array, mol_before)
        for before, after in zip(coords_before, coord_array):
            np.testing.assert_array_equal(before, after)

# ── write_pxyz ────────────────────────────────────────────────────────────────

class TestWritePxyz:
    @pytest.fixture
    def two_mol_data(self):
        mol_array      = np.array(["1MOL", "2MOL"])
        atomtype_array = np.array([np.array(["A", "B"]), np.array(["A", "B"])], dtype=object)
        coord_array    = np.array([
            np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]),
            np.array([[0.5, 0.0, 0.0], [0.6, 0.0, 0.0]]),
        ], dtype=object)
        return mol_array, atomtype_array, coord_array

    def test_atom_count_line(self, two_mol_data):
        buf = StringIO()
        write_pxyz(*two_mol_data, file=buf)
        lines = buf.getvalue().splitlines()
        assert lines[0] == "4"

    def test_comment_line(self, two_mol_data):
        buf = StringIO()
        write_pxyz(*two_mol_data, file=buf)
        lines = buf.getvalue().splitlines()
        assert lines[1] == "comment"

    def test_coordinate_scaling(self, two_mol_data):
        buf = StringIO()
        write_pxyz(*two_mol_data, file=buf)
        lines = buf.getvalue().splitlines()
        assert float(lines[2].split()[1]) == pytest.approx(0.0)    # 0.0 nm → 0.0 Å
        assert float(lines[3].split()[1]) == pytest.approx(1.0)    # 0.1 nm → 1.0 Å

    def test_default_mol_tag(self, two_mol_data):
        buf = StringIO()
        write_pxyz(*two_mol_data, file=buf)
        for line in buf.getvalue().splitlines()[2:]:
            assert line.split()[-1] == "-9"

    def test_custom_mol_tag(self, two_mol_data):
        buf = StringIO()
        write_pxyz(*two_mol_data, mol_tag=42, file=buf)
        for line in buf.getvalue().splitlines()[2:]:
            assert line.split()[-1] == "42"

    def test_total_line_count(self, two_mol_data):
        buf = StringIO()
        write_pxyz(*two_mol_data, file=buf)
        lines = buf.getvalue().splitlines()
        assert len(lines) == 2 + 4    # header + 4 atoms
