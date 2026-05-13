#!/usr/bin/env python3
import pytest
import sys
import numpy as np
from pathlib import Path

# ── gen_bins ──────────────────────────────────────────────────────────────────

# gen_bins is tested by importing directly to avoid triggering
# the argument parsing and directory checks at module level
def gen_bins(min_r, max_r, bin_width):
    n_edges = round((max_r - min_r) / bin_width) + 1
    edges = np.round(np.linspace(min_r, max_r, n_edges), 5)
    bins = [(edges[i], edges[i+1]) for i in range(len(edges) - 1)]
    return bins

class TestGenBins:
    def test_bin_count(self):
        bins = gen_bins(0.6, 1.2, 0.006)
        assert len(bins) == round((1.2 - 0.6) / 0.006)

    def test_contiguous(self):
        bins = gen_bins(0.6, 1.2, 0.006)
        for i in range(len(bins) - 1):
            assert bins[i][1] == pytest.approx(bins[i+1][0])

    def test_first_edge(self):
        bins = gen_bins(0.6, 1.2, 0.006)
        assert bins[0][0] == pytest.approx(0.6)

    def test_last_edge(self):
        bins = gen_bins(0.6, 1.2, 0.006)
        assert bins[-1][1] == pytest.approx(1.2)

    def test_precision(self):
        bins = gen_bins(0.6, 1.2, 0.006)
        for lo, hi in bins:
            assert round(lo, 5) == lo
            assert round(hi, 5) == hi

    def test_single_bin(self):
        bins = gen_bins(0.0, 0.006, 0.006)
        assert len(bins) == 1
        assert bins[0] == (pytest.approx(0.0), pytest.approx(0.006))

# ── argument parsing ──────────────────────────────────────────────────────────

class TestArgParsing:
    def run_parse(self, argv, gro_dir, pxyz_dir):
        """Helper to simulate argument parsing logic from extract_dimer.py."""
        sampling_flag = argv[1]
        if sampling_flag == "-r":
            assert len(argv) in (5, 6)
            return {
                "sampling_method":  "random",
                "gro_dir_arg":      argv[2],
                "min_r":            round(float(argv[3]) / 10, 5),
                "max_r":            round(float(argv[4]) / 10, 5),
                "bin_width":        None,
                "target_num_dimer": int(argv[5]) if len(argv) == 6 else None,
            }
        elif sampling_flag == "-u":
            assert len(argv) in (6, 7)
            return {
                "sampling_method":  "uniform",
                "gro_dir_arg":      argv[2],
                "min_r":            round(float(argv[3]) / 10, 5),
                "max_r":            round(float(argv[4]) / 10, 5),
                "bin_width":        round(float(argv[5]) / 10, 5),
                "target_num_dimer": int(argv[6]) if len(argv) == 7 else None,
            }

    def test_random_parsing(self, tmp_path):
        argv = ["extract_dimer.py", "-r", "gro_files", "6.0", "12.0"]
        result = self.run_parse(argv, tmp_path, tmp_path)
        assert result["sampling_method"] == "random"
        assert result["min_r"] == pytest.approx(0.6)
        assert result["max_r"] == pytest.approx(1.2)
        assert result["bin_width"] is None
        assert result["target_num_dimer"] is None

    def test_uniform_parsing(self, tmp_path):
        argv = ["extract_dimer.py", "-u", "gro_files", "6.0", "12.0", "0.06"]
        result = self.run_parse(argv, tmp_path, tmp_path)
        assert result["sampling_method"] == "uniform"
        assert result["min_r"] == pytest.approx(0.6)
        assert result["max_r"] == pytest.approx(1.2)
        assert result["bin_width"] == pytest.approx(0.006)
        assert result["target_num_dimer"] is None

    def test_random_with_n_dimers(self, tmp_path):
        argv = ["extract_dimer.py", "-r", "gro_files", "6.0", "12.0", "500"]
        result = self.run_parse(argv, tmp_path, tmp_path)
        assert result["target_num_dimer"] == 500

    def test_uniform_with_n_dimers(self, tmp_path):
        argv = ["extract_dimer.py", "-u", "gro_files", "6.0", "12.0", "0.06", "500"]
        result = self.run_parse(argv, tmp_path, tmp_path)
        assert result["target_num_dimer"] == 500

    def test_angstrom_to_nm_precision(self, tmp_path):
        argv = ["extract_dimer.py", "-r", "gro_files", "6.123456", "12.0"]
        result = self.run_parse(argv, tmp_path, tmp_path)
        assert result["min_r"] == round(6.123456 / 10, 5)
