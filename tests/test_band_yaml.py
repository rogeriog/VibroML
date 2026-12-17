"""Tests for loading an eigenmode from an existing band.yaml (--band_yaml_path)."""

import os
import subprocess
import sys

import numpy as np
import pytest
import yaml

from vibroml.utils.phonon_utils import load_eigenmode_from_band_yaml

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
BAND_YAML = os.path.join(TESTS_DIR, "other", "simple_cubic_band.yaml")
CIF = os.path.join(TESTS_DIR, "test_structures", "simple_cubic.cif")


def _gamma_band0_from_file():
    data = yaml.safe_load(open(BAND_YAML))
    point = next(p for p in data["points"] if np.allclose(p["q-point"], [0, 0, 0]))
    band = point["bands"][0]
    vec = np.array([[c[0] + 1j * c[1] for c in atom] for atom in band["eigenvector"]])
    return band["frequency"], vec


def test_load_eigenmode_from_band_yaml():
    frequency, eigenvector, lattice, natom = load_eigenmode_from_band_yaml(
        BAND_YAML, np.array([0.0, 0.0, 0.0]), 0
    )
    ref_frequency, ref_vector = _gamma_band0_from_file()

    assert natom == 2
    assert lattice.shape == (3, 3)
    assert eigenvector.shape == (2, 3)
    assert frequency == pytest.approx(ref_frequency)
    np.testing.assert_allclose(eigenvector, ref_vector)


def test_load_eigenmode_missing_q_point_returns_none():
    result = load_eigenmode_from_band_yaml(BAND_YAML, np.array([0.123, 0.456, 0.0]), 0)
    assert result == (None, None, None, None)


@pytest.mark.slow
def test_command_line_interface(tmp_path):
    """Displaced supercell from a band.yaml mode through the command line (loads MACE)."""
    cmd = [sys.executable, "-m", "vibroml.main", "--cif", CIF,
           "--band_yaml_path", BAND_YAML, "--q", "0.0,0.0,0.0", "--band_idx", "0",
           "--displacement", "0.1", "--engine", "mace", "--no-relax", "--units", "THz"]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=tmp_path, timeout=1800)

    assert result.returncode == 0, result.stderr[-2000:]
    summaries = list(tmp_path.rglob("*_preloaded_eigenmode_summary.txt"))
    assert summaries, "no preloaded-eigenmode summary written"
