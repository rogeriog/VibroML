"""Tests for --slab mode (2D slab with vacuum along the third cell vector)."""
import numpy as np
import pytest
from ase.build import fcc111
from ase.calculators.emt import EMT
from ase.io import read

from vibroml.utils.utils import parse_supercell_dimensions
from vibroml.utils.structure_utils import (
    filter_supercells_by_atom_count,
    generate_random_displaced_structures,
)
from vibroml.utils.relaxation_utils import relax_structure


@pytest.fixture
def slab_mode(monkeypatch):
    monkeypatch.setenv("VIBROML_SLAB", "1")


@pytest.fixture
def cu_slab():
    atoms = fcc111("Cu", size=(1, 1, 3), vacuum=10.0)
    atoms.pbc = True
    return atoms


def test_supercell_dims_bulk_unchanged(monkeypatch):
    monkeypatch.delenv("VIBROML_SLAB", raising=False)
    assert parse_supercell_dimensions("4") == (4, 4, 4)
    assert parse_supercell_dimensions("3,3,2") == (3, 3, 2)


def test_supercell_dims_slab(slab_mode):
    assert parse_supercell_dimensions("4") == (4, 4, 1)
    assert parse_supercell_dimensions((3, 3, 3)) == (3, 3, 1)


def test_supercell_variants_slab(slab_mode, cu_slab):
    variants = [(2, 2, 2), (2, 2, 1), (3, 3, 3)]
    assert filter_supercells_by_atom_count(cu_slab, variants, None) == [(2, 2, 1), (3, 3, 1)]


def test_random_structures_keep_vacuum_axis(slab_mode, cu_slab, tmp_path):
    files = generate_random_displaced_structures(
        cu_slab, [0.05, 0.1], [(2, 2, 2)], str(tmp_path), 1, "cu",
        cell_transformation_vector=(0.05, 0.05, 0.3, 10.0, 10.0, 5.0),
        cell_perturbation=True, random_seed=0)
    assert files
    for f in files:
        new = read(f)
        assert len(new) == 4 * len(cu_slab)
        assert np.isclose(new.cell.lengths()[2], cu_slab.cell.lengths()[2])
        assert np.allclose(new.cell.angles()[:2], 90.0)


def test_relax_keeps_vacuum_axis(slab_mode, cu_slab, tmp_path):
    cu_slab.set_cell(cu_slab.cell * [0.97, 0.97, 1.0], scale_atoms=True)
    c0 = cu_slab.cell.copy()[2]
    a0 = cu_slab.cell.lengths()[0]
    cu_slab.calc = EMT()
    relaxed = relax_structure(cu_slab, EMT(), "mace", 0.01, str(tmp_path),
                              str(tmp_path / "cu.cif"), save_trajectory=False)
    assert relaxed is not None
    assert np.allclose(relaxed.cell[2], c0)
    assert not np.isclose(relaxed.cell.lengths()[0], a0)


class _SymmetryBreakingEMT(EMT):
    """EMT plus an anisotropic in-plane stress, mimicking a non-equivariant MLIP."""

    def calculate(self, *args, **kwargs):
        super().calculate(*args, **kwargs)
        if "stress" in self.results:
            self.results["stress"] = self.results["stress"] + np.array([0.02, -0.02, 0, 0, 0, 0])


@pytest.mark.parametrize("fix", [False, True])
def test_fix_symmetry_keeps_hexagonal_cell(slab_mode, monkeypatch, cu_slab, tmp_path, fix):
    if fix:
        monkeypatch.setenv("VIBROML_FIX_SYMMETRY", "1")
    else:
        monkeypatch.delenv("VIBROML_FIX_SYMMETRY", raising=False)
    calc = _SymmetryBreakingEMT()
    cu_slab.calc = calc
    relaxed = relax_structure(cu_slab, calc, "mace", 0.01, str(tmp_path),
                              str(tmp_path / "cu.cif"), save_trajectory=False)
    assert relaxed is not None
    a, b = relaxed.cell.lengths()[:2]
    if fix:
        assert np.isclose(a, b, atol=1e-6)
        assert np.isclose(relaxed.cell.angles()[2], 60.0, atol=1e-4)
        assert relaxed.constraints == []
    else:
        assert not np.isclose(a, b, atol=1e-3)
