"""Tests for NEB end-point compatibility: composition check, supercell matching, interpolation."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from vibroml.utils.neb_utils import (
    check_chemical_compatibility,
    linear_interpolate_structures,
    make_structures_compatible,
)


def _primitive():
    return bulk("NaCl", "rocksalt", a=5.64)              # 2 atoms


def _cubic():
    return bulk("NaCl", "rocksalt", a=5.70, cubic=True)  # 8 atoms, same composition


def test_chemical_compatibility():
    assert check_chemical_compatibility(_primitive(), _cubic())
    assert not check_chemical_compatibility(_primitive(), bulk("KCl", "rocksalt", a=6.3))
    na2cl = Atoms("Na2Cl", positions=[[0, 0, 0], [1.5, 0, 0], [0, 1.5, 0]], cell=[5, 5, 5], pbc=True)
    assert not check_chemical_compatibility(_primitive(), na2cl)


def test_make_structures_compatible_matches_size_and_species():
    initial, final = make_structures_compatible(_primitive(), _cubic())
    assert len(initial) == len(final) == 8
    # atom i is the same species in both end points, so interpolation never swaps elements
    assert initial.get_chemical_symbols() == final.get_chemical_symbols()


def test_incompatible_structures_raise():
    with pytest.raises(ValueError):
        make_structures_compatible(_primitive(), bulk("KCl", "rocksalt", a=6.3))


def test_linear_interpolation():
    n_images = 3
    images = linear_interpolate_structures(_primitive(), _cubic(), n_images)
    initial, final = make_structures_compatible(_primitive(), _cubic())

    assert len(images) == n_images + 2
    assert {len(img) for img in images} == {8}
    np.testing.assert_allclose(images[0].positions, initial.positions)
    np.testing.assert_allclose(images[-1].positions, final.positions)
    # the middle image's cell is the average of the end-point cells
    np.testing.assert_allclose(images[2].cell, 0.5 * (initial.cell + final.cell))
