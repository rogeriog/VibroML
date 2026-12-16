"""Tests for the phonopy phonon backend (--phonon-backend phonopy)."""
import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT

pytest.importorskip("phonopy")

from vibroml.utils.phonon_utils import run_phonon_calculation
from vibroml.utils.phonopy_backend import PhonopyPhonons

SUPERCELL = (3, 3, 2)
# Commensurate with SUPERCELL: no image ambiguity, so both backends must agree.
COMMENSURATE_Q = [(0, 0, 0), (1 / 3, 0, 0), (1 / 3, 1 / 3, 0.5), (2 / 3, 1 / 3, 0)]


def _hcp():
    # Two-atom basis, so the per-atom phase convention is exercised.
    return bulk("Cu", "hcp", a=2.55, c=4.16)


def _run(backend, tmp_path, monkeypatch):
    if backend == "phonopy":
        monkeypatch.setenv("VIBROML_PHONON_BACKEND", "phonopy")
    else:
        monkeypatch.delenv("VIBROML_PHONON_BACKEND", raising=False)
    out = tmp_path / backend
    out.mkdir()
    return run_phonon_calculation(_hcp(), EMT(), SUPERCELL, 0.01, str(out))


@pytest.fixture
def both(tmp_path, monkeypatch):
    return (_run("ase", tmp_path, monkeypatch),
            _run("phonopy", tmp_path, monkeypatch))


def test_backend_selection(both):
    ph_ase, ph_pp = both
    assert not isinstance(ph_ase, PhonopyPhonons)
    assert isinstance(ph_pp, PhonopyPhonons)


def test_dynamical_matrix_matches_ase_at_commensurate_q(both):
    ph_ase, ph_pp = both
    for q in COMMENSURATE_Q:
        q = np.array(q)
        d_ase = ph_ase.compute_dynamical_matrix(q, ph_ase.D_N)
        d_pp = ph_pp.compute_dynamical_matrix(q, ph_pp.D_N)
        scale = np.abs(d_ase).max()
        assert np.abs(d_pp - d_ase).max() < 1e-3 * scale, q


def _projector(u):
    # u: (n_modes, n_atoms, 3) mass-scaled modes of one degenerate group.
    q, _ = np.linalg.qr(u.reshape(len(u), -1).T)
    return q @ q.conj().T


def test_modes_match_ase_at_commensurate_q(both):
    # Eigenvectors are compared through projectors onto degenerate subspaces,
    # which are independent of the phase and basis choice within a subspace.
    ph_ase, ph_pp = both
    q = np.array(COMMENSURATE_Q)
    w_ase, u_ase = ph_ase.band_structure(q, modes=True, verbose=False)
    w_pp, u_pp = ph_pp.band_structure(q, modes=True, verbose=False)
    np.testing.assert_allclose(w_pp, w_ase, rtol=1e-3, atol=1e-4)  # ASE acoustic modes at Gamma ~1e-4 eV
    for k in range(1, len(q)):  # skip Gamma: acoustic triplet is ill-defined
        groups = np.split(np.arange(6), np.where(np.diff(w_ase[k]) > 1e-3 * w_ase[k].max())[0] + 1)
        for g in groups:
            diff = _projector(u_pp[k, g]) - _projector(u_ase[k, g])
            assert np.abs(diff).max() < 1e-2, (q[k], g)


def test_downstream_ase_interface(both):
    _, ph_pp = both
    path = ph_pp.atoms.cell.bandpath(npoints=30)
    bs = ph_pp.get_band_structure(path, verbose=False)
    assert bs.energies.shape == (1, 30, 6)
    gamma = ph_pp.band_structure([[0, 0, 0]], verbose=False)[0]
    assert np.abs(gamma[:3]).max() < 1e-4  # acoustic sum rule
    dos = ph_pp.get_dos(kpts=(4, 4, 4), verbose=False)
    assert np.all(np.isfinite(dos.get_weights()))
