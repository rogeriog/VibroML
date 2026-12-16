# utils/phonopy_backend.py
"""Finite-displacement phonons with phonopy behind the ASE ``Phonons`` interface.

ASE's ``Phonons`` Fourier-interpolates the supercell force constants with one
lattice vector per atom pair. phonopy distributes each force constant over all
equidistant periodic images (minimum-image convention), which removes the
spurious imaginary frequencies that otherwise appear between commensurate
q-points, most visibly for hexagonal and 2D cells.
"""
import os
from math import pi

import numpy as np
from ase import Atoms
from ase.phonons import Phonons

from .utils import PHONOPY_SYMPREC


class PhonopyPhonons(Phonons):
    """ASE ``Phonons`` whose dynamical matrix comes from a phonopy object.

    Only ``compute_dynamical_matrix`` differs from ASE. The matrix is returned
    in ASE's convention (phase exp(-2 pi i q.R) over lattice vectors only), so
    ``band_structure(modes=True)``, ``get_dos``, ``write_modes`` and VibroML's
    mode-following code work unchanged.
    """

    def __init__(self, atoms, phonon, supercell, delta, name):
        super().__init__(atoms, calc=None, supercell=supercell, delta=delta, name=name)
        self.phonopy = phonon
        self.m_inv_x = np.repeat(atoms.get_masses()[self.indices] ** -0.5, 3)
        self._scaled_positions = atoms.get_scaled_positions(wrap=False)
        # ASE's band_structure asserts D_N is set and passes it through;
        # compute_dynamical_matrix below does not use it.
        self.D_N = np.empty(0)

    def compute_dynamical_matrix(self, q_scaled, D_N):
        dm = self.phonopy.dynamical_matrix
        dm.run(np.asarray(q_scaled, dtype=float))
        # phonopy: sum_R Phi exp(+2 pi i q.(R + r_b - r_a)).
        # ASE:     sum_R Phi exp(-2 pi i q.R).
        p = np.repeat(np.exp(2j * pi * self._scaled_positions @ q_scaled), 3)
        return np.outer(p.conj(), p) * np.conj(dm.dynamical_matrix)


def run_phonopy_phonons(atoms, supercell, delta, name, evaluate_forces, output_dir=None):
    """Compute phonons with phonopy and return a ``PhonopyPhonons``.

    Args:
        atoms: primitive structure (used as phonopy's unit and primitive cell).
        supercell: (n1, n2, n3) diagonal supercell.
        delta: displacement amplitude in Angstrom.
        name: ``Phonons.name`` of the returned object.
        evaluate_forces: callable taking a list of (id, Atoms) and returning
            {id: forces or None}.
        output_dir: if given, phonopy_params.yaml (displacements, forces,
            symprec) is written there.
    """
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms

    unitcell = PhonopyAtoms(symbols=atoms.get_chemical_symbols(),
                            cell=np.array(atoms.cell),
                            scaled_positions=atoms.get_scaled_positions(),
                            masses=atoms.get_masses())
    # The input cell must stay the primitive cell, so that q-points and atom order match
    # the ASE Phonons object. Explicit identity: phonopy >= 3 treats None as "auto".
    phonon = Phonopy(unitcell, supercell_matrix=np.diag(supercell),
                     primitive_matrix=np.eye(3), symprec=PHONOPY_SYMPREC)
    phonon.generate_displacements(distance=delta, is_plusminus="auto")

    def to_ase(cell):
        return Atoms(symbols=cell.symbols, cell=cell.cell,
                     scaled_positions=cell.scaled_positions, pbc=atoms.pbc)

    displaced = phonon.supercells_with_displacements
    tasks = [("eq", to_ase(phonon.supercell))]
    tasks += [(i, to_ase(sc)) for i, sc in enumerate(displaced)]
    print(f"   phonopy: {len(displaced)} symmetry-reduced displacements "
          f"(symprec {PHONOPY_SYMPREC})")

    results = evaluate_forces(tasks)
    failed = [k for k, f in results.items() if f is None]
    if failed:
        raise RuntimeError(f"phonopy backend: force evaluation failed for {failed}")

    # Subtracting the undisplaced-supercell forces removes residual forces
    # left by the finite relaxation tolerance.
    phonon.forces = np.array([results[i] - results["eq"] for i in range(len(displaced))])
    phonon.produce_force_constants()
    phonon.symmetrize_force_constants()
    if output_dir is not None:
        phonon.save(filename=os.path.join(output_dir, "phonopy_params.yaml"))

    return PhonopyPhonons(atoms, phonon, supercell, delta, name)
