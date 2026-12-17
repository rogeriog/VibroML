"""EnergyVolumeStopper ends relaxations with RelaxationStopped and a reason.

ASE runs optimizers as generators, so an observer raising StopIteration would surface as
RuntimeError (PEP 479); these tests check that the dedicated exception reaches the caller.
"""

import os

import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.filters import UnitCellFilter
from ase.io import write
from ase.optimize import BFGS

from vibroml.utils.relaxation_utils import (
    EnergyVolumeStopper,
    RelaxationStopped,
    relax_structures_in_folder,
)


def _cu():
    atoms = bulk("Cu", "fcc", a=3.7, cubic=True)
    atoms.rattle(0.05, seed=1)
    atoms.calc = EMT()
    return atoms


# Thresholds chosen so that exactly one criterion triggers on the first monitored step.
@pytest.mark.parametrize("kwargs, reason", [
    ({"energy_increase_threshold": -1.0}, "energy_increase"),
    ({"energy_decrease_threshold": 1.0}, "energy_drop"),
    ({"volume_threshold": 0.5}, "volume_expansion"),
    ({"max_steps": 3}, "max_steps"),
])
def test_stopper_reason_reaches_caller(kwargs, reason):
    opt = BFGS(UnitCellFilter(_cu()), logfile=None)
    opt.attach(EnergyVolumeStopper(opt, min_iterations=0, **kwargs))
    with pytest.raises(RelaxationStopped) as info:
        opt.run(fmax=1e-6, steps=50)
    assert info.value.reason == reason


def test_stopped_structure_is_excluded_and_reported(tmp_path):
    write(os.path.join(tmp_path, "cu.cif"), _cu())
    # volume threshold below 1: the first monitored step stops the relaxation
    relax_structures_in_folder(str(tmp_path), EMT(), "mace", fmax=1e-4,
                               relaxation_patience=0, volume_expansion_threshold=0.5)

    summary = "".join(open(p).read() for p in tmp_path.glob("*summary*.txt"))
    assert "Relaxation Status: STOPPED (volume_expansion)" in summary
    assert not list(tmp_path.glob("*_relaxed.cif"))
