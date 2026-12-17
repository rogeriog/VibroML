"""Tests for vibroml.checkpointing (save / resume of the soft-mode optimizers)."""

import numpy as np
import pytest
from ase.build import bulk

from vibroml.checkpointing import (
    CheckpointManager,
    should_skip_final_analysis,
    should_skip_sample,
)


def _results():
    atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
    atoms.positions[0] += [0.01, 0.02, 0.03]
    return [{"params": (np.float64(1.5), np.int64(2), np.array([1.0, 0.0, 0.0])),
             "energy_per_atom": -3.5, "relaxed_atoms": atoms, "sample": 1}]


def _soft_modes():
    return [{"label": "M", "coordinate": [0.5, 0.0, 0.0], "frequency": -1.2, "band_index": 0,
             "raw_displacements": np.array([[0.1 + 0.2j, 0.0, 0.0]] * 4)}]


def test_ga_round_trip(tmp_path):
    results, modes = _results(), _soft_modes()
    prim = bulk("Cu", "fcc", a=3.61)
    manager = CheckpointManager(str(tmp_path), "ga")
    manager.save_checkpoint_ga(main_iteration=2, ga_generation=3, sample_index=5,
                               all_iterations_results=results,
                               ga_state={"population_size": 20, "best": 1 + 2j},
                               current_primitive_atoms=prim, current_softest_modes=modes,
                               tracked_k_points_data={"soft_modes": [{"frequency": -1.2}]},
                               current_offspring_params=[[1.0, 0.5]])

    data, state = CheckpointManager(str(tmp_path), "ga").load_latest_checkpoint()

    assert state == {"main_iteration": 2, "ga_generation": 3, "sample_index": 5,
                     "total_samples_completed": 1}
    loaded = data["results"][0]
    np.testing.assert_allclose(loaded["relaxed_atoms"].positions, results[0]["relaxed_atoms"].positions)
    assert loaded["relaxed_atoms"].get_chemical_symbols() == ["Cu"] * 4
    assert loaded["params"] == (1.5, 2, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(data["current_primitive_atoms"].cell, prim.cell)
    np.testing.assert_allclose(data["current_softest_modes"][0]["raw_displacements"],
                               modes[0]["raw_displacements"])
    assert data["ga_state"] == {"population_size": 20, "best": 1 + 2j}
    assert data["current_offspring_params"] == [[1.0, 0.5]]


@pytest.mark.parametrize("mode, save, kwargs, expected_state", [
    ("traditional", "save_checkpoint_traditional",
     {"iteration": 3, "sample_index": 8}, {"iteration": 3, "sample_index": 8}),
    ("traditional_all", "save_checkpoint_traditional_all",
     {"iteration": 1, "pairing_index": 2, "config_index": 4, "sample_index": 6},
     {"iteration": 1, "pairing_index": 2, "config_index": 4, "sample_index": 6}),
    ("opt_random", "save_checkpoint_opt_random",
     {"iteration": 2, "sample_index": 7}, {"iteration": 2, "sample_index": 7}),
])
def test_mode_round_trip(tmp_path, mode, save, kwargs, expected_state):
    manager = CheckpointManager(str(tmp_path), mode)
    getattr(manager, save)(all_iterations_results=_results(), **kwargs)
    data, state = CheckpointManager(str(tmp_path), mode).load_latest_checkpoint()
    assert state == {**expected_state, "total_samples_completed": 1}
    assert data["mode"] == mode


def test_opt_random_keeps_best_supercell(tmp_path):
    manager = CheckpointManager(str(tmp_path), "opt_random")
    manager.save_checkpoint_opt_random(iteration=1, sample_index=1, all_iterations_results=[],
                                       current_best_supercell=(np.int64(2), np.int64(3), 1))
    data, _ = manager.load_latest_checkpoint()
    assert data["current_best_supercell"] == [2, 3, 1]


def test_no_checkpoint_and_mode_mismatch(tmp_path):
    assert CheckpointManager(str(tmp_path), "ga").load_latest_checkpoint() is None
    CheckpointManager(str(tmp_path), "traditional").save_checkpoint_traditional(
        iteration=1, sample_index=1, all_iterations_results=[])
    assert CheckpointManager(str(tmp_path), "ga").load_latest_checkpoint() is None


def test_latest_checkpoint_wins_and_cleanup(tmp_path):
    manager = CheckpointManager(str(tmp_path), "traditional")
    for sample in range(1, 8):
        manager.save_checkpoint_traditional(iteration=1, sample_index=sample, all_iterations_results=[])
    assert len(manager.list_checkpoints()) == 7
    assert manager.load_latest_checkpoint()[1]["sample_index"] == 7

    manager.cleanup_old_checkpoints(keep_last_n=3)
    kept = manager.list_checkpoints()
    assert [c["state"]["sample_index"] for c in kept] == [5, 6, 7]
    on_disk = {p.name for p in manager.checkpoint_dir.glob("checkpoint_2*")}
    assert on_disk == {c["filename"] for c in kept}
    assert manager.load_latest_checkpoint()[1]["sample_index"] == 7


@pytest.mark.parametrize("current, expected", [
    ({"main_iteration": 1, "ga_generation": 9, "sample_index": 9}, True),   # earlier iteration
    ({"main_iteration": 2, "ga_generation": 2, "sample_index": 9}, True),   # earlier generation
    ({"main_iteration": 2, "ga_generation": 3, "sample_index": 5}, True),   # the saved sample
    ({"main_iteration": 2, "ga_generation": 3, "sample_index": 6}, False),  # next sample
    ({"main_iteration": 2, "ga_generation": 4, "sample_index": 1}, False),  # next generation
    ({"main_iteration": 3, "ga_generation": 1, "sample_index": 1}, False),  # next iteration
])
def test_should_skip_sample_ga(current, expected):
    saved = {"main_iteration": 2, "ga_generation": 3, "sample_index": 5}
    assert should_skip_sample(saved, current, "ga") is expected


@pytest.mark.parametrize("mode", ["traditional", "opt_random"])
def test_should_skip_sample_iterative(mode):
    saved = {"iteration": 2, "sample_index": 4}
    assert should_skip_sample(saved, {"iteration": 1, "sample_index": 9}, mode)
    assert should_skip_sample(saved, {"iteration": 2, "sample_index": 4}, mode)
    assert not should_skip_sample(saved, {"iteration": 2, "sample_index": 5}, mode)
    assert not should_skip_sample(saved, {"iteration": 3, "sample_index": 1}, mode)
    assert not should_skip_sample(None, {"iteration": 1, "sample_index": 1}, mode)


def test_should_skip_sample_traditional_all():
    saved = {"iteration": 1, "pairing_index": 2, "config_index": 3, "sample_index": 4}
    base = dict(saved)
    assert should_skip_sample(saved, {**base, "pairing_index": 1, "config_index": 9}, "traditional_all")
    assert should_skip_sample(saved, {**base, "config_index": 2, "sample_index": 9}, "traditional_all")
    assert should_skip_sample(saved, base, "traditional_all")
    assert not should_skip_sample(saved, {**base, "sample_index": 5}, "traditional_all")
    assert not should_skip_sample(saved, {**base, "config_index": 4, "sample_index": 1}, "traditional_all")


def test_should_skip_final_analysis():
    saved = {"phase": "final_analysis", "final_struct_type": "unique", "final_struct_index": 3}
    assert should_skip_final_analysis(saved, "top", 99)       # 'top' finished before 'unique'
    assert should_skip_final_analysis(saved, "unique", 3)
    assert not should_skip_final_analysis(saved, "unique", 4)
    assert not should_skip_final_analysis({"phase": "ga"}, "top", 1)
    assert not should_skip_final_analysis(None, "top", 1)


def _rewrite(path, edit):
    import gzip
    import json
    data = json.load(gzip.open(path, "rt"))
    edit(data)
    with gzip.open(path, "wt") as f:
        json.dump(data, f)


def _saved_files(manager):
    return [manager.checkpoint_dir / c["filename"] for c in manager.list_checkpoints()]


def test_tampered_latest_falls_back_to_previous(tmp_path):
    manager = CheckpointManager(str(tmp_path), "traditional")
    for sample in (1, 2, 3):
        manager.save_checkpoint_traditional(iteration=1, sample_index=sample, all_iterations_results=[])
    # edit the newest checkpoint without updating its hash
    _rewrite(_saved_files(manager)[-1], lambda d: d["state"].update(sample_index=99))

    data, state = manager.load_latest_checkpoint()
    assert state["sample_index"] == 2


def test_unreadable_latest_falls_back_to_previous(tmp_path):
    manager = CheckpointManager(str(tmp_path), "traditional")
    for sample in (1, 2):
        manager.save_checkpoint_traditional(iteration=1, sample_index=sample, all_iterations_results=[])
    _saved_files(manager)[-1].write_bytes(b"not a checkpoint")

    assert manager.load_latest_checkpoint()[1]["sample_index"] == 1


def test_no_valid_checkpoint_returns_none(tmp_path):
    manager = CheckpointManager(str(tmp_path), "traditional")
    manager.save_checkpoint_traditional(iteration=1, sample_index=1, all_iterations_results=[])
    _rewrite(_saved_files(manager)[0], lambda d: d.update(hash="0" * 16))

    assert manager.load_latest_checkpoint() is None
