### Tests Directory

This directory contains the comprehensive test suite for the VibroML package, designed to ensure the stability, correctness, and performance of its functionalities.

#### Structure

The tests are organized into several files, each focusing on specific aspects of the VibroML package:

*   `test_auto_ga.py`: Tests specifically for the Genetic Algorithm (GA) auto mode.
*   `test_auto_traditional.py`: Tests specifically for the traditional auto mode.
*   `test_comprehensive_integration.py`: Contains a basic phonon calculation smoke test and unit tests for anisotropic supercell configuration parsing.
*   `test_displaced_supercell.py`: Tests for the generation of displaced supercells.
*   `test_existing_functions.py`: General sanity checks and tests for core utility and existing functions.
*   `test_screen_supercell_ns.py`: Dedicated tests for the `screen_supercell_ns` argument, including anisotropic values.
*   `test_units_functionality.py`: Comprehensive tests for various output unit conversions (THz, cm-1, eV).
*   `test_working_functions.py`: Detailed tests for core utility functions and the `GeneticAlgorithm` class.

#### How to Run Tests

Run pytest from the repository root with the Python environment in which VibroML is installed:

```bash
pytest                 # unit and fast integration tests (slow tests are deselected by default)
pytest -m slow         # end-to-end runs of the vibroml command line with an MLIP (use a GPU node)
pytest -m "slow or not slow"   # everything
```

Tests that need an optional package (fairchem-core for eSEN/UMA, upet for PET, the GPUMD binary)
are skipped when it is not installed. The end-to-end tests call `python -m vibroml.main` with the
interpreter that runs pytest, so no environment path has to be configured.

Standalone engine checks and helper scripts that are not pytest tests are in `scripts/checks/`.
