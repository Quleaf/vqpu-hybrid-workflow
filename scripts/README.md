# Start-up scripts

This directory has the start-up scripts useful for spinning up POSTgres and Prefect server.
Examples for a given system can be found in systems.

`run_sim_tests.sh` runs the tests that execute circuits on a real simulator engine (`pytest -m sim`).
The engine and device come from the environment variables `QBB_TEST_ENGINE` (`aer` or `qsimadv`) and
`QBB_TEST_DEVICE` (`CPU` or `GPU`); see `run_sim_tests.sh --help`.
