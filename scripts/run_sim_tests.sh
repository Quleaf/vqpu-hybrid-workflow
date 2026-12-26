#!/bin/bash
# run_sim_tests.sh

help="Run the tests that execute circuits on a real simulator engine (pytest marker: sim).

These tests are kept out of the default test run and of the pull-request checks. Run this
script where the simulator is meant to run, in an environment that has QBitBridge, pytest
and the engine under test installed.

Environment:
    QBB_TEST_ENGINE - engine the tests run on: aer or qsimadv (default: aer)
    QBB_TEST_DEVICE - device the tests run on: CPU or GPU (default: CPU)
    QSIMADV_BIN     - the qsimadv executable, when the engine is qsimadv and it is not on PATH
    PYTHON          - python interpreter to use (default: python)

Any argument is passed on to pytest, for example:
    run_sim_tests.sh -k grover
    QBB_TEST_ENGINE=qsimadv QBB_TEST_DEVICE=GPU run_sim_tests.sh

Usage:
run_sim_tests.sh [-h] [pytest arguments]
"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    echo "$help"
    exit 0
fi

set -euo pipefail

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
cd "${SCRIPT_DIR}/.."

export QBB_TEST_ENGINE="${QBB_TEST_ENGINE:-aer}"
export QBB_TEST_DEVICE="${QBB_TEST_DEVICE:-CPU}"

echo "Running the simulator tests on engine ${QBB_TEST_ENGINE}, device ${QBB_TEST_DEVICE}"
exec "${PYTHON:-python}" -m pytest -m sim -q "$@"
