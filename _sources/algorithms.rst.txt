.. _algorithms:

Algorithm templates
###################

An algorithm template is a classic quantum algorithm packaged so that it can be listed, described,
given parameters and run without writing a workflow. Each template describes itself: its parameters
(as a JSON Schema, so a form can be generated from it), the results it produces, and the limits it
runs within. Running one is a Prefect flow whose circuits go through the flow's task runner, so the
same template runs on a laptop or on the Dask workers of a cluster.

Two sub-packages provide this:

* ``qbitbridge.sim`` builds a simulator back end from a plain description and runs circuits on it.
* ``qbitbridge.algorithms`` holds the templates, their registry, the context a template runs in,
  and a command line.

Install the simulator engines with the ``sim`` extra:

.. code-block:: bash

   python -m pip install -e ".[sim]"

The templates that ship with QBitBridge are:

.. list-table::
   :header-rows: 1
   :widths: 22 12 66

   * - Id
     - Category
     - What it does
   * - ``bernstein-vazirani``
     - oracle
     - Recovers a secret bitstring with one query to its oracle.
   * - ``grover``
     - search
     - Finds marked bitstrings; runs one iteration count or a range of them and compares the measured
       success probability with what theory gives for a device without noise.
   * - ``qpe``
     - phase
     - Estimates the phase of a phase gate; runs one size of counting register or a range of them and
       shows how the error changes as counting qubits are added. Without noise its bound halves with
       every qubit; on a noisy device it can grow.
   * - ``parameter-sweep``
     - sweep
     - Runs a circuit of your own, written in OpenQASM 3, over a grid of values of one or two of its
       parameters and plots the probability of one measured bitstring.
   * - ``qaoa-maxcut``
     - variational
     - Splits the nodes of a graph into two sides so that as many edges as possible cross: a layered
       circuit is tuned by a classical optimiser, then sampled, and the average cut is compared with the
       true maximum and with random guessing.
   * - ``vqe-h2``
     - variational
     - Finds the ground-state energy of the hydrogen molecule on two qubits, at one bond length or
       along a scan of them, and compares it with the exact energy in the same small basis (STO-3G) and
       with the Hartree-Fock energy.

.. note::

   Bitstrings follow Qiskit's order everywhere: the rightmost character is qubit 0 (classical bit 0).
   A bitstring given as a parameter, such as a Bernstein-Vazirani secret or a Grover marked state,
   is written the same way as the keys of the counts it produces.

Running a template from the command line
========================================

.. code-block:: bash

   python -m qbitbridge.algorithms list                 # a table of the templates
   python -m qbitbridge.algorithms list --json          # the whole catalogue as JSON
   python -m qbitbridge.algorithms describe grover      # one template: parameters, outputs, limits

   python -m qbitbridge.algorithms run bernstein-vazirani --params '{"secret": "1011"}'
   python -m qbitbridge.algorithms run grover \
       --params '{"num_qubits": 4, "marked": ["1011"], "iterations": {"min": 1, "max": 6}}' \
       --shots 2000 --seed 7 --out grover.json
   python -m qbitbridge.algorithms run qpe --params '{"phase": 0.3125, "counting_qubits": {"min": 2, "max": 6}}'
   python -m qbitbridge.algorithms run parameter-sweep --params @sweep.json --shots 2000
   python -m qbitbridge.algorithms run qaoa-maxcut \
       --params '{"graph": {"kind": "ring", "nodes": 4}, "layers": 1}' --shots 4096
   python -m qbitbridge.algorithms run vqe-h2 \
       --params '{"bond_length": {"start": 0.5, "stop": 2.0, "points": 4}}' --shots 8192 --out h2.json

``run`` prints each step as it happens on standard error and writes one JSON object, to the file
named by ``--out`` or to standard output:

.. code-block:: text

   {
     "outputs": {"success_curve": {...}, "counts": {...}, "best_iterations": {...}, ...},
     "usage":   {"circuits": 6, "shots": 12000, "engine_seconds": ...},
     "engine":  {"id": "aer", "version": "...", "device": "CPU", "precision": "double", ...}
   }

``outputs`` has one value per output the template declares (see `Output types`_), ``usage`` counts
what the run executed, and ``engine`` names what ran it: the engine, its version, and the device,
precision and simulation method its circuits ran with, and, from the process that ran them,
``qiskit_version`` and ``batch_job_id`` (the Slurm job that process was in, ``null`` outside one). No
host name is written. ``reported_by_engine`` says whether the device and the method are the engine's
own words or, where it does not say, what was asked for (see :ref:`algorithms_engines`).

``engine_seconds`` is the time of all engine calls added up. It includes what an engine does before it
simulates, such as starting a process or setting up a device, once for every batch of circuits, and
batches that ran side by side each count in full. It can be more than the time the run took, and it
does not say how fast an engine simulates.

The options of ``run`` are:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Option
     - Meaning
   * - ``--params JSON``
     - The template's parameters as a JSON object, or ``@FILE`` to read them from a file.
   * - ``--engine aer|qsimadv``
     - The simulation engine (see :ref:`algorithms_engines`).
   * - ``--device CPU|GPU``
     - Where the engine runs.
   * - ``--shots N``
     - Shots per circuit (default 1024).
   * - ``--seed N``
     - Simulator seed, for repeatable counts.
   * - ``--noise depolarizing:P1,P2``
     - Depolarising noise with probability ``P1`` after each one-qubit gate and ``P2`` after each
       two-qubit gate. Circuits are transpiled to ``rz``, ``sx``, ``x`` and ``cx`` first; the error
       is attached to ``sx``, ``x`` and ``cx``.
   * - ``--precision single|double``
     - Floating-point precision; the engine's own default when omitted.
   * - ``--option KEY=VALUE``
     - An engine-specific option, for example ``--option sampling_mode=per_trajectory``. May be repeated.
   * - ``--out FILE``
     - Write the result to a file.
   * - ``--cluster NAME_OR_YAML`` and ``--runner NAME``
     - Run the circuits on a cluster (see below).

The exit status is 0 on success, 2 when the command line or the parameters cannot be used, and 1
when the run itself fails.

A Prefect API is needed to run a flow. If ``PREFECT_API_URL`` is set it is used; otherwise a local
run starts Prefect's own temporary server for the duration of the command.

On a cluster
------------

``--cluster`` takes the name of a cluster specification, or the path of one, exactly as
:func:`qbitbridge.clusters.get_dask_runners` does (see :ref:`usage`). The specification's task runner
named by ``--runner`` (default ``circuit``) becomes the flow's task runner, so every circuit batch is
a task on a Dask worker started through Slurm or PBS:

.. code-block:: bash

   export PREFECT_API_URL=http://<prefect-host>:4200/api
   python -m qbitbridge.algorithms run grover \
       --params '{"num_qubits": 10, "marked": ["1011001110"]}' \
       --device GPU --cluster workflow/clusters/example.yaml --runner circuit

The workers must be able to reach the Prefect server, so a cluster run requires ``PREFECT_API_URL``;
the temporary server of a local run is not reachable from other nodes. The workers also need the
same Python environment as the command: QBitBridge, Qiskit and the engine.

Sweeping a circuit of your own
------------------------------

``parameter-sweep`` takes its circuit as OpenQASM 3 text, so its parameters are easiest to keep in a
file. The circuit names its free parameters with ``input float``; one or two of them are swept, and
any others are given a value in ``fixed``:

.. code-block:: json

   {
     "circuit": "OPENQASM 3.0;\ninclude \"stdgates.inc\";\ninput float theta;\ninput float phi;\nqubit[2] q;\nbit[2] c;\nry(theta) q[0];\nry(phi) q[1];\nc[0] = measure q[0];\nc[1] = measure q[1];\n",
     "sweep": [{"name": "theta", "start": 0, "stop": 3.141592653589793, "points": 9}],
     "fixed": {"phi": 0.5},
     "observe": "01"
   }

.. code-block:: bash

   python -m qbitbridge.algorithms run parameter-sweep --params @sweep.json --shots 2000

``observe`` is the measured bitstring whose probability is reported, with one character per classical
bit of the circuit and classical bit 0 on the right. With one swept parameter the result is one curve;
with two, every combination is run and there is one curve per value of the second parameter, which
may have at most 8 values.

The circuit runs gate for gate. It is placed on the device and translated into its gates, but nothing is
cancelled or merged on the way, so a gate followed by its inverse, or a long row of the same gate, shows
the noise it collects.

A gate the text defines does what its body says, whatever it is called: Qiskit and the engines know many
gates by name, ``rzz`` for example, and would otherwise run theirs. Such a gate therefore gets an underscore
at the end of its name, which the ``circuit`` output shows. ``id`` stays an identity, so it has the noise the
device has for one.

The text is checked before it becomes a circuit:

* it is OpenQASM 3: a version header, if there is one, says ``OPENQASM 3;``, ``3.0`` or ``3.1``. A
  text without a header is read as OpenQASM 3;
* the only file it may include is ``stdgates.inc``, and the word ``include`` may appear nowhere else,
  not even in a comment;
* every ``input`` parameter is either swept or fixed, and every swept or fixed name is declared;
* it measures at least one qubit into a classical bit;
* it has at most 20 000 characters, declares at most 10 000 qubits and classical bits, and comes to
  at most 20 000 operations once its gate definitions are expanded, its modifiers applied and its ``for``
  loops unrolled. Register sizes, loop ranges and numbers of controls are written as plain whole numbers,
  and ``while`` loops are not supported;
* modifiers count what they build. Controls on a gate the text defines are put on each of its operations,
  which then counts 8 times, and 8 times for every control if the gate contains rotations. ``pow`` works out
  a matrix and counts as its entries: it applies to gates of at most 7 qubits, controls included, and goes
  in front of the controls: ``pow(2) @ ctrl @ g``, not ``ctrl @ pow(2) @ g``;
* no angle has more than 100 terms (names and numbers) once the gate definitions are expanded. A
  definition that passes ``a + a / 3`` on to another one doubles the angle, so a chain of seven such
  definitions is already over the limit. A part of an angle made of numbers alone counts as one term.

These bounds are worked out from the text before anything is built, and a text that breaks one is
refused with a sentence that says which. They cannot foresee everything: some angles of a dozen terms
take the symbol algebra underneath Qiskit minutes to simplify. Therefore the text is read, and the
parameters are set at every point of the grid, in a separate process
(``qbitbridge.algorithms.text_reader``), which the operating system stops after 30 seconds of reading
or 60 seconds of setting the parameters, and which may use 2 GB of memory. The time it takes that
process to start does not count. It gets the text on its standard input and none of the environment of
the process that started it except how to find libraries, and it answers with circuits in which every
angle is a number. The process that runs the template never holds a user's expression, so no text can
keep its other threads waiting.

A ``for`` loop that uses its variable in an angle is written out before it runs; other loops are kept.

Each of the two requests, one for the plan and one for the run, costs about half a second for
starting Python and importing Qiskit, plus the time it takes to read the text (about four seconds for
the longest one allowed). The facts the plan needs are remembered for the last few texts.

Reading OpenQASM 3 needs the ``qiskit-qasm3-import`` and ``openqasm3`` packages. The ``sim`` extra
installs both, at the versions the template is tested with.

Running a template from Python
==============================

.. code-block:: python

   from qbitbridge.sim import BackendSpec
   from qbitbridge.algorithms import FlowContext, LoggingReporter, run_algorithm

   ctx = FlowContext(
       backend=BackendSpec(engine="aer", device="CPU", seed=7),
       shots=2000,
       reporter=LoggingReporter(),
   )
   outputs = run_algorithm("bernstein-vazirani", {"secret": "1011"}, ctx)
   print(outputs["recovered"])            # {"value": "1011", "unit": None}
   print(ctx.usage)                       # {"circuits": 1, "shots": 2000, "engine_seconds": ...}

``run_algorithm(algorithm_id, params, ctx, task_runner=None)`` validates the parameters, asks the
template for its plan, checks the plan against the limits, runs the template as a Prefect flow and
returns its outputs. Pass a ``DaskTaskRunner`` as ``task_runner`` to run the circuits on a Dask
cluster. It raises ``ParamError`` for a bad parameter, ``LimitExceeded`` when the run needs more than
the limits allow, ``RunCancelled`` when the run is cancelled, and ``EngineUnavailable`` or
``EngineRunError`` when the engine cannot run or fails.

The :class:`FlowContext` carries what is specific to one run. Use a new one for every run.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Field
     - Meaning
   * - ``backend``
     - A ``BackendSpec``: how circuits are simulated.
   * - ``shots``
     - Shots per circuit.
   * - ``reporter``
     - Receives ``step_started``, ``step_updated``, ``step_finished`` and ``output`` calls as the run
       progresses. ``NullReporter`` (the default) ignores them, ``LoggingReporter`` logs them. Steps
       are reported from the flow body on the driver, never from a worker, so a reporter can be any
       ordinary object. With the optional method ``batch_updated`` it is also told where and when the
       circuits ran (see :ref:`algorithms_batches`).
   * - ``is_cancelled``
     - A function that returns ``True`` once the run should stop. It is checked before each step,
       before every batch is submitted, while a batch is awaited and after every batch, the last one
       included. Once it has been seen to be true, no further batch is submitted.
   * - ``limits``
     - The ``Limits`` in effect. ``None`` means the template's own.
   * - ``usage``
     - ``{"circuits", "shots", "engine_seconds"}``, kept up to date while the run executes circuits.
       ``engine_seconds`` adds up all engine calls, their start-up included.

Two more attributes are filled in by the run and are not constructor arguments: ``ctx.flow_run_id``
is the id of the Prefect flow run, as a string, from the moment the flow starts (``None`` before),
and ``ctx.engine_info`` says which engine ran the circuits and in which version, on which device, with
which method and in which precision, together with the Qiskit version and the batch job id of the
process that ran the latest batch. Circuits of one run may run differently: an engine can pick a method
for each. Device, method and precision then name everything that occurred, joined by ``+``.

Two methods are for whoever owns the Dask cluster a run uses. ``ctx.in_flight_keys()`` returns the
Dask keys of the circuit batches that have been submitted and have not finished; it is empty when
the task runner is not Dask. ``ctx.cancel_in_flight()`` asks those batches to cancel and makes the
run raise ``RunCancelled`` promptly. Both methods may be called from another thread, and also after
the run has ended.

What a cancellation does to a run's batches depends on how far each one has got. The same holds for a
run whose time budget ends, or one of whose batches fails:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - The batch is
     - After ``cancel_in_flight()`` has returned, or the run has raised
   * - not submitted yet
     - It is never submitted. This is guaranteed.
   * - submitted and still queued
     - It has been asked to cancel, and usually does not start. This is best effort: a task Dask had
       already dispatched to a worker, behind one that is running there, can still start if the
       worker gets to it before the cancellation does.
   * - computing
     - It is not interrupted and runs to its end. Dask cannot interrupt a running task.
       ``in_flight_keys()`` lists it until then, also when the run has long raised.

The results of batches that start or finish after that are discarded: they are not returned and not
counted in ``usage``. Stopping the compute itself means stopping the workers, which is up to the owner
of the cluster and goes in this order:

#. Take ``ctx.in_flight_keys()`` and ask the scheduler which workers hold these keys. A scheduler
   forgets a key as soon as it is cancelled, so this comes first.
#. Call ``ctx.cancel_in_flight()``. Without it Dask would give the batch of a stopped worker to another
   one.
#. Stop those of the workers that are still computing one of the keys.

To follow the batches a run has left behind, the context opens a small Dask client of its own when the
run gives up on them. It closes as soon as the last of them has finished.

.. _algorithms_batches:

What ran where
--------------

A reporter can have one more method, ``batch_updated(batch)``, so that whoever started the run can show
what ran where. It is called when a batch of circuits is submitted and whenever something about it
changes. ``batch`` is always the full state of the batch and never a difference:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Key
     - Meaning
   * - ``n``
     - Number of the batch within the run, from 1, in order of submission.
   * - ``step``
     - Number of the innermost step that was open when the batch was submitted, or ``None``.
   * - ``first_circuit``, ``circuits``
     - Index of its first circuit within the run, from 0, and how many it holds.
   * - ``qubits``, ``shots``
     - Width of its widest circuit, as the template built it, and shots per circuit.
   * - ``status``
     - ``"waiting"``, ``"running"``, and in the end ``"completed"``, ``"failed"`` or ``"cancelled"``.
   * - ``submitted_at``, ``started_at``, ``finished_at``
     - ``time.time()`` of the driver, or ``None``. What a worker reports counts from the moment the driver
       hears it, so the clocks of different hosts are never compared.
   * - ``worker``
     - Dask address of the worker that has (last) started it. ``None`` outside Dask.
   * - ``starts``
     - How often it was started. Dask starts the batch of a lost worker again on another one, and
       ``started_at`` and ``worker`` are then the new ones.
   * - ``engine_seconds``
     - How long the engine call took. ``None`` until the batch is completed.

.. code-block:: python

   class Watcher(NullReporter):
       def batch_updated(self, batch):
           print(batch["n"], batch["status"], batch["worker"])

A batch is completed when its result has been collected. Results are collected in the order of submission,
so a worker can be through with a batch before that: the batch is then still ``"running"`` and has its
``finished_at``. The batch whose error ends the run is failed. The others that are out when a run ends early
are cancelled, although one that is computing runs to its end. Nothing is said about a batch after that.

A start that was not heard of follows from the time the batch says it was at work, and is ``None`` when it
does not say. Prefect's own task runners are asked a few times per second which batches are running, so there
a start is first reported a little late and corrected when the result is in.

The method is called by whichever thread learns of a change, and under Dask that is mostly the event loop of
the Dask client. It must not block, and it must not call ``ctx`` from there. Calls never overlap, and
the updates of each batch arrive in order. When ``ctx.execute`` returns or raises, the last update about its
batches has been delivered. An exception in the method is logged and does not harm the run.

``LoggingReporter`` logs these updates at debug level.

The time budget
---------------

``limits.max_run_seconds`` is counted from the moment the first circuit of the run starts to compute.
Waiting for the first worker, which on a busy cluster can take hours, does not use any of it; what
comes after that moment does, a later wait for a worker included. When the budget ends while circuits
are out or still to be submitted, the run raises ``LimitExceeded``: it stops waiting, cancels the batches
that have not started, and submits no more. As after a cancellation, a batch that is computing runs to
its end unless its worker is stopped, and is listed by ``in_flight_keys()`` until then. The budget is not
looked at once the last circuit has returned, so a run whose results are in is never failed for being late.

How the start is learned depends on the task runner. Prefect's own runners can tell whether a batch is
running. A Dask future cannot: it looks the same whether its task is queued or computing. There, the
circuit task writes an event to Dask's event log as it starts and another when it ends, which the
scheduler passes on to the driver. Every batch also reports with its result how long it was at work,
which gives the start in hindsight where neither is available. All of it is put on the driver's clock, so
the clocks of different hosts are never compared.

.. _algorithms_engines:

Engines
=======

``qbitbridge.sim`` runs circuits on one of two engines, chosen by ``BackendSpec.engine``:

* ``aer``: Qiskit Aer (``qiskit_aer.AerSimulator``).
* ``qsimadv``: the qsimadv simulator, through its ``qsimadv_aer`` front end. It needs the
  ``qsimadv_aer`` package and a ``qsimadv`` executable, found on ``PATH`` or through the
  ``QSIMADV_BIN`` environment variable.

``probe_engines()`` reports the engines that can really run in the current environment, with their
versions, devices and methods. For ``aer`` the devices are the ones the simulator itself lists. For
``qsimadv`` each device is proven by running a minimal circuit on it, once per process, and only the
devices that ran are listed; setting the environment variable ``QBB_QSIMADV_DEVICES`` (``CPU``,
``GPU`` or ``CPU,GPU``) states them instead and skips that run.

.. code-block:: python

   from qbitbridge.sim import BackendSpec, probe_engines, run_circuits

   for engine in probe_engines():
       print(engine.to_dict())

   result = run_circuits(BackendSpec(engine="aer", seed=7), [circuit], shots=1024)
   print(result.counts[0], result.seconds, result.engine_version)

``result.device``, ``result.precision`` and ``result.metadata["method"]`` say what ran, which can differ
from what the spec asked for. Aer, for example, runs a Clifford circuit on ``automatic`` with its
stabilizer method, which has no GPU version, whatever device was asked for. The device and the method
are read from what the engine reports about each circuit, and the precision from the options its back
end ran with.
Circuits that ran differently are all named, joined by ``+`` in alphabetical order, as in
``"stabilizer+statevector"``. An engine that does not report them leaves what was asked for, and then
``result.metadata["reported_by_engine"]`` is ``False``.

Every key of ``result.counts[i]`` is one bitstring with a character per classical bit of circuit
``i``, the rightmost being classical bit 0, without spaces between classical registers. That holds
for a circuit whose classical bits are partly in registers and partly not, too: Qiskit's own
``Result.get_counts`` cuts the keys of such a circuit short, so the counts are read from the result
as it stores them (``qbitbridge.sim.run.normalise_counts``).

A ``BackendSpec`` is plain data that survives being pickled and sent to a worker:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Field
     - Meaning
   * - ``engine``
     - ``"aer"`` or ``"qsimadv"``.
   * - ``method``
     - Simulation method, named as Qiskit Aer names them (default ``"automatic"``).
   * - ``device``
     - ``"CPU"`` or ``"GPU"``.
   * - ``precision``
     - ``"single"``, ``"double"`` or ``None`` for the engine's default. The defaults differ between
       engines and devices; the precision that was used is reported in the result.
   * - ``noise_model``
     - A ``qiskit_aer.noise.NoiseModel``, or ``None`` for an ideal run.
   * - ``basis_gates``, ``coupling_map``
     - A transpile target, or ``None``.
   * - ``seed``
     - Simulator seed. Circuit ``i`` of one ``run_circuits`` call runs with ``seed + i``; within a
       template run, circuit number ``n`` of the whole run runs with ``seed + n``.
   * - ``options``
     - Engine-specific options passed to the back end as they are, for example
       ``{"sampling_mode": "per_trajectory"}`` or ``{"timeout": 600}`` for ``qsimadv``.
   * - ``prepare``
     - An optional device hook, described below.

``run_circuits`` works in one of two modes:

* **Without a hook.** Each circuit is transpiled to ``basis_gates`` / ``coupling_map`` when either is
  set, with light optimisation. Otherwise a circuit is decomposed only as far as it must be: to the
  noise model's gates when there is a noise model (a noise model is keyed on gate names), and to gates
  the engine accepts.
  All circuits then run on one back end built with ``noise_model``.
* **With a hook.** ``prepare(circuit, shots)`` is called for each circuit and returns the circuit to
  run and the noise model to run it with. The returned circuit runs as it is, and nothing else is
  transpiled. This is for callers that own a device model: the noise model depends on the layout the
  routing chose, so it has to be built per circuit. The hook must be picklable, and an exception it
  raises propagates unchanged.

A circuit whose ``metadata["preserve_gates"]`` is true runs **gate for gate**: it is placed, routed and
translated to the gates of its target, and no gate is cancelled or merged with another. A circuit that is on
its target already is not touched. Without a hook ``run_circuits`` sees to this; a ``prepare`` hook gets the
circuit with its metadata and is expected to do the same.

An engine failure is raised as ``EngineRunError``, which carries the engine's own ``code``,
``family``, ``reason`` and ``hint`` when the engine reports them.

.. note::

   With a noise model, ``qsimadv`` samples in its ``"average"`` mode unless told otherwise, which is
   not the same statistical procedure as one noise trajectory per shot. Set
   ``options={"sampling_mode": "per_trajectory"}`` to get one trajectory per shot. The mode that was
   used is reported in ``RunResult.metadata["sampling_mode"]``.

Output types
============

A template declares its outputs, each with one of six types. The type fixes the shape of the value,
and every value is JSON-serialisable:

.. list-table::
   :header-rows: 1
   :widths: 14 86

   * - Type
     - Value
   * - ``counts``
     - ``{"counts": {"<bitstring>": int}, "shots": int}``
   * - ``series``
     - ``{"x_label": str, "y_label": str, "series": [{"name": str, "x": [number], "y": [number]}]}``
   * - ``table``
     - ``{"columns": [str], "rows": [[str | number | bool | null]]}``
   * - ``scalar``
     - ``{"value": number | str | bool, "unit": str | null}``
   * - ``text``
     - ``{"text": str}``
   * - ``circuit``
     - ``{"qasm3": str, "num_qubits": int, "depth": int}``. For every template this is the logical
       circuit, before it is placed on the qubits of a device and translated into the device's gates;
       what an engine ran can be wider and deeper.

``qbitbridge.algorithms.outputs`` has a constructor for each type (``counts_value``,
``series_value``, ``table_value``, ``scalar_value``, ``text_value``, ``circuit_value``), and
``qbitbridge.algorithms.base.validate_output`` checks a value against its type. ``run_algorithm``
applies that check to everything a template returns, so a malformed output never leaves a run.

Variational templates
=====================

``qaoa-maxcut`` and ``vqe-h2`` repeat a loop: run circuits, work out a number from the counts, let a
classical optimiser choose the next parameters. A run of either reports one step per optimiser
iteration, whose detail carries the iteration number and the value that was measured (``objective``).
The curve is published again after every iteration, or, in a scan of ``vqe-h2``, the curve and the
table after every bond length, so the progress can be watched while a run is under way.

* **Optimisers.** ``"cobyla"`` (SciPy's COBYLA) measures one point per iteration and may stop before
  ``max_iterations`` once its steps have become small. ``"spsa"`` measures two points per iteration,
  always uses every iteration, and has a ``seed`` for its random directions. Both are behind
  ``qbitbridge.algorithms.optimizers.minimize``; the circuits of one iteration go to the engine together.
  ``"cobyla"`` needs SciPy 1.16 or newer, which the package requires: older versions hold one lock for
  the whole process while COBYLA runs, so ``minimize`` refuses to start it there
  (``OptimizerUnavailable``) rather than let every other run in the process wait.
* **The final point.** The values an optimiser collects on the way are not a fair estimate of where
  it ends up, so the final parameters are measured once more, with four times the shots of an
  iteration (at most 1,000,000): the ``sample`` step of ``qaoa-maxcut`` and the ``measure`` step of
  ``vqe-h2``. The reported cut and energy come from that measurement. With ``"cobyla"`` the final
  parameters are the ones with the best measured value of all iterations, with ``"spsa"`` the ones after
  its last step.
* **Reading the curves.** With ``"spsa"`` the value of an iteration is the mean of the two points it
  measured to either side of its current parameters, not a measurement at those parameters.
* **Checked before the first iteration.** The ``check`` step prepares one circuit as the back end will
  (see ``ctx.check_circuit`` below) with the shots of the final measurement, the most of the whole run.
  A circuit that gets too wide when it is placed on a device, or would run too long, is refused there and
  not after the optimisation.
* **What the cut is worth.** On a small graph, thousands of random bitstrings contain a maximum cut
  too, so the best cut alone does not show that the optimisation worked. The average does:
  ``approximation_ratio`` stands next to ``random_guess_ratio``, what tossing a coin for every node
  gives on average.
* **What the energy is compared with.** ``exact in STO-3G`` is the lowest eigenvalue of the
  Hamiltonian, worked out without shots or device noise. It is exact for this small basis, not for the
  real molecule.
* **Outputs that depend on the run.** ``qaoa-maxcut`` finds the true maximum cut by trying every split
  for graphs of up to 16 nodes; beyond that ``approximation_ratio`` and ``random_guess_ratio`` are left
  out. ``vqe-h2`` returns
  ``energy_curve``, ``final_energy``, ``exact_energy``, ``error`` and ``parameters`` for one bond
  length, and ``dissociation_curve`` and ``energies`` for a scan.
* **Limits.** ``max_iterations`` bounds one optimisation. A scan of ``vqe-h2`` runs one optimisation per
  bond length, each starting from the parameters the previous one ended at; the number of circuits
  of the whole scan is what is checked against ``max_circuits``.
* **Bit order.** In ``qaoa-maxcut`` node ``i`` is qubit ``i``: the rightmost character of a measured
  bitstring is node 0. In ``vqe-h2`` the Hartree-Fock state is ``01``.

The Hamiltonian of ``vqe-h2`` is derived in ``qbitbridge.algorithms.chemistry.h2_sto3g`` from the bond
length alone: integrals over the STO-3G basis functions, the molecular orbitals, and the parity
mapping to two qubits. No chemistry package is needed.

Writing a new template
======================

A template is one module in ``qbitbridge/algorithms/`` plus its tests. Use
``bernstein_vazirani.py`` (one circuit) and ``grover.py`` (several circuits in parallel) as models.

Files to add or change
----------------------

#. ``qbitbridge/algorithms/<name>.py``: the template.
#. ``qbitbridge/algorithms/registry.py``: add the module name to ``_BUILTIN_MODULES``.
#. ``tests/test_<name>.py``: its tests.
#. The table at the top of this page.

What the module contains
------------------------

**A parameter model.** A ``pydantic.BaseModel`` with ``extra="forbid"``. Its JSON Schema is what a
front end builds a form from, so:

* every field, including those of nested models, has a ``title`` and a ``description``;
* ranges, lengths and patterns are declared on the field (``ge``, ``le``, ``min_length``,
  ``pattern``, ...) so that they appear in the schema;
* a field that is a bitstring says in its description that the rightmost character is qubit 0;
* checks that involve more than one field go in a ``model_validator`` and raise ``ParamError``
  with a sentence a non-expert can act on.

**Pure builder functions.** Parameters to circuits, and counts to results. They import Qiskit inside
the function body, and never import Prefect, so they can be tested with neither.

**A plan function.** ``plan(params) -> RunPlan`` gives the exact number of qubits and an upper bound
on the circuits (and on optimiser iterations, or 0) without building a circuit. It is what the
limits are checked against before anything runs.

**A run function.** ``run(params, ctx) -> {output key: value}`` wraps each stage in ``ctx.step``,
runs circuits with ``ctx.execute`` and returns one value per declared output:

.. code-block:: python

   def run(params: MyParams, ctx: FlowContext) -> dict:
       with ctx.step("build", "Build the circuits", num_qubits=params.num_qubits) as step:
           circuits = [build_circuit(params, point) for point in points(params)]
           ctx.check_circuit(circuits[-1])           # the largest one: does it fit?
           step.update(circuits=len(circuits))

       with ctx.step("run", "Run the circuits", kind="circuits"):
           all_counts = ctx.execute(circuits)        # counts, in the order of the circuits

       with ctx.step("analyse", "Work out the result"):
           analysis = analyse_counts(params, all_counts)

       return {
           "curve": series_value("x", "y", [("measured", analysis["x"], analysis["y"])]),
           "best": scalar_value(analysis["best"]),
       }

``ctx.execute`` submits the circuits to the flow's task runner in batches, at most
``limits.max_parallel`` at a time, returns the counts in input order and keeps ``ctx.usage`` up to
date. A template that loops, such as a variational algorithm, uses one step per iteration, calls
``ctx.execute`` inside it, and may publish a growing result with ``ctx.output(key, value)``;
``qaoa_maxcut.py`` and ``vqe_h2.py`` do this with the optimisers of ``optimizers.py``.

How many circuits a batch holds follows from how long they take. Handing a batch to a worker costs a tenth of a
second or more, so small circuits are put together; a worker that has been at a batch for a second starts no
further circuit of it, and the rest is submitted again, so large circuits run one per batch. Set
``FlowContext.batch_size`` for batches of a fixed size.

A back end may optimise a circuit on its way to the engine: neighbouring gates that undo each other are
cancelled and others are merged. That is welcome for most circuits. It defeats one whose repetitions are
the point, such as gates followed by their inverses that are there to collect noise, a long row of one gate
that shows how its error adds up, or anything a user wrote gate by gate. Mark such a circuit before it is
executed:

.. code-block:: python

   from qbitbridge.sim import PRESERVE_GATES

   circuit.metadata = {**(circuit.metadata or {}), PRESERVE_GATES: True}

It is then still placed, routed and translated, so every gate becomes one or more gates of the device, and
swaps can be added, but none is dropped. The parameter sweep marks every circuit it runs.

``ctx.check_circuit(circuit, shots)`` makes sure that a circuit can run before anything is submitted. When
the back end has a ``prepare`` hook, it calls the hook as a worker will and lets its exception through:
placing a circuit on a device can make it wider than ``plan`` knows. Nothing is simulated. Call it
once with the largest circuit and the largest number of shots of the run; for a template that loops this
is the final measurement, checked before the first iteration. Choose angles at which no gate can be
dropped, so not 0.

**A spec.** The module ends by registering its description:

.. code-block:: python

   SPEC = register(
       AlgorithmSpec(
           id="my-algorithm",                # kebab-case, never changes
           version="1.0.0",                  # minor: an output or a series was added or renamed
           title="My algorithm",
           summary="One paragraph on what it does and what the user sees.",
           category="oracle",                # oracle, search, phase, variational or sweep
           params_model=MyParams,
           outputs=(
               OutputSpec("curve", "Measured curve", "series", "What the curve shows."),
               OutputSpec("best", "Best value", "scalar", "What the number means."),
           ),
           limits=Limits(max_qubits=12, max_circuits=32, max_iterations=0, max_parallel=8, max_run_seconds=900),
           run=run,
           plan=plan,
       )
   )

``register`` refuses a spec that breaks these rules, for example a parameter without a description
or an output of an unknown type.

Testing a template
------------------

Tests must not need a simulator to be useful. ``qbitbridge.sim.testing.fake_engine`` replaces an
engine with a stand-in that returns the counts a test gives it and records the circuits it received:

.. code-block:: python

   from qbitbridge.sim import BackendSpec
   from qbitbridge.sim.testing import fake_engine
   from qbitbridge.algorithms import FlowContext, validate_params

   def test_run_reports_the_secret():
       ctx = FlowContext(BackendSpec(), shots=100)
       with fake_engine({"1011": 100}) as engine:
           outputs = SPEC.run(validate_params(SPEC, {"secret": "1011"}), ctx)
       assert outputs["recovered"]["value"] == "1011"
       assert engine.circuits[0].num_qubits == 5

``fake_engine(..., reports={"method": "stabilizer", "device": "CPU"})`` makes it say how it ran a circuit, as
Aer does.

Test the circuits by their structure (which qubits a gate acts on, how many gates of each kind), the
analysis with hand-written counts, and a whole run with the stand-in engine. Tests that execute a
circuit on a real engine are marked ``sim``; they take the engine and device from the environment
variables ``QBB_TEST_ENGINE`` (default ``aer``) and ``QBB_TEST_DEVICE`` (default ``CPU``) through the
``sim_spec`` fixture. A plain ``pytest`` leaves them out, and ``scripts/run_sim_tests.sh`` runs them:

.. code-block:: bash

   python -m pytest                                               # everything that does not simulate
   scripts/run_sim_tests.sh                                       # the simulator tests, on aer / CPU
   QBB_TEST_ENGINE=qsimadv QBB_TEST_DEVICE=GPU scripts/run_sim_tests.sh

Checklist
---------

* The id is kebab-case and the version is ``MAJOR.MINOR.PATCH``.
* Every parameter has a title and a description; bitstring parameters state the bit order.
* Invalid parameters raise ``ParamError`` with a message that says what to change.
* ``plan`` is exact about qubits, an upper bound on circuits, and builds no circuit.
* The builder and analysis functions run without Prefect and without a simulator.
* ``run`` wraps its stages in ``ctx.step`` and runs every circuit through ``ctx.execute``.
* ``run`` calls ``ctx.check_circuit`` for its largest circuit, at its largest number of shots, before the
  first ``ctx.execute``.
* Every description says what a number is and is not: measured or worked out, with or without noise, and
  picked from how many. A ``circuit`` output ends with ``outputs.LOGICAL_CIRCUIT``.
* Every declared output is returned in the shape of its type; numbers are plain ``int`` or ``float``.
* The module is listed in ``_BUILTIN_MODULES`` and in the table at the top of this page.
* The tests cover parameters, plan, circuit structure, analysis, a run on the stand-in engine, and,
  marked ``sim``, a run on a real engine that checks the physics.
