"""Experiment 5: MS-ASL recovery ledger.

A data-management milestone. This package builds a record-level provenance map of
the existing processed dataset and an exact, prioritized queue of untried
official training records. It downloads nothing, trains nothing, evaluates
nothing, and reads no test array.

Isolated from experiments 1-4 and from production. Nothing in this package
modifies an existing dataset, manifest, checkpoint, report or production file.
All output goes to ``ml_pipeline/models/exp_100_recovery_ledger/``.

Policy boundaries enforced in code
----------------------------------
* **No downloads.** Nothing here opens a socket. The only external read is the
  already-present local MS-ASL metadata under ``app.core.config.MSASL_DIR``.
* **No test array reads.** Test provenance is derived from file *names* and
  metadata records only. Test ``.npy`` content hashes are recorded as
  ``withheld_test_policy`` rather than computed, because hashing requires
  reading the bytes.
* **No inference of missing provenance.** A field that cannot be joined is
  ``null`` with a ``*_known: false`` companion flag, never guessed.
* **Deterministic output.** Every emitted collection has an explicit sort key.
  Running the builder twice must produce byte-identical artifacts.
"""