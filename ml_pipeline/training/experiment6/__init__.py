"""Experiment 6: signer-diversity-targeted data acquisition.

Stage retrieved official MS-ASL material for six thin classes that already have
both validation and test support. Everything lands under
``ml_pipeline/models/exp_100_signer_acquisition/`` — never in a dataset tree,
never in an existing model directory.

Rationale
---------
The diagnosis measured that on the 29 adequately-populated classes, test F1
correlates with **distinct signer count at r = 0.310** but with **train count at
r = 0.026**. Every previous data expansion in this project added *samples* and
each one made validation worse. This experiment is the first to target *signers*.

Isolation guarantees
--------------------
* Official MS-ASL only. No auxiliary, no WLASL.
* The 100-class vocabulary is read but never written.
* The frozen 705-sample baseline, all datasets and all production code are
  untouched; this package writes only under its own model directory.
* Validation and test **samples** are never opened. Class-level support counts
  are read from the existing manifest purely to select targets; no array is
  loaded and no test-derived quantity enters any decision.
* Nothing is trained, evaluated or pretrained here.
"""