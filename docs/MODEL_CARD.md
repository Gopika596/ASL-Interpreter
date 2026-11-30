# Model and evaluation notes

## Intended use
Personal portfolio and academic ASL webcam demonstration. The current application exposes 40 signs: A–Z, 0–9, BIG, BLACK, BOOK and BORED. This is an isolated-sign prototype, not a general ASL language interpreter or a substitute for a qualified interpreter.

## Recognition paths
Static characters use a browser landmark classifier built on normalized 3D hand landmarks and joint/distance features. J and Z use motion trajectories. Words use shared holistic sequence preprocessing with both hands, wrist motion and upper-body references. The deployed word models retain larger original label spaces. An explicit allowlist limits accepted word outputs without rewriting index mappings or renormalizing scores.

## Evaluation boundaries
Offline feature validation and regression tests do not measure end-to-end webcam accuracy. The four words were selected from user-reported live behavior, not a statistically representative benchmark. No aggregate accuracy is claimed for the current 40-sign configuration. The validation UI records expected labels separately from committed outputs, including wrong and silent attempts. Expected labels are not inputs to the recognizer.

Source-model metrics and their limitations are documented in UPGRADE_SOURCE_STATUS_2026-11-18.md. Those evaluations include small per-class support and signer overlap; they cannot support a claim of perfect or signer-independent live performance. A rejected out-of-scope sign can still be confused with an allowed word.

## Assets and rights
Runtime asset paths and hashes are in runtime_assets.json. Training data and trained model artifacts are excluded from new Git uploads. Restore authorized copies to run the trained demo. Third-party datasets, pretrained tracking assets and model artifacts have their own terms; the repository code license does not grant rights to them. No new training or test-set tuning was performed while preparing this repository.
