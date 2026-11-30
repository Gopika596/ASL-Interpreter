# SignLang — ASL presentation prototype

A webcam application with a Flask backend, MediaPipe hand/body tracking, browser inference for static characters, and sequence-based word recognition. Intended for personal portfolio and academic demonstration.

## Current scope: 40 signs

- 26 letters: A–Z. J and Z use motion trajectories.
- 10 numbers: 0–9.
- 4 words: **BIG, BLACK, BOOK, BORED**.

Select LETTERS, NUMBERS, or WORDS in the app. The dictionary and live validation panel use this scope. The word model retains its original output indices; an allowlist restricts displayed/committed words. Removed outputs are rejected, not reassigned to one of the remaining four.

This is a vocabulary count, **not a claim of 100% accuracy**. Live recognition depends on hand visibility, signer, motion, and camera conditions. Existing offline metrics do not establish live accuracy for this reduced scope. Use the validation panel to record correct, wrong, and silent attempts.

## Open in VS Code

Open `signlang.code-workspace`. It shows the maintained project folders and hides local experimental clutter without deleting or moving files. Open the folder normally to view those files again.

```text
app/                 Flask API, inference, shared configuration
frontend/            Existing camera UI, recognition, dictionary, validation
ml_pipeline/         Collection, feature extraction, training and evaluation
scripts/             Setup, training utilities, repository checks
tests/               Backend regression tests
frontend/js/*test*    Browser logic regression tests
docs/                Architecture, audits, model provenance and asset manifest
legacy/              Older implementations retained for reference
README.md            Current setup and presentation scope
requirements.txt     Python dependencies
pyproject.toml       Python project and test configuration
signlang.code-workspace  Clean VS Code view
```

Local datasets, experiment checkpoints, diagnostic recordings, backups, caches and root-level exploratory scripts are excluded from new Git additions. They remain on disk; `.gitignore` does not remove previously tracked files or Git history.

## Run locally (Windows PowerShell)

The current environment uses Python 3.12. Create an environment if needed:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m app.main
```

Do not overwrite an existing `.env`. Open `http://127.0.0.1:5000` and allow webcam access. Browser MediaPipe modules/WASM load from a CDN, so initial setup needs internet access. Speech uses the browser's available voices.

### Model files are required

A source-only clone does **not** reproduce the trained demo without its assets. See [runtime assets](docs/runtime_assets.json) for exact paths, sizes and SHA-256 hashes. Restore authorized copies to those paths, then run:

```powershell
.\.venv\Scripts\python.exe scripts/check_runtime_assets.py
```

The static classifier, holistic models/metadata, and baseline model/labels stay local by default. Do not remove entries from label JSON files, edit model output dimensions, or prune weights to match the four-word UI. Research dataset use permission does not automatically grant redistribution rights for downloaded videos or checkpoints. The repository's code license does not override third-party terms. See [source status](docs/UPGRADE_SOURCE_STATUS_2026-11-18.md).

## Checks

```powershell
.\.venv\Scripts\python.exe -m pytest tests/integration/test_dictionary.py tests/integration/test_upgrade_routes.py -q
node --experimental-default-type=module frontend/js/asl_rules.test.mjs
node --experimental-default-type=module frontend/js/presentation_flow.test.js
node --experimental-default-type=module frontend/js/validation.test.js
node --experimental-vm-modules --experimental-default-type=module frontend/js/dictionary_scope.test.mjs
```

Synthetic geometry and regression checks verify behavior; they are not measured webcam accuracy. No training or untouched test-set evaluation is needed for repository cleanup.

See the [model card](docs/MODEL_CARD.md) for architecture and evaluation boundaries.

## Before publishing

Run `python scripts/check_repository_files.py` to inspect the proposed tracked/unignored file set for oversized files, local artifacts, and likely credential filenames. It is a filename/size check, not a full secret or license audit. Review `git diff` and `git status --short` before staging. Never force-add datasets or local backups. This cleanup does not commit or push anything.

Historical experiments are documented under `docs/`; they are not claims about the current four-word demo. Runtime code, weights, thresholds and the 40-sign configuration were not modified during repository cleanup.
