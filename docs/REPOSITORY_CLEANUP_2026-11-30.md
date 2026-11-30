# Repository cleanup — 30 November 2026

The active recognition configuration was frozen before cleanup. SHA-256 checks verified that all 76 snapshotted backend/frontend code and asset files were unchanged. Nine runtime assets match docs/runtime_assets.json. Browser presentation output and validation scoring checks passed.

Changes:
- Replaced historical README claims with the current 40-sign scope, setup, asset requirements, limitations and verification commands.
- Added signlang.code-workspace to hide local research clutter without moving dependent files or datasets.
- Expanded Git exclusions for datasets, recordings, trained artifacts, experiment exports, backups, documents, executables and scratch files. Restored pyproject.toml eligibility for tracking.
- Added read-only runtime-asset verification and repository filename/size checks. The latter checked 472 current tracked/unignored candidate files with no flagged entries after cleanup. It is not a complete secret, provenance or history scan.
- Untracked tools/ffmpeg.exe with git rm --cached; the local executable remains. This staged removal does not erase the 102,856,192-byte executable from earlier Git history. No history rewriting, commit, or push was performed.

Local data was not deleted. Full model output mappings were not pruned. A source-only clone needs separately restored, authorized runtime assets before it reproduces the trained demo. Dataset permissions for academic use must not be assumed to grant redistribution rights. The tracked MediaPipe hand task remains an existing third-party artifact; review upstream notices before redistribution.

Backup of the old README/ignore file and full runtime hash snapshot: results/repository_cleanup_2026-11-30. Existing working changes were preserved. Workspace hiding is reversible by opening the project folder normally or editing files.exclude in the workspace file.
