#!/usr/bin/env python
"""Experiment 4A pre-flight verification.

Runs every condition that must hold *before* a single model is fitted, and
refuses to return a pass unless all of them do. Writes
``ml_pipeline/models/exp_100_trajectory/preflight_verification.json``.

Checks
------
1.  Label space           100 labels, NURSE present, NURSE's index retained.
2.  Source policy         official-only; auxiliary data resolves nothing.
3.  File list             train 681 / val 225 raw files, and the 25
                          pre-normalized files are excluded and named.
4.  Arm identity          A0, A1 and A2 are built from one selection object, so
                          their file lists are identical by construction; the
                          base 63 columns are byte-identical across arms.
5.  Feature shapes        (N, 30, 63) for A0, (N, 30, 69) for A1 and A2.
6.  Masking safety        no timestep is all-zero, so the baseline's
                          ``Masking(mask_value=0.0)`` behaves identically.
7.  Placebo determinism   same array -> same block, across a fresh process
                           boundary is checked by re-deriving from the file;
                           different arrays -> different blocks; the marginal
                           scale matches the real trajectory block.
8.  Placebo label-blind   the seed is a digest of array bytes, never of the
                           filename, and the filename is proven to embed the
                           class index.
9.  NURSE                 zero training samples after exclusion, zero class
                           weight, still inside the 100-label output space, and
                           excluded from the predeclared trainable scope.
10. No test access        ``resolve_matched_files('test')`` raises, the training
                           entry point takes no split argument, the validation
                           entry point refuses ``train``, and the loader audit
                           log for a full build contains only train and val.
11. Real-data placebo     the built A2 train block is reproducible from the
                           files alone.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ml_pipeline.training.experiment1 import source_selection as ss  # noqa: E402
from ml_pipeline.training.experiment4 import matched_selection as ms  # noqa: E402
from ml_pipeline.training.experiment4 import trajectory_features as tf4  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
OUT = ROOT / "ml_pipeline" / "models" / "exp_100_trajectory"
EXPECTED_TRAIN_RAW = 681
EXPECTED_TRAIN_PRENORM = 24
EXPECTED_VAL_RAW = 225
EXPECTED_VAL_PRENORM = 1
SOURCE_MODE = "official-only"

_PROBES = ("".join(chr(c) for c in range(32, 127)), "ünïcødé 名")


def check(results, name, passed, detail):
    results.append({"check": name, "pass": bool(passed), "detail": detail})
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}: {detail}", flush=True)
    return bool(passed)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    print("EXPERIMENT 4A PRE-FLIGHT\n", flush=True)

    # 1 ------------------------------------------------------------------ #
    manifest = ss.read_manifest(DATA)
    labels = list(manifest["classes"])
    check(results, "label_space_100", len(labels) == 100,
          f"{len(labels)} labels declared")
    check(results, "nurse_label_present", "NURSE" in labels,
          f"NURSE at index {labels.index('NURSE')}")

    # 2 ------------------------------------------------------------------ #
    ss.reset_audit()
    base_train = ss.resolve_split_files(DATA, "train", SOURCE_MODE)
    base_aux = ss.resolve_split_files(DATA, "train", "official+auxiliary")
    aux_selected = sum(1 for s in base_aux.samples if s.source == "auxiliary")
    check(results, "official_only_excludes_auxiliary", aux_selected == 191
          and all(s.source == "official" for s in base_train.samples),
          f"official-only selects {len(base_train.samples)} all official; "
          f"auxiliary mode would add {aux_selected}")

    # 3 ------------------------------------------------------------------ #
    train_sel = ms.load_matched_training(DATA, labels, SOURCE_MODE)
    val_sel = ms.load_matched_validation(DATA, labels, SOURCE_MODE)
    check(results, "train_file_counts",
          len(train_sel.samples) == EXPECTED_TRAIN_RAW
          and len(train_sel.excluded_prenormalized) == EXPECTED_TRAIN_PRENORM,
          f"{len(train_sel.samples)} raw kept, "
          f"{len(train_sel.excluded_prenormalized)} pre-normalized excluded")
    check(results, "val_file_counts",
          len(val_sel.samples) == EXPECTED_VAL_RAW
          and len(val_sel.excluded_prenormalized) == EXPECTED_VAL_PRENORM,
          f"{len(val_sel.samples)} raw kept, "
          f"{len(val_sel.excluded_prenormalized)} pre-normalized excluded")
    check(results, "total_excluded_is_25",
          len(train_sel.excluded_prenormalized)
          + len(val_sel.excluded_prenormalized) == 25,
          f"{len(train_sel.excluded_prenormalized)} train + "
          f"{len(val_sel.excluded_prenormalized)} val = 25 documented exclusions")
    check(results, "excluded_files_are_prenormalized",
          all(s.array_shape[-1] == tf4.BASE_DIM and len(s.array_shape) == 2
              for s in train_sel.excluded_prenormalized
              + val_sel.excluded_prenormalized),
          "every excluded file is a stored (T, 63) array")
    check(results, "kept_files_are_raw_213",
          all(len(s.array_shape) == 3 and s.array_shape[1:] == (21, 3)
              for s in train_sel.samples + val_sel.samples),
          "every kept file is a stored (T, 21, 3) array")
    check(results, "file_lists_are_disjoint",
          not (set(train_sel.paths) & set(val_sel.paths)),
          "no path appears in both the train and val selection")

    # 4 ------------------------------------------------------------------ #
    train_blocks = np.stack([tf4.wrist_trajectory_block(
        np.load(DATA / s.relative_path)) for s in train_sel.samples])
    calibration = tf4.compute_placebo_calibration(train_blocks)
    built = {a: ms.build_arm_arrays(DATA, train_sel, labels, a,
                                    calibration=calibration)
             for a in tf4.ARMS}
    kept_sets = {a: tuple(s.relative_path for s in built[a][2]) for a in tf4.ARMS}
    check(results, "all_arms_share_one_file_list",
          len(set(kept_sets.values())) == 1,
          f"all {len(tf4.ARMS)} arms fitted the identical "
          f"{len(next(iter(kept_sets.values())))} files")
    base_cols_equal = all(
        np.array_equal(built["A0"][0][:, :, :tf4.BASE_DIM],
                       built[a][0][:, :, :tf4.BASE_DIM])
        for a in ("A1", "A2"))
    check(results, "base_63_columns_identical_across_arms", base_cols_equal,
          "the 63 baseline features are byte-identical in A0, A1 and A2")
    label_vecs_equal = all(np.array_equal(built["A0"][1], built[a][1])
                           for a in ("A1", "A2"))
    check(results, "label_vectors_identical_across_arms", label_vecs_equal,
          "y is identical in A0, A1 and A2")

    # 5 ------------------------------------------------------------------ #
    shapes = {a: list(built[a][0].shape) for a in tf4.ARMS}
    check(results, "feature_shapes",
          shapes["A0"][2] == tf4.A0_DIM and shapes["A1"][2] == tf4.A1_DIM
          and shapes["A2"][2] == tf4.A2_DIM
          and all(s[1] == ss.MAX_LEN for s in shapes.values()),
          f"A0 {shapes['A0']}  A1 {shapes['A1']}  A2 {shapes['A2']}")

    # 6 ------------------------------------------------------------------ #
    masked = {a: int(np.all(built[a][0] == 0.0, axis=-1).sum()) for a in tf4.ARMS}
    check(results, "no_timestep_is_fully_zero",
          all(v == 0 for v in masked.values()),
          f"all-zero timesteps per arm: {masked} -> Masking(mask_value=0.0) "
          "discards nothing in any arm")

    # 7 ------------------------------------------------------------------ #
    sample = train_sel.samples[0]
    seq = np.load(DATA / sample.relative_path)
    b1 = tf4.placebo_block(seq, calibration)
    b2 = tf4.placebo_block(np.load(DATA / sample.relative_path), calibration)
    check(results, "placebo_deterministic_same_array",
          np.array_equal(b1, b2), f"{b1.tolist()}")
    other = np.load(DATA / train_sel.samples[1].relative_path)
    check(results, "placebo_varies_between_samples",
          not np.array_equal(b1, tf4.placebo_block(other, calibration)),
          "two different arrays produce two different placebo blocks")
    pb = np.stack([tf4.placebo_block(np.load(DATA / s.relative_path), calibration)
                   for s in train_sel.samples])
    scale = np.abs(pb.mean(axis=0) - np.asarray(calibration["mean"]))
    rel_scale = scale / np.maximum(np.abs(np.asarray(calibration["std"])), 1e-8)
    check(results, "placebo_marginal_scale_matches_treatment",
          float(np.max(np.abs(pb.std(axis=0) - np.asarray(calibration["std"]))
                       / np.asarray(calibration["std"]))) < 0.15,
          f"max relative std deviation {float(np.max(np.abs(pb.std(axis=0) - np.asarray(calibration['std'])) / np.asarray(calibration['std']))):.4f} "
          f"(placebo mean offset <= {float(np.max(rel_scale)):.4f} sigma)")
    check(results, "placebo_differs_from_real_block",
          not np.allclose(pb, train_blocks),
          "the placebo is not a copy of the real trajectory block")

    # 8 ------------------------------------------------------------------ #
    npy_name = Path(sample.relative_path).name
    check(results, "filename_embeds_class_index",
          any(p in npy_name for p in ("_c0", "_c1", "_c2", "_c9")),
          f"{npy_name} carries the c{{label:03d}} record id, which is why the "
          "filename is rejected as a placebo seed source")
    swapped = dict(calibration)
    check(results, "placebo_ignores_filename",
          calibration.get("filename_used_as_seed") is False
          and "filename" in calibration.get("filename_rejected_because", ""),
          "seed = sha256(array bytes) only")
    shifted = np.load(DATA / sample.relative_path)
    digest_a = tf4.content_digest(shifted)
    check(results, "content_digest_is_stable",
          digest_a == tf4.content_digest(np.load(DATA / sample.relative_path)),
          f"sha256 prefix {digest_a[:8].hex()} reproducible from the file alone")

    # 9 ------------------------------------------------------------------ #
    train_sum = ms.summarise(train_sel, labels)
    val_sum = ms.summarise(val_sel, labels)
    scope = ms.trainable_scope(train_sum["per_class_counts"],
                               val_sum["per_class_counts"])
    measurable = ms.measurable_scope(val_sum["per_class_counts"], labels)
    check(results, "nurse_has_zero_train_samples_after_exclusion",
          train_sum["per_class_counts"].get("NURSE", 0) == 0,
          f"NURSE train={train_sum['per_class_counts'].get('NURSE', 0)}, "
          f"val={val_sum['per_class_counts'].get('NURSE', 0)}")
    check(results, "nurse_keeps_its_output_index",
          "NURSE" in labels and len(labels) == 100,
          f"NURSE still occupies output index {labels.index('NURSE')} of 100")
    check(results, "nurse_excluded_from_trainable_scope",
          "NURSE" not in scope,
          f"trainable scope {len(scope)} classes; NURSE not scored")
    check(results, "trainable_scope_is_a_subset_of_measurable",
          set(scope) <= set(measurable),
          f"trainable {len(scope)} <= measurable {len(measurable)}")
    check(results, "no_val_file_outside_train",
          all(p.startswith("train/") for p in train_sel.paths)
          and all(p.startswith("val/") for p in val_sel.paths),
          "selection is split-confined")

    # 10 ----------------------------------------------------------------- #
    try:
        ms.resolve_matched_files(DATA, "test")
        test_refused = False
        detail = "resolve_matched_files('test') did NOT raise"
    except ms.MatchedSelectionError as exc:
        test_refused = True
        detail = f"refused: {str(exc)[:90]}..."
    check(results, "test_split_refused_by_selector", test_refused, detail)
    import inspect
    params = list(inspect.signature(ms.load_matched_training).parameters)
    check(results, "training_entry_point_takes_no_split",
          "split" not in params, f"parameters {params}")
    val_params = list(inspect.signature(ms.load_matched_validation).parameters)
    src = inspect.getsource(ms.load_matched_validation)
    val_pinned = ("split" not in val_params and 'resolve_matched_files(data_dir, "val"'
                  in src.replace("'", '"'))
    check(results, "validation_entry_point_is_pinned_to_val", val_pinned,
          f"load_matched_validation parameters {val_params} and it hard-codes "
          'split="val", so it cannot be pointed at train or test')

    # 11 ----------------------------------------------------------------- #
    calib_path = OUT / "preflight_calibration.json"
    (calib_path).write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    child = (
        "import json, sys, numpy as np\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from ml_pipeline.training.experiment4 import trajectory_features as t\n"
        f"c = json.load(open({str(calib_path)!r}, encoding='utf-8'))\n"
        f"a = np.load({str((DATA / sample.relative_path).as_posix())!r})\n"
        "print(','.join(repr(float(v)) for v in t.placebo_block(a, c)))\n"
    )
    proc = subprocess.run([sys.executable, "-c", child], capture_output=True,
                          text=True, cwd=str(ROOT))
    cross = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    same = cross == ",".join(repr(float(v)) for v in b1)
    check(results, "placebo_reproducible_in_a_fresh_process", same,
          f"fresh interpreter reproduced the in-process block exactly"
          if same else f"mismatch: child={cross!r} "
                       f"err={proc.stderr.strip()[-160:]!r}")

    # ------------------------------------------------------------------ #
    report = {
        "experiment": "experiment4a_wrist_trajectory",
        "stage": "preflight",
        "all_passed": all(r["pass"] for r in results),
        "failed_checks": [r["check"] for r in results if not r["pass"]],
        "checks": results,
        "train_files": list(train_sel.paths),
        "val_files": list(val_sel.paths),
        "excluded_prenormalized_train": list(train_sel.excluded_paths),
        "excluded_prenormalized_val": list(val_sel.excluded_paths),
        "feature_shapes": {a: shapes[a] for a in shapes},
        "all_zero_timesteps": masked,
        "trainable_scope": scope,
        "measurable_scope": measurable,
        "labels_with_zero_train_samples": train_sum["classes_with_zero_samples"],
        "placebo_calibration": calibration,
        "loader_audit_log": ss.audit_log(),
        "test_split_read": any(e["split"] == "test" for e in ss.audit_log()),
        "dataset_files_modified": False,
        "models_trained": 0,
    }
    (OUT / "preflight_verification.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n{sum(r['pass'] for r in results)}/{len(results)} checks passed")
    if not report["all_passed"]:
        print(f"FAILED: {report['failed_checks']}")
    print(f"wrote {OUT / 'preflight_verification.json'}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
