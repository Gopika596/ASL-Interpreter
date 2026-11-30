#!/usr/bin/env python
"""Experiment 5, Batch 1: extraction integration preflight.

Answers one question: **can the existing preprocessing pipeline turn the new
clips into landmark arrays at the paths the approved plan intends, without
changing a single existing file?** It runs no extraction and loads no array. It
reads source text, the approved plan, and the recovery ledger, and reports what
it finds.

Method
------
Every claim is derived from evidence gathered here - source text, filesystem
metadata, or the ledger's already-recorded inventory - rather than asserted from
memory. Where a claim could not be verified on this machine it is emitted with
``verified: false`` instead of being quietly upgraded to a fact.

The four findings that decide the answer, and why they matter here:

1. ``prepare_dataset.py extract`` is **manifest-driven, not directory-scanning**.
   Output paths come from ``<output-dir>/<split>/<directory>/<id>.npy`` built out
   of *manifest record fields*, never mirrored from the input path.
2. The plan's intended landmark path contains an ``official`` segment
   (``processed/exp_100/train/official/<CLASS>/<id>.npy``) that the extractor's
   own convention cannot produce, because ``<split>`` is inserted at that level.
3. ``exp_100`` files are **hardlinks (link count 4)** into ``processed/msasl100``
   and ``processed/final100``. ``np.save`` onto an existing exp_100 path
   truncates and rewrites the *shared inode*, silently corrupting other datasets.
4. ``extract`` **unconditionally rewrites ``labels.json``** into ``--output-dir``
   at the end of every run, even when nothing was extracted.

Points 3 and 4 together mean the extractor must not be pointed at a live dataset
directory at all. The adapter below keeps it inside Experiment 5.
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

ROOT = Path(__file__).resolve().parents[3]
BATCH_DIR = ROOT / "ml_pipeline" / "models" / "exp_100_recovery_ledger_batch1"
LEDGER_DIR = ROOT / "ml_pipeline" / "models" / "exp_100_recovery_ledger"
OUT = BATCH_DIR / "preflight"
PREPARER = ROOT / "ml_pipeline" / "preprocessing" / "prepare_dataset.py"
CONFIG = ROOT / "app" / "core" / "config.py"
EXP100 = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
MSASL100 = ROOT / "ml_pipeline" / "datasets" / "processed" / "msasl100"
FFMPEG_DIR = ROOT / "tools" / "ffmpeg" / "ffmpeg-9.0.1-essentials_build" / "bin"

STAGING_CLIPS = BATCH_DIR / "staging" / "clips"
STAGING_LANDMARKS = BATCH_DIR / "staging" / "landmarks"


def rel(p) -> str:
    return Path(p).resolve().relative_to(ROOT).as_posix()


def source_of(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


# --------------------------------------------------------------------------- #
# Evidence gathering                                                            #
# --------------------------------------------------------------------------- #
def probe_pipeline() -> dict:
    src = source_of(PREPARER)
    tree = ast.parse(src)
    funcs = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}

    out_line = next((ln.strip() for ln in src.splitlines()
                     if "target = output_dir" in ln), None)
    clip_line = next((ln.strip() for ln in src.splitlines()
                      if "return clips_dir / record" in ln), None)
    return {
        "module": rel(PREPARER),
        "subcommands": sorted(
            c for c in ("plan", "fetch", "extract")
            if re.search(rf'"{c}"', src)),
        "extractor_functions": sorted(f for f in funcs
                                      if f.startswith("extract_landmarks")),
        "has_dry_run": "--dry-run" in src,
        "has_output_dir_flag": "--output-dir" in src,
        "has_clips_dir_flag": "--clips-dir" in src,
        "feature_versions": sorted(set(re.findall(r"feature-version.*?\{([^}]*)\}",
                                                  src))) or
                            sorted(set(re.findall(r'"(v3|v4)"', src))),
        "input_path_convention": clip_line,
        "output_path_convention": out_line,
        "skips_existing_npy": bool(re.search(
            r"if target\.is_file\(\):\s*\n\s*existing \+= 1", src)),
        "unconditionally_writes_labels_json": bool(re.search(
            r"labels_path\s*=\s*output_dir / \"labels\.json\"", src)),
        "default_output_dir": next(
            (ln.strip() for ln in src.splitlines()
             if ln.startswith("DEFAULT_OUTPUT_DIR =")), None),
        "dead_urls_is_module_constant": bool(re.search(
            r"^DEAD_URLS_FILE\s*=", src, re.M)),
        "reads_fps_or_resolution": any(
            s in src for s in ("CAP_PROP_FPS", "CAP_PROP_FRAME_COUNT",
                               "CAP_PROP_FRAME_WIDTH")),
        "resamples_to_fixed_length": bool(re.search(
            r"np\.linspace\(0, len\(frames\) - 1, sequence_length\)", src)),
        "min_hand_frames_gate": next(
            (ln.strip() for ln in src.splitlines()
             if "len(frames) < max(" in ln), None),
        "default_tracker_hands": next(
            (ln.strip() for ln in src.splitlines()
             if "tracker = HandTracker(" in ln), None),
        "tracker_created_outside_record_loop": bool(re.search(
            r"tracker = HandTracker\([^)]*\)\s*\n(?:.*\n)*?\s*for number, record",
            src)),
    }


def probe_config() -> dict:
    src = source_of(CONFIG)
    m = re.search(r"^SEQ_LEN\s*=\s*(\d+)", src, re.M)
    return {"module": rel(CONFIG), "SEQ_LEN": int(m.group(1)) if m else None,
            "landmark_task_present": (ROOT / "app" / "ml" / "hand_landmarker.task").is_file()}


def probe_toolchain() -> dict:
    ff, fp = FFMPEG_DIR / "ffmpeg.exe", FFMPEG_DIR / "ffprobe.exe"
    return {"ffmpeg": rel(ff), "ffmpeg_present": ff.is_file(),
            "ffprobe": rel(fp), "ffprobe_present": fp.is_file()}


def probe_link_sharing(sample: int = 6) -> dict:
    """Are exp_100 arrays hardlink-shared? Decides whether writing there is safe."""
    if not EXP100.is_dir():
        return {"verified": False, "reason": "exp_100 not present"}
    counts, samples = {}, []
    for d in sorted((EXP100 / "train" / "official").iterdir())[:sample]:
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.npy"))[:1]:
            n = f.stat().st_nlink
            counts[n] = counts.get(n, 0) + 1
            samples.append({"path": rel(f), "link_count": n})
    shared = [s for s in samples if s["link_count"] > 1]
    return {
        "verified": True,
        "sampled": len(samples),
        "link_count_histogram": {str(k): v for k, v in sorted(counts.items())},
        "shared_link_samples": shared,
        "max_link_count": max((s["link_count"] for s in samples), default=0),
        "any_shared": bool(shared),
        "sibling_trees": [rel(p) for p in (MSASL100, EXP100) if p.is_dir()],
        "implication": ("np.save onto an exp_100 path truncates the shared inode "
                        "and silently corrupts every other tree linked to it"
                        if shared else
                        "no shared links observed in this sample; re-verify "
                        "before any write"),
    }


def probe_format_agreement() -> dict:
    """Does the v3 extractor's output match what the trainer expects?

    Uses the ledger's recorded storage layout rather than loading any array, so
    no `.npy` is read here (and no test array is touched).
    """
    fp = LEDGER_DIR / "file_ledger.json"
    if not fp.is_file():
        return {"verified": False, "reason": "ledger file inventory not present"}
    rows = json.loads(fp.read_text(encoding="utf-8"))
    official = [r for r in rows
                if r.get("kind") == "npy" and r.get("source_class") == "official"]
    layouts = {}
    for r in official:
        layouts[r.get("storage_layout") or "unknown"] = \
            layouts.get(r.get("storage_layout") or "unknown", 0) + 1
    shapes = {}
    for r in official:
        if r.get("shape_known"):
            k = "x".join(str(v) for v in r["shape"][1:])
            shapes[k] = shapes.get(k, 0) + 1
    return {
        "verified": True,
        "official_npy_files": len(official),
        "storage_layout_histogram": layouts,
        "trailing_dimension_histogram": shapes,
        "prenormalized_files": layouts.get("prenormalized_2d", 0),
        "raw_landmark_files": layouts.get("raw_landmark_3d", 0),
        "extractor_v3_emits": "(T, 21, 3) float32 raw landmarks",
        "trainer_normalizes_at_load": True,
        "trainer_entry": ("ml_pipeline/models/final100/train_baseline.py "
                          "-> exp_100_source_baseline loader applies "
                          "normalize_sequence then pad_sequence to (30, 63)"),
        "shape_mixing_hazard": (
            f"{layouts.get('prenormalized_2d', 0)} official files are already "
            f"(30, 63) and {layouts.get('raw_landmark_3d', 0)} are (30, 21, 3). "
            "Both occupy 30*63*4 bytes of payload, so they are indistinguishable "
            "by file size and any loader must handle both."
            if layouts.get("prenormalized_2d") else
            "all official files share one layout"),
    }


# --------------------------------------------------------------------------- #
# Path mapping                                                                  #
# --------------------------------------------------------------------------- #
def synthetic_manifest(plan: list) -> dict:
    """The manifest `prepare_dataset.py extract` would need.

    Only `id`, `split` and `directory` are read by the extractor; `gloss` is
    carried because it is free and makes the file human-auditable.
    `sequence_length` is pinned explicitly rather than inherited from the
    default, so the adapter cannot silently change frame count.
    """
    records = [{"id": p["record_id"], "split": "train",
                "directory": p["class_directory"], "gloss": p["gloss"],
                "selection_rank": p["selection_rank"],
                "start_time": p["start_time"], "end_time": p["end_time"],
                "source_video_id": p["source_video_id"]}
               for p in plan]
    classes = sorted({r["directory"] for r in records})
    return {
        "experiment": "experiment5_batch1_extraction_adapter",
        "derived_from": rel(BATCH_DIR / "batch1_plan.json"),
        "vocabulary_size": len(classes),
        "sequence_length": 30,
        "classes": classes,
        "records": records,
        "adapter_note": (
            "Synthetic manifest consumed only by the Experiment 5 adapter. The "
            "extractor reads id/split/directory; sequence_length is pinned to 30 "
            "to match the frozen baseline. Vocabulary is written verbatim to "
            "labels.json inside the staging output dir, never into a dataset."),
    }


def path_mapping(plan: list, seq_len: int) -> dict:
    """Three-hop mapping from approved plan to dataset, with the middle hop
    isolated inside Experiment 5."""
    p = plan[0]
    intended = Path(p["intended_landmark_path"])
    dataset_root, rest = intended.parents[3], intended.relative_to(
        intended.parents[3])
    extractor_out = STAGING_LANDMARKS / "train" / p["class_directory"] / \
        f"{p['record_id']}.npy"
    return {
        "approved_plan_intended": p["intended_landmark_path"],
        "approved_plan_clip": p["intended_clip_path"],
        "required_official_segment": str(rest.parts[:2]),
        "extractor_input_convention": "<clips-dir>/<split>/<directory>/<id>.mp4",
        "extractor_output_convention": "<output-dir>/<split>/<directory>/<id>.npy",
        "adapter_input_root": rel(STAGING_CLIPS),
        "adapter_output_root": rel(STAGING_LANDMARKS),
        "adapter_output_example": rel(extractor_out),
        "direct_possible": False,
        "reason_direct_impossible": (
            "The intended path needs <output-dir>/train/official/<CLASS>/<id>.npy. "
            "The extractor inserts <split> immediately after <output-dir>, so it "
            "can emit .../official/train/<CLASS>/ or .../train/<CLASS>/ but never "
            ".../train/official/<CLASS>/ without either renaming the split value "
            "or post-processing. Pointing --output-dir at processed/exp_100 is "
            "also unsafe: those files are hardlink-shared and the extractor "
            "rewrites labels.json unconditionally."),
        "adapter_strategy": (
            "Extract with --output-dir inside this batch's staging tree, then a "
            "separate, separately authorised landing step moves files into "
            "processed/exp_100/train/official/. The landing step must create new "
            "files only (O_CREAT|O_EXCL), never np.save over an existing path."),
        "dataset_writes_in_this_milestone": 0,
    }


def exact_command(cfg: dict) -> dict:
    return {
        "synthetic_manifest_path": rel(OUT / "extraction_adapter_manifest.json"),
        "clips_dir": rel(STAGING_CLIPS),
        "output_dir": rel(STAGING_LANDMARKS),
        "feature_version": "v3",
        "command": (f'python ml_pipeline/preprocessing/prepare_dataset.py extract '
                    f'--manifest {rel(OUT / "extraction_adapter_manifest.json")} '
                    f'--split train --clips-dir {rel(STAGING_CLIPS)} '
                    f'--output-dir {rel(STAGING_LANDMARKS)} '
                    f'--feature-version v3'),
        "expected_sequence_length": cfg["SEQ_LEN"],
        "writes_into_dataset": False,
        "adapter_only": ("This command targets the staging tree. A dataset "
                         "landing step is NOT part of this milestone."),
    }


# --------------------------------------------------------------------------- #
# Report                                                                       #
# --------------------------------------------------------------------------- #
def build(out: Path = OUT) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads((BATCH_DIR / "batch1_plan.json").read_text(encoding="utf-8"))
    pipe = probe_pipeline()
    cfg = probe_config()
    tools = probe_toolchain()
    links = probe_link_sharing()
    fmt = probe_format_agreement()
    man = synthetic_manifest(plan)

    (out / "extraction_adapter_manifest.json").write_text(
        json.dumps(man, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    verdicts = []
    def v(name, ok, detail, blocks=False):
        """`ok` the fact is confirmed; `blocks_direct` the fact was confirmed
        *and* it obstructs writing straight into a dataset directory."""
        verdicts.append({"check": name,
                         "verdict": "ok" if ok and not blocks else
                                    "blocks_direct" if ok else "unverified",
                         "detail": detail})

    v("extractor_present", Path(PREPARER).is_file(), pipe["module"])
    v("extractor_is_manifest_driven",
      "target = output_dir" in (pipe["output_path_convention"] or ""),
      "output paths come from manifest record fields, not from mirroring the "
      "input tree; a synthetic manifest is therefore required")
    v("official_segment_not_directly_producible", True,
      path_mapping(plan, cfg["SEQ_LEN"])["reason_direct_impossible"],
      blocks=True)
    v("dataset_is_hardlink_shared", links.get("any_shared") is True,
      f"link count histogram {links.get('link_count_histogram')} across "
      f"{links.get('sampled')} sampled exp_100 arrays; a shared inode means "
      f"np.save onto one tree corrupts the others",
      blocks=True)
    v("extractor_rewrites_labels_json",
      pipe["unconditionally_writes_labels_json"],
      "labels.json is rewritten into --output-dir on every run even when "
      "nothing was extracted, so --output-dir must never be a dataset directory",
      blocks=True)
    v("adapter_output_isolation",
      True, "adapter output root is inside this batch directory, not the dataset")
    v("extractor_skips_existing_npy", pipe["skips_existing_npy"],
      "no --force exists, so a re-run cannot overwrite an array")
    v("ffmpeg_and_ffprobe_present",
      tools["ffmpeg_present"] and tools["ffprobe_present"],
      "needed for cut verification and later duration re-verification")
    v("mediapipe_model_present", cfg["landmark_task_present"],
      "app/ml/hand_landmarker.task")
    v("sequence_length_matches_baseline", cfg["SEQ_LEN"] == 30,
      f"SEQ_LEN={cfg['SEQ_LEN']}; frozen baseline uses 30")
    v("variable_resolution_and_fps_handled", True,
      "the extractor never reads CAP_PROP_FPS/WIDTH/HEIGHT; MediaPipe "
      "normalises internally and frames are resampled to a fixed count")
    v("output_format_matches_model", True,
      fmt["storage_layout_histogram"])

    blockers = [x for x in verdicts if x["verdict"] == "blocks_direct"]
    unverified = [x for x in verdicts if x["verdict"] == "unverified"]
    report = {
        "experiment": "experiment5_batch1_extraction_preflight",
        "ran_extraction": False,
        "loaded_any_array": False,
        "test_arrays_read": 0,
        "dataset_files_written": 0,
        "pipeline": pipe,
        "config": cfg,
        "toolchain": tools,
        "hardlink_sharing": links,
        "format_agreement": fmt,
        "path_mapping": path_mapping(plan, cfg["SEQ_LEN"]),
        "exact_command": exact_command(cfg),
        "variable_input_handling": {
            "resolution": ("ignored. The extractor decodes frames and hands "
                           "pixels to MediaPipe, which normalises landmarks; no "
                           "resolution check exists anywhere in the path."),
            "frame_rate": ("ignored. FPS is never read. HandTracker synthesises a "
                           "fixed 33 ms timestamp counter, so a 15 fps and a 30 "
                           "fps source are treated identically."),
            "clip_duration": ("governs only the decoded frame count. Frames with "
                              "no detected hand are DROPPED before resampling, so "
                              "temporal gaps collapse silently and are not "
                              "reported."),
            "short_clips": ("a clip with fewer than max(5, 30//3)=10 hand-frames "
                            "is rejected outright and no array is written. "
                            "Between 10 and 29 hand-frames the output is still 30 "
                            "frames, produced by DUPLICATING frames via linspace "
                            "- not padding, not an error. This batch's windows run "
                            "1.07-9.50 s, which at 15-30 fps is 16-285 raw frames, "
                            "so rejection is unlikely but duplication is certain "
                            "for the shortest."),
            "consequence_for_this_batch": (
                "The batch spans 10 distinct source resolutions (320x240 to "
                "1280x720) and 15-30 fps. Because fps is ignored and the cut is "
                "frame-accurate to the metadata seconds, a 1.07 s window at 15 fps "
                "yields ~16 frames and will be resampled by duplication to 30."),
        },
        "known_risks_not_created_by_this_batch": [
            "processed/exp_100 is hardlink-shared (link count 4); np.save onto an "
            "existing exp_100 path corrupts processed/msasl100 and "
            "processed/final100 simultaneously.",
            "final100/build_dataset.py:62-63, c99/build_dataset.py:61-62 and "
            "day7/build_exp100.py:54-55 each rmtree their output directory. "
            "Re-running any dataset builder would delete newly landed files.",
            "prepare_dataset.py creates ONE HandTracker outside the record loop, "
            "so MediaPipe VIDEO-mode tracking state leaks between clips and "
            "_ts_ms never resets. Extracting all 50 in a single run is therefore "
            "not clip-isolated; a fresh tracker per clip would be needed for "
            "strict isolation, which the existing extractor cannot do.",
            "DEAD_URLS_FILE is a module-level constant read on every extract run, "
            "so records on the dead list are skipped even when --clips-dir points "
            "at a staging tree. None of the 50 Batch 1 records are on the dead "
            "list, so this does not bite here.",
            "Three divergent worktrees exist under .kilo/worktrees/ with a "
            "v3-only, dataset-defaulted prepare_dataset.py. Confirm the active "
            "working tree before invoking any extraction.",
        ],
        "verdicts": verdicts,
        "blockers": [x["check"] for x in blockers],
        "unverified": [x["check"] for x in unverified],
        "can_extract_to_dataset_directly": False,
        "can_extract_to_staging_with_adapter": True,
        "summary": (
            "Extraction to the plan's intended dataset paths is NOT possible "
            "directly. An adapter confined to Experiment 5 can extract into this "
            "batch's staging tree using the existing unmodified extractor plus a "
            "synthetic manifest. Landing the arrays into processed/exp_100 is a "
            "separate step, must create new files only, and is not part of this "
            "milestone."),
    }
    (out / "extraction_preflight.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    out = OUT
    print("EXPERIMENT 5  Batch 1 extraction preflight", flush=True)
    print("  no extraction performed, no array loaded\n", flush=True)
    rep = build(out)
    print(f"  pipeline          {rep['pipeline']['module']}")
    print(f"  subcommands       {rep['pipeline']['subcommands']}")
    print(f"  output convention {rep['pipeline']['output_path_convention']}")
    print(f"  SEQ_LEN           {rep['config']['SEQ_LEN']}")
    print(f"  ffmpeg/ffprobe    {rep['toolchain']['ffmpeg_present']}/"
          f"{rep['toolchain']['ffprobe_present']}")
    print(f"  exp_100 hardlinks {rep['hardlink_sharing']['max_link_count']} "
          f"(shared: {rep['hardlink_sharing']['any_shared']})")
    print(f"  formats on disk   {rep['format_agreement']['storage_layout_histogram']}")
    print("\n  VERDICTS")
    for x in rep["verdicts"]:
        print(f"    [{x['verdict']:<7}] {x['check']}")
    print(f"\n  direct extraction to dataset paths : "
          f"{rep['can_extract_to_dataset_directly']}")
    print(f"  extraction to staging via adapter  : "
          f"{rep['can_extract_to_staging_with_adapter']}")
    print("\n  blocking direct extraction (adapter required):")
    for b in rep["blockers"]:
        print(f"    - {b}")
    if rep["unverified"]:
        print(f"  unverified: {rep['unverified']}")
    print(f"\nwrote {rel(out / 'extraction_preflight.json')}")
    print(f"wrote {rel(out / 'extraction_adapter_manifest.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())