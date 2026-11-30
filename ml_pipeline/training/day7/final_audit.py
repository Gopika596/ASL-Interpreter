#!/usr/bin/env python
"""Task 1: final 100-class dataset audit for Day 7.

Recalculates every class from live disk state and records, per class:
train/val/test (official MS-ASL), confirmed auxiliary samples with provenance,
eligibility, and the specific missing-data blocker.

Only `label_status == confirmed` auxiliary sequences are counted. Unverified and
rejected clips exist on disk and are reported as such, but never counted.

Also verifies split independence and actual VIDEO-level overlap, because signer
ids are namespaced per corpus and cannot be joined.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MSASL = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "msasl100"
DAY4 = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "northtexas_day4"
DAY5 = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "acquisition_day5"
DAY6 = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "acquisition_day6"
D5_PROG = PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day5" / "acquisition_progress.json"
D6_PROG = PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day6" / "acquisition_progress.json"
D6_REVIEW = PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day6" / "review24_verdicts.json"
D4_RES = PROJECT_ROOT / "ml_pipeline" / "models" / "exp_24" / "acquisition" / "acquisition_results.json"
MANIFEST = PROJECT_ROOT / "ml_pipeline" / "datasets" / "manifests" / "msasl100.json"
OUT = PROJECT_ROOT / "ml_pipeline" / "models" / "exp_28"
SPLITS = ("train", "val", "test")
MIN_TRAIN, MIN_VAL, MIN_TEST = 10, 1, 1


def load(p, d):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).is_file() else d
    except json.JSONDecodeError:
        return d


def audit_msasl():
    """Per-class file counts AND per-class sha1 sets, for overlap detection."""
    counts, hashes, signers = {}, defaultdict(set), defaultdict(lambda: defaultdict(set))
    for s in SPLITS:
        d = MSASL / s
        if not d.is_dir():
            continue
        for c in d.iterdir():
            if not c.is_dir():
                continue
            counts.setdefault(c.name, {x: 0 for x in SPLITS})[s] = \
                sum(1 for f in c.glob("*.npy") if f.is_file())
            for f in c.glob("*.npy"):
                try:
                    hashes[s].add(hashlib.sha1(f.read_bytes()).hexdigest())
                except OSError:
                    pass
    # signer sets come from the official manifest, keyed by gloss
    m = load(MANIFEST, {})
    for r in m.get("records", []):
        g = str(r.get("gloss", "")).upper()
        sp = r.get("split")
        if g and sp in SPLITS and r.get("signer_id") is not None:
            signers[g][sp].add(r["signer_id"])
    return counts, hashes, signers


def confirmed_auxiliary():
    """gloss -> list of confirmed sequence records (day4/day5/day6 merged)."""
    out = defaultdict(list)
    d6_review = load(D6_REVIEW, {})

    for r in load(D4_RES, []):
        if r.get("visual_verdict") == "confirmed" and r.get("new"):
            out[r["gloss"]].append({
                "sprint": "day4", "source": r["source"],
                "video_id": r["url"].rsplit("=", 1)[-1],
                "frames": [r.get("frame_start"), r.get("frame_end")],
                "basis": "whole-video annotation" if r.get("run_frames", [0])[0] == 0
                         else "inferred from frame window",
                "label_basis": "visual-confirmed",
            })

    d5 = load(D5_PROG, [])
    for r in d5:
        key = f"{r['gloss']}|{r['source']}|{r['video_id']}|{r['frame_start']}"
        status = d6_review.get(key, {}).get("verdict", r.get("label_status"))
        if status != "confirmed" or not r.get("accepted"):
            continue
        p = DAY5 / Path(r["sequence"]).name
        if not p.is_file():
            continue
        out[r["gloss"]].append({
            "sprint": "day5", "source": r["source"],
            "video_id": r.get("video_id"), "path": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "sha1": hashlib.sha1(p.read_bytes()).hexdigest(),
            "frames": [r.get("frame_start"), r.get("frame_end")],
            "label_basis": r.get("label_evidence", "visually confirmed")[:120],
        })

    for r in load(D6_PROG, []):
        if r.get("label_status") != "confirmed" or not r.get("accepted"):
            continue
        p = DAY6 / f"{r['gloss']}_{r['source']}_{r['video_id']}_{r['frame_start']}.npy"
        if not p.is_file():
            continue
        out[r["gloss"]].append({
            "sprint": "day6", "source": r["source"], "video_id": r["video_id"],
            "path": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "sha1": hashlib.sha1(p.read_bytes()).hexdigest(),
            "whole_video": r.get("whole_video"),
            "label_basis": r.get("label_basis", "structural"),
            "visually_sampled": r.get("visually_sampled", False),
            "wlasl_split": r.get("split_wlasl"),
        })
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    counts, hashes, signers = audit_msasl()
    aux = confirmed_auxiliary()

    # unverified / rejected, reported but NOT counted
    d6 = load(D6_PROG, [])
    unverified = Counter(r["gloss"] for r in d6
                         if r.get("accepted") and r.get("label_status") != "confirmed")
    for r in load(D5_PROG, []):
        k = f"{r['gloss']}|{r['source']}|{r['video_id']}|{r['frame_start']}"
        st = load(D6_REVIEW, {}).get(k, {}).get("verdict", r.get("label_status"))
        if r.get("accepted") and st != "confirmed":
            unverified[r["gloss"]] += 1
    rejected = Counter(r["gloss"] for r in d6 if not r.get("accepted"))

    classes = []
    for g in sorted(counts):
        m = counts[g]
        total = sum(m[s] for s in SPLITS)
        a = aux.get(g, [])
        blockers = []
        if m["train"] + len(a) < MIN_TRAIN:
            blockers.append(f"train={m['train']}+aux{len(a)} < {MIN_TRAIN}")
        if m["val"] < MIN_VAL:
            blockers.append("val=0 (no early-stopping signal)")
        if m["test"] < MIN_TEST:
            blockers.append("test=0 (no per-class metric)")
        classes.append({
            "gloss": g,
            "train": m["train"], "val": m["val"], "test": m["test"],
            "msasl_total": total,
            "aux_confirmed": len(a),
            "aux_sources": dict(Counter(x["source"] for x in a).most_common()),
            "aux_provenance": a,
            "unverified_excluded": unverified.get(g, 0),
            "rejected_excluded": rejected.get(g, 0),
            "usable_total": total + len(a),
            "eligible_official": (m["train"] >= MIN_TRAIN and m["val"] >= MIN_VAL
                                  and m["test"] >= MIN_TEST),
            "eligible_with_aux": (m["train"] + len(a) >= MIN_TRAIN
                                  and m["val"] >= MIN_VAL and m["test"] >= MIN_TEST),
            "blockers": blockers,
            "eligible": (m["train"] + len(a) >= MIN_TRAIN and m["val"] >= MIN_VAL
                         and m["test"] >= MIN_TEST),
        })

    elig = sorted(c["gloss"] for c in classes if c["eligible"])
    elig_o = sorted(c["gloss"] for c in classes if c["eligible_official"])

    # ---- split independence -------------------------------------------- #
    tr_only = hashes["train"] - hashes["val"] - hashes["test"]
    val_only = hashes["val"] - hashes["train"] - hashes["test"]
    te_only = hashes["test"] - hashes["train"] - hashes["val"]
    inter = set()
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        inter |= hashes[a] & hashes[b]
    signer_overlap = {}
    for g in counts:
        s = signers.get(g, {})
        ov = {f"{a}&{b}": sorted((s.get(a, set()) & s.get(b, set())))
              for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
              if s.get(a, set()) & s.get(b, set())}
        if ov:
            signer_overlap[g] = ov

    # ---- auxiliary vs official content overlap --------------------------- #
    aux_hashes, aux_videos = set(), set()
    for g, items in aux.items():
        for it in items:
            if it.get("sha1"):
                aux_hashes.add(it["sha1"])
            if it.get("video_id"):
                aux_videos.add(it["video_id"])
    official_hashes = hashes["train"] | hashes["val"] | hashes["test"]
    msaasl_videos = set()
    msaasl_gv = set()
    for r in load(MANIFEST, {}).get("records", []):
        vid = str(r.get("url", "")).rsplit("=", 1)[-1].split("&")[0]
        if vid:
            msaasl_videos.add(vid)
        msaasl_gv.add((str(r.get("gloss", "")).upper(), vid))

    seq_overlap = sorted(aux_hashes & official_hashes)
    video_overlap = sorted(aux_videos & msaasl_videos)
    gv_overlap = sorted({f"{g}|{v}" for g, it in aux.items()
                         for x in it if x.get("video_id")
                         for v in [x["video_id"]]} & msaasl_gv)

    audit = {
        "rule": {"min_train": MIN_TRAIN, "min_val": MIN_VAL, "min_test": MIN_TEST},
        "counting_rule": ("only label_status == confirmed auxiliary sequences are "
                          "counted; unverified and rejected clips are reported and "
                          "excluded"),
        "totals": {
            "classes": len(classes),
            "official_sequences": sum(c["msasl_total"] for c in classes),
            "aux_confirmed": sum(len(v) for v in aux.values()),
            "aux_by_sprint": dict(Counter(x["sprint"] for v in aux.values()
                                          for x in v)),
            "aux_by_source": dict(Counter(x["source"] for v in aux.values()
                                          for x in v)),
            "unverified_excluded": sum(unverified.values()),
            "rejected_excluded": sum(rejected.values()),
            "classes_with_aux": sum(1 for c in classes if c["aux_confirmed"]),
            "eligible_official": len(elig_o),
            "eligible_with_aux": len(elig),
            "ineligible": len(classes) - len(elig),
        },
        "split_independence": {
            "train_unique": len(tr_only), "val_unique": len(val_only),
            "test_unique": len(te_only),
            "cross_split_shared_sequences": len(inter),
            "classes_with_signer_overlap": len(signer_overlap),
            "signer_overlap_detail": signer_overlap,
            "clean": not inter and not signer_overlap,
        },
        "content_overlap": {
            "aux_sequences_identical_to_official": len(seq_overlap),
            "aux_videos_also_in_msasl": len(video_overlap),
            "aux_same_gloss_same_video_as_msasl": len(gv_overlap),
            "aux_videos": len(aux_videos), "msaasl_videos": len(msaasl_videos),
            "clean": not seq_overlap and not gv_overlap,
        },
        "eligible_classes": elig,
        "classes": classes,
    }
    (OUT / "final_dataset_audit.json").write_text(json.dumps(audit, indent=2),
                                                  encoding="utf-8")
    t = audit["totals"]
    print(f"classes                  : {t['classes']}")
    print(f"official sequences       : {t['official_sequences']}")
    print(f"aux confirmed            : {t['aux_confirmed']} {t['aux_by_sprint']}")
    print(f"  by source              : {t['aux_by_source']}")
    print(f"unverified excluded      : {t['unverified_excluded']}")
    print(f"rejected excluded        : {t['rejected_excluded']}")
    print(f"eligible (official only) : {t['eligible_official']}")
    print(f"eligible (with aux)      : {t['eligible_with_aux']}")
    print(f"ineligible classes       : {t['ineligible']}")
    si, co = audit["split_independence"], audit["content_overlap"]
    print(f"\nsplit independence       : cross-split shared={si['cross_split_shared_sequences']} "
          f"signer overlaps={si['classes_with_signer_overlap']} clean={si['clean']}")
    print(f"content overlap          : seq={co['aux_sequences_identical_to_official']} "
          f"video={co['aux_videos_also_in_msasl']} gloss+video={co['aux_same_gloss_same_video_as_msasl']} "
          f"clean={co['clean']}")
    print(f"\nwrote {OUT / 'final_dataset_audit.json'}")


if __name__ == "__main__":
    main()
