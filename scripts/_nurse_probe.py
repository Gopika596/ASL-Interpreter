#!/usr/bin/env python
"""Probe for NURSE data across all project sources."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# 1. All NURSE instances in WLASL_v0.3.json
print("=" * 70)
print("1. WLASL_v0.3.json NURSE instances")
print("=" * 70)
w = json.loads((ROOT / "ml_pipeline/datasets/raw/wlasl_metadata/WLASL_v0.3.json").read_text(encoding="utf-8"))
print("total top-level entries:", len(w))
nurse_wlasl = [r for r in w if r.get('gloss', '').lower() == 'nurse']
print("NURSE gloss entries:", len(nurse_wlasl))
all_instances = []
for entry in nurse_wlasl:
    for inst in entry.get('instances', []):
        all_instances.append(inst)
print("total NURSE instances:", len(all_instances))
for inst in all_instances:
    print("  url=", inst.get('url'), "| split=", inst.get('split'),
          "| start=", inst.get('frame_start'), "| end=", inst.get('frame_end'),
          "| signer=", inst.get('signer_id'))

# 2. MS-ASL records for NURSE
print()
print("=" * 70)
print("2. MS-ASL manifest NURSE records")
print("=" * 70)
m = json.loads((ROOT / "ml_pipeline/datasets/manifests/msasl100.json").read_text(encoding="utf-8"))
print("vocab size:", m.get('vocabulary_size'))
nurse_vocab = [v for v in m.get('vocabulary', []) if v.get('directory', '').upper() == 'NURSE']
print("NURSE vocab entry:", nurse_vocab)
recs = m.get('records', [])
print("records type:", type(recs).__name__, "len:", len(recs) if isinstance(recs,(list,dict)) else 'n/a')
if isinstance(recs, list):
    nurse_recs = [r for r in recs if isinstance(r, dict) and str(r.get('label','')).upper() == 'NURSE']
    print("NURSE records (by label==NURSE):", len(nurse_recs))
    for r in nurse_recs:
        print("  ", {k: r.get(k) for k in ['label','split','video_id','url','frame_start','frame_end','signer_id']})
elif isinstance(recs, dict):
    # maybe records is keyed by video_id
    nurse_recs = [(k,v) for k,v in recs.items() if isinstance(v,dict) and str(v.get('label','')).upper()=='NURSE']
    print("NURSE records (dict):", len(nurse_recs))
    for k,v in nurse_recs[:20]:
        print("  ", k, {kk: v.get(kk) for kk in ['label','split','video_id','url','frame_start','frame_end']})

# 3. Check MS-ASL class_split_counts for NURSE
print()
print("=" * 70)
print("3. MS-ASL class_split_counts for NURSE")
print("=" * 70)
csc = m.get('class_split_counts', {})
print("NURSE in class_split_counts:", 'NURSE' in csc, csc.get('NURSE', csc.get('nurse')))

# 4. Scan processed datasets for any NURSE
print()
print("=" * 70)
print("4. Processed .npy files for NURSE across all processed trees")
print("=" * 70)
proc = ROOT / "ml_pipeline/datasets/processed"
nurse_npys = []
if proc.is_dir():
    for f in proc.rglob("*NURSE*"):
        nurse_npys.append(f)
for f in nurse_npys:
    print("  ", str(f.relative_to(ROOT)), "|", f.stat().st_size, "bytes")
print("total NURSE .npy files:", len(nurse_npys))

# 5. Scan raw datasets for NURSE clips
print()
print("=" * 70)
print("5. Raw video files containing 'nurse' across all raw trees")
print("=" * 70)
raw = ROOT / "ml_pipeline/datasets/raw"
nurse_clips = []
if raw.is_dir():
    for f in raw.rglob("*"):
        if f.is_file() and 'nurse' in f.name.lower():
            nurse_clips.append(f)
for f in nurse_clips:
    print("  ", str(f.relative_to(ROOT)), "|", f.stat().st_size, "bytes")
print("total NURSE-related raw files:", len(nurse_clips))

# 6. Check wlasl_pilot contents
print()
print("=" * 70)
print("6. wlasl_pilot directory contents")
print("=" * 70)
wp_raw = ROOT / "ml_pipeline/datasets/raw/wlasl_pilot"
wp_proc = ROOT / "ml_pipeline/datasets/processed/wlasl_pilot"
if wp_raw.is_dir():
    for f in sorted(wp_raw.iterdir()):
        print("  RAW:", f.name, f.stat().st_size, "bytes")
if wp_proc.is_dir():
    for f in sorted(wp_proc.iterdir()):
        print("  PROC:", f.name, f.stat().st_size, "bytes")

# 7. Check the asl5200 Day 5 clip (duplicate)
print()
print("=" * 70)
print("7. Day5 / Day6 acquisition nurses")
print("=" * 70)
for base in ['acquisition_day5', 'acquisition_day6']:
    d = ROOT / 'ml_pipeline/datasets/raw' / base
    if d.is_dir():
        for f in sorted(d.rglob('*nurse*')):
            print("  ", str(f.relative_to(ROOT)), f.stat().st_size)
    dproc = ROOT / 'ml_pipeline/datasets/processed' / base
    if dproc.is_dir():
        for f in sorted(dproc.rglob('*NURSE*')):
            print("  PROC", str(f.relative_to(ROOT)), f.stat().st_size)

# 8. Check existing label mapping / manifests for NURSE counts
print()
print("=" * 70)
print("8. exp_100 processed NURSE split counts")
print("=" * 70)
for split in ['train', 'val', 'test']:
    d = ROOT / "ml_pipeline/datasets/processed/exp_100" / split / "NURSE"
    if d.is_dir():
        files = list(d.glob("*.npy"))
        print("  exp_100/%s/NURSE: %d files" % (split, len(files)))
    else:
        print("  exp_100/%s/NURSE: does not exist" % split)

print()
print("=" * 70)
print("DONE")
print("=" * 70)
