"""Validate opt-in browser exports; prepare isolated data, never train or read test features.

Usage: python scripts/prepare_live_captures.py captures/*.json --out results/live_capture_dataset
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.ml.preprocessing import normalize_sequence

WORDS = ['AGAIN', 'BAD', 'BATHROOM', 'BEAUTIFUL', 'BIG', 'BIRD', 'BLACK', 'BLUE', 'BOOK', 'BORED']
TARGETS = {'LETTERS': list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'), 'NUMBERS': list('0123456789'), 'WORDS': WORDS}


def collect(paths):
    """Fail closed on invalid provenance, split leakage, malformed or duplicate windows."""
    records, signer_splits, seen = [], {}, set()
    counts, attempts = Counter(), Counter()
    for path in paths:
        payload = json.loads(Path(path).read_text(encoding='utf-8'))
        for trial in payload.get('trials', []):
            rec = trial.get('recording')
            if rec is None:
                continue  # Old score-only exports cannot reconstruct landmarks.
            if (rec.get('consent') is not True or rec.get('rights_confirmed') is not True or
                    rec.get('provenance') != 'consented-local-webcam'):
                raise ValueError('Local recording consent and rights_confirmed:true are required.')
            if rec.get('truncated') or rec.get('pipeline') != 'browser-ema045-left-first-30-v1':
                raise ValueError('Truncated or incompatible capture.')
            signer, session, split = rec.get('signer'), rec.get('session'), rec.get('split')
            if not signer or not session or split not in ('train', 'validation', 'test'):
                raise ValueError('Missing signer/session or invalid split.')
            if signer in signer_splits and signer_splits[signer] != split:
                raise ValueError(f'Signer leakage: {signer}')
            signer_splits[signer] = split
            category, label = rec.get('category'), rec.get('label')
            if label not in TARGETS.get(category, []) or (category, label) != (trial.get('category'), trial.get('expected')):
                raise ValueError('Capture label differs from attempt label.')
            if split == 'test':
                continue  # Metadata checked only; test frames are never prepared or scored.
            attempts[f'{split}:{category}:{label}'] += 1
            if category != 'WORDS':
                continue  # Letters/digits use JS rules; replay their recorded frames instead.
            for window in rec['windows']:
                left, right = (np.asarray(window[k], dtype=np.float32) for k in ('left', 'right'))
                if any(a.shape != (30, 21, 3) or not np.isfinite(a).all() for a in (left, right)):
                    raise ValueError('Invalid window shape or nonfinite landmark.')
                if not np.any(left) and not np.any(right):
                    raise ValueError('Empty window cannot be assigned a word.')
                # Exactly the deployed FINAL100 left-first selection and normalization.
                selected = left if np.any(left) else right
                features = normalize_sequence(selected)
                digest = hashlib.sha256(features.tobytes()).hexdigest()
                if digest in seen:
                    raise ValueError('Duplicate model input; remove duplicate exports/attempts.')
                seen.add(digest)
                counts[f'{split}:{label}'] += 1
                records.append((split, label, features, signer, session, digest))
    if not attempts:
        raise ValueError('No eligible training/validation recordings. Score-only exports contain no landmarks.')
    return records, dict(attempts), dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exports', nargs='+', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    records, attempts, counts = collect(args.exports)
    # Refuse overwrite: preserve previous datasets, model and label files.
    args.out.mkdir(parents=True, exist_ok=False)
    for split in ('train', 'validation'):
        rows = [r for r in records if r[0] == split]
        if rows:
            np.savez_compressed(args.out / f'{split}.npz',
                X=np.stack([r[2] for r in rows]), y=np.array([WORDS.index(r[1]) for r in rows]),
                signer=np.array([r[3] for r in rows]), session=np.array([r[4] for r in rows]))
    report = {'pipeline':'browser-ema045-left-first-30-v1', 'labels':WORDS,
              'attempts':attempts, 'word_windows':counts,
              'missing': [f'{s}:{c}:{l}' for s in ('train','validation') for c, labels in TARGETS.items()
                          for l in labels if not attempts.get(f'{s}:{c}:{l}')],
              'inputs':[{'path':str(p), 'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in args.exports],
              'limitations':['Consent/rights are operator attestations; retain signed permissions separately.',
                             'Correlated windows are not independent attempts. Split by signer, never by window.',
                             'Word features are already normalized; do not normalize twice.',
                             'Ten-class labels are NOT the deployed 100-class output indices. No auto-deployment.']}
    (args.out / 'manifest.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
