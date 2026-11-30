"""Fetch pinned research input assets; never download the ASL-HG test split."""
import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
assets = [
 ('https://huggingface.co/datasets/juanjodurillo/asl-hg/resolve/main/data/train-00000-of-00001.parquet',
  'ml_pipeline/datasets/external/asl_hg/train.parquet', 'a7636b8d71f6351d86f63e47923b718b105393ce4c9bb8c6eeed5a11c214e7ee'),
 ('https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
  'app/ml/pose_landmarker.task', None),
]
for url, relative, expected in assets:
    path=ROOT/relative; path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        temp=path.with_suffix('.download')
        print('Downloading',relative,flush=True)
        urllib.request.urlretrieve(url,temp)
        digest=hashlib.sha256(temp.read_bytes()).hexdigest()
        if expected and digest!=expected: raise ValueError('Checksum mismatch')
        temp.replace(path)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if expected and digest!=expected: raise ValueError('Checksum mismatch')
    print(relative,digest,flush=True)
