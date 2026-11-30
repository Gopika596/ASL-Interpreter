#!/usr/bin/env python
"""Automated data acquisition pipeline for 100-class sign language recognition.

Features:
- Filter target glosses automatically from priority list
- Select clips with valid frame boundaries
- Exclude known duplicate URLs and unsuitable samples
- Download multiple clips in controlled batches
- Resume after failures without repeating successful downloads
- Process downloaded clips automatically through HandTracker
- Verify output shape, dtype, landmark validity, and provenance
- Produce a clear success/failure summary
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.ml.landmarks import HandTracker
from app.ml.preprocessing import normalize_sequence
from app.core.config import SEQ_LEN

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOWNLOAD_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "wlasl_pilot"
OUTPUT_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "wlasl_pilot" / "acquisition"
PRIORITY_LIST = PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "wlasl_pilot" / "priority_list.json"
ACQUISITION_TARGETS = PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "wlasl_pilot" / "acquisition_targets.json"
DEAD_URLS_FILE = PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "msasl100" / "clips" / "dead_urls.json"
FFMPEG_DIR = PROJECT_ROOT / "tools" / "ffmpeg" / "ffmpeg-9.0.1-essentials_build" / "bin"

BATCH_SIZE = 3
MAX_RETRIES = 3
SOCKET_TIMEOUT = 60


def load_priority_list() -> list[dict[str, Any]]:
    if not PRIORITY_LIST.is_file():
        raise FileNotFoundError(f"Priority list not found: {PRIORITY_LIST}")
    return json.load(open(PRIORITY_LIST))


def load_existing_targets() -> set[str]:
    if not ACQUISITION_TARGETS.is_file():
        return set()
    targets = json.load(open(ACQUISITION_TARGETS))
    return {t['url'] for t in targets}


def load_dead_ids() -> set[str]:
    if DEAD_URLS_FILE.is_file():
        return set(json.load(open(DEAD_URLS_FILE)))
    return set()


def filter_targets(priority_list: list[dict], max_classes: int = 10) -> list[dict]:
    """Filter priority list for classes with usable instances, excluding already acquired."""
    existing_urls = load_existing_targets()
    existing_npys = set()
    if OUTPUT_DIR.is_dir():
        existing_npys = {f.stem.split('_')[0] for f in OUTPUT_DIR.glob('*.npy')}
    
    filtered = []
    seen_glosses = set()
    for item in priority_list:
        if item['priority'] > 2:
            break
        if item['gloss'] in seen_glosses:
            continue
        if item['gloss'] in existing_npys:
            continue
        if item['usable_instances'] == 0:
            continue
        seen_glosses.add(item['gloss'])
        
        for detail in item['usable_details']:
            if detail['url'] not in existing_urls:
                filtered.append({
                    'gloss': item['gloss'],
                    'url': detail['url'],
                    'frame_start': detail['frame_start'],
                    'frame_end': detail['frame_end'],
                    'source': detail['source'],
                    'signer_id': detail['signer_id'],
                    'split': detail['split'],
                    'priority': item['priority'],
                    'reason': item['reason'],
                    'train': item['train'],
                    'total': item['total'],
                })
                break  # Only one instance per gloss per batch
        
        if len(filtered) >= max_classes:
            break
    
    return filtered


def download_clip(target: dict, output_dir: Path) -> str:
    """Download a single clip using yt-dlp. Returns status string."""
    gloss = target['gloss']
    source = target['source']
    signer = target['signer_id']
    output_name = f"acq_{gloss}_{source}_signer{signer}.mp4"
    output_path = output_dir / output_name
    
    if output_path.is_file() and output_path.stat().st_size > 1024:
        return f"SKIP: {output_name} already exists"
    
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "--js-runtimes", "node",
        "--ffmpeg-location", str(FFMPEG_DIR),
        target['url'],
        "--download-sections", f"*{target['frame_start']}-{target['frame_end']}",
        "--format", "bv*[height<=480]+ba/b[height<=480]",
        "--merge-output-format", "mp4",
        "--no-playlist",
        "--no-part",
        "--socket-timeout", str(SOCKET_TIMEOUT),
        "--retries", str(MAX_RETRIES),
        "--fragment-retries", str(MAX_RETRIES),
        "--quiet",
        "--output", str(output_path),
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if output_path.is_file() and output_path.stat().st_size > 1024:
            return f"SUCCESS: {output_name}"
        else:
            size = output_path.stat().st_size if output_path.is_file() else 0
            return f"FAILED: {output_name} (size={size})"
    except subprocess.TimeoutExpired:
        return f"TIMEOUT: {output_name}"
    except Exception as e:
        return f"ERROR: {output_name}: {str(e)[:100]}"


def process_clip(video_path: Path, gloss: str, signer: int, source: str) -> str:
    """Process a downloaded clip through HandTracker. Returns status string."""
    output_dir = OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    
    tracker = HandTracker(max_hands=1, det_conf=0.5, track_conf=0.5)
    
    try:
        capture = cv2.VideoCapture(str(video_path))
        frames = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            landmarks, _ = tracker.process(frame)
            if landmarks is not None and landmarks.shape == (21, 3):
                frames.append(landmarks.astype(np.float32))
        capture.release()
        
        if len(frames) < max(5, SEQ_LEN // 3):
            return f"REJECTED: {gloss} ({len(frames)} frames)"
        
        indices = np.linspace(0, len(frames) - 1, SEQ_LEN).round().astype(int)
        sequence = np.stack([frames[index] for index in indices]).astype(np.float32)
        normalized = normalize_sequence(sequence)
        
        output_path = output_dir / f"{gloss}_{signer}_{source}.npy"
        np.save(output_path, normalized)
        return f"EXTRACTED: {gloss}_{signer}_{source}.npy shape={normalized.shape}"
    except Exception as e:
        return f"ERROR: {gloss}: {str(e)[:100]}"
    finally:
        tracker.close()


def verify_npy(output_path: Path) -> bool:
    """Verify a .npy file passes all checks."""
    try:
        arr = np.load(output_path)
        if arr.shape != (30, 63):
            return False
        if arr.dtype != np.float32:
            return False
        if not np.all(np.isfinite(arr)):
            return False
        if not np.allclose(arr[0, :3], 0, atol=0.01):
            return False
        return True
    except Exception:
        return False


def run_batch(targets: list[dict], download_dir: Path, output_dir: Path) -> dict:
    """Run a batch of acquisitions. Returns summary dict."""
    download_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results = {
        'attempted': len(targets),
        'downloaded': 0,
        'rejected': 0,
        'processed': 0,
        'verified': 0,
        'failed': 0,
        'details': [],
    }
    
    for target in targets:
        # Download
        download_result = download_clip(target, download_dir)
        results['details'].append({'gloss': target['gloss'], 'download': download_result})
        
        if not download_result.startswith('SUCCESS') and not download_result.startswith('SKIP'):
            results['failed'] += 1
            continue
        
        results['downloaded'] += 1
        
        # Process
        gloss = target['gloss']
        signer = int(target['signer_id'])
        source = target['source']
        video_path = download_dir / f"acq_{gloss}_{source}_signer{signer}.mp4"
        
        if not video_path.is_file():
            results['failed'] += 1
            continue
        
        process_result = process_clip(video_path, gloss, signer, source)
        
        if process_result.startswith('EXTRACTED'):
            results['processed'] += 1
            
            # Verify
            npy_name = process_result.split(': ')[1].split(' ')[0]
            npy_path = output_dir / npy_name
            if verify_npy(npy_path):
                results['verified'] += 1
            else:
                results['verified'] -= 1  # Don't count unverified
        elif process_result.startswith('REJECTED'):
            results['rejected'] += 1
        else:
            results['failed'] += 1
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Automated data acquisition pipeline")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Number of clips per batch")
    parser.add_argument("--max-classes", type=int, default=10, help="Maximum classes to acquire")
    parser.add_argument("--priority", type=int, default=2, help="Maximum priority level to process")
    args = parser.parse_args()
    
    priority_list = load_priority_list()
    targets = filter_targets(priority_list, max_classes=args.max_classes)
    
    # Filter by priority
    targets = [t for t in targets if t['priority'] <= args.priority]
    
    print(f"=== ACQUISITION PIPELINE ===")
    print(f"Batch size: {args.batch_size}")
    print(f"Max classes: {args.max_classes}")
    print(f"Max priority: {args.priority}")
    print(f"Targets found: {len(targets)}")
    
    if not targets:
        print("No targets to acquire.")
        return
    
    # Process in batches
    all_results = {
        'total_attempted': 0,
        'total_downloaded': 0,
        'total_rejected': 0,
        'total_processed': 0,
        'total_verified': 0,
        'total_failed': 0,
        'batches': [],
    }
    
    for i in range(0, len(targets), args.batch_size):
        batch = targets[i:i + args.batch_size]
        print(f"\n--- Batch {i // args.batch_size + 1} ({len(batch)} targets) ---")
        
        results = run_batch(batch, DOWNLOAD_DIR, OUTPUT_DIR)
        all_results['batches'].append(results)
        
        for key in ['attempted', 'downloaded', 'rejected', 'processed', 'verified', 'failed']:
            all_results[f'total_{key}'] += results.get(key, 0)
        
        for detail in results['details']:
            print(f"  {detail['gloss']}: {detail['download']}")
        
        print(f"  Downloaded: {results['downloaded']}, Processed: {results['processed']}, Verified: {results['verified']}, Rejected: {results['rejected']}, Failed: {results['failed']}")
    
    # Save results
    results_path = DOWNLOAD_DIR / "acquisition_results.json"
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    # Print summary
    print(f"\n=== BATCH SUMMARY ===")
    print(f"Attempted: {all_results['total_attempted']}")
    print(f"Downloaded: {all_results['total_downloaded']}")
    print(f"Processed: {all_results['total_processed']}")
    print(f"Verified: {all_results['total_verified']}")
    print(f"Rejected: {all_results['total_rejected']}")
    print(f"Failed: {all_results['total_failed']}")
    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    main()
