"""
CQT caching script for ASVspoof 2017 V2 (.wav files).
Separate from cache_cqt.py because 2017 uses .wav and a different protocol format.
"""
import os
import sys
import numpy as np
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
import argparse

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.audio import load_wav
from features.cqt import extract_log_cqt


def parse_2017_protocol(protocol_path):
    entries = []
    with open(protocol_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                file_id = os.path.splitext(parts[0])[0]
                entries.append(file_id)
    return entries


def process_file(args):
    wav_path, out_path = args
    if os.path.exists(out_path):
        return True
    try:
        y = load_wav(wav_path)
        cqt = extract_log_cqt(y)
        np.save(out_path, cqt)
        return True
    except Exception as e:
        print(f"Error: {wav_path}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--audio_dir', required=True)
    parser.add_argument('--protocol', required=True)
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    file_ids = parse_2017_protocol(args.protocol)

    tasks = []
    for fid in file_ids:
        wav_path = os.path.join(args.audio_dir, f"{fid}.wav")
        out_path = os.path.join(args.out_dir, f"{fid}.npy")
        tasks.append((wav_path, out_path))

    print(f"Extracting CQT for {len(tasks)} .wav files into {args.out_dir} ({args.workers} workers)...")

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        results = list(tqdm(executor.map(process_file, tasks), total=len(tasks)))

    print(f"Done: {sum(results)}/{len(tasks)} files processed.")


if __name__ == "__main__":
    main()
