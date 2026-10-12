import os
import sys
import numpy as np
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
import argparse

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.dataset import parse_protocol
from utils.audio import load_wav
from features.cqt import extract_log_cqt

def process_file(args):
    wav_path, out_path = args
    if os.path.exists(out_path):
        return True
    
    try:
        y = load_wav(wav_path)
        cqt = extract_log_cqt(y) # (432, time_frames)
        np.save(out_path, cqt)
        return True
    except Exception as e:
        print(f"Error processing {wav_path}: {e}")
        return False

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--audio_dir', type=str, required=True)
    parser.add_argument('--protocol', type=str, required=True)
    parser.add_argument('--out_dir', type=str, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    entries = parse_protocol(args.protocol)
    
    tasks = []
    for entry in entries:
        wav_path = os.path.join(args.audio_dir, f"{entry.file_id}.flac")
        out_path = os.path.join(args.out_dir, f"{entry.file_id}.npy")
        tasks.append((wav_path, out_path))
    
    print(f"Extracting CQT for {len(tasks)} files into {args.out_dir} using {args.workers} workers...")
    
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        results = list(tqdm(executor.map(process_file, tasks), total=len(tasks)))
        
    success = sum(results)
    print(f"Successfully processed {success}/{len(tasks)} files.")

if __name__ == "__main__":
    main()
