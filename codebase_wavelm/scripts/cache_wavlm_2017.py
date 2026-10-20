"""
WavLM pooled feature caching for ASVspoof 2017 V2 (.wav files).
Separate from cache_wavlm_pooled.py because 2017 uses .wav and a different protocol format.
"""
import os
import sys
import torch
import numpy as np
from tqdm import tqdm
import argparse

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.audio import load_wav
from models.ssl_backbone import WavLMFeatureExtractor


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_2017_protocol(protocol_path):
    entries = []
    with open(protocol_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                file_id = os.path.splitext(parts[0])[0]
                entries.append(file_id)
    return entries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio_dir", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--max_len", type=int, default=64000)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = get_device()

    print(f"Loading WavLM-Base+ on {device}...")
    extractor = WavLMFeatureExtractor().to(device)
    extractor.eval()

    file_ids = parse_2017_protocol(args.protocol)

    already_done = sum(1 for fid in file_ids
                       if os.path.exists(os.path.join(args.out_dir, f"{fid}.npy")))
    print(f"Found {already_done}/{len(file_ids)} already cached. Resuming...")

    with torch.no_grad():
        for fid in tqdm(file_ids, desc="Caching WavLM (2017)", initial=already_done):
            out_path = os.path.join(args.out_dir, f"{fid}.npy")
            if os.path.exists(out_path):
                continue

            wav_path = os.path.join(args.audio_dir, f"{fid}.wav")
            try:
                y = load_wav(wav_path)
                if len(y) > args.max_len:
                    y = y[:args.max_len]

                wav_tensor = torch.from_numpy(y).unsqueeze(0).to(device)
                hidden_states = extractor(wav_tensor)

                mean_pool = hidden_states.mean(dim=2).squeeze(0).cpu().numpy()
                std_pool = hidden_states.std(dim=2).squeeze(0).cpu().numpy()
                pooled = np.concatenate([mean_pool, std_pool], axis=-1).astype(np.float32)

                np.save(out_path, pooled)
            except Exception as e:
                print(f"\nError on {fid}: {e}")

    total_done = sum(1 for fid in file_ids
                     if os.path.exists(os.path.join(args.out_dir, f"{fid}.npy")))
    print(f"Done. {total_done}/{len(file_ids)} files cached.")


if __name__ == "__main__":
    main()
