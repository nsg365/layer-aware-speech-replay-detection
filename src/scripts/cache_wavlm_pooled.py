"""
Cache WavLM pooled features (mean+std over time) for all 13 layers.
Saves one .npy file per utterance of shape (13, 1536).
Skips files that already exist, so safe to resume after interruption.
"""
import os
import sys
import torch
import numpy as np
from tqdm import tqdm
import argparse

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.dataset import parse_protocol
from utils.audio import load_wav
from models.ssl_backbone import WavLMFeatureExtractor


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio_dir", type=str, required=True)
    parser.add_argument("--protocol", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--max_len", type=int, default=64000,
                        help="Max waveform length in samples (64000 = 4s at 16kHz)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = get_device()

    print(f"Loading WavLM-Base+ on {device}...")
    extractor = WavLMFeatureExtractor().to(device)
    extractor.eval()

    entries = parse_protocol(args.protocol)
    
    # Count how many already cached to report resume progress
    already_done = sum(1 for e in entries
                       if os.path.exists(os.path.join(args.out_dir, f"{e.file_id}.npy")))
    print(f"Found {already_done}/{len(entries)} already cached. Resuming...")

    with torch.no_grad():
        for entry in tqdm(entries, desc="Caching WavLM Pooled", initial=already_done):
            out_path = os.path.join(args.out_dir, f"{entry.file_id}.npy")
            if os.path.exists(out_path):
                continue

            wav_path = os.path.join(args.audio_dir, f"{entry.file_id}.flac")
            try:
                y = load_wav(wav_path)
                # Truncate to max_len for memory consistency
                if len(y) > args.max_len:
                    y = y[:args.max_len]

                # Shape: (1, Time)
                wav_tensor = torch.from_numpy(y).unsqueeze(0).to(device)

                # hidden_states: (1, 13, Seq_len, 768)
                hidden_states = extractor(wav_tensor)

                # Mean and Std pooling over time -> (13, 768) each
                mean_pool = hidden_states.mean(dim=2).squeeze(0).cpu().numpy()
                std_pool = hidden_states.std(dim=2).squeeze(0).cpu().numpy()

                # Concatenate to (13, 1536)
                pooled = np.concatenate([mean_pool, std_pool], axis=-1).astype(np.float32)

                np.save(out_path, pooled)
            except Exception as e:
                print(f"\nError on {entry.file_id}: {e}")

    total_done = sum(1 for e in entries
                     if os.path.exists(os.path.join(args.out_dir, f"{e.file_id}.npy")))
    print(f"Done. {total_done}/{len(entries)} files cached.")


if __name__ == "__main__":
    main()
