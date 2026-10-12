"""
ASVspoof 2019 PA dataset and protocol parser.

Protocol format (5 space-separated columns):
    SPEAKER_ID  FILE_ID  ENV_ID  ATTACK_ID  KEY

Labels:
    bonafide -> 1
    spoof    -> 0
"""

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

from utils.audio import load_wav


@dataclass
class ProtocolEntry:
    """A single row from an ASVspoof 2019 PA protocol file."""
    speaker_id: str
    file_id: str
    env_id: str
    attack_id: str
    key: str

    @property
    def label(self) -> int:
        """1 = bonafide, 0 = spoof."""
        return 1 if self.key == "bonafide" else 0


def parse_protocol(protocol_path: str) -> list[ProtocolEntry]:
    """Parse an ASVspoof 2019 PA protocol file."""
    entries = []
    with open(protocol_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f"Expected 5 columns, got {len(parts)}: {line!r}")
            entries.append(ProtocolEntry(*parts))
    return entries


class ASVspoofDataset:
    """
    Lightweight dataset that loads waveforms on-the-fly from ASVspoof 2019 PA.
    """
    def __init__(
        self,
        audio_dir: str,
        protocol_path: str,
        max_length: Optional[int] = None,
    ):
        self.audio_dir = audio_dir
        self.entries = parse_protocol(protocol_path)
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, int, ProtocolEntry]:
        entry = self.entries[idx]
        wav_path = os.path.join(self.audio_dir, f"{entry.file_id}.flac")
        
        # ASVspoof 2019 uses FLAC format
        waveform = load_wav(wav_path)

        if self.max_length is not None:
            from utils.audio import pad_or_truncate
            waveform = pad_or_truncate(waveform, self.max_length)

        return waveform, entry.label, entry

    def get_genuine_indices(self) -> list[int]:
        return [i for i, e in enumerate(self.entries) if e.key == "bonafide"]

    def get_spoof_indices(self) -> list[int]:
        return [i for i, e in enumerate(self.entries) if e.key == "spoof"]

import torch
from torch.utils.data import Dataset

class CachedCQTDataset(Dataset):
    """
    PyTorch Dataset for pre-computed CQT features.
    """
    def __init__(self, cqt_dir: str, protocol_path: str, max_frames: int = 250):
        self.cqt_dir = cqt_dir
        self.entries = parse_protocol(protocol_path)
        self.max_frames = max_frames

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int):
        entry = self.entries[idx]
        cqt_path = os.path.join(self.cqt_dir, f"{entry.file_id}.npy")
        
        # Load CQT: (freq_bins, time_frames)
        try:
            cqt = np.load(cqt_path)
        except Exception:
            # Fallback if corrupted or missing (zero padding)
            cqt = np.zeros((432, self.max_frames), dtype=np.float32)

        # Pad or truncate along time axis
        time_frames = cqt.shape[1]
        if time_frames < self.max_frames:
            pad_width = self.max_frames - time_frames
            cqt = np.pad(cqt, ((0, 0), (0, pad_width)), mode='constant')
        elif time_frames > self.max_frames:
            cqt = cqt[:, :self.max_frames]

        # LCNN expects (Channels, Freq, Time)
        cqt_tensor = torch.from_numpy(cqt).unsqueeze(0).float() # (1, 432, max_frames)
        label_tensor = torch.tensor(entry.label, dtype=torch.long)
        
        return cqt_tensor, label_tensor, entry.file_id
