"""
ASVspoof 2017 V2 dataset and protocol parser.

Protocol format (7 space-separated columns):
    file_id  key  speaker_id  phrase_id  env_id  playback_id  record_id

Labels:
    genuine -> 1  (bonafide / target)
    spoof   -> 0  (nontarget)
"""

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

from utils.audio import load_wav


# ---------------------------------------------------------------------------
# Protocol entry dataclass
# ---------------------------------------------------------------------------

@dataclass
class ProtocolEntry:
    """A single row from an ASVspoof 2017 V2 protocol file."""
    file_id: str          # e.g. "T_1000001.wav"
    key: str              # "genuine" or "spoof"
    speaker_id: str       # e.g. "M0002"
    phrase_id: str        # e.g. "S05"
    env_id: str           # e.g. "E03" or "-" for genuine
    playback_id: str      # e.g. "P01" or "-" for genuine
    record_id: str        # e.g. "R01" or "-" for genuine

    @property
    def label(self) -> int:
        """1 = genuine (bonafide), 0 = spoof (nontarget)."""
        return 1 if self.key == "genuine" else 0


# ---------------------------------------------------------------------------
# Protocol parser
# ---------------------------------------------------------------------------

def parse_protocol(protocol_path: str) -> list[ProtocolEntry]:
    """
    Parse an ASVspoof 2017 V2 protocol file.

    Parameters
    ----------
    protocol_path : str
        Path to the protocol .txt file.

    Returns
    -------
    list[ProtocolEntry]
        List of parsed protocol entries.
    """
    entries = []
    with open(protocol_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 7:
                raise ValueError(
                    f"Expected 7 columns, got {len(parts)}: {line!r}"
                )
            entries.append(ProtocolEntry(*parts))
    return entries


# ---------------------------------------------------------------------------
# Dataset for CQCC + GMM pipeline (numpy-based, no torch dependency)
# ---------------------------------------------------------------------------

class ASVspoofDataset:
    """
    Lightweight dataset that loads waveforms on-the-fly from ASVspoof 2017 V2.
    Does not depend on PyTorch — suitable for the CQCC + GMM pipeline.

    Parameters
    ----------
    audio_dir : str
        Directory containing .wav files for this split.
    protocol_path : str
        Path to the protocol .txt file for this split.
    max_length : int or None
        If set, pad or truncate waveforms to this many samples.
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
        """
        Returns
        -------
        waveform : np.ndarray
            1-D float64 waveform.
        label : int
            1 = genuine, 0 = spoof.
        entry : ProtocolEntry
            Full metadata for this trial.
        """
        entry = self.entries[idx]
        wav_path = os.path.join(self.audio_dir, entry.file_id)
        waveform = load_wav(wav_path)

        if self.max_length is not None:
            from utils.audio import pad_or_truncate
            waveform = pad_or_truncate(waveform, self.max_length)

        return waveform, entry.label, entry

    def get_genuine_indices(self) -> list[int]:
        """Return indices of all genuine trials."""
        return [i for i, e in enumerate(self.entries) if e.key == "genuine"]

    def get_spoof_indices(self) -> list[int]:
        """Return indices of all spoof trials."""
        return [i for i, e in enumerate(self.entries) if e.key == "spoof"]
