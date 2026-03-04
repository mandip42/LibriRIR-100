"""Utility functions and configuration for LibriRIR-100 pipeline."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

TARGET_HOURS_SECONDS = 360_000  # 100 hours


@dataclass
class SpeechConfig:
    """Configuration for speech source (LibriSpeech)."""

    dataset: str
    config: str
    split: str
    target_hours: float
    target_sample_rate: int


@dataclass
class RIRConfig:
    """Configuration for RIR source (RIR-Mega)."""

    dataset: str
    use_splits: list[str]
    min_qc_grade: str
    target_sample_rate: int


@dataclass
class ConvolutionConfig:
    """Configuration for convolution pipeline."""

    seed: int
    workers: int | None
    normalize_rir: bool
    peak_normalize: bool
    flac_compression_level: int
    batch_size: int


@dataclass
class OutputConfig:
    """Configuration for output paths and publishing."""

    local_path: str
    hf_repo: str
    hf_private: bool
    github_user: str
    github_repo: str


@dataclass
class SplitsConfig:
    """Configuration for train/validation splits."""

    validation_fraction: float
    stratify_by: str
    seed: int


@dataclass
class Config:
    """Full pipeline configuration."""

    speech: SpeechConfig
    rir: RIRConfig
    convolution: ConvolutionConfig
    output: OutputConfig
    splits: SplitsConfig

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        """Load configuration from a YAML file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)

        return cls(
            speech=SpeechConfig(**data["speech"]),
            rir=RIRConfig(**data["rir"]),
            convolution=ConvolutionConfig(**data["convolution"]),
            output=OutputConfig(**data["output"]),
            splits=SplitsConfig(**data["splits"]),
        )


def get_rt60_bin(rt60: float | None) -> str:
    """Map RT60 value to bin label."""
    if rt60 is None:
        return "unknown"
    if rt60 < 0.3:
        return "short"
    if rt60 < 0.6:
        return "medium"
    if rt60 < 1.0:
        return "long"
    return "very_long"


def estimate_dataset_size_gb(
    num_samples: int,
    avg_duration_s: float,
    sample_rate: int = 16000,
    bits_per_sample: int = 16,
    flac_compression_ratio: float = 0.4,
) -> float:
    """
    Estimate dataset size in GB for paired clean+reverb FLAC at given sample rate.

    Assumes 16-bit PCM equivalent, FLAC compression ~40% of raw.
    """
    bytes_per_sample = bits_per_sample / 8
    total_seconds = num_samples * avg_duration_s
    raw_bytes_per_channel = total_seconds * sample_rate * bytes_per_sample
    # Two channels: clean + reverb
    raw_total = raw_bytes_per_channel * 2
    compressed = raw_total * flac_compression_ratio
    return compressed / (1024**3)
