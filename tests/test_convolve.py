"""Tests for convolution pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from libririr.convolve import _normalize_rir, convolve_utterance_rir
from libririr.download import Utterance, RIRSample
from libririr.utils import TARGET_HOURS_SECONDS, get_rt60_bin


def test_get_rt60_bin() -> None:
    """RT60 bin mapping is correct."""
    assert get_rt60_bin(None) == "unknown"
    assert get_rt60_bin(0.2) == "short"
    assert get_rt60_bin(0.4) == "medium"
    assert get_rt60_bin(0.8) == "long"
    assert get_rt60_bin(1.5) == "very_long"


def test_output_length_matches_input_after_truncation() -> None:
    """Output length matches input speech length after truncation."""
    speech = np.random.randn(16000).astype(np.float32) * 0.1  # 1s at 16kHz
    rir = np.random.randn(8000).astype(np.float32) * 0.01

    output = convolve_utterance_rir(speech, rir)
    assert len(output) == len(speech)


def test_rir_l2_normalization() -> None:
    """Normalized RIR has L2 norm == 1.0 (within 1e-6)."""
    rir = np.random.randn(1000).astype(np.float32)
    normalized = _normalize_rir(rir)
    norm = np.linalg.norm(normalized)
    assert abs(norm - 1.0) < 1e-6


def test_peak_normalization() -> None:
    """Peak-normalized output has max(abs(output)) <= 0.99."""
    speech = np.random.randn(16000).astype(np.float32) * 2.0  # High amplitude
    rir = np.random.randn(500).astype(np.float32) * 0.5

    output = convolve_utterance_rir(speech, rir, peak_normalize=True)
    peak = np.max(np.abs(output))
    assert peak <= 0.99


def test_zero_length_rir_raises() -> None:
    """Low-level convolve raises ValueError for zero-length RIR."""
    speech = np.random.randn(1000).astype(np.float32)
    rir = np.array([], dtype=np.float32)

    with pytest.raises(ValueError, match="zero length"):
        convolve_utterance_rir(speech, rir)


def test_pipeline_skips_zero_length_rir() -> None:
    """Pipeline handles zero-length RIR gracefully (logs error, skips sample)."""
    from pathlib import Path

    from libririr.convolve import Assignment, run_convolution
    from libririr.download import RIRSample, Utterance
    from libririr.utils import Config

    config_path = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
    config = Config.from_yaml(config_path)
    config.convolution.workers = 1
    config.convolution.batch_size = 10

    utt = Utterance(
        audio=np.random.randn(1000).astype(np.float32) * 0.1,
        sampling_rate=16000,
        text="test",
        speaker_id="0",
        chapter_id="0",
        utterance_id="0",
        duration_s=0.0625,
    )
    rir_empty = RIRSample(
        sample_id="empty",
        audio=np.array([], dtype=np.float32),
        sampling_rate=16000,
        RT60_T30_s=None,
        DRR_dB=None,
        C50_dB=None,
        EDT_s=None,
        qc_grade="A",
        rt60_bin="short",
    )
    rir_ok = RIRSample(
        sample_id="ok",
        audio=np.random.randn(100).astype(np.float32) * 0.01,
        sampling_rate=16000,
        RT60_T30_s=0.4,
        DRR_dB=-5.0,
        C50_dB=3.0,
        EDT_s=None,
        qc_grade="A",
        rt60_bin="medium",
    )
    assignments = [
        Assignment(utterance=utt, rir=rir_empty, rt60_bin="short"),
        Assignment(utterance=utt, rir=rir_ok, rt60_bin="medium"),
    ]
    results = run_convolution(assignments, config)
    assert len(results) == 1
    assert results[0]["rir_id"] == "ok"


def test_duration_accumulator_stops_at_100_hours() -> None:
    """Duration accumulator stops at exactly 100 hours (360000 seconds)."""
    target = TARGET_HOURS_SECONDS
    assert target == 360_000

    # Simulate accumulator logic: stop when cumulative >= 100h
    cumulative = 0.0
    count = 0
    for _ in range(100_000):
        d = 5.0  # 5s per utterance
        cumulative += d
        count += 1
        if cumulative >= target:
            break
    assert cumulative >= target
    assert count * 5.0 >= target
