"""Convolution pipeline: RIR assignment and speech-RIR convolution."""

from __future__ import annotations

import io
import logging
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve
from tqdm import tqdm

from libririr.download import RIRSample, Utterance
from libririr.utils import Config, get_rt60_bin

logger = logging.getLogger(__name__)


@dataclass
class Assignment:
    """RIR assignment for a single utterance."""

    utterance: Utterance
    rir: RIRSample
    rt60_bin: str


def _bin_rirs(rirs: list[RIRSample]) -> dict[str, list[RIRSample]]:
    """Bin RIRs by RT60 bucket."""
    bins: dict[str, list[RIRSample]] = defaultdict(list)
    for r in rirs:
        bins[r.rt60_bin].append(r)
    return dict(bins)


def _assign_rirs(
    utterances: list[Utterance],
    rirs: list[RIRSample],
    seed: int,
) -> list[Assignment]:
    """
    Assign RIRs to utterances: 25% each for the 4 known RT60 bins, round-robin within bin.
    """
    rng = np.random.default_rng(seed)
    bins = _bin_rirs(rirs)

    known_bins = ["short", "medium", "long", "very_long"]
    available_bins = [b for b in known_bins if b in bins and len(bins[b]) > 0]

    if not available_bins:
        logger.warning("No RIRs in known bins; using all RIRs")
        available_bins = list(bins.keys()) if bins else []

    # Shuffle RIR order within each bin for round-robin (deterministic with seed)
    bin_orders: dict[str, list[RIRSample]] = {}
    for b in available_bins:
        order = list(bins[b])
        rng.shuffle(order)
        bin_orders[b] = order

    # Assign 25% to each bin (or equal split)
    n = len(utterances)
    n_bins = len(available_bins)
    assignments: list[Assignment] = []
    bin_indices = {b: 0 for b in available_bins}

    for i, utt in enumerate(utterances):
        bin_idx = i % n_bins
        bin_name = available_bins[bin_idx]
        rir_list = bin_orders[bin_name]
        rir_idx = bin_indices[bin_name] % len(rir_list)
        rir = rir_list[rir_idx]
        bin_indices[bin_name] += 1
        assignments.append(
            Assignment(utterance=utt, rir=rir, rt60_bin=rir.rt60_bin)
        )

    # Log distribution
    dist = defaultdict(int)
    for a in assignments:
        dist[a.rt60_bin] += 1
    total = len(assignments)
    logger.info("RT60 bin distribution:")
    for b, c in sorted(dist.items()):
        logger.info("  %s: %d (%.1f%%)", b, c, 100 * c / total)

    return assignments


def _normalize_rir(rir: np.ndarray) -> np.ndarray:
    """L2-normalize RIR so energy is preserved."""
    norm = np.linalg.norm(rir)
    if norm < 1e-10:
        return rir
    return rir.astype(np.float32) / float(norm)


def _convolve_single(args: tuple[dict, dict, dict]) -> dict[str, Any] | None:
    """
    Worker: convolve one (utterance, RIR) pair. Returns sample dict or None on error.
    """
    utt_data, rir_data, conv_config = args
    try:
        speech = np.frombuffer(utt_data["audio_bytes"], dtype=np.float32)
        rir = np.frombuffer(rir_data["audio_bytes"], dtype=np.float32)

        if len(rir) == 0:
            return None

        if conv_config.get("normalize_rir", True):
            rir = _normalize_rir(rir)

        output = fftconvolve(speech, rir, mode="full")
        output = output[: len(speech)].astype(np.float32)

        if conv_config.get("peak_normalize", True):
            peak = np.max(np.abs(output))
            if peak > 0.99:
                output = output * (0.99 / peak)

        sr = utt_data["sampling_rate"]
        comp = conv_config.get("flac_compression_level", 5)

        def _write_flac(buf: io.BytesIO, data: np.ndarray) -> bytes:
            try:
                sf.write(buf, data, sr, format="FLAC", subtype="PCM_16", compression_level=comp)
            except (ValueError, TypeError):
                # Some libsndfile builds use 0-1 range for FLAC
                sf.write(buf, data, sr, format="FLAC", subtype="PCM_16", compression_level=min(comp, 1))
            return buf.getvalue()

        # Encode clean
        buf_clean = io.BytesIO()
        clean_bytes = _write_flac(buf_clean, speech)

        # Encode reverb
        buf_reverb = io.BytesIO()
        reverb_bytes = _write_flac(buf_reverb, output)

        return {
            "sample_id": utt_data["sample_id"],
            "audio_clean_bytes": clean_bytes,
            "audio_reverb_bytes": reverb_bytes,
            "text": utt_data["text"],
            "speaker_id": utt_data["speaker_id"],
            "chapter_id": utt_data["chapter_id"],
            "utterance_id": utt_data["utterance_id"],
            "rir_id": rir_data["sample_id"],
            "rt60_bin": utt_data["rt60_bin"],
            "RT60_T30_s": rir_data.get("RT60_T30_s"),
            "DRR_dB": rir_data.get("DRR_dB"),
            "C50_dB": rir_data.get("C50_dB"),
            "duration_s": utt_data["duration_s"],
        }
    except Exception as e:
        logger.error("Convolution failed for %s: %s", utt_data.get("sample_id"), e)
        return None


def _prepare_batch(
    assignments: list[Assignment],
) -> list[tuple[dict, dict, dict]]:
    """Prepare (utt, rir, config) tuples for workers."""
    tasks = []
    conv_config = {
        "normalize_rir": True,
        "peak_normalize": True,
        "flac_compression_level": 8,
    }
    for a in assignments:
        utt_data = {
            "audio_bytes": a.utterance.audio.tobytes(),
            "sampling_rate": a.utterance.sampling_rate,
            "text": a.utterance.text,
            "speaker_id": a.utterance.speaker_id,
            "chapter_id": a.utterance.chapter_id,
            "utterance_id": a.utterance.utterance_id,
            "duration_s": a.utterance.duration_s,
            "sample_id": f"{a.utterance.speaker_id}_{a.utterance.chapter_id}_{a.utterance.utterance_id}_{a.rir.sample_id}",
            "rt60_bin": a.rt60_bin,
        }
        rir_data = {
            "audio_bytes": a.rir.audio.tobytes(),
            "sample_id": a.rir.sample_id,
            "RT60_T30_s": a.rir.RT60_T30_s,
            "DRR_dB": a.rir.DRR_dB,
            "C50_dB": a.rir.C50_dB,
        }
        tasks.append((utt_data, rir_data, conv_config))
    return tasks


def run_convolution(
    assignments: list[Assignment],
    config: Config,
) -> list[dict[str, Any]]:
    """
    Run convolution pipeline in parallel. Returns list of sample dicts.
    """
    workers = config.convolution.workers
    if workers is None:
        workers = max(1, (os.cpu_count() or 4) - 1)
    # Windows ProcessPoolExecutor limit is 61
    if os.name == "nt":
        workers = min(workers, 61)

    conv_config = {
        "normalize_rir": config.convolution.normalize_rir,
        "peak_normalize": config.convolution.peak_normalize,
        "flac_compression_level": config.convolution.flac_compression_level,
    }

    batch_size = config.convolution.batch_size
    results: list[dict[str, Any]] = []
    total_hours = 0.0
    failed = 0

    for batch_start in range(0, len(assignments), batch_size):
        batch = assignments[batch_start : batch_start + batch_size]
        tasks = []
        for a in batch:
            utt_data = {
                "audio_bytes": a.utterance.audio.tobytes(),
                "sampling_rate": a.utterance.sampling_rate,
                "text": a.utterance.text,
                "speaker_id": a.utterance.speaker_id,
                "chapter_id": a.utterance.chapter_id,
                "utterance_id": a.utterance.utterance_id,
                "duration_s": a.utterance.duration_s,
                "sample_id": f"{a.utterance.speaker_id}_{a.utterance.chapter_id}_{a.utterance.utterance_id}_{a.rir.sample_id}",
                "rt60_bin": a.rt60_bin,
            }
            rir_data = {
                "audio_bytes": a.rir.audio.tobytes(),
                "sample_id": a.rir.sample_id,
                "RT60_T30_s": a.rir.RT60_T30_s,
                "DRR_dB": a.rir.DRR_dB,
                "C50_dB": a.rir.C50_dB,
            }
            tasks.append((utt_data, rir_data, conv_config))

        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(_convolve_single, t): t for t in tasks}
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc="Convolving",
                unit="utt",
            ):
                r = future.result()
                if r is not None:
                    results.append(r)
                    total_hours += r["duration_s"] / 3600
                else:
                    failed += 1

        logger.info("Processed %.2f hours so far", total_hours)

    if failed:
        logger.warning("Skipped %d samples due to errors", failed)
    return results


def convolve_utterance_rir(
    speech: np.ndarray,
    rir: np.ndarray,
    normalize_rir: bool = True,
    peak_normalize: bool = True,
) -> np.ndarray:
    """
    Convolve speech with RIR (single sample, for testing).
    Returns reverberant audio truncated to speech length.
    """
    if len(rir) == 0:
        raise ValueError("RIR has zero length")
    if normalize_rir:
        rir = _normalize_rir(rir)
    output = fftconvolve(speech.astype(np.float32), rir.astype(np.float32), mode="full")
    output = output[: len(speech)].astype(np.float32)
    if peak_normalize:
        peak = np.max(np.abs(output))
        if peak > 0.99:
            output = output * (0.99 / peak)
    return output
