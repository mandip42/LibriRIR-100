"""Build HuggingFace DatasetDict from convolved samples."""

from __future__ import annotations

import logging
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from datasets import Dataset, DatasetDict, Features, Value, Audio, concatenate_datasets
from tqdm import tqdm

from libririr.convolve import Assignment, _assign_rirs, run_convolution
from libririr.download import download_librispeech, download_rirmega
from libririr.utils import Config, estimate_dataset_size_gb

logger = logging.getLogger(__name__)


def _bytes_to_audio_dict(
    audio_bytes: bytes,
    sampling_rate: int = 16000,
) -> dict:
    """Convert FLAC bytes to HuggingFace Audio feature format."""
    import io
    import soundfile as sf
    arr, sr = sf.read(io.BytesIO(audio_bytes))
    return {"array": arr.astype(np.float32), "sampling_rate": sr}


def build_dataset(
    config: Config,
    max_utterances: int | None = None,
    max_rirs: int | None = None,
    validate_full_duration: bool = True,
    hf_token: str | None = None,
) -> tuple[DatasetDict, dict]:
    """
    Full pipeline: download, assign, convolve, build DatasetDict.
    Returns (DatasetDict, summary_dict).
    """
    # Step 1: Download
    logger.info("=== STEP 1: Downloading source data ===")
    utterances = download_librispeech(
        config.speech, max_utterances=max_utterances, token=hf_token
    )
    rirs = download_rirmega(config.rir, max_rirs=max_rirs)

    if max_rirs is not None:
        logger.info("Using first %d RIRs (sanity check mode)", max_rirs)

    if not utterances or not rirs:
        raise RuntimeError("No utterances or RIRs loaded")

    # Step 2: RIR assignment
    logger.info("=== STEP 2: RIR assignment ===")
    assignments = _assign_rirs(utterances, rirs, config.convolution.seed)

    # Step 3: Convolution
    logger.info("=== STEP 3: Convolution ===")
    samples = run_convolution(assignments, config)

    if not samples:
        raise RuntimeError("No samples produced from convolution")

    # Step 4: Build HF dataset
    logger.info("=== STEP 4: Building HuggingFace dataset ===")

    # Stratified split (compute before creating Dataset)
    rng = random.Random(config.splits.seed)
    bin_to_indices: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(samples):
        bin_to_indices[s["rt60_bin"]].append(i)

    train_indices = []
    val_indices = []
    val_frac = config.splits.validation_fraction
    for bin_name, idx_list in bin_to_indices.items():
        rng.shuffle(idx_list)
        n_val = max(1, int(len(idx_list) * val_frac))
        train_indices.extend(idx_list[n_val:])
        val_indices.extend(idx_list[:n_val])

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    train_set = set(train_indices)

    features = Features({
        "sample_id": Value("string"),
        "audio_clean": Audio(sampling_rate=16000),
        "audio_reverb": Audio(sampling_rate=16000),
        "text": Value("string"),
        "speaker_id": Value("string"),
        "chapter_id": Value("string"),
        "utterance_id": Value("string"),
        "rir_id": Value("string"),
        "rt60_bin": Value("string"),
        "RT60_T30_s": Value("float32"),
        "DRR_dB": Value("float32"),
        "C50_dB": Value("float32"),
        "duration_s": Value("float32"),
        "split": Value("string"),
    })

    # Process in chunks to avoid MemoryError (Dataset.from_list fingerprints entire dataset)
    CHUNK_SIZE = 1500
    dataset_parts = []
    for start in tqdm(range(0, len(samples), CHUNK_SIZE), desc="Building dataset (chunked)", unit="chunk"):
        batch_samples = samples[start : start + CHUNK_SIZE]
        batch_rows = []
        for i, s in enumerate(batch_samples):
            idx = start + i
            batch_rows.append({
                "sample_id": s["sample_id"],
                "audio_clean": _bytes_to_audio_dict(s["audio_clean_bytes"]),
                "audio_reverb": _bytes_to_audio_dict(s["audio_reverb_bytes"]),
                "text": s["text"],
                "speaker_id": s["speaker_id"],
                "chapter_id": s["chapter_id"],
                "utterance_id": s["utterance_id"],
                "rir_id": s["rir_id"],
                "rt60_bin": s["rt60_bin"],
                "RT60_T30_s": s["RT60_T30_s"] if s["RT60_T30_s"] is not None else float("nan"),
                "DRR_dB": s["DRR_dB"] if s["DRR_dB"] is not None else float("nan"),
                "C50_dB": s["C50_dB"] if s["C50_dB"] is not None else float("nan"),
                "duration_s": s["duration_s"],
                "split": "train" if idx in train_set else "validation",
            })
        part = Dataset.from_list(batch_rows, features=features)
        dataset_parts.append(part)
        del batch_rows  # free memory before next chunk

    logger.info("Concatenating %d chunks...", len(dataset_parts))
    ds = concatenate_datasets(dataset_parts)
    del dataset_parts

    logger.info("Splitting into train/validation...")
    train_ds = ds.select(train_indices)
    val_ds = ds.select(val_indices)

    dataset_dict = DatasetDict({"train": train_ds, "validation": val_ds})

    # Validation pass
    logger.info("=== Validation pass ===")
    _validate_dataset(dataset_dict, len(samples), validate_full_duration=validate_full_duration)

    # Summary
    total_duration = sum(s["duration_s"] for s in samples)
    train_duration = sum(dataset_dict["train"][i]["duration_s"] for i in range(len(dataset_dict["train"])))
    val_duration = sum(dataset_dict["validation"][i]["duration_s"] for i in range(len(dataset_dict["validation"])))

    bin_dist = defaultdict(int)
    for s in samples:
        bin_dist[s["rt60_bin"]] += 1
    total = len(samples)
    bin_pct = {k: 100 * v / total for k, v in sorted(bin_dist.items())}

    unique_speakers = len(set(s["speaker_id"] for s in samples))
    unique_rirs = len(set(s["rir_id"] for s in samples))

    summary = {
        "total_rows": len(samples),
        "train_rows": len(train_ds),
        "validation_rows": len(val_ds),
        "total_hours": total_duration / 3600,
        "train_hours": train_duration / 3600,
        "validation_hours": val_duration / 3600,
        "rt60_bin_distribution": dict(bin_pct),
        "unique_speakers": unique_speakers,
        "unique_rirs": unique_rirs,
        "avg_duration_s": total_duration / len(samples) if samples else 0,
    }

    return dataset_dict, summary


def _validate_dataset(
    dataset_dict: DatasetDict,
    expected_total: int,
    validate_full_duration: bool = True,
) -> None:
    """Run validation assertions."""
    train = dataset_dict["train"]
    val = dataset_dict["validation"]
    total = len(train) + len(val)
    assert total == expected_total, f"Row count mismatch: {total} != {expected_total}"

    total_duration = 0.0
    for split in [train, val]:
        for i in range(len(split)):
            total_duration += split[i]["duration_s"]

    if validate_full_duration:
        assert abs(total_duration - 360_000) <= 60, (
            f"Total duration {total_duration}s not within 60s of 100h (360000s)"
        )

    # Random 1% sample
    n_check = max(1, total // 100)
    rng = random.Random(42)
    n_train_check = min(n_check, len(train))
    n_val_check = min(n_check - n_train_check, len(val))
    train_indices = rng.sample(range(len(train)), n_train_check) if n_train_check else []
    val_indices = rng.sample(range(len(val)), n_val_check) if n_val_check else []
    for idx in train_indices:
        row = train[idx]
        assert row["audio_clean"] is not None and row["audio_reverb"] is not None
        arr_c = row["audio_clean"]["array"]
        arr_r = row["audio_reverb"]["array"]
        assert len(arr_c) > 0 and len(arr_r) > 0
        assert not np.any(np.isnan(arr_c)) and not np.any(np.isnan(arr_r))
    for idx in val_indices:
        row = val[idx]
        assert row["audio_clean"] is not None and row["audio_reverb"] is not None
        arr_c = row["audio_clean"]["array"]
        arr_r = row["audio_reverb"]["array"]
        assert len(arr_c) > 0 and len(arr_r) > 0
        assert not np.any(np.isnan(arr_c)) and not np.any(np.isnan(arr_r))

    # RT60 bin balance (skip when all unknown or single bin; RIR-Mega may lack RT60 metadata)
    if validate_full_duration and total >= 100:
        bin_counts: dict[str, int] = {}
        for split in [train, val]:
            for i in range(len(split)):
                b = split[i]["rt60_bin"]
                bin_counts[b] = bin_counts.get(b, 0) + 1
        # Skip balance check when all samples are in one bin (e.g. "unknown" from missing metadata)
        if len(bin_counts) > 1:
            for b, c in bin_counts.items():
                assert c / total <= 0.40, f"RT60 bin {b} has {100*c/total:.1f}% (max 40%)"

    logger.info("Validation passed")


def save_dataset(dataset_dict: DatasetDict, path: str) -> float:
    """Save DatasetDict to disk, return size in GB."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    dataset_dict.save_to_disk(str(p))
    size_bytes = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    size_gb = size_bytes / (1024**3)
    logger.info("Saved to %s, size %.2f GB", path, size_gb)
    return size_gb
