"""Download LibriSpeech and RIR-Mega source data."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from tqdm import tqdm

from libririr.utils import Config, SpeechConfig, RIRConfig, get_rt60_bin

logger = logging.getLogger(__name__)


def _load_dataset_with_retry(
    dataset: str,
    config: str,
    split: str,
    streaming: bool = True,
    token: str | None = None,
    max_retries: int = 5,
) -> Any:
    """Load dataset with retry on 429 rate limit."""
    last_error = None
    for attempt in range(max_retries):
        try:
            return load_dataset(
                dataset,
                config,
                split=split,
                streaming=streaming,
                trust_remote_code=True,
                token=token,
            )
        except Exception as e:
            last_error = e
            is_429 = "429" in str(e) or "Too Many Requests" in str(e)
            if is_429 and attempt < max_retries - 1:
                # HF rate limit: 1000 API requests per 5 min. Wait for window reset.
                wait = min(90 * (2**attempt), 320)  # 90s, 180s, ..., max ~5min
                logger.warning(
                    "Rate limited (429). Waiting %ds before retry %d/%d...",
                    wait,
                    attempt + 1,
                    max_retries,
                )
                time.sleep(wait)
            else:
                raise
    raise last_error


@dataclass
class Utterance:
    """A single LibriSpeech utterance with audio and metadata."""

    audio: np.ndarray
    sampling_rate: int
    text: str
    speaker_id: str
    chapter_id: str
    utterance_id: str
    duration_s: float


@dataclass
class RIRSample:
    """A single RIR from RIR-Mega with metadata."""

    sample_id: str
    audio: np.ndarray
    sampling_rate: int
    RT60_T30_s: float | None
    DRR_dB: float | None
    C50_dB: float | None
    EDT_s: float | None
    qc_grade: str | None
    rt60_bin: str


def _resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample audio to target sample rate."""
    if orig_sr == target_sr:
        return audio.astype(np.float32)
    import librosa
    return librosa.resample(
        audio.astype(np.float32), orig_sr=orig_sr, target_sr=target_sr
    )


def download_librispeech(
    config: SpeechConfig,
    max_utterances: int | None = None,
    token: str | None = None,
) -> list[Utterance]:
    """
    Stream LibriSpeech and collect utterances until target duration (100h) is reached.

    Uses duration as stopping criterion, not utterance count.
    """
    target_seconds = config.target_hours * 3600
    utterances: list[Utterance] = []
    cumulative_duration = 0.0

    logger.info(
        "Loading LibriSpeech %s/%s split=%s in streaming mode",
        config.dataset,
        config.config,
        config.split,
    )

    ds = _load_dataset_with_retry(
        config.dataset,
        config.config,
        config.split,
        streaming=True,
        token=token,
    )

    pbar = tqdm(desc="Collecting LibriSpeech utterances", unit="utt")
    count = 0

    for example in ds:
        if cumulative_duration >= target_seconds:
            break
        if max_utterances is not None and count >= max_utterances:
            break

        try:
            audio_data = example.get("audio")
            if audio_data is None:
                logger.warning("Skipping example with no audio: %s", example.get("id"))
                continue

            audio = np.array(audio_data["array"], dtype=np.float32)
            sr = audio_data["sampling_rate"]

            if sr != config.target_sample_rate:
                audio = _resample_audio(audio, sr, config.target_sample_rate)

            duration_s = len(audio) / config.target_sample_rate
            cumulative_duration += duration_s

            # LibriSpeech id format: speaker_id-chapter_id-utterance_id
            sample_id = example.get("id", f"unknown_{count}")
            parts = str(sample_id).split("-")
            speaker_id = parts[0] if len(parts) >= 1 else "unknown"
            chapter_id = parts[1] if len(parts) >= 2 else "unknown"
            utterance_id = parts[2] if len(parts) >= 3 else str(count)

            text = example.get("text", "")
            if isinstance(example.get("speaker_id"), (int, float)):
                speaker_id = str(int(example["speaker_id"]))
            if isinstance(example.get("chapter_id"), (int, float)):
                chapter_id = str(int(example["chapter_id"]))

            utterances.append(
                Utterance(
                    audio=audio,
                    sampling_rate=config.target_sample_rate,
                    text=text.lower(),
                    speaker_id=speaker_id,
                    chapter_id=chapter_id,
                    utterance_id=utterance_id,
                    duration_s=duration_s,
                )
            )
            count += 1
            pbar.update(1)
            pbar.set_postfix(hours=f"{cumulative_duration / 3600:.2f}h", target=f"{config.target_hours}h")

        except Exception as e:
            logger.warning("Error processing example %s: %s", example.get("id"), e)
            continue

    pbar.close()
    total_duration = sum(u.duration_s for u in utterances)
    logger.info(
        "Collected %d utterances, total duration %.2f hours (%.1f seconds)",
        len(utterances),
        total_duration / 3600,
        total_duration,
    )
    return utterances


def _qc_grade_acceptable(grade: str | None, min_grade: str) -> bool:
    """Check if QC grade passes the minimum (A > B > C)."""
    if grade is None:
        return False
    order = {"A": 3, "B": 2, "C": 1}
    return order.get(grade.upper(), 0) >= order.get(min_grade.upper(), 0)


def _load_rirmega_from_parquet(config: RIRConfig, max_rirs: int | None = None) -> list[RIRSample]:
    """
    Load RIR-Mega using metadata_v2.parquet + direct audio download.
    Bypasses load_dataset schema mismatch (checksum_sha256 differs across parquet files).
    """
    logger.info("Loading RIR-Mega from metadata_v2.parquet (bypassing schema mismatch)")

    meta_path = hf_hub_download(config.dataset, "metadata_v2.parquet", repo_type="dataset")
    df = pd.read_parquet(meta_path)

    # Map split_v1 to our use_splits
    valid_splits = set(config.use_splits)
    df = df[df["split_v1"].str.lower().isin({s.lower() for s in valid_splits})]

    # QC filter: min B means A or B; if < 500, include C
    min_grade = config.min_qc_grade.upper()
    grade_order = {"A": 3, "B": 2, "C": 1}
    min_val = grade_order.get(min_grade, 2)
    df["_grade_val"] = df["qc_grade"].astype(str).str.upper().map(grade_order).fillna(0)
    passed = df[df["_grade_val"] >= min_val]
    if len(passed) < 500 and min_grade == "B":
        df = df[df["qc_grade"].astype(str).str.upper().isin({"A", "B", "C"})]
    else:
        df = passed
    df = df.drop(columns=["_grade_val"], errors="ignore")

    all_rirs: list[RIRSample] = []
    audio_subdir = "data/audio/rir_output_1k"  # 16kHz RIRs
    total = min(len(df), max_rirs) if max_rirs else len(df)

    for _, row in tqdm(df.iterrows(), total=total, desc="Loading RIRs"):
        if max_rirs and len(all_rirs) >= max_rirs:
            break
        sample_id = str(row["sample_id"])
        split_v1 = str(row["split_v1"]).lower()
        wav_path = f"{audio_subdir}/{split_v1}/wavs/{sample_id}.wav"

        try:
            local_path = hf_hub_download(config.dataset, wav_path, repo_type="dataset")
            audio, sr = sf.read(local_path, dtype="float32")
        except Exception as e:
            logger.debug("Could not load %s: %s", wav_path, e)
            continue

        if sr != config.target_sample_rate:
            audio = _resample_audio(audio, sr, config.target_sample_rate)

        rt60 = row.get("RT60_T30_s")
        if rt60 is None or pd.isna(rt60):
            rt60 = row.get("RT60_T20_s")
        rt60 = float(rt60) if rt60 is not None and not pd.isna(rt60) else None

        def _safe_float(v) -> float | None:
            if v is None or pd.isna(v):
                return None
            try:
                return float(v)
            except (TypeError, ValueError):
                return None

        all_rirs.append(
            RIRSample(
                sample_id=sample_id,
                audio=audio.astype(np.float32),
                sampling_rate=config.target_sample_rate,
                RT60_T30_s=rt60,
                DRR_dB=_safe_float(row.get("DRR_dB")),
                C50_dB=_safe_float(row.get("C50_dB")),
                EDT_s=_safe_float(row.get("EDT_s")),
                qc_grade=str(row["qc_grade"]) if pd.notna(row.get("qc_grade")) else None,
                rt60_bin=get_rt60_bin(rt60),
            )
        )

    logger.info("Loaded %d RIRs from metadata_v2.parquet", len(all_rirs))
    return all_rirs


def download_rirmega(config: RIRConfig, max_rirs: int | None = None) -> list[RIRSample]:
    """
    Load RIR-Mega from HuggingFace, filter by QC grade, resample to 16kHz.
    Uses metadata_v2.parquet + direct audio download to avoid parquet schema mismatch.
    """
    logger.info("Loading RIR-Mega %s", config.dataset)

    try:
        all_rirs = _load_rirmega_from_parquet(config, max_rirs=max_rirs)
    except Exception as e:
        logger.warning("Parquet-based load failed: %s. Trying load_dataset.", e)
        all_rirs = _load_rirmega_from_datasets(config)
        if max_rirs:
            all_rirs = all_rirs[:max_rirs]

    if not all_rirs:
        raise RuntimeError(
            "No RIRs loaded. Check metadata_v2.parquet and audio paths in the repo."
        )

    logger.info("Loaded %d RIRs after QC filtering", len(all_rirs))
    return all_rirs


def _load_rirmega_from_datasets(config: RIRConfig) -> list[RIRSample]:
    """Fallback: load via datasets library (may fail on schema mismatch)."""
    all_rirs: list[RIRSample] = []
    seen_ids: set[str] = set()

    for split_name in config.use_splits:
        try:
            ds = load_dataset(
                config.dataset,
                split=split_name,
                trust_remote_code=True,
                verification_mode="no_checks",
            )
        except Exception as e:
            logger.warning("Could not load split %s: %s", split_name, e)
            continue

        for idx, row in enumerate(ds):
            sample_id = row.get("sample_id") or row.get("id") or f"{split_name}_{idx}"
            if sample_id in seen_ids:
                continue

            qc_grade = row.get("qc_grade")
            if not _qc_grade_acceptable(qc_grade, config.min_qc_grade):
                continue

            audio_data = row.get("audio") or row.get("rir") or row.get("array")
            if audio_data is None:
                logger.debug("Skipping row %s: no audio", sample_id)
                continue

            if isinstance(audio_data, dict):
                audio = np.array(audio_data["array"], dtype=np.float32)
                sr = audio_data.get("sampling_rate", 16000)
            else:
                audio = np.array(audio_data, dtype=np.float32)
                sr = row.get("sample_rate") or row.get("sampling_rate") or 16000

            if sr != config.target_sample_rate:
                audio = _resample_audio(audio, sr, config.target_sample_rate)

            rt60 = row.get("RT60_T30_s") or row.get("RT60_T20_s")
            drr = row.get("DRR_dB")
            c50 = row.get("C50_dB")
            edt = row.get("EDT_s")
            rt60_bin = get_rt60_bin(float(rt60) if rt60 is not None else None)

            all_rirs.append(
                RIRSample(
                    sample_id=str(sample_id),
                    audio=audio,
                    sampling_rate=config.target_sample_rate,
                    RT60_T30_s=float(rt60) if rt60 is not None else None,
                    DRR_dB=float(drr) if drr is not None else None,
                    C50_dB=float(c50) if c50 is not None else None,
                    EDT_s=float(edt) if edt is not None else None,
                    qc_grade=str(qc_grade) if qc_grade else None,
                    rt60_bin=rt60_bin,
                )
            )
            seen_ids.add(str(sample_id))

    # If fewer than 500 passed QC with min B, include C
    grade_b_plus = [r for r in all_rirs if r.qc_grade in ("A", "B")]
    if len(grade_b_plus) < 500 and config.min_qc_grade.upper() == "B":
        all_rirs = [r for r in all_rirs if r.qc_grade in ("A", "B", "C")]
    else:
        all_rirs = grade_b_plus

    return all_rirs
