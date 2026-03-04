#!/usr/bin/env python3
"""Sanity check: run pipeline on 10 utterances and 10 RIRs, save locally only (no upload)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from libririr.build_dataset import build_dataset, save_dataset
from libririr.utils import Config


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    root = Path(__file__).resolve().parent.parent
    config = Config.from_yaml(root / "configs/default.yaml")

    # Override for fast sanity check
    out_path = "./output/sanity_check"
    config.output.local_path = out_path
    config.rir.use_splits = ["train"]  # Only train split for speed (cached after first run)

    logging.info("=== Sanity Check: 10 utterances, 10 RIRs ===")
    dataset_dict, summary = build_dataset(
        config,
        max_utterances=10,
        max_rirs=10,
        validate_full_duration=False,
    )

    save_dataset(dataset_dict, out_path)

    logging.info("Sanity check complete. Dataset saved to %s", out_path)
    logging.info("Summary: %s rows, %.2f hours", summary["total_rows"], summary["total_hours"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
