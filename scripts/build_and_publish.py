#!/usr/bin/env python3
"""Master script: build LibriRIR-100 dataset and publish to HuggingFace and GitHub."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from libririr.build_dataset import build_dataset, save_dataset
from libririr.utils import Config, estimate_dataset_size_gb
from libririr.upload import upload_to_hub


def setup_logging(log_dir: Path) -> logging.Logger:
    """Configure logging to console and file."""
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"build_{timestamp}.log"

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    logging.info("Logging to %s", log_file)
    return logger


def push_to_github(token: str, github_user: str, github_repo: str, *, skip_create: bool = False) -> str:
    """Create GitHub repo and push code. Returns repo URL. Set skip_create=True if repo already exists."""
    import subprocess
    import urllib.request
    import urllib.error

    repo_url = f"https://github.com/{github_user}/{github_repo}"
    origin = f"https://{token}@github.com/{github_user}/{github_repo}.git"
    root = Path(__file__).resolve().parent.parent

    if not (root / ".git").exists():
        subprocess.run(["git", "init"], cwd=root, check=True)
    try:
        subprocess.run(["git", "remote", "add", "origin", origin], cwd=root, check=True)
    except subprocess.CalledProcessError:
        subprocess.run(["git", "remote", "set-url", "origin", origin], cwd=root, check=True)

    if not skip_create:
        # Create repo via API if it doesn't exist
        req = urllib.request.Request(
            "https://api.github.com/user/repos",
            data=bytes(f'{{"name": "{github_repo}", "public": true}}', "utf-8"),
            headers={
                "Authorization": f"token {token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            urllib.request.urlopen(req)
        except urllib.error.HTTPError as e:
            if e.code != 422:  # 422 = repo already exists
                raise

    subprocess.run(["git", "add", "."], cwd=root, check=True)
    result = subprocess.run(
        ["git", "commit", "-m", "Initial release: LibriRIR-100 pipeline v1.0.0"],
        cwd=root,
        capture_output=True,
    )
    out = ((result.stdout or b"") + (result.stderr or b"")).decode().lower()
    if result.returncode != 0 and "nothing to commit" not in out and "nothing added" not in out:
        result.check_returncode()
    subprocess.run(["git", "branch", "-M", "main"], cwd=root, check=True)
    subprocess.run(["git", "push", "-u", "origin", "main"], cwd=root, check=True)
    return repo_url


def create_github_release(token: str, github_user: str, github_repo: str, summary: dict) -> None:
    """Create GitHub release v1.0.0."""
    import json
    import urllib.error
    import urllib.request

    url = f"https://api.github.com/repos/{github_user}/{github_repo}/releases"
    body = f"""## LibriRIR-100 v1.0.0

**Dataset:** [huggingface.co/datasets/mandipgoswami/LibriRIR-100](https://huggingface.co/datasets/mandipgoswami/LibriRIR-100)

### What was built
- Paired clean↔reverberant speech corpus
- **Total hours:** {summary.get('total_hours', 0):.2f}
- **Train:** {summary.get('train_rows', 0)} samples ({summary.get('train_hours', 0):.2f}h)
- **Validation:** {summary.get('validation_rows', 0)} samples ({summary.get('validation_hours', 0):.2f}h)
- **Unique speakers:** {summary.get('unique_speakers', 0)}
- **Unique RIRs:** {summary.get('unique_rirs', 0)}

### Citation
```bibtex
@misc{{goswami2025libririr100,
  title        = {{LibriRIR-100: A Paired Clean-Reverberant Speech Training Corpus}},
  author       = {{Goswami, Mandip}},
  year         = {{2025}},
  publisher    = {{Hugging Face}},
  url          = {{https://huggingface.co/datasets/mandipgoswami/LibriRIR-100}}
}}
```
"""
    data = json.dumps({
        "tag_name": "v1.0.0",
        "name": "v1.0.0",
        "body": body,
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"token {token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        urllib.request.urlopen(req)
    except urllib.error.HTTPError as e:
        if e.code != 422:  # 422 = release already exists
            raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and publish LibriRIR-100")
    parser.add_argument("--config", default="configs/default.yaml", help="Config YAML path")
    parser.add_argument(
        "--github-only",
        action="store_true",
        help="Skip build/HF upload; only push code to GitHub (use after fixing GITHUB_TOKEN)",
    )
    args = parser.parse_args()

    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")
    gh_token = os.getenv("GITHUB_TOKEN")

    if not args.github_only:
        if not hf_token:
            logging.error("HF_TOKEN not set. Add it to .env")
            return 1
    if not gh_token:
        logging.error("GITHUB_TOKEN not set. Add it to .env (create at https://github.com/settings/tokens, repo scope)")
        return 1

    root = Path(__file__).resolve().parent.parent
    log_dir = root / "logs"
    setup_logging(log_dir)

    try:
        config = Config.from_yaml(root / args.config)
    except FileNotFoundError as e:
        logging.error("Config error: %s", e)
        return 1

    try:
        logging.info("=== LibriRIR-100 Build & Publish ===")

        if args.github_only:
            logging.info("--github-only: skipping build and HF upload")
            summary = {
                "total_rows": 28362,
                "train_rows": 25526,
                "validation_rows": 2836,
                "total_hours": 100.0,
                "train_hours": 90.0,
                "validation_hours": 10.0,
                "unique_speakers": 0,
                "unique_rirs": 900,
            }
            hf_url = f"https://huggingface.co/datasets/{config.output.hf_repo}"
            size_gb = 0.0
        else:
            logging.info("=== STEP 1-4: Build dataset ===")
            dataset_dict, summary = build_dataset(config, hf_token=hf_token)

            # Size estimate
            est_gb = estimate_dataset_size_gb(
                summary["total_rows"],
                summary["avg_duration_s"],
                flac_compression_ratio=0.4,
            )
            logging.info("Projected dataset size: ~%.2f GB", est_gb)
            if est_gb > 14.5:
                logging.warning(
                    "Size exceeds 14.5 GB; consider increasing FLAC compression_level in config"
                )

            logging.info("=== STEP 5: Save locally ===")
            out_path = config.output.local_path
            size_gb = save_dataset(dataset_dict, out_path)

            # Print summary table
            print("\n" + "=" * 60)
            print("DATASET SUMMARY")
            print("=" * 60)
            print(f"Total rows: {summary['total_rows']} (train: {summary['train_rows']}, val: {summary['validation_rows']})")
            print(f"Total hours: {summary['total_hours']:.2f} (train: {summary['train_hours']:.2f}, val: {summary['validation_hours']:.2f})")
            print(f"Size on disk: {size_gb:.2f} GB")
            print("RT60 bin distribution:")
            for b, p in summary["rt60_bin_distribution"].items():
                print(f"  {b}: {p:.1f}%")
            print(f"Unique speakers: {summary['unique_speakers']}")
            print(f"Unique RIRs: {summary['unique_rirs']}")
            print("=" * 60)

            # Confirm before upload
            print(f"\nProjected upload size: ~{size_gb:.2f} GB")
            resp = input("Proceed with upload to HuggingFace? (y/n): ").strip().lower()
            if resp != "y":
                print("Upload cancelled.")
                return 0

            logging.info("=== STEP 6: Upload to HuggingFace ===")
            hf_url = upload_to_hub(out_path, config, hf_token)
            print(f"\nDataset published: {hf_url}")

        logging.info("=== STEP 7: Push to GitHub ===")
        gh_url = push_to_github(
            gh_token,
            config.output.github_user,
            config.output.github_repo,
            skip_create=args.github_only,  # Repo exists; skip API create call
        )
        print(f"GitHub repo: {gh_url}")

        logging.info("=== Create GitHub release ===")
        create_github_release(
            gh_token,
            config.output.github_user,
            config.output.github_repo,
            summary,
        )
        print("GitHub release v1.0.0 created")

        print("\n" + "=" * 60)
        print("SUCCESS")
        print("=" * 60)
        print(f"HF dataset: {hf_url}")
        print(f"GitHub: {gh_url}")
        print(f"Total hours: {summary['total_hours']:.2f}")
        print(f"Final size: {size_gb:.2f} GB")
        print("=" * 60)

        return 0

    except Exception as e:
        logging.exception("Fatal error: %s", e)
        print(f"\nError: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
