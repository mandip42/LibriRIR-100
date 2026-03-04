# LibriRIR-100

A production-ready pipeline that creates and publishes the **LibriRIR-100** dataset — a paired clean↔reverberant speech training corpus with exactly 100 hours of speech.

## What is LibriRIR-100?

LibriRIR-100 is a large-scale paired clean↔reverberant speech training corpus. Each utterance from LibriSpeech train-clean-100 is convolved with a room impulse response (RIR) from [RIR-Mega](https://huggingface.co/datasets/mandipgoswami/rirmega), stratified across four RT60 reverberation conditions (short, medium, long, very_long). The "100" in LibriRIR-100 is a deliberate design choice meaning **exactly 100 hours of speech** — defined by cumulative duration, not utterance count.

**Dataset:** [huggingface.co/datasets/mandipgoswami/LibriRIR-100](https://huggingface.co/datasets/mandipgoswami/LibriRIR-100)

## Quickstart

```python
from datasets import load_dataset

ds = load_dataset("mandipgoswami/LibriRIR-100")
sample = ds["train"][0]
# sample["audio_clean"], sample["audio_reverb"], sample["text"], sample["RT60_T30_s"]
```

## Installation

```bash
git clone https://github.com/mandip42/LibriRIR-100.git
cd LibriRIR-100
pip install -e .
```

## Configuration

Copy `.env.example` to `.env` and set your tokens:

```
HF_TOKEN=your_huggingface_token
GITHUB_TOKEN=your_github_token
```

Edit `configs/default.yaml` to customize:

| Section | Key | Description |
|---------|-----|-------------|
| speech | target_hours | Target duration (default: 100) |
| speech | target_sample_rate | Output sample rate (default: 16000) |
| rir | min_qc_grade | Minimum RIR QC grade: A, B, or C |
| convolution | workers | Parallel workers (null = CPU count - 1) |
| convolution | flac_compression_level | FLAC compression (default: 8) |
| splits | validation_fraction | Validation split ratio (default: 0.10) |

## Reproduction

### Sanity check (under 3 minutes)

Runs the pipeline on 10 utterances and 10 RIRs, saves locally only:

```bash
python scripts/sanity_check.py
```

### Full build and publish

```bash
python scripts/build_and_publish.py --config configs/default.yaml
```

This will:

1. Download LibriSpeech train-clean-100 (streaming) until 100h
2. Download RIR-Mega and filter by QC grade
3. Assign RIRs (25% per RT60 bin, round-robin)
4. Convolve in parallel
5. Build HuggingFace DatasetDict (90% train, 10% val, stratified)
6. Save to `./output/hf_dataset`
7. Prompt for upload confirmation
8. Upload to HuggingFace
9. Push code to GitHub and create release v1.0.0

## How "100" is defined

The target is **exactly 100 hours** of paired audio. The pipeline:

- Streams LibriSpeech utterances one at a time
- Accumulates duration in seconds
- **Stops when cumulative duration ≥ 360,000 seconds** (100 hours)
- Does **not** use a fixed utterance count

This ensures "100" always means 100 hours regardless of utterance length distribution.

## Extending to LibriRIR-460

To build a 360h or 460h variant:

1. Change `configs/default.yaml`:
   - `speech.split`: `train.360` (for 360h) or use `train` with `train.500` for 500h
   - `speech.target_hours`: `360.0` or `500.0`
2. Run `build_and_publish.py` as usual.

## Project structure

```
LibriRIR-100/
├── README.md
├── .env.example
├── .gitignore
├── pyproject.toml
├── configs/default.yaml
├── libririr/
│   ├── download.py      # LibriSpeech + RIR-Mega
│   ├── convolve.py      # RIR assignment + convolution
│   ├── build_dataset.py # HF DatasetDict
│   ├── upload.py        # HuggingFace upload + card
│   └── utils.py         # Config, helpers
├── scripts/
│   ├── build_and_publish.py
│   └── sanity_check.py
└── tests/
    └── test_convolve.py
```

## Tests

```bash
pytest tests/ -v
```

## License

- **Pipeline:** MIT
- **Dataset:** CC BY-NC 4.0 (derived from LibriSpeech CC BY 4.0 and RIR-Mega CC BY-NC 4.0)

## Citation

```bibtex
@misc{goswami2025libririr100,
  title        = {LibriRIR-100: A Paired Clean-Reverberant Speech Training Corpus},
  author       = {Goswami, Mandip},
  year         = {2025},
  publisher    = {Hugging Face},
  url          = {https://huggingface.co/datasets/mandipgoswami/LibriRIR-100}
}
```
