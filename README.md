# GATE: Gap-Aligned Commits for Streaming Whisper without Model Internals

Code, configurations and run logs for the paper

> Ajay Panthagani. *GATE: Gap-Aligned Commits for Streaming Whisper without
> Model Internals.* Preprint, 2026. ([paper/main.pdf](paper/main.pdf); arXiv
> link to follow.)

Whisper is made to stream by re-decoding a growing audio buffer and deciding
which words to commit. **GATE** (Gap-Aligned decoding with confidence-gated Edge
commits) is a training-free commit policy that needs only the word timestamps
and probabilities of a standard transcribe call, so it runs on fast inference
engines such as faster-whisper/CTranslate2. It decodes at short inter-word gaps
found by an energy detector and commits confident words before the gap after
one decode.

The repository is also a benchmark: a simulated real-time clock that charges
the *measured* recogniser time, so word latency includes buffering, queueing
and compute, plus paired speaker-bootstrap statistics.

## Main results (from the paper)

Whisper small.en, GTX 1650 Ti (4 GB), LibriSpeech test-clean as 213 long-form
streams (5.4 h). Latency is the mean over words, including compute; load is
recogniser seconds per audio second.

| policy (faster-whisper) | WER % | latency s | load |
|---|---|---|---|
| Offline (whole stream) | 2.95 | 57.7 | 0.05 |
| LocalAgreement, 2 s | 2.81 | 4.30 | 0.38 |
| LocalAgreement, 1 s | 2.88 | 2.71 | 0.64 |
| **GATE** | 2.98 | 2.28 | **0.25** |

- GATE's WER is not significantly different from LocalAgreement 1 s, at 0.44 s
  lower latency and 62% less compute.
- Against SimulStreaming (attention-based, PyTorch), on the same engine GATE is
  not significantly more accurate and is slower: where cross-attention is
  available, SimulStreaming is the better policy.
- On AMI meetings GATE is faster than LocalAgreement 2 s at lower compute and
  similar WER, but slower than LocalAgreement 1 s. Its gap cue survives
  simulated reverberation but degrades in stationary noise.

See the paper for confidence intervals, ablations and limitations.

## What is where

```
src/sasr/            the package
  policies.py        GATE and the baselines (LocalAgreement, Edge+pause, fixed, VAD, ablations)
  simulator.py       real-time clock, measured/modelled compute, queueing
  vad.py             streaming energy gap detector used by GATE (NumPy, from scratch)
  dsp.py             framing, STFT, mel filterbank, frame energy (NumPy, from scratch)
  asr.py             faster-whisper, openai-whisper and SimulStreaming backends
  metrics.py         Whisper normalisation, alignment, WER, per-word latency
  data.py            LibriSpeech download, reference word timings, long-form streams
  ami.py             AMI meeting windows (Mix-Headset, single distant mic, headsets)
  run.py             TOML-driven runs -> results/<name>/runs.jsonl + summary.csv
configs/             one TOML per run (see the table below)
scripts/             paper statistics (*_numbers.py), profiling, arXiv packaging
scripts/explore/     development experiments (gap-window tests, noise test, error analyses)
results/             run logs of every run reported in the paper (runs.jsonl per stream x policy)
paper/               LaTeX source and PDF
PLAN.md              research log: protocols and predictions written before each run, deviations, fixes
tests/               pytest suite (runs in seconds, no models needed)
```

## Setup

With [uv](https://docs.astral.sh/uv/) and Python 3.12:

```powershell
uv sync --extra asr --extra norm --extra plot     # add --extra cuda on Windows without a CUDA toolkit
uv run pytest
uv run sasr-run configs/demo.toml                 # synthetic audio + oracle recogniser, no downloads
```

Versions used for the paper: faster-whisper 1.2.1, CTranslate2 4.9.2 (pinned in
`uv.lock`). On GPUs without tensor cores (GTX 16xx) use
`compute_type = "int8_float32"`, as the configs do.

**PyTorch environment** (only for the second-engine comparison, Table 3), kept
separate so the faster-whisper environment is untouched:

```powershell
uv venv .venv-torch --python 3.12
uv pip install --python .venv-torch torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv-torch openai-whisper==20250625 librosa whisper-normalizer -e .
git clone https://github.com/ufal/SimulStreaming third_party/SimulStreaming
git -C third_party/SimulStreaming checkout 077ea37
```

The Whisper `small.en.pt` weights are downloaded to `models/whisper/` on first
use; SimulStreaming's Silero VAD is fetched through `torch.hub`.

## Data

**LibriSpeech** (CC BY 4.0, [openslr.org/12](https://www.openslr.org/12)):

```powershell
uv run sasr-data download test-clean
uv run sasr-data download dev-clean
uv run sasr-data pseudo-align --split test-clean --model large-v3-turbo
uv run sasr-data pseudo-align --split dev-clean --model large-v3-turbo
```

Reference word times come from Whisper large-v3-turbo transferred to the
reference words (the paper's Limitations discuss the bias); MFA alignments can be
imported with `sasr-data import-alignments` instead.

**AMI meeting corpus** (CC BY 4.0, [groups.inf.ed.ac.uk/ami](https://groups.inf.ed.ac.uk/ami/corpus/)),
test partition (16 meetings):

```sh
cd data/ami
curl -LO https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip
unzip ami_public_manual_1.6.2.zip -d annotations
sh download.sh        # headsets and Array1-01 (about 4 GB)
sh download_mix.sh    # Mix-Headset (1.04 GB)
```

## Reproducing the paper

Every run appends to `results/<name>/runs.jsonl` and resumes if interrupted.
Measured compute makes runs non-deterministic (re-runs changed WER by up to 0.1
points), so expect small differences; run nothing else on the machine.

| paper | run (`uv run sasr-run <config>`) | numbers |
|---|---|---|
| Table 1-2, main test-clean | `configs/final_test.toml` | `scripts/paper_numbers.py` |
| Table 1-2, ablations | `configs/ablation_test.toml` | `scripts/ablation_numbers.py`, `scripts/holm_family.py` |
| Tuning on dev-clean | `configs/dev_tune.toml` | `PLAN.md` |
| Table 3, PyTorch | `configs/torch_final_policies.toml`, `torch_final_gate_greedy.toml`, `torch_final_simul_beam1_fix.toml` (run with `.venv-torch/Scripts/sasr-run`) | `scripts/simul_numbers.py` |
| Table 4, AMI | `configs/ami_mix.toml`, `ami_sdm.toml`, `ami_ihm.toml` | `scripts/ami_numbers.py` |
| Gap-window test (Section 4) | - | `scripts/explore/gap_cut_online.py` |
| Noise and reverberation (Section 8) | - | `scripts/explore/gap_cut_noise.py` |
| Paired-word latency, gap-metric variants | - | `scripts/review_checks.py` |
| Gap-detector CPU cost | - | `scripts/detector_cost.py` |

`configs/pilot*.toml`, `edge.toml`, `gap*.toml`, `pause*.toml` and
`control.toml` are the development runs on 20 test-clean streams, kept for the
record (the paper reports the 193 held-out streams separately). `PLAN.md`
records when each protocol was written relative to its run, every deviation,
and the bugs found and fixed along the way.

The paper builds with [tectonic](https://tectonic-typesetting.github.io)
(`tectonic -X compile paper/main.tex`) or on Overleaf;
`scripts/make_arxiv.py` builds the arXiv source package.

## Citation

```bibtex
@misc{panthagani2026gate,
  author = {Panthagani, Ajay},
  title  = {{GATE}: Gap-Aligned Commits for Streaming {Whisper} without Model Internals},
  year   = {2026},
  note   = {Preprint}
}
```

## License

Code: MIT (see [LICENSE](LICENSE)). The run logs in `results/` contain
transcripts derived from LibriSpeech and the AMI Meeting Corpus, both CC BY 4.0;
SimulStreaming is not included and keeps its own license.
