# KoASR

**100% Commercial-Safe (`Apache-2.0`) Korean & Multilingual Speech Recognition** — Full training, relabeling, anti-loop GRPO, script-aware merging, 10ms alignment distillation, GGUF export, evaluation harness, and arXiv technical report for **[`minpeter/koasr-nano-450m`](https://huggingface.co/minpeter/koasr-nano-450m)** (`V4.0`).

- **PyTorch / Transformers Weights (`Apache-2.0`)**: [`minpeter/koasr-nano-450m`](https://huggingface.co/minpeter/koasr-nano-450m) (`v4.0` on `main`; legacy V3.5 archived under tag/branch [`v3.5`](https://huggingface.co/minpeter/koasr-nano-450m/tree/v3.5))
- **On-Device C++ / `transcribe.cpp` / `hex` GGUF (`Q8_0` 503 MiB & `BF16` 898 MiB)**: [`minpeter/koasr-nano-450m-gguf`](https://huggingface.co/minpeter/koasr-nano-450m-gguf) (`v4.0`)
- **Hugging Face Collection**: [KoASR — Commercial-Safe Korean ASR Suite](https://huggingface.co/collections/minpeter/koasr-commercial-safe-korean-asr-suite-6b1130d82680527dad7389bd)
- **Private Training Bundle & Audit Archive**: `minpeter/koasr-vnext-data-private` *(private HF dataset repository)*

---

## Highlights (V4.0)

- **100% Commercial-Safe & Zero-Leakage**: Trained on `93,094` decontaminated utterances (`241.12h`, `Apache-2.0` / `CC-BY` / `CC0` / Public Domain) with **`0%` AI Hub**, **`0%` Google SVQ**, **`0%` `CC-BY-NC`/`SA`**, and **`0%` closed third-party APIs**. Full per-source provenance is documented in [`docs/DATA_ATTRIBUTION.md`](./docs/DATA_ATTRIBUTION.md).
- **#1 Overall on Spontaneous Korean Disfluency Cleanup (`Gate 6B`, `N = 481` human-annotated clips)**: **`11.78%` Clean Content KoCER (`71.04%` filler/stutter removal, `98.63%` 1:1 word-LCS cleanliness)** — outperforming 4× larger 1.7B–2.0B models (`TeamUNIVA-Qwen3-1.7B-KO` `12.00%`, `Cohere-Transcribe-2.0` `12.38%`, `Qwen3-ASR-1.7B` `12.80%`) with `0%` AI Hub training data.
- **Native Dual-Mode Prompt Control (`suppress_tokens = null`)**:
  - `<|clean|>` vs. `<|verbatim|>` (zero-shot `KsponSpeech`: `10.54%` / `9.65%` KoCER in verbatim mode)
  - `<|pnc|>` vs. `<|nopnc|>` (`0.0000%` punctuation leakage on `TeamUNIVA 16k`)
  - **`0 / 290 (0.0%)` silence hallucinations** and **`0` pure-Hanzi CJK leaks** natively without post-hoc token suppression.
- **Zero-Shot Noise, Unseen Names & Multilingual Non-Regression**:
  - **True Zero-Shot `Google SVQ-6520`**: **`4.78%` CER** (vs. Base `6.04%`, `TeamUNIVA-1.7B-KO` `5.02%`)
  - **Unseen Korean Personal Names (`Gate 5B`, 240 clips)**: **`69.58%`** exact recall (vs. Base `54.17%`, 2.0B Teacher `61.67%`)
  - **Open ASR Leaderboard `ESB` (`82,185` English utterances, `bf16`)**: **`6.85%` Macro-Avg WER** (`LibriSpeech clean/other` `2.24% / 4.29%`, `SPGISpeech` `2.67%`, `TED-LIUM` `3.77%`)
  - **6-Language `FLEURS`**: `ko 4.28%` · `en 4.69%` · `ja 4.98%` · `zh 10.94%` · `de 11.64%` · `fr 13.63%`.
- **Repaired 10ms Forced Alignment & Compact GGUF**:
  - Stage 4 post-merge `FP32` alignment distillation repairs corrupted Base CTC Row `8834` (L2 norm `505.85 → 120.57`) with `0.000%` transcription drift.
  - `koasr-nano-450m-v4-Q8_0.gguf` (`503.35 MiB`, `505.01 MiB` peak RSS) is **`5.1×` smaller on disk**, **`8.6×` lower peak RAM**, and **`1.53×` faster on 4-thread CPU** than `qwen3_asr_1.7b_ko-LiteRT` (`INT8`).

---

## Quickstart

### Python (`transformers`)

```bash
pip install "git+https://github.com/huggingface/transformers" soundfile librosa torch
```

```python
import librosa, soundfile as sf, torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

model_id = "minpeter/koasr-nano-450m"
device = "cuda:0" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if (device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float32

processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype).to(device).eval()

wav, sr = sf.read("sample_ko.wav", dtype="float32")
if wav.ndim > 1:
    wav = wav.mean(axis=1)
if sr != 16000:
    wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)

inputs = processor.apply_transcription_request(
    audio=wav,
    language="ko",               # "ko", "en", "ja", "zh", or None for Auto-LID
    transcript_mode="clean",     # "clean" or "verbatim"
    audio_kwargs={"sampling_rate": 16000},
)
inputs.pop("audio_chunk_index", None)
prompt_len = inputs["decoder_input_ids"].shape[1]
inputs = {k: v.to(device, dtype=dtype if torch.is_floating_point(v) else v.dtype) for k, v in inputs.items()}

with torch.inference_mode():
    seqs = model.generate(**inputs, max_new_tokens=256, do_sample=False)
print(processor.tokenizer.batch_decode(seqs[:, prompt_len:], skip_special_tokens=True)[0].strip())
```

### C++ (`transcribe.cpp` / `hex`)

Download [`koasr-nano-450m-v4-Q8_0.gguf`](https://huggingface.co/minpeter/koasr-nano-450m-gguf):

```bash
transcribe-cli -m koasr-nano-450m-v4-Q8_0.gguf -f sample_ko.wav -l ko --style clean --timestamps word
```

---

## Repository Layout

```text
koasr/
├── LICENSE                                       # Apache-2.0 License
├── Makefile                                      # make figures | make pdf | make arxiv | make clean
├── README.md
├── docs/
│   ├── DATA_ATTRIBUTION.md                       # Per-source commercial-safe license & attribution manifest
│   └── V4_MASTER_PLAN.md                         # Executable V4 training, ablation & evaluation spec
├── scripts/
│   ├── 01_build_v4_master_pool_and_dev_split.py  # Fail-closed license allowlist, 2× ZeroLeakageBlocker & disjoint Dev split
│   ├── 02b_build_v4_synth_and_longform.py        # Apache-2.0 Qwen3-TTS names + commercial-safe MUSAN long-form builder
│   ├── 03_relabel_and_clean_pairs_v4.py          # Self-hosted 3+1 open STT + Qwen3-14B-AWQ deletion-only <|clean|> synthesis
│   ├── 04_train_s1_s2_v4.py                      # Stages 1 & 2 online 2.0B KD, window-norm loss, BN eval_lock, 4-tier LLRD
│   ├── 05_train_s3_grpo_v4.py                    # Stage 3 True Detached Group-Standardized Anti-Loop GRPO (+ A5 matched_sft)
│   ├── 06_merge_and_stage4_align_v4.py           # Phase 4 8-candidate script-aware merge (+ M0) & Stage 4 FP32 10ms alignment
│   ├── 06b_run_phase3_ablations_v4.py            # Controlled matched-budget leave-one-out ablation orchestrator (V4_matched, A0–A5, M0)
│   ├── 07_eval_v4_full_suite.py                  # Unified ESB, FLEURS 6-lang, Korean Core, KsponSpeech, Gate 6B & custom gates harness
│   ├── 08_compute_v4_paper_stats_and_audit.py    # Clustered bootstrap 95% CIs, paired MAPSSWE & Holm-Bonferroni FWER audit
│   ├── 09_dump_verified_v4_facts.py              # Deterministic cross-model benchmark table aggregator
│   ├── export_v4_gguf.py                         # Non-invasive transcribe.cpp BF16 & Q8_0 GGUF converter (F32-pinned ts.*)
│   └── test_v4_unit_checks.py                    # CPU PyTorch unit tests (grad equivalence, masks, GRPO EOS, 0.0 Stage-4 drift)
└── paper/
    ├── main.tex                                  # arXiv Technical Report LaTeX source
    ├── main.bbl                                  # Pre-built bibliography for arXiv AutoTeX
    ├── references.bib                            # Verified BibTeX references
    ├── KoASR_Nano_450M_arXiv_Draft.pdf           # Compiled arXiv preprint draft
    ├── koasr_nano_450m_arxiv_source.tar.gz       # Clean arXiv AutoTeX submission tarball
    ├── figures/                                  # Publication-grade vector figures (.pdf + .png)
    ├── scripts/make_figures.py                   # Reproducible Matplotlib figure generator
    └── ref/                                      # Verified ground-truth facts, config, eval JSON
```

---

## Reproducing Unit Checks & Paper Build

```bash
# Run CPU PyTorch structural-invariant unit tests (8/8 checks)
python3 scripts/test_v4_unit_checks.py

# Regenerate figures, compile arXiv PDF, and build AutoTeX tarball
make figures
make pdf
make arxiv
```

## License

All code, scripts, paper sources, and model weights are released under the **Apache License 2.0** (`LICENSE`). See [`docs/DATA_ATTRIBUTION.md`](./docs/DATA_ATTRIBUTION.md) for individual open dataset attributions.
