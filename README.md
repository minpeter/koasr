# KoASR

**100% Commercial-Safe (`Apache-2.0`) Korean & Multilingual On-Device Speech Recognition Archive** — Training pipelines, anti-loop GRPO, `<|startofcontext|>` hotword biasing, synthetic KO–EN code-switching prompt data, GGUF export, and verified cross-model benchmarks for **`KoASR-Nano-450M` (`v5.1.3`)** and **`KoASR-Pico-300M` (`v5.1.3`)**.

![KoASR V5.1.3 Commercial-Safe Pareto Frontier](./assets/benchmark_v513_pareto.png)

## Released Models (`Apache-2.0`)

| Model | Params / Arch | PyTorch (`transformers`) | On-Device GGUF (`transcribe.cpp` / `hex`) | Recommended Use |
| :--- | :--- | :--- | :--- | :--- |
| **`KoASR-Nano-450M` (`v5.1.3`)** | `456M` (`24L/4L` + 10ms align) | [`minpeter/koasr-nano-450m`](https://huggingface.co/minpeter/koasr-nano-450m) *(legacy tags: `v4.0`, `v3.5`)* | [`minpeter/koasr-nano-450m-gguf`](https://huggingface.co/minpeter/koasr-nano-450m-gguf) (`Q8_0` `503 MiB`, `BF16` `898 MiB`) | **Default daily driver** — best KO–EN code-switching, multilingual (`6`-lang), clean dictation & hotwords |
| **`KoASR-Pico-300M` (`v5.1.3`)** | `308M` (`14L/4L` + 10ms align) | [`minpeter/koasr-pico-300m`](https://huggingface.co/minpeter/koasr-pico-300m) | [`minpeter/koasr-pico-300m-gguf`](https://huggingface.co/minpeter/koasr-pico-300m-gguf) (`Q8_0` `353 MiB`, `Q5_K_M` `264 MiB`, `BF16` `616 MiB`) | **Ultra-light / low-latency** — `~1.6×` faster CPU/iGPU inference & `~429 MiB` RSS |

- **Hugging Face Collection**: [KoASR — Commercial-Safe Korean ASR Suite](https://huggingface.co/collections/minpeter/koasr-commercial-safe-korean-asr-suite-6b1130d82680527dad7389bd)
- **Full Benchmark Report & Interactive Pareto Explorer**: [`docs/V5_BENCHMARKS.md`](./docs/V5_BENCHMARKS.md) · [`docs/koasr_pareto_explorer.html`](./docs/koasr_pareto_explorer.html) · [`benchmarks/`](./benchmarks/)

---

## Highlights (`v5.1.3`)

- **100% Commercial-Safe & Zero-Leakage**: `0%` AI Hub, `0%` Google SVQ, `0%` `CC-BY-NC`/`SA`, and `0%` proprietary APIs in training data. Full per-source provenance is documented in [`docs/DATA_ATTRIBUTION.md`](./docs/DATA_ATTRIBUTION.md).
- **Best-in-Class Korean–English Code-Switching (`HiKE 1,121`)**: `KoASR-Nano-450M (v5.1.3)` reaches **`16.26%` CER**, beating 4.4× larger `Cohere-Transcribe-2.0` (`17.61%`), `TeamUNIVA 1.7B-ko*` (`24.05%`), `Qwen3-ASR-1.7B` (`28.59%`), and `Kanana-2-o-1.3b*` (`32.80%`).
- **Native `<|startofcontext|>` Hotword Prompting**: Lifts unseen Korean personal-name recall (`Gate 5B 240`) from **`69.2% → 90.0%`** (and **`80.0% → 91.7%`** on C++ `transcribe-cli --vocabulary`) with `1.0–1.7%` false-trigger rate.
- **Native Clean/Verbatim Control & Silence Safety (`suppress_tokens = null`)**:
  - **`0 / 290 (0.0%)`** silence hallucinations under both dithered and exact zero-mel inputs, and **`0 / 481`** decode loops on `Gate 6B` (`74.2%` filler/stutter removal).
  - **6-Language `FLEURS` Mean**: **`5.77%`** (`ko 4.33%` · `en 4.64%` · `ja 4.69%` · `de 5.07%` · `fr 5.42%` · `zh 10.49%`).
- **Repaired 10ms Word Timestamps**: Stage 4 post-merge `FP32` alignment distillation (`33/33` `F32`-pinned tensors in every GGUF) with `0.0` drift on transcription weights.

---

## Quickstart

### On-Device C++ (`transcribe.cpp` / `hex`)

Download [`koasr-nano-450m-v5.1.3-Q8_0.gguf`](https://huggingface.co/minpeter/koasr-nano-450m-gguf) (`503 MiB`) or [`koasr-pico-300m-v5.1.3-Q8_0.gguf`](https://huggingface.co/minpeter/koasr-pico-300m-gguf) (`353 MiB`):

```bash
# Auto language detection + native clean dictation style + 10ms word timestamps
transcribe-cli -m koasr-nano-450m-v5.1.3-Q8_0.gguf \
  --style clean --timestamps word sample_ko_en.wav

# With native <|startofcontext|> vocabulary biasing (transcribe.cpp PR #8)
transcribe-cli -m koasr-nano-450m-v5.1.3-Q8_0.gguf \
  --style clean --vocabulary "OpenCode,transcribe.cpp,KoASR" sample_ko_en.wav
```

> **Using with [Hex](https://github.com/anomalyco/hex)**: Import `koasr-nano-450m-v5.1.3-Q8_0.gguf` via `hex model import <path> --name "KoASR-Nano-450M (v5.1.3)"`, select **`Auto`** language (for seamless Korean/English switching), and enable `Labs › Clean transcript for Cohere 2`. On Vulkan Linux/Windows laptops, `Q8_0` is the speed/accuracy sweet spot.

### Python (`transformers`)

```bash
pip install "git+https://github.com/huggingface/transformers" soundfile librosa torch
```

```python
import librosa, soundfile as sf, torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

model_id = "minpeter/koasr-nano-450m"  # or "minpeter/koasr-pico-300m"
device = "cuda:0" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if (device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float32

processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype).to(device).eval()

wav, sr = sf.read("sample_ko_en.wav", dtype="float32")
if wav.ndim > 1:
    wav = wav.mean(axis=1)
if sr != 16000:
    wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)

inputs = processor.apply_transcription_request(
    audio=wav,
    language=None,               # None for Auto-LID, or "ko", "en", "ja", "zh", "de", "fr", ...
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

---

## Upstream Ecosystem Contributions

Work from this project also contributed directly to the on-device `cohere_v2` ecosystem:

- [`anomalyco/transcribe.cpp#8`](https://github.com/anomalyco/transcribe.cpp/pull/8): Native `<|startofcontext|>` vocabulary prompting (`--vocabulary` / `RunOptions::vocabulary`) for `cohere_v2`.
- [`anomalyco/transcribe.cpp#9`](https://github.com/anomalyco/transcribe.cpp/pull/9): Resolve `AUTO` `kv_type` to `F16` KV cache on GPU backends and quantized presets for `cohere_v2` (preserving CPU unquantized `F32` parity).
- [`anomalyco/hex#3991`](https://github.com/anomalyco/hex/issues/3991): Native `<|clean|>` transcript mode & optional background verbatim diff for Cohere Transcribe 2.
- [`anomalyco/hex#3992`](https://github.com/anomalyco/hex/issues/3992): Wiring Hex's Vocabulary sheet into `cohere_v2`'s native `<|startofcontext|>` decoder slot.

---

## Repository Archive Map

```text
koasr/
├── LICENSE                                                  # Apache-2.0 License
├── README.md
├── assets/
│   └── benchmark_v513_pareto.png                            # V5.1.3 Commercial-Safe Pareto chart
├── benchmarks/
│   ├── koasr_nano_450m_v513_eval.json                       # Verified Nano V5.1.3 BF16 + Q8_0 GGUF metrics
│   ├── koasr_nano_450m_v513_config.json                     # Nano 24L/4L architecture config
│   ├── koasr_nano_450m_v513_stage4_alignment.json           # Stage 4 FP32 alignment audit (0.0 non-align diff)
│   ├── koasr_pico_300m_v513_eval.json                       # Verified Pico V5.1.3 BF16 + Q8_0/Q5_K_M metrics
│   ├── koasr_pico_300m_v513_config.json                     # Pico 14L/4L pruned architecture config
│   ├── koasr_pico_300m_v513_stage4_alignment.json           # Stage 4 FP32 alignment audit
│   ├── kanana2o_1p3b_eval.json                              # Cross-family Kanana-2-o-1.3b* baseline report
│   └── release_manifest_v513.json                           # SHA-256 & byte-size manifest for all 4 HF repos
├── data/
│   ├── README.md                                            # Schema & synthesis guide
│   └── v5_ko_en_codeswitch_hotword_scripts_7937.jsonl       # 7,937 Apache-2.0 KO–EN CS & hotword prompt scripts
├── docs/
│   ├── DATA_ATTRIBUTION.md                                  # Fail-closed V5.1.3 commercial-safe source & license manifest
│   ├── V5_BENCHMARKS.md                                     # Complete V5.1.3 architecture & benchmark archive
│   ├── V4_MASTER_PLAN.md                                    # Legacy V4 training & ablation spec
│   └── koasr_pareto_explorer.html                           # Self-contained interactive Pareto frontier explorer
└── scripts/
    ├── v5/                                                  # V5.1.3 trainers, Apache-2.0 TTS synthesis, eval, GGUF export & HF release
    │   ├── 01_prepare_v51_clean_itn_manifests.py
    │   ├── 02a_tpu_harvest_emilia_ccby.py
    │   ├── 02b_tpu_relabel_emilia_cohere2b.py
    │   ├── 02e_curate_v5_emilia_manifest.py
    │   ├── 04_train_v51_s1_s2.py
    │   ├── 05_train_v5_opd_grpo.py
    │   ├── 06_eval_v5_hotwords_and_panel.py
    │   ├── 07_export_v5_gguf_and_pareto.py
    │   ├── 08_eval_v5_gguf_full_suite.py
    │   ├── 12_train_v512_pub_lineup_gpu.py
    │   ├── 13_bench_v512_lineup_pareto_and_vocab.py
    │   ├── 14_eval_kanana2o_full_suite.py
    │   ├── 15_synth_v513_apache_cs_tts_gpu.py
    │   ├── 16_train_v513_pub_hikesweep_a100.py
    │   ├── 18_finalize_v513_nano_pub_soup_a100.py
    │   ├── 19_train_v513_pico_a100.py
    │   ├── 20_publish_v513_hf_release.py
    │   └── export_v5_gguf.py
    ├── 01_build_v4_master_pool_and_dev_split.py             # Legacy V4.0 training, ablation & eval scripts
    ├── ...
    └── test_v4_unit_checks.py                               # CPU PyTorch structural-invariant unit tests
```

## License

All code, training/evaluation scripts, synthetic prompt data, documentation, and released model weights are licensed under the **Apache License 2.0** (`LICENSE`). See [`docs/DATA_ATTRIBUTION.md`](./docs/DATA_ATTRIBUTION.md) for individual upstream dataset attributions.
