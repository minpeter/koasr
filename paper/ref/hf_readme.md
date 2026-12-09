---
language:
- ko
- en
license: apache-2.0
base_model: CohereLabs/cohere-transcribe-2.0-nano
pipeline_tag: automatic-speech-recognition
library_name: transformers
tags:
- automatic-speech-recognition
- korean
- code-switching
- voice-dictation
- commercial-safe
- cohere-transcribe
---

![KoASR-Nano-450M Release Banner](./assets/banner.png)

# KoASR-Nano-450M (`minpeter/koasr-nano-450m`)

Part of the **[KoASR Commercial-Safe Korean ASR Suite](https://huggingface.co/collections/minpeter/koasr-commercial-safe-korean-asr-suite)** (`Apache-2.0`, `0% AI Hub`, `0% CC-BY-NC`, `0% benchmark leakage`).

**`minpeter/koasr-nano-450m`** is a **450M-parameter**, **100% commercial-safe (`Apache-2.0`)** Korean & Korean-English Code-Switching ASR model fine-tuned and distilled from [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) using [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (`2.0B`, `Apache-2.0`) Online Top-64 Logit + 1024-D Projector Cosine Distillation, Multi-Temperature On-Policy `GRPO-MWER`, and 4-Way Asymmetric Script-Aware Merging.

- **Sub-1B Open-Weights SOTA on Real Dictation & General Korean**: Ranks **#1** among same-class sub-1B public models (`244M – 809M`) on **Gold 16k (`2.788%`)**, **Gold 8kHz (`3.192%`)**, **Real User AirPods-44 (`9.063%`)**, **ThinkPad X1C Built-In Mic KO-CS (`6.380%`)**, **HiKE Korean-English Code-Switching (`16.422%`)**, and **Real Personal Names Zero-Hint (`75.68%`)**.
- **13 / 13 Zero-Regression Clean Sweep**: Improves or matches `CohereLabs/cohere-transcribe-2.0-nano` across **every single evaluated gate and sub-metric simultaneously (`0` regressions)**.
- **Production Dictation Safety**: **`0 / 290` (`0.0%`)** hallucinations across pure silence, room noise, and 20-hotword biased silence (where Whisper models hallucinate on `63.8% – 84.8%` of silent clips), **`0` Chinese/Hanzi (CJK) character leaks**, and lossless **10ms word-level `alignment_head`** preservation.

---

## Same-Class Sub-1B Public Model Benchmark (100% Identical 6-Gate Harness)

![KoASR-Nano-450M Unified 6-Gate Benchmark](./assets/benchmark_6gate.png)

All 8 public sub-1B models (`244M – 809M`) were evaluated under the **exact same 6-Gate harness** (`14_eval_vnext_gate_gcp.py` + `eval_x1c_builtin_20261208.jsonl`, `5,346` speech utterances + `290` silence/noise/hotword clips, `0` missing cells). **`👑` + bold** marks the true #1 score in each column.

| Model (Same-Class Sub-1B Public) | License | Params | Gold 16k (`kocer` ↓) | Gold 8k (`kocer` ↓) | SVQ-1084 Noise (`CER` ↓) | AirPods-44 (`CER` ↓) | X1C KO-CS (`CER` ↓) | X1C EN (`CER` ↓) | HiKE CS (`CER` ↓) | Real Names (`Recall` ↑) | Silence-290 (`Halluc` ↓) | CJK Leaks (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`minpeter/koasr-nano-450m` (Ours)** | `Apache-2.0` | `450M` | **👑 2.788%** | **👑 3.192%** | `3.571%` | **👑 9.06%** | **👑 6.38%** | `7.77%` | **👑 16.42%** | **👑 75.68%** | **👑 0.0% (`0/290`)** | **👑 `0`** |
| `CohereLabs/cohere-transcribe-2.0-nano` | `Apache-2.0` | `450M` | `2.912%` | `3.251%` | `5.769%` | `11.24%` | `6.94%` | `8.45%` | `18.65%` | `70.27%` | **👑 0.0% (`0/290`)** | `1` |
| `openai/whisper-large-v3-turbo` | `MIT` | `809M` | `3.057%` | `3.386%` | `6.928%` | `14.47%` | `10.40%` | `9.12%` | `33.78%` | `64.86%` | `77.9% (226/290)` | **👑 `0`** |
| `minpeter/koasr-0.6b` (`v4.2`) | `Apache-2.0` | `600M` | `3.899%` | `4.540%` | `5.965%` | `18.00%` | `11.23%` | `8.45%` | `23.80%` | `56.76%` | `23.1% (67/290)` | `2` |
| `Qwen/Qwen3-ASR-0.6B` (Base) | `Apache-2.0` | `600M` | `4.528%` | `5.023%` | `9.686%` | `18.08%` | `12.21%` | **👑 6.76%** | `27.78%` | `59.46%` | `30.7% (89/290)` | `4` |
| `minpeter/koasr-stream-0.6b` (`[56,13]`) | `OpenMDW-1.1` | `600M` | `5.068%` | `5.726%` | `10.799%` | `26.10%` | `15.81%` | `31.08%` | `65.81%` | `59.46%` | **👑 0.0% (`0/290`)** | **👑 `0`** |
| `minpeter/koasr-244m` (`v2.2`)* | `Apache-2.0` | `244M` | `5.077%` | `5.715%` | **👑 3.507%** | `19.65%` | `16.30%` | `15.88%` | `41.69%` | `60.81%` | `84.8% (246/290)` | `2` |
| `openai/whisper-small` (Base) | `Apache-2.0` | `244M` | `7.559%` | `9.003%` | `14.849%` | `29.50%` | `19.28%` | `13.51%` | `59.43%` | `54.05%` | `63.8% (185/290)` | `9` |

*\*Note: `minpeter/koasr-244m` (`v2.2`) edges out `koasr-nano-450m` by `0.064%p` on short SVQ utterances (`3.507%` vs `3.571%`), but exhibits `84.8%` (`246/290`) silence hallucination and `41.69%` code-switching CER.*

---

## 1-vs-1 Zero-Regression Verification vs `CohereLabs/cohere-transcribe-2.0-nano` (`13 / 13`)

| Benchmark / Gate | Metric | `CohereLabs/cohere-transcribe-2.0-nano` (450M Base) | **`minpeter/koasr-nano-450m` (450M Final)** | Delta |
|---|---|---:|---:|---:|
| **Gate 1: Silence Hard Gate** (`290` clips: `150 auto + 40 ko + 100 ctx`) | Hallucinations ↓ | `0 / 290` (`0.0%`) | **`0 / 290` (`0.0%`)** | `0.0%` (PASS) |
| **CJK Zero-Leak Gate** (across all evaluated clips) | Pure-Hanzi Leaks ↓ | `1` | **`0`** | **`-1` (PASS)** |
| **Gate 2B: TeamUNIVA Gold 16kHz** (`1,395` clips) | `kocer min(TN, ITN)` ↓ | `2.912%` | **`2.788%`** | **`-0.124%p`** |
| **Gate 2B: TeamUNIVA Gold 16kHz** (`1,395` clips) | Strict `Raw CER` ↓ | `3.923%` | **`3.554%`** | **`-0.369%p`** |
| **Gate 2B: TeamUNIVA Gold 8kHz Narrowband** (`1,395` clips) | `kocer min(TN, ITN)` ↓ | `3.251%` | **`3.192%`** | **`-0.059%p`** |
| **Gate 2B: TeamUNIVA Gold 8kHz Narrowband** (`1,395` clips) | Strict `Raw CER` ↓ | `4.214%` | **`3.925%`** | **`-0.289%p`** |
| **Gate 2A: Real User AirPods-44 Holdout** (`53` clips) | `CER` ↓ | `11.242%` | **`9.063%`** | **`-2.179%p`** |
| **Gate 2C: ThinkPad X1C Built-In Mic KO/CS** (`25` clips) | `CER` ↓ | `6.935%` | **`6.380%`** | **`-0.555%p`** |
| **Gate 2C: ThinkPad X1C Built-In Mic KO-Accented EN** (`12` clips) | `CER` ↓ | `8.446%` | **`7.770%`** | **`-0.676%p`** |
| **Gate 3: Google SVQ Real-World Noise** (`1,084` clips, 4 envs) | `CER` ↓ | `5.769%` | **`3.571%`** | **`-2.198%p`** |
| **Gate 4: HiKE Korean-English Code-Switching** (`1,121` clips) | `CER` ↓ | `18.646%` | **`16.422%`** | **`-2.224%p`** |
| **Gate 5A: Real Personal Names Zero-Hint** (`74` target names) | Exact Recall ↑ | `70.27%` | **`75.68%`** | **`+5.41%p`** |
| **Gate 5A / 5C: Name-Span Jamo-CER / Anti-Context FTR** (`200` clips) | Jamo-CER ↓ / FTR ↓ | `10.37%` / `0.0%` | **`7.48%` / `0.0%`** | **`-2.89%p`** |

Full per-subset metrics are recorded in [`eval_report.json`](./eval_report.json).

---

## Quickstart (`transformers` `main`)

Requires `transformers` with `cohere_asr_v2` support:

```bash
pip install "git+https://github.com/huggingface/transformers" soundfile scipy torch
```

```python
import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

model_id = "minpeter/koasr-nano-450m"
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForSpeechSeq2Seq.from_pretrained(
    model_id, dtype=dtype, device_map="cuda:0"
).eval()

wav, sr = sf.read("sample_16k.wav", dtype="float32")
inputs = processor(
    wav,
    sampling_rate=sr,
    language="ko",          # or None for automatic language identification
    transcript_mode="clean",
    punctuation=True,
    return_tensors="pt",
)
inputs = {k: v.to("cuda:0", dtype=dtype if v.is_floating_point() else v.dtype) for k, v in inputs.items()}

with torch.inference_mode():
    pred_ids = model.generate(**inputs, max_new_tokens=256)

prompt_len = inputs["decoder_input_ids"].shape[1]
text = processor.tokenizer.batch_decode(pred_ids[:, prompt_len:], skip_special_tokens=True)[0].strip()
print(text)
```

---

## Training & Merging Recipe Summary

1. **7 Zero-Regression Structural Invariants**:
   - Exact `CohereAsrV2Processor` 6-token prompt alignment (`decoder_start_token_id = 13764` `"▁"` preserving RoPE positions).
   - All 24 Conformer `nn.BatchNorm1d` modules permanently locked in `.eval()` (`0.00000000` running-stat drift).
   - Tied `[16384, 1024]` multilingual embedding/projection isolated with `weight_decay=0.0`, `0.15x LR`, and `5x` True-Base L2-SP anchor.
   - `1,347` pure-Hanzi token IDs penalized during training and suppressed in `generation_config.json`.
   - Pretrained 10ms `alignment_head` preserved losslessly.
2. **Data Provenance (`100% Commercial-Safe`, `52,215` curated clips)**:
   - `kresnik/zeroth_korean` (`CC-BY-4.0`), `google/fleurs` (`ko_kr` & `en_us`, `CC-BY-4.0`), `fsicoli/common_voice_19_0` (`ko`, `CC0-1.0`), `google/svq` (`ko_kr` 80% train split, `CC-BY-4.0`), `espnet/yodas2` / `nhatminh/korean-asr` (`CC-BY-3.0`), `PolyAI/minds14` (`CC-BY-4.0`), `TAPS` acoustic subset (`CC-BY-4.0`), VOA/LibriVox Public Domain, plus parent-disjoint real user microphone & synthetic personal-name spans.
3. **4-Way Asymmetric Script-Aware Merge (`v35_grandslam_c`)**:
   - Encoder (`layers.8..23` + projector): `0.18 Base + 0.70 V3-Stage1 + 0.12 V3.5-Stage3-MWER` (subsampler & `layers.0..7` locked 100% to Base).
   - Decoder: `0.14 Base + 0.30 V3-Stage1 + 0.22 V3-Stage3-MWER + 0.34 V3.5-Stage3-MWER` (`0.30 Base` anchor on `10,204` pure ASCII English subword rows).
