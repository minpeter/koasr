---
language:
- ko
- en
- ja
- zh
license: apache-2.0
base_model: CohereLabs/cohere-transcribe-2.0-nano
pipeline_tag: automatic-speech-recognition
library_name: transformers
tags:
- automatic-speech-recognition
- korean
- code-switching
- disfluency-removal
- voice-dictation
- commercial-safe
- cohere-transcribe
---

![KoASR-Nano-450M Release Banner](./assets/banner.png)

# KoASR-Nano-450M (`minpeter/koasr-nano-450m`, V4.0)

Part of the **[KoASR Commercial-Safe Korean ASR Suite](https://huggingface.co/collections/minpeter/koasr-commercial-safe-korean-asr-suite-6b1130d82680527dad7389bd)** (`Apache-2.0`, `0% AI Hub`, `0% CC-BY-NC`, `0% Google SVQ leakage`, `0% third-party closed APIs`).

- **On-Device C++ / `hex` / `transcribe.cpp` GGUF Weights (`Q8_0` 503 MiB & `BF16` 898 MiB)**: **[`minpeter/koasr-nano-450m-gguf`](https://huggingface.co/minpeter/koasr-nano-450m-gguf)**
- **Previous Single-Mode KO/EN Checkpoint (`v3.5`)**: Preserved permanently under Git tag/branch **[`v3.5`](https://huggingface.co/minpeter/koasr-nano-450m/tree/v3.5)** (`revision="v3.5"`).

**`minpeter/koasr-nano-450m` (V4.0)** is a **456M-parameter**, **100% commercial-safe (`Apache-2.0`)** full-capability Korean & multilingual ASR model adapted from [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) across **241.12 hours (`93,094` decontaminated utterances)** of open commercial-safe speech using 100% self-hosted open-weight multi-teacher distillation ([`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)), **True Detached Group-Standardized Anti-Loop GRPO**, **4-Way Asymmetric Script-Aware Merging**, and **Post-Merge 10ms Alignment Head Distillation (`FP32`)**.

### Headline Capabilities in V4.0
- **#1 Overall on Spontaneous Korean Disfluency Cleanup (`Gate 6B`, `N = 481` human-annotated multi-speaker clips)**: Achieves **`11.78%` Clean Content KoCER (`71.04%` human filler/stutter removal, `98.63%` 1:1 word-LCS subsequence cleanliness)** with **0% AI Hub training data** — outperforming 4× larger 1.7B–2.0B models including `TeamUNIVA/qwen3_asr_1.7b_ko` (`12.00%`), `Cohere-Transcribe-2.0` (`12.38%`), and `Qwen/Qwen3-ASR-1.7B` (`12.80%`).
- **Native Dual-Mode Prompt Control (`<|clean|>` / `<|verbatim|>` × `<|pnc|>` / `<|nopnc|>`)**: Switching from `<|clean|>` to `<|verbatim|>` preserves human fillers verbatim on zero-shot `KsponSpeech` (`eval_clean 10.54%` / `eval_other 9.65%` KoCER), enabling instant word-level strikethrough diffing in [`hex`](https://github.com/anomalyco/hex); `<|nopnc|>` achieves **`0.0000%`** (`0 / 47,319` chars) punctuation leakage on `TeamUNIVA 16k`.
- **Sub-1B Open-Weight Zero-Shot SOTA & Dictation Safety**: Ranks **#1 among all sub-1B models** on **True Zero-Shot `Google SVQ-6520` (`4.78%` CER, 0% SVQ in train/dev)**, **Unseen Korean Personal Names (`Gate 5B`, `69.58%` exact recall, beating the 2.0B Teacher's `61.67%`)**, and **HiKE Korean–English Code-Switching (`17.13%` nopnc / `18.99%` pnc)**, while achieving **`0 / 290 (0.0%)` silence hallucinations** and **`0` CJK leaks** natively with **`suppress_tokens = null`** (identical behavior in Python and C++/GGUF).
- **Repaired 10ms Forced Alignment Head (`Stage 4`) & `503 MiB` `Q8_0` GGUF**: Repairs corrupted Base CTC Row `8834` (L2 norm `505.85 → 120.57`) with `0.0` transcription drift (`33/33` alignment tensors preserved in `FP32`); `Q8_0` GGUF uses **`5.1×` less disk (`503 MiB` vs `2,568 MiB`)** and **`8.6×` less peak RAM (`505 MiB` vs `4,342 MiB`)** than `qwen3_asr_1.7b_ko-LiteRT` (`INT8`).

---

## Korean, Spontaneous Disfluency & Dictation Safety Benchmarks

![KoASR-Nano-450M V4 Benchmark Summary](./assets/benchmark_v4.png)

All models were evaluated under the **exact same preprocessing and scoring harness** (`07_eval_v4_full_suite.py`, **`suppress_tokens = null`**). Note that `KoASR-Nano-450M V4` uses **0% AI Hub** and **0% Google SVQ** in training or development (`KsponSpeech`, `Gate 6B`, and `SVQ-6520` are strictly zero-shot).

| Model | License | Params | `TeamUNIVA` 16k / 8k (`KoCER` ↓) | `Zero-Shot SVQ-6520` (`CER` ↓) | `HiKE` KO-EN CS (`CER` ↓) | `KsponSpeech` Clean / Other (`KoCER` ↓) | **`Gate 6B` Disfluency Clean (`KoCER` ↓ / `Rem` ↑)** | `Gate 5B` Unseen Names (`Recall` ↑) | `Silence-290` (`Halluc` ↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`KoASR-Nano-450M V4` (`clean` / `verbatim`)** | `Apache-2.0` | `456M` | `3.25%` / `3.52%` | **`4.78%`** *(0% SVQ)* | `18.99%` *(`17.13%` nopnc)* | `10.54%` / `9.65%` *(verbatim)*<br>`11.74%` / `10.70%` *(clean)* | **👑 `11.78%` (`71.0%` rem)** | **👑 `69.58%`** | **👑 `0 / 290`** |
| `KoASR-Nano-450M V3.5` (`v3.5` tag) | `Apache-2.0` | `456M` | `3.17%` / `3.57%` | `3.13%`† *(80% SVQ train)* | **`16.52%`** | `10.44%` / `9.77%` | `13.79%` (`36.4%` rem) | `61.67%` | **👑 `0 / 290`** |
| `Cohere-Transcribe-Nano` (Base) | `Apache-2.0` | `456M` | `3.33%` / `3.66%` | `6.04%` | `18.51%` | `10.43%` / `9.32%` | `13.89%` (`35.3%` rem) | `54.17%` | **👑 `0 / 290`** |
| `Cohere-Transcribe-2.0` (2.0B Teacher) | `Apache-2.0` | `2.0B` | **`2.29%` / `2.41%`** | `3.53%` | `17.61%` | `8.21%` / `7.36%` | `12.38%` (`32.6%` rem) | `61.67%` | **👑 `0 / 290`** |
| `TeamUNIVA/qwen3_asr_1.7b_ko`‡ | `Apache-2.0` | `1.7B` | `2.86%` / `3.11%` | `5.02%` | `24.05%` | **`6.08%` / `6.47%`**‡ | `12.00%` (`24.5%` rem)‡ | `60.00%` | `164 / 290` |
| `Qwen/Qwen3-ASR-1.7B` | `Apache-2.0` | `1.7B` | `3.35%` / `3.66%` | `5.97%` | `28.59%` | `8.67%` / `8.57%` | `12.80%` (`39.1%` rem) | `62.50%` | `90 / 290` |
| `Qwen/Qwen3-ASR-0.6B` | `Apache-2.0` | `600M` | `4.88%` / `5.43%` | `10.03%` | `27.82%` | — | — | `53.33%` | `87 / 290` |
| `openai/whisper-large-v3-turbo` | `MIT` | `809M` | `3.49%` / `3.80%` | `7.19%` | `33.79%` | `12.15%` / `11.89%` | `14.48%` (`69.3%` rem) | `60.83%` | `229 / 290` |
| `seastar105/whisper-medium-ko-zeroth` | `Apache-2.0` | `769M` | `4.40%` / `4.91%` | `10.71%` | `83.40%` | — | — | `50.42%` | `286 / 290` |
| `ghost613/whisper-large-v3-turbo-korean`‡ | `MIT` | `809M` | `9.23%` / `9.83%` | `25.05%` | `83.77%` | — | — | `24.58%` | `290 / 290` |
| `FunAudioLLM/SenseVoiceSmall` | `Custom` | `234M` | `4.89%` / `5.48%` | `9.88%` | `34.29%` | `13.15%` / `13.81%` | `15.08%` (`61.9%` rem) | `43.75%` | `288 / 290` |

*†Forensic audit confirmed `google/svq` (`ko_kr`) shares 28 speakers across splits; V4 excludes 100% of `Google SVQ` from Train and Dev for true zero-shot evaluation. ‡Trained on AI Hub Korean corpora.*

### Multilingual Non-Regression (`google/fleurs` & `Open ASR Leaderboard ESB`)
- **6-Language `FLEURS` (`suppress_tokens = null`)**: `ko_kr` **`4.28%`** KoCER (vs Base `4.37%`) · `en_us` **`4.69%`** WER · `ja_jp` **`4.98%`** CER · `cmn_hans_cn` **`10.94%`** CER · `de_de` `11.64%` WER · `fr_fr` `13.63%` WER (`mlboydaisuke/qwen3_asr_1.7b_ko-LiteRT` INT8 achieves `4.21%` on `ko_kr` and `14.70%` on `Gate 6B`).
- **Open ASR Leaderboard `ESB` (`82,185` English utterances across all 8 splits, `bf16` on L4)**: **`6.85%` Macro-Avg WER** (`LibriSpeech test-clean` **`2.24%`** / `test-other` **`4.29%`** · `SPGISpeech` **`2.67%`** · `TED-LIUM` **`3.77%`** · `VoxPopuli` **`7.54%`** · `GigaSpeech` **`10.25%`** · `Earnings-22` **`10.79%`** · `AMI` **`13.23%`**).

---

## Quickstart (`transformers`)

```bash
pip install "git+https://github.com/huggingface/transformers" soundfile librosa torch
```

### 1. Dual-Mode Clean vs. Verbatim Dictation (`<|clean|>` / `<|verbatim|>`)

```python
import librosa
import soundfile as sf
import torch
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

for mode in ("clean", "verbatim"):
    inputs = processor.apply_transcription_request(
        audio=wav,
        language="ko",               # "ko", "en", "ja", "zh", or None for Auto-LID (<|unklang|>)
        transcript_mode=mode,        # "clean" removes fillers/stutters; "verbatim" preserves them
        audio_kwargs={"sampling_rate": 16000},
    )
    inputs.pop("audio_chunk_index", None)
    prompt_len = inputs["decoder_input_ids"].shape[1]
    inputs = {
        k: v.to(device, dtype=dtype if torch.is_floating_point(v) else v.dtype)
        for k, v in inputs.items()
    }
    with torch.inference_mode():
        seqs = model.generate(**inputs, max_new_tokens=256, do_sample=False)
    text = processor.tokenizer.batch_decode(seqs[:, prompt_len:], skip_special_tokens=True)[0].strip()
    print(f"[{mode}] {text}")
# Example output on spontaneous speech:
# [verbatim] 그러니까 그러니까 내 말은 그게 아니라.
# [clean]    그러니까 내 말은 그게 아니라.
```

### 2. C++ / Desktop / Mobile GGUF (`transcribe.cpp` & `hex`)

Download [`koasr-nano-450m-v4-Q8_0.gguf`](https://huggingface.co/minpeter/koasr-nano-450m-gguf) (`503.35 MiB`, `505 MiB` peak RSS, `33/33` alignment tensors pinned to `F32`):

```bash
transcribe-cli \
  -m koasr-nano-450m-v4-Q8_0.gguf \
  -f sample_ko.wav \
  -l ko \
  --style clean \
  --timestamps word
```

---

## V4 Training, Alignment & Legal Provenance Summary

1. **100% Commercial-Safe Corpus (`93,094` Train / `241.12h` + `2,888` Human-Verified Dev / `7.32h`)**:
   - Strict `ZeroLeakageBlocker` executed both pre-relabel and post-relabel (`0` speaker/text/5-gram/3-gram-Jaccard/video/parent overlap across all 19 evaluation holdouts; `0%` AI Hub; `0%` Google SVQ; `0%` `NC`/`SA` MUSAN tracks).
   - 100% self-hosted open-weight teacher ensemble (`Cohere-Transcribe-2.0`, `Qwen3-ASR-1.7B`, `faster-whisper-large-v3`, `voxtral-mini-2602`) + self-hosted `Qwen3-14B-AWQ` deletion-only `<|clean|>` pair synthesis verified by programmatic `is_word_subsequence` (`0%` paraphrasing).
   - Full per-source license attribution is provided in [`DATA_ATTRIBUTION.md`](./DATA_ATTRIBUTION.md).
2. **4-Stage Bug-Fixed Distillation, True GRPO, Asymmetric Merge & Post-Merge Alignment**:
   - **Stage 1 (`3.0 ep` WSD, `6,958` updates)** & **Stage 2 (`1.5 ep` WSD, `3,483` updates)**: Dynamic-duration window-normalized loss, permanently `.eval()`-locked Conformer `BatchNorm1d` (`0.00000000` drift), per-sample KD masking on divergent Korean `<|clean|>` rows, and language-gated pure-Hanzi mass penalty (`suppress_tokens = null`).
   - **Stage 3 (`800` steps, $G=7$)**: True Detached Group-Standardized Anti-Loop GRPO omitting `[eos_id]` on truncated rollouts (`-7.71%p` singing/BGM CER & `-10` loop collapses vs. matched-budget SFT).
   - **Phase 4 Script-Aware 4-Way Merge (`C5_strong_multilingual_anchor`, $J_{\text{dev}} = 4.2909\%$)** + **Stage 4 Post-Merge `FP32` 10ms Alignment Head Distillation (`800` steps, `0.0` non-alignment drift, CTC Row `8834` repaired)**.

## Citation

```bibtex
@techreport{min2026koasrnano450m,
  title       = {{KoASR-Nano-450M}: Commercial-Safe Full-Capability Korean Speech Recognition via Multi-Teacher Distillation, Anti-Loop {GRPO}, and Script-Aware Model Merging},
  author      = {Min, Woonggi},
  institution = {KoASR Open Speech Project},
  year        = {2026},
  url         = {https://huggingface.co/minpeter/koasr-nano-450m}
}
```
