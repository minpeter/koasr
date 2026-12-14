# KoASR V5.1.3 — Architecture, Training Pipeline & Verified Benchmarks

This document archives the verified engineering recipe, benchmark results, and release artifacts for the **100% Commercial-Safe (`Apache-2.0`) KoASR V5.1.3** lineup:

- **`KoASR-Nano-450M (v5.1.3)`** — `456M` params (`24L` Conformer encoder / `4L` GQA decoder, tied embeddings, `33× FP32` 10ms alignment head)
- **`KoASR-Pico-300M (v5.1.3)`** — `308M` params (`14L` depth-pruned Conformer encoder / `4L` GQA decoder, tied embeddings, `33× FP32` 10ms alignment head)

Raw machine-readable JSON reports for all metrics below live in [`../benchmarks/`](../benchmarks/), and an interactive multi-tab size-vs-accuracy Pareto explorer is archived at [`./koasr_pareto_explorer.html`](./koasr_pareto_explorer.html).

---

## 1. Key Engineering Changes from V4.0 → V5.1.3

1. **100% Commercial-Safe KO–EN Code-Switching Synthesis (`7,937` clips / `13.32 h`)**:
   - Synthesized from [`../data/v5_ko_en_codeswitch_hotword_scripts_7937.jsonl`](../data/v5_ko_en_codeswitch_hotword_scripts_7937.jsonl) using 3 self-hosted `Qwen/Qwen3-TTS-12Hz-1.7B` (`Apache-2.0`) variants across 80 voices (`Base` zero-shot cloning from 48 `CC-BY`/`CC0` Korean speakers, `CustomVoice`, and `VoiceDesign`).
   - Eliminated Hangul-transliterated English drift in public web data and cut **`HiKE 1,121` CER from `18.99%` (V4.0) → `16.26%` (V5.1.3)** (`-2.73%p`), surpassing 4.4× larger `Cohere-Transcribe-2.0` (`17.61%`).
2. **Native `<|startofcontext|>` Hotword Prompting**:
   - Trained with positive + 50% hard-negative `<|startofcontext|>` vocabulary contexts, lifting unseen Korean personal-name recall (`Gate 5B 240`) from **`69.2% → 90.0%`** (and **`80.0% → 91.7%`** via `transcribe-cli --vocabulary` on 60 clips) at `1.0–1.7%` false-trigger rate.
3. **Full 6-Language `FLEURS` Recovery (`5.77%` Mean Error)**:
   - Added `FLEURS fr_fr` / `de_de` replay alongside script-aware checkpoint souping, recovering European languages (`de 11.64% → 5.07%`, `fr 13.63% → 5.42%`) while beating Base Nano on `ko_kr` (`4.33%` vs `4.37%`).
4. **Native Zero-Mel Silence Defense & Anti-Loop GRPO**:
   - Injected exact `mel == 0.0` (`dither=0.0`) silence tensors + short backchannel anti-loop GRPO so unmodified `transcribe-cli` hits **`0 / 290` silence hallucinations** and **`0 / 481` decode loops** on `Gate 6B` with `suppress_tokens = null`.
5. **14-Layer Pruned `KoASR-Pico-300M` (`308M`, `Q8_0 353 MiB` / `Q5_K_M 264 MiB`)**:
   - Depth-pruned Conformer (`24L → 14L`) distilled directly from `KoASR-Nano-450M (v5.1.3)` (`Apache-2.0`), achieving `~1.6×` faster CPU/iGPU inference (`0.82` core RTF vs `1.34`), `429 MiB` peak RSS, `0/290` silence hallucinations, and `75.0% → 95.0%` C++ CLI hotword recall.
6. **Zero-Drift Stage 4 `FP32` 10ms Alignment Distillation**:
   - Repaired upstream `aux_ctc` outlier Row `8834` while locking `non_alignment_max_abs_diff = 0.0` and pinning all `33` alignment tensors to `F32` in every GGUF preset.

---

## 2. Cross-Model Benchmark Matrix

> \* Models trained on restricted AI-Hub Korean speech datasets (`Kanana-2-o-1.3b`: 12 AI-Hub datasets; `TeamUNIVA/qwen3_asr_1.7b_ko`). All `KoASR` models use **`0%` AI-Hub** and are **`100% Apache-2.0`**.

| Model | Params | License | `TeamUNIVA 16k / 8k` KoCER ↓ | `HiKE 1,121` CS CER ↓ | `Gate 5B 240` Zero → Hotword ↑ | `Silence-290` Halluc. ↓ | `FLEURS 6-Lang` Mean ↓ | 7-Bench Composite ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`KoASR-Pico-300M (V5.1.3)`** | **`308M`** | **`Apache-2.0`** | `6.21% / 7.29%` | `24.70%` | `65.4% → 86.3%` | **`0 / 290`** | `19.90%` | **`84.16%`** |
| **`KoASR-Nano-450M (V5.1.3)`** | **`456M`** | **`Apache-2.0`** | **`3.33% / 3.70%`** | **👑 `16.26%`** | **👑 `69.2% → 90.0%`** | **`0 / 290`** | **`5.77%`** | **`89.11%`** |
| `KoASR-Nano-450M (V4.0)` *(legacy)* | `456M` | `Apache-2.0` | `3.25% / 3.52%` | `18.99%` | `69.6%` *(no HW)* | `0 / 290` | `8.36%` | `87.98%` |
| `Cohere-Transcribe-2.0-Nano` | `456M` | `Apache-2.0` | `3.33% / 3.66%` | `18.51%` | `54.2%` *(no HW)* | `0 / 290` | `5.20%` | `86.69%` |
| `Qwen3-ASR-0.6B` | `600M` | `Apache-2.0` | `4.88% / 5.43%` | `27.82%` | `53.3%` | `87 / 290` | — | `80.17%` |
| `Whisper-large-v3-turbo` | `809M` | `MIT` | `3.49% / 3.80%` | `33.79%` | `60.8%` | `229 / 290` | — | `71.09%` |
| `Kanana-2-o-1.3b`* | `1.53B` | `Kanana*` | `2.93% / 3.61%` | `32.80%` | `53.3% → 87.9%` | `290 / 290` | *(KO+EN only)* | `68.58%` |
| `Whisper-large-v3` | `1.55B` | `MIT` | `3.19% / 3.47%` | `55.73%` | `62.9%` | `257 / 290` | `5.26%` | `68.67%` |
| `Qwen3-ASR-1.7B` | `1.70B` | `Apache-2.0` | `3.35% / 3.66%` | `28.59%` | `62.5%` | `90 / 290` | — | `82.77%` |
| `TeamUNIVA/qwen3_asr_1.7b_ko`* | `1.70B` | `Apache-2.0*` | `2.86% / 3.11%` | `24.05%` | `60.0%` | `164 / 290` | — | `81.36%` |
| `Cohere-Transcribe-2.0` | `2.00B` | `Apache-2.0` | `2.29% / 2.41%` | `17.61%` | `61.7%` | `0 / 290` | `3.95%` | `89.57%` |

### `FLEURS` 6-Language Breakdown (`V5.1.3` BF16)

| Model | `ko_kr` (CER) | `en_us` (WER) | `ja_jp` (CER) | `de_de` (WER) | `fr_fr` (WER) | `cmn_hans_cn` (CER) | 6-Lang Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`KoASR-Nano-450M (V5.1.3)`** | **`4.33%`** | **`4.64%`** | **`4.69%`** | **`5.07%`** | **`5.42%`** | **`10.49%`** | **`5.77%`** |
| `KoASR-Nano-450M (V4.0)` | `4.28%` | `4.69%` | `4.98%` | `11.64%` | `13.63%` | `10.94%` | `8.36%` |
| `Cohere-Transcribe-2.0-Nano` | `4.37%` | `4.05%` | `4.57%` | `4.40%` | `4.86%` | `10.04%` | `5.38%` |
| **`KoASR-Pico-300M (V5.1.3)`** | `6.42%` | `15.37%` | `17.24%` | `23.39%` | `27.79%` | `29.19%` | `19.90%` |

### Spontaneous Korean Disfluency (`Gate 6B`, `N = 481` Human-Annotated Clips, Zero-Shot) & On-Device `transcribe.cpp` Metrics

| Model (`Q8_0` GGUF) | Disk Size | Peak RSS | Core RTF ↓ | `Gate 6B` Clean CER ↓ | Filler Removal ↑ | Word-LCS Cleanliness ↑ | Loops / CJK Leaks | C++ `--vocabulary` (60 clips) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`KoASR-Nano-450M (V5.1.3)`** | `503.35 MiB` | `579.9 MiB` | `1.34` | `12.48%` | **`74.21%`** | `98.17%` | **`0 / 0`** | `80.0% → 91.7%` (`1.67%` FTR) |
| **`KoASR-Pico-300M (V5.1.3)`** | `352.85 MiB` | `429.3 MiB` | **`0.82`** | `21.95%` *(17.33% excl. 2 loops)* | **`77.06%`** | — | `2 / 0` | `75.0% → 95.0%` (`1.67%` FTR) |
| `KoASR-Pico-300M (Q5_K_M)` | `263.56 MiB` | `341.3 MiB` | `1.18` | — | — | — | — | `73.3% → 93.3%` (`1.67%` FTR) |

---

## 3. Published Hugging Face Release Checksums (`v5.1.3`)

See [`../benchmarks/release_manifest_v513.json`](../benchmarks/release_manifest_v513.json) for full machine-readable SHA-256 checksums across all 4 public `Apache-2.0` repositories:

| Repository | Artifact | Size | SHA-256 (prefix) |
| :--- | :--- | :---: | :--- |
| [`minpeter/koasr-nano-450m`](https://huggingface.co/minpeter/koasr-nano-450m) | `model.safetensors` (`v5.1.3`) | `895.48 MiB` | `68f5f7a89aa8fb9c...` |
| [`minpeter/koasr-nano-450m-gguf`](https://huggingface.co/minpeter/koasr-nano-450m-gguf) | `koasr-nano-450m-v5.1.3-Q8_0.gguf` | `503.35 MiB` | `6d622caeccf1562a...` |
| [`minpeter/koasr-nano-450m-gguf`](https://huggingface.co/minpeter/koasr-nano-450m-gguf) | `koasr-nano-450m-v5.1.3-BF16.gguf` | `898.27 MiB` | `7a068856610a883e...` |
| [`minpeter/koasr-pico-300m`](https://huggingface.co/minpeter/koasr-pico-300m) | `model.safetensors` (`v5.1.3`) | `613.66 MiB` | `095cf224118bc869...` |
| [`minpeter/koasr-pico-300m-gguf`](https://huggingface.co/minpeter/koasr-pico-300m-gguf) | `koasr-pico-300m-v5.1.3-Q8_0.gguf` | `352.85 MiB` | `04e5c5f095d452e3...` |
| [`minpeter/koasr-pico-300m-gguf`](https://huggingface.co/minpeter/koasr-pico-300m-gguf) | `koasr-pico-300m-v5.1.3-Q5_K_M.gguf` | `263.56 MiB` | `1359b4ac4a1ca07c...` |
| [`minpeter/koasr-pico-300m-gguf`](https://huggingface.co/minpeter/koasr-pico-300m-gguf) | `koasr-pico-300m-v5.1.3-BF16.gguf` | `615.94 MiB` | `e51e0b2b2bea28be...` |
