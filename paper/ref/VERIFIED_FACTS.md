# KoASR-Nano-450M V4 (`minpeter/koasr-nano-450m`, `v4.0`) — Verified Ground-Truth Fact Sheet

> **Audit Guarantee**: Every single metric, count, hyperparameter, equation, runtime, SHA-256 checksum, and license below was audited directly from local artifacts in `/data/koasr_vnext/v4/`. Unfinished runs are explicitly marked `PENDING`. Zero estimated or interpolated numbers are included.

---

## 1. Release Identity, Provenance & Artifact Checksums

- **Primary HF Repository**: [`minpeter/koasr-nano-450m`](https://huggingface.co/minpeter/koasr-nano-450m)
  - **`main` & `v4.0` tag**: `f090cc1dcfa9678a021d44a42b03c861f79d90aa` (`model.safetensors`: `938,983,204` bytes, SHA-256 `fd1a1ce9060166ba378daf0acbaea1e1fc9378e44fbe75417f992866bf67e545`)
  - **`v3.5` archived branch & tag**: `2047275d017d3190eb2d9d23859efffa656d0efc` (previous single-mode V3.5 Grandslam-C checkpoint)
- **Official GGUF Repository (`transcribe.cpp` / `hex`)**: [`minpeter/koasr-nano-450m-gguf`](https://huggingface.co/minpeter/koasr-nano-450m-gguf)
  - **`main` & `v4.0` tag**: `9a077e80f7e0ad2fd8c9d877235b5e6fa9fe1065`
  - **`koasr-nano-450m-v4-Q8_0.gguf`**: `527,797,280` bytes (`503.35 MiB`), SHA-256 `f818d145b76e60d878f74719195a9c6eb620f9f8fa6a5dda5f9395144684f111` (`580` F32 + `335` Q8_0 tensors; `33/33` `ts.*` alignment tensors pinned to `F32`)
  - **`koasr-nano-450m-v4-BF16.gguf`**: `941,902,880` bytes (`898.27 MiB`), SHA-256 `7d50420e246cf3373f3242274fbc807520dfef71880d3fbf8d1f0b2f2cb7e203` (`33/33` `ts.*` alignment tensors pinned to `F32`)
- **Collection**: [KoASR — Commercial-Safe Korean ASR Suite](https://huggingface.co/collections/minpeter/koasr-commercial-safe-korean-asr-suite-6b1130d82680527dad7389bd)
- **License**: `Apache-2.0` (`0%` AI Hub, `0%` Google SVQ, `0%` `CC-BY-NC`/`SA`, `0%` third-party closed APIs, `0%` benchmark leakage)
- **Base Model**: `CohereLabs/cohere-transcribe-2.0-nano` (`455,948,663` params, `Apache-2.0`)
- **Self-Hosted Open-Weight Teachers**: `CohereLabs/cohere-transcribe-2.0` (`2.0B`, `Apache-2.0`), `Qwen/Qwen3-ASR-1.7B` (`Apache-2.0`), `Systran/faster-whisper-large-v3` (`MIT`), `mistralai/voxtral-mini-2602` (`Apache-2.0`, Tier-2/3 tie-breaker), `Qwen/Qwen3-14B-AWQ` (`Apache-2.0`, deletion-only `<|clean|>` synthesis & arbitration with `is_word_subsequence` guard)
- **Primary Evaluation Policy**: `generation_config.suppress_tokens = null` (native weight-level CJK/silence control matching C++/GGUF behavior identically).

---

## 2. Corpus Provenance, Zero-Leakage Audit & Dev Disjointness (`v4_pool_audit.json`)

- **Duration & Length Bounds**: Strict `[0.2s, 27.5s]` pre-augmentation (`432` clips `> 27.5s` dropped), dynamically bounded speed perturbation (`<= 29.5s` post-augmentation, zero silent cropping), target length `<= 448` tokens.
- **Zero-Shot Exclusions**:
  - `google_svq_in_train_or_dev = 0` (`4,668` SVQ clips excluded 100% from V4 Train and Dev; V3 forensic audit `v3_svq_forensic_audit.json` showed `google/svq` `ko_kr` has only 28 speakers sharing 1,350 prompts, with V3's SVQ-1084 sharing 28/28 speakers and 787/788 prompts with V3 Train).
  - `taps_throat_in_train_or_dev = 0` (`4,997` throat-mic clips dropped).
  - `0%` AI Hub (`KsponSpeech` strictly local zero-shot evaluation only), `0%` copyrighted K-Pop (`KoPop-Bench-200` strictly local zero-shot evaluation only).
  - `minds14_ko` (`579` clips) removed from human-verified sources and relabeled by the open-weight ensemble.
- **Fail-Closed `ZeroLeakageBlocker` (Run Twice: Pre-Relabel & Post-Relabel)**:
  - Screens against **19 holdout sources**: `61,768` exact normalized strings (`len >= 2`), `61,769` NFD Jamo strings, `1,699,115` word 5-grams, `59,105` char-3-gram Jaccard (`>= 0.48`) references, `229` blocked `video_id`s (`4,311` sibling segments dropped), `6,807` blocked `parent_id`s, `47` blocked `client_id`s, `344` audio SHA-256 hashes.
- **Verified Train / Dev Split Disjointness**:
  - **Train Pool (`v4_train_pool.jsonl`)**: `93,094` real clips / `241.120h` (`7,269` speakers; `27,902` human-verified + `65,192` open-weight relabeled) + `5,500` Apache-2.0 `Qwen3-TTS` personal-name clips + `15–27.5s` commercial-safe MUSAN (`CC0`/`PD`/`CC-BY` only) concatenated long-form clips.
  - **100% Human-Verified Dev Pool (`v4_dev_pool.jsonl`)**: `2,888` clips / `7.319h` (`553` speakers, `0` pseudo-labels, `dev_train_speaker_overlap = 0`, `dev_train_norm_text_overlap = 0`, `dev_train_word_5gram_overlap = 0`, `dev_train_group_key_overlap = 0`).
  - **Composite Dev Objective $J_{\text{dev}}$**: $0.25\,\text{KoCER}_{\text{fleurs\_ko}} + 0.15\,\text{KoCER}_{\text{cv19\_ko}} + 0.15\,\text{KoCER}_{\text{zeroth}} + 0.15\,\text{KoCER}_{\text{taps}} + 0.20\,\overline{\text{WER}}_{\text{fleurs\_en}} + 0.10\,\overline{\text{CER}}_{\text{fleurs\_ja+zh}}$, gated by 4 hard safety invariants (`Dev-Silence-100 == 0.0%`, `Dev-Ko-CJK-Leak == 0`, `Dev-Loop-Rate == 0.0%`, `Dev-NoPnC-PuncRate < 0.5%`).

---

## 3. V4 4-Stage Training, Merge Grid & Stage-4 Alignment Audit

### 3.1 Compute Budget & Stage Progression (Single NVIDIA L4 24GB BF16)
| Stage | Budget / Steps | Wall-Clock (L4h) | $J_{\text{dev}}$ (%) ↓ | 4/4 Safety Gates | Key Audited Invariant |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Stage 1: Foundation Distillation** (`v4_s1_foundation`) | `3.0 ep` (`6,958` updates, `225,896` ex, WSD) | `5.29 h` | `4.5806%` (`ep=3.0`) | **PASS (`0/0/0/0`)** | `max_bn_drift = 0.00000000` |
| **Stage 2: Anchored Annealing** (`v4_s2_anneal`) | `1.5 ep` (`3,483` updates, `172,799` ex, WSD) | `3.24 h` | `4.5095%` (`ep=1.5`) | **PASS (`0/0/0/0`)** | `base_kl_beta=0.15`, `kd_alpha=0.35` |
| **Stage 3: True Detached Anti-Loop GRPO** (`v4_s3_grpo`) | `800` steps (`B=8`, `G=7`, `beta_kl=0.04`) | `0.76 h` (`2,751s`) | `4.4803%` (`C0_pure_s3`) | **PASS (`0/0/0/0`)** | Truncated-EOS omission (`avg_cost 0.0838 → 0.0451`) |
| **Phase 4: 8-Candidate Script-Aware Merge** (`C5_strong_multilingual_anchor`) | 8 candidates evaluated on `2,788` Dev clips | `0.94 h` | **`4.2909%`** | **PASS (`0/0/0/0`)** | `w_enc=(0.24,0.11,0.35,0.30)`, `w_dec=(0.14,0.11,0.30,0.45)`, `9,946` ASCII (`0.36`) + `1,708` CJK/Kana (`0.44`) Base anchor |
| **Stage 4: Post-Merge `FP32` 10ms Alignment Distillation** (`v4_final_stage4`) | `800` steps (`encoder`/`decoder` 100% frozen) | `0.27 h` (`962s`) | **`4.2909%`** (`0.0` drift) | **PASS (`0/0/0/0`)** | Non-align max abs diff = `0.0`; CTC Row `8834` norm `505.85 → 120.57`; `33/33` FP32 tensors |
| **Total Main V4 Active Training Compute** | — | **`10.50 L4-hours`** | — | — | — |

### 3.2 200-Step Conformer BatchNorm Padding Sweep (`padding_sweep_200step_diagnostic.json`)
Proves that `transformers#51940` Conformer `BatchNorm1d` running-stat corruption is NOT solely caused by unmasked padding zeros — even at **`0.94%` actual padding**, both `masked_bn` and `unmasked_train` suffer severe `running_var` explosion (`+53.1` to `+135.6`), whereas `eval_lock` holds drift at exactly `0.0`:

| Target / Actual Padding | `eval_lock` (`mean` / `var` drift) | `masked_bn` (`mean` / `var` drift) | `unmasked_train` (`mean` / `var` drift) |
| :---: | :---: | :---: | :---: |
| `1%` (`0.94%`) | **`0.000` / `0.000`** | `13.797` / `53.125` | `13.734` / `54.625` |
| `10%` (`9.94%`) | **`0.000` / `0.000`** | `13.734` / `62.625` | `12.297` / `88.125` |
| `59%` (`59.06%`) | **`0.000` / `0.000`** | `13.047` / `135.625` | `4.109` / `84.125` |

---

## 4. Authoritative Multi-Suite Evaluation Tables (`suppress_tokens = null`)

### 4.1 Korean Core, Zero-Shot `KsponSpeech`, `Gate 6B` Disfluency & Dictation Safety
| Model | Params | `TeamUNIVA` 16k / 8k (`KoCER` ↓) | `HiKE` CS (`CER` ↓) | `Zero-Shot SVQ-6520` (`CER` ↓) | `KsponSpeech` Clean / Other (`KoCER` ↓) | `Gate 6B` Clean (`KoCER` ↓ / `Rem` ↑ / `Drift`) | `Gate 5B` Unseen 240 (`Rec` ↑) | `Silence-290` (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`KoASR-Nano-450M V4` (`clean`)** | `456M` | `3.25% / 3.52%` | `18.99%` (`17.13%` nopnc) | **`4.78%`** *(0% SVQ)* | `11.74% / 10.70%` *(clean)*<br>`10.54% / 9.65%` *(verbatim)* | **`11.78%` / `71.04%` / `+0.74pp`** | **`69.58%`** | **`0 / 290`** |
| `KoASR-Nano-450M V3.5` | `456M` | `3.17% / 3.57%` | `16.52%` | `3.13%` *(80% SVQ train)* | `10.44% / 9.77%` | `13.79%` / `36.39%` / `+3.93pp` | `61.67%` | **`0 / 290`** |
| `Cohere-Transcribe-Nano` (Base) | `456M` | `3.33% / 3.66%` | `18.51%` | `6.04%` | `10.43% / 9.32%` | `13.89%` / `35.28%` / `+4.08pp` | `54.17%` | **`0 / 290`** |
| `Cohere-Transcribe-2.0` (2.0B) | `2.0B` | `2.29% / 2.41%` | `17.61%` | `3.53%` | `8.21% / 7.36%` | `12.38%` / `32.59%` / `+4.28pp` | `61.67%` | **`0 / 290`** |
| `TeamUNIVA/qwen3_asr_1.7b_ko`* | `1.7B` | `2.86% / 3.11%` | `24.05%` | `5.02%` | `6.08% / 6.47%`* | `12.00%` / `24.53%` / `+5.33pp`* | `60.00%` | `164 / 290` |
| `qwen3_asr_1.7b_ko-LiteRT` (INT8)* | `1.7B` | `PENDING` | `PENDING` | `PENDING` (`s4: 3.47%`) | `PENDING` | `14.70%` / `25.00%` / `+5.26pp`* | `PENDING` | `PENDING` |
| `Qwen/Qwen3-ASR-1.7B` | `1.7B` | `3.35% / 3.66%` | `28.59%` | `5.97%` | `8.67% / 8.57%` | `12.80%` / `39.08%` / `+3.60pp` | `62.50%` | `90 / 290` |
| `Qwen/Qwen3-ASR-0.6B` | `600M` | `4.88% / 5.43%` | `27.82%` | `10.03%` | — | — | `53.33%` | `87 / 290` |
| `openai/whisper-large-v3` | `1.55B` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `openai/whisper-large-v3-turbo` | `809M` | `3.49% / 3.80%` | `33.79%` | `7.19%` | `12.15% / 11.89%` | `14.48%` / `69.30%` / `-1.06pp` | `60.83%` | `229 / 290` |
| `seastar105/whisper-medium-ko` | `769M` | `4.40% / 4.91%` | `83.40%` | `10.71%` | — | — | `50.42%` | `286 / 290` |
| `ghost613/whisper-v3-turbo-ko`* | `809M` | `9.23% / 9.83%` | `83.77%` | `25.05%` | — | — | `24.58%` | `290 / 290` |
| `FunAudioLLM/SenseVoiceSmall` | `234M` | `4.89% / 5.48%` | `34.29%` | `9.88%` | `13.15% / 13.81%` | `15.08%` / `61.87%` / `+0.42pp` | `43.75%` | `288 / 290` |

*\*Trained on AI Hub Korean corpora.*

### 4.2 Open ASR Leaderboard `ESB` (`82,185` English Utts, `EnglishTextNormalizer` WER ↓) & 6-Language `FLEURS`
| Model | `LS-Clean` | `LS-Other` | `SPGI` | `TED-LIUM` | `VoxPopuli` | `GigaSpeech` | `Earnings-22` | `AMI` | **`ESB` Macro** | `FLEURS` `ko/en/ja/zh/de/fr` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Cohere-Transcribe-Nano` (Base) | `1.82%` | `3.44%` | `2.48%` | `3.46%` | `7.16%` | `9.79%` | `10.47%` | `11.83%` | `6.31%` | `4.36 / 4.25 / 4.52 / 8.79 / 4.48 / 4.82` |
| **`KoASR-Nano-450M V4`** (`bf16` L4) | **`2.24%`** | **`4.29%`** | **`2.67%`** | **`3.77%`** | **`7.54%`** | **`10.25%`** | **`10.79%`** | **`13.23%`** | **`6.85%`** | **`4.28 / 4.69 / 4.98 / 10.94 / 11.64 / 13.63`** |
| `Cohere-Transcribe-2.0` (2.0B) | `1.57%` | `2.73%` | — | — | — | — | — | — | — | `3.80 / 3.56 / 2.54 / 6.78 / 3.43 / 3.60` |

### 4.3 Controlled Phase 3 Causal Ablations & Zero-Retrain Capability Checks (`C1–C3`, `M0`, `A5`)
- **`M0` (Remove `9,946`-row ASCII Script Anchor Only, identical `enc_w`/`dec_w`) vs `V4`**:
  - `HiKE` CS CER: `19.489% → 18.992%` (`-0.497pp`; EN-span `24.782% → 24.121%`), `FLEURS fr_fr` `14.493% → 13.626%` (`-0.867pp`), `de_de` `11.948% → 11.638%` (`-0.310pp`), `en_us` `4.726% → 4.685%`, while Korean is completely untouched (`TeamUNIVA 3.252%`, `Gate 6B 11.782%`, `Kspon Other 10.70%`).
- **`A5` (Matched-SFT 800 steps on identical Stage-3 pool) vs `V4` (True Anti-Loop GRPO + Merge)**:
  - `KoPop-Bench-200` `vocals_ko`: `64.57%` (`45/208` loops, `21.6%`) → **`56.86%` (`35/208` loops, `16.8%`, `-7.71pp` / `-10` tracks)**; `KsponSpeech` Clean/Other `12.63/11.29% → 11.74/10.70%`; `Gate 6B` `11.95% → 11.78%`; `AirPods-53` `10.50% → 9.67%`; `FLEURS` `6/6` sweep (`fr/de` `-8.03 / -5.65pp`).
- **`C1–C3` Zero-Retrain Capability Checks**:
  - **C1 (`<|clean|>` vs `<|verbatim|>`)**: `Gate 6B` filler removal `71.04%`, verbatim preservation `63.45%`, `KsponSpeech` `-1.20 / -1.05pp` under `<|verbatim|>`, `Gate 6A` X1C divergence `27.91%` (`12/43` clips vs `0/43` on Base & 2.0B).
  - **C2 (`<|nopnc|>`)**: `TeamUNIVA 16k` punctuation leakage `0 / 47,319` (`0.0000%`), `KoCER 3.210%`, `HiKE 17.133%`.
  - **C3 (Stage 4 Post-Merge Alignment)**: `KoPop-Bench-200` LRC onset MAE: Base `6423.2ms` → Pre-S4 (`v4_merged_best`) `6384.5ms` → Post-S4 (`v4_final_stage4`) **`6336.3ms`** (`-86.9ms` vs Base, `0.000%` ASR drift).
- **Matched-Budget Leave-One-Out Queue (`1.0 ep S1 + 0.5 ep S2`)**:
  - **`V4_matched` (`1.0 ep S1 + 0.5 ep S2`, 100% verified SHA-256 `738c8cbf002a...`)**: `s1_1p0ep J_dev = 4.5408%`, `s2_0p5ep J_dev = 4.4272%` (`4/4` safety PASS); `TeamUNIVA 16k/8k` `3.42% / 3.83%` (→ V4 Final `3.25% / 3.52%`), `HiKE` `19.49%` (→ `18.99%`), `SVQ-6520` `4.89%` (→ `4.78%`), `KsponSpeech` `12.16% / 10.76%` (→ `11.74% / 10.70%`), `Gate 6B` `12.15%` (`71.04%` rem, drift `+1.92pp` → `11.78%`, drift `+0.74pp`), `AirPods-53` `10.72%` (→ `9.67%`), `KoPop-200` `59.37%` (`37` loops, `6957.4ms` → `56.86%`, `35` loops, `6336.3ms`), `ESB LibriSpeech` `2.33% / 4.14%`, `Silence-290` `0/290`.
  - `A0`, `A1`, `A2`, `A3`, `A4`: `PENDING` (running sequentially on Colab L4 `koasr-ablation-l4`).

### 4.4 On-Device C++ Footprint (`ondevice_gguf_vs_litert_benchmark.json`)
- **`koasr-nano-450m-v4-Q8_0.gguf` (`transcribe.cpp`)**: `503.35 MiB` disk (**`5.1×↓`**), `505.01 MiB` peak RSS (**`8.6×↓`**), `11.24s` uncontended 4-thread CPU (**`1.53×`** faster) vs `mlboydaisuke/qwen3_asr_1.7b_ko-LiteRT` (`2,568.37 MiB` disk, `4,341.80 MiB` RSS, `17.15s`).
