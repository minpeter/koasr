# KoASR-Nano-450M V4 — Council-Hardened Full-Capability Korean Adaptation & Publication-Grade Ablation Master Plan (v3, Executable Spec)

> **Goal**: Upgrade `KoASR-Nano-450M` (`Apache-2.0`) from a speech-only V3.5 release to a **full-capability, 100% self-hosted open-weight commercial-safe Korean & multilingual ASR model (V4)** tuning every built-in `CohereAsrV2` capability (`<|clean|>`/`<|verbatim|>`, `<|pnc|>`/`<|nopnc|>`, `<|ko|>`/`<|en|>`/`<|ja|>`/`<|zh|>`/`<|unklang|>`, 10ms forced alignment + CTC Row `8834` repair, long-form anti-loop stability, and noisy/BGM robustness) with a **reviewer-proof Interspeech / ICASSP / EMNLP / TMLR evaluation & controlled ablation package**.

---

## 0. Executable Artifacts, Legal/ToS Provenance & Zero-Leakage Guardrails

### 0.0 Executable V4 Pipeline Scripts & Audit Manifests on Disk
- [01_build_v4_master_pool_and_dev_split.py](file:///data/koasr_vnext/v4/scripts/01_build_v4_master_pool_and_dev_split.py) → generates [v4_pool_audit.json](file:///data/koasr_vnext/v4/manifests/v4_pool_audit.json), [v3_svq_forensic_audit.json](file:///data/koasr_vnext/v4/manifests/v3_svq_forensic_audit.json), `v4_train_pool.jsonl`, `v4_dev_pool.jsonl`, `v4_x1c_delta20261210_splits.jsonl`.
- [03_relabel_and_clean_pairs_v4.py](file:///data/koasr_vnext/v4/scripts/03_relabel_and_clean_pairs_v4.py) → sharded 3+1 open-weight teacher relabeling + self-hosted `Qwen3-14B-AWQ` arbitration/deletion-only `<|clean|>` pairs + **post-relabel Zero-Leakage gate**.
- [04_train_s1_s2_v4.py](file:///data/koasr_vnext/v4/scripts/04_train_s1_s2_v4.py) → Stage 1 & Stage 2 trainer + matched-budget ablations `A0–A4` + `JDevEvalAndEarlyStopCallback`.
- [05_train_s3_grpo_v4.py](file:///data/koasr_vnext/v4/scripts/05_train_s3_grpo_v4.py) → Stage 3 **True Detached Group-Standardized GRPO** + `A5` (`--mode matched_sft` on identical Stage 3 pool).
- [06_merge_and_stage4_align_v4.py](file:///data/koasr_vnext/v4/scripts/06_merge_and_stage4_align_v4.py) → Phase 4 Script-Aware Merge (`M0` ASCII-only ablation) + **Stage 4 (Post-Merge) 10ms Alignment Head 2.0B Distillation & Row `8834` Repair**.
- [07_eval_v4_full_suite.py](file:///data/koasr_vnext/v4/scripts/07_eval_v4_full_suite.py) → Unified Global + Korean + Custom Benchmark & Grouped-Bootstrap/Holm-Bonferroni Significance Runner.
- [test_v4_unit_checks.py](file:///data/koasr_vnext/v4/scripts/test_v4_unit_checks.py) → CPU PyTorch unit-test suite verifying gradient equivalence, mask invariants, GRPO EOS handling, and Stage 4 `0.0` hook/transcript drift.
- [DATA_ATTRIBUTION.md](file:///home/minpeter/github.com/minpeter/koasr/docs/DATA_ATTRIBUTION.md) → Full per-source `CC-BY-4.0` / `CC0-1.0` / `Public Domain` / `Apache-2.0` / `MIT` attribution manifest.

### 0.1 100% Commercial-Safe Audio & 100% Self-Hosted Open-Weight Labels (`Apache-2.0` / `MIT`)
1. **Fail-Closed Source→License Allowlist**:
   - Every training source is validated against an explicit `SOURCE_LICENSE_ALLOWLIST` (`CC-BY-4.0`, `CC0-1.0`, `Public Domain`, `First-Party-Author-Audio`; unknown/`NC`/`SA` licenses fail closed).
   - **0% AI Hub** (`KsponSpeech` strictly local zero-shot evaluation only), **0% copyrighted K-Pop** (`KoPop-Bench-200` strictly local zero-shot evaluation only).
   - **MUSAN License Filter**: `OpenSLR-17` MUSAN `music/` contains Jamendo `CC-BY-NC`/`SA` tracks; our mixer parses `music/ANNOTATIONS` and admits **strictly `CC0` / `Public Domain` / `CC-BY` tracks ONLY** (`0% NC/SA`). Synthetic TTS names (`5,000+` prompts) use strictly `Apache-2.0` `Qwen3-TTS` built-in/CC0 voices.
2. **Zero Third-Party Hosted APIs in Training Data**:
   - All closed STT APIs (`Soniox`, `ElevenLabs`) and all third-party hosted LLM APIs (`upstage/solar-pro-4`, `qwen-max`, hosted DeepSeek/OpenAI endpoints) are **strictly excluded from training-label generation** (`02_analyze_spotcheck_30.py` is marked local diagnostic analysis only; none of its outputs enter training).
   - **100% Self-Hosted Open-Weight Teachers**:
     - STT Teachers: `CohereLabs/cohere-transcribe-2.0` (`Apache-2.0`), `Qwen/Qwen3-ASR-1.7B` (`Apache-2.0`), `Systran/faster-whisper-large-v3` (`MIT`), and local self-hosted `mistralai/voxtral-mini-2602` (`Apache-2.0`, Tier-2/3 tie-breaker only).
     - LLM Arbitrator & Deletion-Only `<|clean|>` Pair Generator: **100% self-hosted `Qwen/Qwen3-14B-AWQ`** (`Apache-2.0`, INT4 AWQ ~`9.5 GB` VRAM on L4 24GB via vLLM with **`enable_thinking=False`**, ~`600–900 tok/s` — eliminating `Qwen3-32B` FP8 `32.8 GB` OOM!), executed **only** on Tier-2/3 disagreements and Korean disfluency-prefiltered clips.
     - **Programmatic Subsequence & Deletion Guard**: Every generated `<|clean|>` target MUST satisfy `is_word_subsequence(clean_words, verbatim_words)`, `len(clean_words) > 0` on non-silence rows, and deletion ratio `<= 0.45` (falling back conservatively on violation), guaranteeing `0%` paraphrasing and exact 1:1 Hex LCS word-level strikethrough diffing.
   - **`minds14_ko` Fix**: Empirical audit found `PolyAI/minds14` (`ko-KR`, `579` clips) transcripts contain raw ASR errors (`"돈을 출근"`, `"atms 도일출"`). Removed from `HUMAN_VERIFIED_SOURCES` and routed through 3-teacher open-weight relabeling.

### 0.2 Strict Dev / Train / Test Separation & Zero Speaker/Prompt Leakage
1. **100% Zero-Shot `Google SVQ` (`0` SVQ Clips in V4 Train or Dev) + V3 Forensic Reconciliation**:
   - Forensic audit ([v3_svq_forensic_audit.json](file:///data/koasr_vnext/v4/manifests/v3_svq_forensic_audit.json)) established that `google/svq` (`ko_kr`, `6,520` clips) has only **28 speakers** reading from a shared pool of `1,350` queries, and V3's `SVQ-1084` holdout was an 80/20 utterance-disjoint split (`28/28` speakers and `787/788` prompts shared with V3 train).
   - **V4 Resolution**: **100% of `Google SVQ` (`ko_kr`) is excluded from both V4 Train and V4 Dev**, making full **`SVQ-6520`** (plus the `SVQ-1084` subset for legacy reference) a **100% Zero-Shot Out-of-Domain Noisy Benchmark** (`0` speaker overlap, `0` prompt overlap). V3's prompt-sharing caveat is explicitly disclosed whenever comparing V3 vs. V4 on SVQ.
2. **Fail-Closed Pre-Relabel AND Post-Relabel `ZeroLeakageBlocker`**:
   - Requires every holdout file to exist and match schema (fails closed on missing file): `TeamUNIVA`, `HiKE`, `SVQ-1084`/`6520`, `AirPods-44` (reconciled clearly against the 53-clip superset), `Real Names` (67+7), `X1C Built-In`, `KsponSpeech eval_clean/other` (blocking orthographic `(A)` + phonetic `(B)`), `Nhatminh holdout`, `Windows holdout`, `FLEURS en_us/ja_jp/cmn_hans_cn test`, `CV19 ko test.tsv` (`client_id` + text), `ESB` English test texts, `x1c_delta_20261210` Test (`hex_id 462–504`), and `KoPop-Bench-200` IDs.
   - Blocks: (a) exact normalized alphanumeric/Hangul & NFD-Jamo match for **all nonempty strings `len >= 2`**, (b) word 5-gram overlap, (c) **character 3-gram Jaccard `>= 0.48`** (`len >= 10`), and (d) **whole `video_id`, `parent_id` (stripping `__segXX`), `client_id`, and `pcm_sha256`** across all audio holdouts (preventing sibling segments from Real-Names videos or X1C/AirPods sessions from entering Train).
   - **Executed Twice**: Once during Phase 1 pool assembly (`01_build`) and **again on all newly generated teacher transcripts** in `03_relabel` prior to training!
3. **True Bipartite Speaker + Sentence Disjoint Dev vs. Train**:
   - Joins true `speaker_id` for `TAPS` (`10` dev speakers vs. `40` train speakers, purging `2` crossing prompts) and `Zeroth` (via `kresnik/zeroth_korean` bipartite `(speaker_id ↔ norm_text)` isolation), and `client_id` for `Common Voice 19.0 ko`.
   - Enforces hard assertions on disk: `len(dev_speakers & train_speakers) == 0`, `len(dev_norm_texts & train_norm_texts) == 0`, and `len(dev_5grams & train_5grams) == 0`.
4. **100% Human-Verified Composite Dev Metric $J_{\text{dev}}$ (`0` Pseudo-Labels, `0` Circularity)**:
   - All `579` unverified clips (`youtube_ccby`, `voa`, `yodas2_cs`) are stripped from `v4_dev_pool.jsonl`. $J_{\text{dev}}$ uses **100.0% official human-annotated benchmark dev splits** (corpus-level percentage points `0..100`):
     $$J_{\text{dev}} = 0.25\,\text{KoCER}_{\text{fleurs\_ko}} + 0.15\,\text{KoCER}_{\text{cv19\_ko}} + 0.15\,\text{KoCER}_{\text{zeroth}} + 0.15\,\text{KoCER}_{\text{taps}} + 0.20\,\overline{\text{WER}}_{\text{fleurs\_en (en+auto)}} + 0.10\,\overline{\text{CER}}_{\text{fleurs\_ja+zh}}$$
     (`KoCER` via `TeamUNIVA/kocer` on Korean folds; `EnglishTextNormalizer` corpus WER averaged across `<|en|>` and `<|unklang|>` on `fleurs_en_us_dev`; corpus character CER on `fleurs_ja_jp_dev` + `fleurs_cmn_hans_cn_dev`), subject to hard Dev safety gates: `Dev-Silence-100 == 0.0%`, `Dev-Ko-CJK-Leak == 0`, `Dev-Loop-Rate == 0.0%`, `Dev-NoPnC-PuncRate < 0.5%`.
   - **Statistically Grounded Early Stopping**: Evaluate every `0.5` epoch after `min_epochs` (`1.5` in S1, `0.5` in S2); compute **speaker/group-clustered paired bootstrap standard error** $\text{SE}_{\text{paired}}$ between current and best checkpoint; stop after `patience = 2` consecutive evaluations with $J_{\text{best}} - J_{\text{cur}} < \max(0.15\text{\%p},\, 1.0\,\text{SE}_{\text{paired}})$ and **restore the global-best checkpoint**.
   - **Independence Framing**: Internal diagnostic gates (`Silence-290`, `AirPods-44`, `X1C`, `Names`, `KoPop-Bench-200`) informed V3→V4 failure analysis and are framed transparently as **development-informed diagnostic benchmarks**, while **untouched external confirmation benchmarks** (`KsponSpeech eval_clean/other`, `Zero-Shot Google SVQ-6520`, `Open ASR Leaderboard ESB`, `Gate 6B KsponSpeech Human Disfluency`) provide strictly unpeeked out-of-domain confirmation.

### 0.3 Hard Audio, Token, Loss & Serialization Invariants
- **Zero Silent Audio Cropping / Zero Chunking Crash**: Reject/resegment raw clips `> 27.5s` or `< 0.2s`; bound speed-perturbation factor dynamically (`min_speed = max(0.95, (dur + pad_s) / 29.4)`) so post-augmentation audio is **strictly `<= 29.5s` (`< 30.0s` `fast_path_threshold_s`) with ZERO audio truncation**. Assert `all(c is None for _, c in fe.get("audio_chunk_index", []))` in collator.
- **Zero Silent Label Truncation**: Validate tokenized target length `<= 448` tokens (`6` prompt + `448` body + `1` EOS = `455 <= 1024`) prior to training and reject/resegment violations (never slice `t_ids[:448]` before `[eos_id]`).
- **Explicit 6-Token Prompt IDs & `suppress_tokens = None`**: Construct all prompts (`<|pnc|>=5`/`<|nopnc|>=6`, `<|verbatim|>=221`/`<|clean|>=222`, `<|ko|>=110`/`<|en|>=62`/`<|ja|>`/`<|zh|>`/`<|unklang|>=21`) via explicit token IDs; clear `generation_config.suppress_tokens = None` across all stages so HF and GGUF/Hex behave identically.
- **Kernel & FP32 Alignment Guards**: Always pass `use_kernels=False`; assert all 33 `alignment_head` (`aux_ctc.*`) tensors are `torch.float32` on save and pin `aux_ctc.*` to `F32` during GGUF conversion if `BF16` degrades timestamp MAE.

---

## 1. Phase 1 — Commercial-Safe Corpus Scaling (`93,094` Train Clips / `241.12h` + `2,888` Human-GT Dev / `7.32h`) & Sharded Multi-Teacher Relabeling

### 1.1 Verified Corpus Composition ([v4_pool_audit.json](file:///data/koasr_vnext/v4/manifests/v4_pool_audit.json), `[0.2s, 27.5s]` Strict Pre-Aug Bounds)
- **Total Decontaminated Master Pool (`v4_master_pool.jsonl`)**: **`95,982` clips / `248.439h`** (`7,822` unique speakers; `ko`: `90,952` / `233.67h`, `en`: `2,950` / `8.32h`, `ja`: `990` / `3.29h`, `zh`: `990` / `2.98h`, `silence`: `100` / `0.19h`), after dropping `taps_throat` (`4,997`), `100%` of `google_svq_*` (`4,668`, held out zero-shot), and `4,311` sibling YouTube segments from holdout `video_id`s (`229` blocked video IDs, `6,807` blocked parent IDs, `61,768` exact norms, `1,699,115` word 5-grams, `59,105` char-3-gram Jaccard `>= 0.48` references).
- **100% Human-Verified Dev Pool (`v4_dev_pool.jsonl`)**: **`2,888` clips / `7.319h`** (`553` speakers, **`human_verified_clips = 2,888`, `needs_open_relabel = 0`**):
  - `taps_dev` (`999`, 10 speakers), `zeroth_dev` (`390`, 7 speakers), `fleurs_en_us_dev` (`379`), `cv19_ko_dev` (`316`, 5 clients), `fleurs_ja_jp_dev` (`240`), `fleurs_cmn_hans_cn_dev` (`240`), `google_fleurs_ko_dev` (`224`), `v4_dev_silence_100` (`100`).
  - **Verified Disjointness vs. Train**: `dev_train_speaker_overlap = 0`, `dev_train_norm_text_overlap = 0`, `dev_train_word_5gram_overlap = 0`, `dev_train_group_key_overlap = 0`.
- **Train Pool (`v4_train_pool.jsonl`)**: **`93,094` clips / `241.120h`** (`7,269` speakers; `human_verified_clips = 27,902`, `needs_open_relabel = 65,192` incl. `minds14_ko = 579`, `needs_pnc_relabel = 20,270`):
  - Includes `youtube_ccby`, `zeroth_train` (`16,302` after 7-speaker + bipartite prompt quarantine), `voa_korean_pd`, `nhatminh_yodas2_tiera`, `taps_train` (`3,968`, 40 speakers), `nhatminh_yodas2_cs` + `wave7_cs_delta_clean` (legacy Soniox stripped), `google_fleurs_ko_train` (`2,304`), `Common Voice 19.0 ko train` (`1,269`, 55 disjoint clients, `CC0-1.0`), `librivox_korean_pd`, `minds14_ko` (`579`, relabeled), `wikimedia_ccby`, and multilingual `google/fleurs` replay (`en_us`: `2,559`, `ja_jp`: `750`, `cmn_hans_cn`: `750`).
- **First-Party Hardware Dictation (`x1c_user_vibecoding_delta_20261210.tar`, `185` clips / `28.97m`, `hex_id 320–504` → `v4_x1c_delta20261210_splits.jsonl`)**:
  - Split chronologically along natural session breaks (`11.5m` gap `396→397`; `29.3m` gap `461→462`):
    - **`hex_id 320–396` (`77` raw → `76` `<= 27.5s` in `v4_train_pool.jsonl`)**: `Train` (`needs_open_relabel=True`; noisy Hex `raw_text` discarded).
    - **`hex_id 397–461` (`65` clips)**: `device_dev_silver` (excluded from `v4_dev_pool.jsonl` / $J_{\text{dev}}$ to prevent single-speaker/teacher circularity).
    - **`hex_id 462–504` (`43` clips, incl. `#466` & 2 long-form clips `46.0s`/`63.1s`)**: **Gate 2C / Gate 6A Test** (explicitly framed as single-speaker longitudinal device adaptation, paired with multi-speaker human-annotated **Gate 6B**).
- **Targeted Synthetic & Long-Form Expansion**:
  - `5,000+` multi-speaker Korean personal names & entities (`Apache-2.0` `Qwen3-TTS`, zero-leakage filtered).
  - `15–27.5s` concatenated multi-utterance clips (validated pre-concatenation, `0.5–2.0s` silence or `CC0`/`PD`/`CC-BY`-only MUSAN BGM gaps, `SNR -2 to +12 dB`).

### 1.2 Two-Stage Resumable Phase 1 Execution (`03_relabel_and_clean_pairs_v4.py`)
- **Empirical 30-Clip Calibration (`spotcheck_30_full_comparison.json`)**:
  - **Crucial Discovery**: `CohereLabs/cohere-transcribe-2.0` (`2.0B` Teacher) removes English stutters in `<|clean|>` (`"I'm re really" → "I'm really"`), **but removes `0 / 30` (`0.0%`) of Korean fillers and stutters in `<|clean|>`** (`"어 어"`, `"저희 저희의"`, `"오늘 오늘"`, `"제가 제"` remain 100% untouched). Thus:
    1. Running `Cohere-2.0B` in **single `<|verbatim|>` pass on Korean** cuts 2.0B Korean Phase-1A GPU time by ~40–50% (`~1.8–2.2h` instead of `3.5h`).
    2. Teaching `KoASR-Nano-450M` native Korean `<|clean|>` disfluency removal via open-weight deletion-only LLM pairs + `is_word_subsequence` becomes a **student-surpasses-teacher capability**!
  - `Voxtral-mini-2602` achieved `5.41%` NFD Jamo-CER vs. `Cohere-2.0B`'s `3.07%` on human anchors (`6.90%` pairwise diff), confirming its role strictly as a secondary Tier-2/3 tie-breaker.
- **Phase 1A (GPU STT Teachers)**:
  1. `CohereLabs/cohere-transcribe-2.0` (`bf16`, single `<|verbatim|>` pass on Korean + punctuation pass on unpunctuated Zeroth/TAPS, ~`2.0–2.4h` on L4).
  2. `Qwen/Qwen3-ASR-1.7B` (`bf16`, ~`2.2–2.5h` on L4).
  3. `Systran/faster-whisper-large-v3` (`MIT`, `float16`, offloaded in parallel to **Kaggle Free T4×2**, `$0`, ~`1.0h`).
  4. `mistralai/voxtral-mini-2602` (`Apache-2.0`, local FreeRouter, secondary Tier-2/3 tie-breaker only, ~`1.5h`, `$0`).
- **Phase 1B (Self-Hosted `Qwen3-14B-AWQ` Clean/Judge + Post-Relabel Decontamination)**:
  - Runs `Qwen/Qwen3-14B-AWQ` (`Apache-2.0`, ~`9.5 GB` VRAM on L4, `enable_thinking=False`) on Tier-2 disagreements and Korean disfluency-prefiltered clips (~`1.5–2.0h`), deleting hesitation fillers/false-starts while preserving sentence-initial discourse framing words (`"자,"`, `"그럼,"`), enforces `is_word_subsequence` + deletion-ratio `<= 0.45`, tags `is_clean_divergent = (norm(text_clean) != norm(text_verbatim))`, runs **Post-Relabel `ZeroLeakageBlocker`**, validates `text != ""` and `tokens <= 448`, and emits trainer-ready `v4_train_relabeled.jsonl`.

---

## 2. Phase 2 — Bug-Fixed 4-Stage Training, Merge & Post-Merge Alignment Pipeline

### 2.1 Stage 1 & Stage 2 (`04_train_s1_s2_v4.py`)
- **`DynamicDurationBatchSampler` (`max_batch_seconds = 120s`, `bs ∈ [4, 16]`) + Global Accumulation-Window Normalization**: Scales each micro-batch loss by `micro_valid_tokens / window_total_valid_tokens` (and valid encoder frames for Projector KD) with `loss_is_scaled_for_ga=True`, eliminating variable-duration micro-batch bias (CPU unit-tested against full-batch gradients to `atol < 1e-5`).
- **Loss & Optimizer Correctness**:
  - Frame-masked 1024-D Projector Cosine KD (`sp_mask * enc_out_mask`); student-only SpecAugment within valid `attention_mask`.
  - Unconditional `ce_weight = max(0.0, 1.0 - kd_alpha - base_kl_beta)` in all branches (clean `A2` scaling), **WITH Per-Sample Token-KD Masking on Divergent Korean `<|clean|>` Rows**: because `Cohere-2.0B` and Base Nano remove `0%` of Korean fillers in `<|clean|>`, whenever `lang == "ko" and transcript_mode == "clean" and is_clean_divergent`, token-level Teacher Logit KL and Base-Ref KL are masked to `0.0` (`ce_weight_i = 1.0` on that sample, while mode-agnostic encoder `proj_beta` Cosine KD remains active!) so the Teacher never pulls `<|clean|>` back toward `<|verbatim|>`.
  - **Language-Gated `cjk_gamma`**: active ONLY on `source_lang in {"ko", "en", "silence"}` and **`0.0` on `ja`/`zh` replay**!
  - `no_decay` (`wd = 0.0` on 1D `RMSNorm`/biases/tied-embeddings, preserved in `A3` for 1D norms/biases).
  - `--bn-mode {eval_lock, masked_bn, unmasked_train}` preserving learned stats under `masked_bn`.
  - **WSD (Warmup-Stable-Decay) LR schedule** + `JDevEvalAndEarlyStopCallback` + per-eval workstation `rsync`.
  -*(Note: regularizer weights `proj_beta`, `cjk_gamma`, `l2sp` are explicitly documented as additive auxiliary regularizers on top of convex `ce_weight + kd_alpha + base_kl_beta = 1.0`.)*

### 2.2 Stage 3 — True Detached Group-Standardized Anti-Loop GRPO (`05_train_s3_grpo_v4.py`)
- Samples $G$ rollouts per utterance across multi-prompt combinations (`<|ko|>/<|en|>/<|unklang|>` × `<|clean|>/<|verbatim|>` × `<|pnc|>/<|nopnc|>`) up to `29.5s` / `max_new_tokens=224` with **`suppress_tokens = None`**.
- Records `saw_eos` / `hit_max_tokens` **before** padding strip; **omits `[eos_id]` from target tokens whenever `hit_max_tokens=True`** so positive cost advantage NEVER suppresses $P(\text{EOS})$.
- Computes detached standardized group advantage $A_i = \text{clip}((c_i - \mu_c)/\max(\sigma_c, 0.05), -3, 3)$ over `kocer` (KO) / `EnglishTextNormalizer` WER (EN) + language-gated CJK penalty + n-gram repetition ratio + truncated-EOS penalty, optimizing per-token mean log-prob $\mathcal{L}_{\text{GRPO}} = \frac{1}{N_{\text{active}} G}\sum A_{u,i}\bar{\ell}_{u,i} + \beta_{\text{KL}}\,\text{KL}_{\text{Top-64}}(\pi_{\text{S2}} \parallel \pi_\theta)$ via **utterance-grouped micro-chunk backward** normalized by global `N_active`.

### 2.3 Phase 4 — Dev-Selected Asymmetric Script-Aware Merge (`06_merge_and_stage4_align_v4.py`)
- Coarse grid (`<= 12` candidates) selected strictly on $J_{\text{dev}}$, asserting non-negative weights summing to `1.0` (`atol=1e-6`).
- Anchors **`pure_ascii_subword_mask` (`9,946` English subwords, excluding `<unk>`, `<pad>`, specials, and 256 `<0xNN>` byte tokens — correcting V3 paper's `10,204` wording)** with `w_0^en` AND **`cjk_kana_mask`** (Hanzi/Kana rows) with `w_0^cjk` so Japanese/Mandarin embeddings remain intact alongside Korean/English!

### 2.4 Stage 4 (Renamed Post-Merge Final Stage) — 10ms Alignment Head 2.0B Distillation & Row `8834` Repair (`06_merge_and_stage4_align_v4.py`)
- Executed **after Phase 4 Merge** with `encoder`, `decoder`, and `proj_out` 100% frozen (verified by pre/post parameter+buffer SHA-256 assertion → **strictly `0.0` transcription drift**).
- Captures exact 2 encoder layers (`8` & `18` on Nano; `8` & `24` on 2.0B Teacher) via `register_forward_hook` into sparse dict `{ts_l+1: ..., wb_l+1: ...}` (verified `0.0` max abs diff vs `output_hidden_states=True` on CPU, caching 2 tensors instead of 48 layers!).
- Runs `student.alignment_head.float()` inside `torch.amp.autocast("cuda", enabled=False)`, resets corrupted Student CTC Row `8834` (`'διαίτε'`, L2 norm `505.85` vs median `120.57`, excluded from L2-SP), masks any outlier teacher row, optimizes frame-masked output-probability CTC KL + `5×`-positive-weighted boundary soft-BCE, and verifies word-timestamp onset/offset MAE in both HF `fp32` and GGUF (`F32`-pinned `aux_ctc.*`).

---

## 3. Phase 3 — Cleanly Controlled Matched-Data/Update Leave-One-Out Ablations

All `A0–A4` runs use the **identical V4 corpus, seed, and matched example & optimizer-update budget (`1.0 ep S1 + 0.5 ep S2` with dedicated `1.0/0.5 ep` LR schedule, logging GPU-hours separately)** compared against **`V4@matched-updates`** (trained with the identical `1.0/0.5 ep` schedule — zero LR-decay confound!), plus a scaling row **`V4@matched-updates → V4@full-convergence`**:

| Run | Configuration | Causal Claim Isolated (Zero Confounds) |
| :---: | :--- | :--- |
| **A0** | **`SFT-Fixed`** (0 bugs, pure CE SFT) | Separates V2 bug fixes from V4 algorithmic gains |
| **A1** | **`V4 - BN Protection`** (`--bn-mode unmasked_train`) + **200-step Padding Sweep (`1%`/`10%`/`59%`)** | Isolates `transformers#51940` damage & disentangles length-bucketing |
| **A2** | **`V4 - Online 2.0B KD`** (`kd_alpha=0, proj_beta=0`, unconditional `ce_weight`) | Isolates Top-64 Logit + frame-masked 1024-D Projector KD |
| **A3** | **`V4 - 4-Tier LLRD & Tied-Emb Protection`** (uniform LR, `wd=0.01` on 2D/emb, keeping `wd=0.0` on 1D norms/biases) | Isolates LLRD + tied-embedding protection without norm-decay confound |
| **A4** | **`V4 - 50/30/20 EN/JA/ZH Replay Routing`** (single-tag `<|en|>`/`<|ja|>`/`<|zh|>` 100% only) | Isolates multi-prompt CS & Auto-LID routing gain on HiKE & FLEURS |
| **A5** | **`V4 S2 + Matched-Update SFT` (`--mode matched_sft` on exact Stage 3 pool) vs. `True GRPO`** | Isolates True GRPO vs. SFT on identical Stage 3 curated data & updates |
| **M0** | **Merge Ablation (`--ablation-m0-no-script-anchor`: `en_extra=0` ONLY, identical `enc_w`/`dec_w`)** | Isolates `9,946`-row ASCII embedding anchoring with 0 encoder/decoder confound |
| **C1–C3** | **Zero-Retrain Capability Checks**: (C1) `<|clean|>` vs `<|verbatim|>` prompt toggle on Gate 6B, (C2) `<|pnc|>` vs `<|nopnc|>` toggle, (C3) Pre-Stage-4 vs Post-Stage-4 10ms alignment & Row `8834` | Directly verifies each new V4 capability without extra training runs |

*(Single-seed leave-one-out runs are reported with speaker/video-grouped Bootstrap 95% CIs and paired significance tests, explicitly noting single-seed budget vs. multi-seed variance.)*

---

## 4. Phase 4 — Authoritative Global + Korean + Custom Benchmark Suite (`07_eval_v4_full_suite.py`)

### 4.1 Untouched External & Standard Benchmarks
1. **Open ASR Leaderboard (`hf-audio/esb-datasets-test-only-sorted`, 7 datasets, ~88k utt)**:
   - Full 7 datasets (`LibriSpeech clean/other`, `AMI`, `TED-LIUM v3`, `Earnings-22`, `SPGISpeech`, `VoxPopuli`, `GigaSpeech`; verify public shards & route `>29.5s` clips to `bs=1` chunked inference; run 50-clip `fp16` vs `bf16` parity check before T4 offload) on `Base Nano` vs. `KoASR-Nano V4` (`EnglishTextNormalizer` corpus WER). `A0–A5` run `LibriSpeech clean/other` + full Korean/CS/Silence suite.
2. **Zero-Shot `KsponSpeech` `eval_clean` (3,000) & `eval_other` (3,000)** (0% AI Hub in training):
   - Local raw 16kHz int16 LE `.pcm` + `eval_clean.trn`/`eval_other.trn`; orthographic `(A)/(B) → A` + noise-tag stripping; report **all 3 metrics** (space-included CER for ESPnet/Conformer parity, space-free CER, and `kocer`), clearly marking Zero-Shot V4 vs. AI-Hub-trained baselines.
3. **Zero-Shot `Google SVQ` (`ko_kr`, MSEB 2026)**:
   - Both **full official `SVQ-6520`** across 4 noise conditions AND legacy **`SVQ-1084`** subset (**0% SVQ in V4 Train/Dev**).
4. **`TeamUNIVA/ko_asr_benchmarks` (16 kHz & 8 kHz, `kocer` + Raw CER)** (`CV-ko` 564, `FLEURS-ko` 382, `Zeroth test` 449) & **`thetaone-ai/HiKE`** (EACL 2026, 1,121 clips, with KO vs. EN token CER breakdown).
5. **6-Language `google/fleurs` Non-Regression** (`ko_kr`, `en_us`, `fr_fr`, `de_de`, `ja_jp`, `cmn_hans_cn`, **`suppress_tokens = None` primary** + ON comparison).
6. **NEW Gate 6B (Headline Multi-Speaker Human-Annotated Clean vs. Verbatim Benchmark, `N = 481`)**:
   - Extracted from **100% human-transcribed `KsponSpeech eval_clean.trn`** utterances containing explicit human filler (`어/`, `음/`, `아/`, `그/`, `뭐/`) and stutter (`w+`) annotations → zero-shot, multi-speaker, 0% LLM/teacher circularity! Measures (a) `<|verbatim|>` filler preservation, (b) `<|clean|>` filler removal, (c) non-filler content-word CER non-regression, (d) 1:1 word-LCS cleanliness.

### 4.2 Development-Informed Diagnostic & Hardware Benchmarks + External Baselines
- **Diagnostic & Longitudinal Device Gates**: `Gate 1 Silence-290` (`suppress_tokens=None`), `Gate 2A AirPods-44` (reconciled with 53-clip superset), `Gate 2C X1C Built-In`, `Gate 5 Personal Names 3-Part`, `Gate 6A X1C Longitudinal Single-Speaker Clean/Verbatim` (`hex_id 462–504`), and **`KoPop-Bench-200` (`N = 208`)** + human-checked word-timestamp onset/offset MAE (HF `fp32` & GGUF `F32`-pinned `aux_ctc` + `Q8_0`).
- **External Korean Baselines**: `ghost613/whisper-large-v3-turbo-korean` (`809M`), `seastar105/whisper-medium-ko-zeroth` (`769M`), `FunAudioLLM/SenseVoiceSmall` (`234M`, `rich_transcription_postprocess`), `TeamUNIVA/qwen3_asr_1.7b_ko` (`1.7B`) + existing 8 sub-1B models & 2.0B Teacher.
- **Statistical Rigor**: Per-utterance JSONL dumps for all models → **speaker/video-grouped Bootstrap 95% CIs** + **paired permutation / MAPSSWE p-values with Holm-Bonferroni correction**.

---

## 5. Safely Bounded Compute Schedule (Zero Auto-Delete Fuse Risk, Preflight-Verified)

Every session runs a **Step-0 worst-case VRAM & throughput preflight** (`bs=4 × 29.5s` audio + `448`-token labels) and auto-`rsync`s checkpoints/shards to workstation `/data/koasr_vnext/v4/`:

| Session | Workload | Resource & Safety Fuse | Realistic Wall-Clock | Est. Cost |
| :---: | :--- | :--- | :---: | :---: |
| **Phase 1A** | 65.2k 3-Teacher STT (`Cohere-2.0B` single `<|verbatim|>` KO + 20.3k PnC + dual EN + `Qwen3-ASR-1.7B`; `faster-whisper-v3` parallel on Kaggle T4×2; `Voxtral` Tier-2/3 local) | **GCP Spot L4 24GB** (`200GB` disk, `maxRunDuration=8h`) + **Kaggle Free T4×2** | ~4.2–5.2h | `~$1.5` GCP (`$0` Kaggle) |
| **Phase 1B** | Self-hosted `Qwen3-14B-AWQ` (`enable_thinking=False`) Tier-2 Judge & `<|clean|>` Pairs + Post-Relabel Zero-Leakage Gate | **GCP Spot L4 24GB** (`maxRunDuration=5h`, 200-clip throughput preflight first) | ~1.5–2.5h | `~$0.7` GCP |
| **Phase 2A-1** | **Stage 1** Foundation Distillation (`2.5–3.5 ep` to $J_{\text{dev}}$ early stop) | **GCP On-Demand L4 24GB** (**`maxRunDuration=15h`**, 0% preemption) | ~9.5–12.5h | `~$9.5–11.5` GCP |
| **Phase 2A-2** | **Stage 2** Multi-Domain Anchored Annealing (`1.0–1.5 ep` to $J_{\text{dev}}$ early stop) | **GCP On-Demand L4 24GB** (**`maxRunDuration=8h`**, 0% preemption) | ~3.5–5.0h | `~$3.5–4.5` GCP |
| **Phase 2B-1** | **Stage 3** True GRPO (`800–1,200 steps`, utterance-chunked, resumable cursor) | **GCP On-Demand L4 24GB** (**`maxRunDuration=9h`**, 0% preemption) | ~4.5–6.5h | `~$4.5–6.0` GCP |
| **Phase 2B-2** | **Phase 4 Merge** + **Stage 4 Post-Merge 10ms Alignment Distillation** (`fp32`) | **GCP On-Demand L4 24GB** (**`maxRunDuration=4h`**) | ~1.5–2.0h | `~$1.5–1.8` GCP |
| **Phase 3** | **`V4@matched-updates` + `A0–A4` + `A5` (`~25–28 L4h` total)** + zero-retrain `M0`, `C1–C3` | **`13:30+ KST` Colab Ultra unlock**: **Colab Ultra L4/A100 (`2–3` parallel)** + **GCP Spot L4 (`1`)** | ~6–8h | `~$3.5` GCP + `~65–95 CU` Colab |
| **Phase 4** | Full ESB (`Base` vs `V4`) + Zero-Shot `KsponSpeech` + Zero-Shot `SVQ-6520` + `Gate 6B` + All Gates & External SOTA | **GCP Spot L4 (`maxRunDuration=8h`)** + **Kaggle Free T4×2** | ~5–7h | `~$2.0` GCP (`$0` Kaggle) |

- **Total Realistic Budget**: **`~$27–32` GCP credit** (≈ `₩38,000–45,000` of `₩201,537 ≈ $145` free credit balance, **`$0` real card charge**) + **`~65–95 CU` Colab Ultra** (of `~2,500 CU`) + **Kaggle Free (`$0`)**.
- **Hard Resource Rule**: GCP `ultra-ml-lab` quota is `GPUS_ALL_REGIONS = 0/1`, `L4 = 1` (`A100 = 0/0`). Never touch other threads' active Colab sessions (`arena-t4-hm/2/3`). Delete every VM immediately upon `rsync` completion via GPU Master.
