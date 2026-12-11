# KoASR-Nano-450M V4 — Data, Teacher & Benchmark Attribution Manifest

> **License & Provenance Guarantee**: Every audio waveform, ground-truth transcript, synthetic prompt, background noise track, and teacher-generated pseudo-label used to train or select **KoASR-Nano-450M V4** (`Apache-2.0`) is **100% commercially permissive** (`CC-BY-4.0`, `CC-BY-3.0`, `CC0-1.0`, `Public Domain`, `MIT`, `Apache-2.0`, or first-party author-owned audio released under `CC-BY-4.0`).
> - **0% Non-Commercial (`NC`) or ShareAlike (`SA`) audio/music**
> - **0% AI Hub restricted datasets in training or dev** (`KsponSpeech` is strictly zero-shot local evaluation only)
> - **0% Copyrighted K-Pop in training or dev** (`KoPop-Bench-200` is strictly zero-shot local evaluation only)
> - **0% Closed/Proprietary Third-Party STT or LLM APIs in V4 training labels** (all legacy Soniox/API transcripts were stripped and regenerated strictly via self-hosted `Apache-2.0` / `MIT` open-weight models)

---

## 1. Fail-Closed Source → License Allowlist (V4 Train & $J_{\text{dev}}$ Pools)

`01_build_v4_master_pool_and_dev_split.py` enforces an explicit fail-closed `SOURCE_LICENSE_ALLOWLIST`. Any unknown source or any record carrying an `NC`, `SA`, or restricted tag raises an immediate fatal exception during manifest assembly.

### 1.1 Human-Verified Commercial-Safe Sources (Train + Official $J_{\text{dev}}$ Folds)

| Canonical `source` | Split(s) (`<= 27.5s` Decontaminated) | Lang | Exact License | Label Treatment | Attribution & Upstream Link |
| :--- | :--- | :---: | :--- | :--- | :--- |
| `zeroth_korean_train` | Train (`16,302`) & `zeroth_dev` (`390`, 7 disjoint speakers) | `ko` | `CC-BY-4.0` | Human-verified (`nopnc` read speech; exact monotonic + bipartite speaker/prompt isolation via `kresnik/zeroth_korean`) | **Zeroth-Korean** (OpenSLR-40), created by Lucas Jo (Atlas Guide) & Good Listener. [openslr.org/40](https://www.openslr.org/40/) · [Bingsu/zeroth-korean](https://huggingface.co/datasets/Bingsu/zeroth-korean) · [kresnik/zeroth_korean](https://huggingface.co/datasets/kresnik/zeroth_korean) |
| `taps_acoustic` | Train (`3,968`, 40 speakers) & `taps_dev` (`999`, 10 disjoint speakers) | `ko` | `CC-BY-4.0` | Human-verified acoustic microphone channel only (**100% of `taps_throat` accelerometer clips excluded**; crossing sentences/5-grams purged from Train) | **TAPS (Throat and Acoustic Pairing Speech Dataset)**, Korean paired speech corpus (acoustic condenser mic subset only). [huggingface.co/datasets/yskim3271/Throat_and_Acoustic_Pairing_Speech_Dataset](https://huggingface.co/datasets/yskim3271/Throat_and_Acoustic_Pairing_Speech_Dataset) |
| `google_fleurs_ko_train` / `google_fleurs_ko_dev` | Train (`2,304`) & `google_fleurs_ko_dev` (`224`) | `ko` | `CC-BY-4.0` | Human-verified punctuated encyclopedic read speech | **Google FLEURS (`ko_kr`)**, Conneau et al. (SLT 2022). [huggingface.co/datasets/google/fleurs](https://huggingface.co/datasets/google/fleurs) |
| `common_voice_19_ko_train` / `common_voice_19_ko_dev` | Train (`1,269`, 55 clients) & `cv19_ko_dev` (`316`, 5 disjoint clients; `0` `client_id` or sentence overlap across `train`/`dev`/`test`) | `ko` | `CC0-1.0` | Human-validated crowd speech (`down_votes == 0` filter on `other.tsv`; parenthetical Hanja stripped) | **Mozilla Common Voice Corpus 19.0 (`ko`)**, dedicated to the public domain under CC0-1.0. [commonvoice.mozilla.org](https://commonvoice.mozilla.org/) · [fsicoli/common_voice_19_0](https://huggingface.co/datasets/fsicoli/common_voice_19_0) |
| `google_fleurs_en_us_train` / `google_fleurs_en_us_dev` | Train (`2,559`) & `fleurs_en_us_dev` (`379`) | `en` | `CC-BY-4.0` | Human-verified true-case punctuated English replay | **Google FLEURS (`en_us`)**, Conneau et al. (SLT 2022). [huggingface.co/datasets/google/fleurs](https://huggingface.co/datasets/google/fleurs) |
| `google_fleurs_ja_jp_train` / `google_fleurs_ja_jp_dev` | Train (`750`) & `fleurs_ja_jp_dev` (`240`) | `ja` | `CC-BY-4.0` | Human-verified Japanese replay & $J_{\text{dev}}$ CJK non-regression fold | **Google FLEURS (`ja_jp`)**, Conneau et al. (SLT 2022). [huggingface.co/datasets/google/fleurs](https://huggingface.co/datasets/google/fleurs) |
| `google_fleurs_cmn_hans_cn_train` / `google_fleurs_cmn_hans_cn_dev` | Train (`750`) & `fleurs_cmn_hans_cn_dev` (`240`) | `zh` | `CC-BY-4.0` | Human-verified Simplified Mandarin replay & $J_{\text{dev}}$ CJK non-regression fold | **Google FLEURS (`cmn_hans_cn`)**, Conneau et al. (SLT 2022). [huggingface.co/datasets/google/fleurs](https://huggingface.co/datasets/google/fleurs) |
| `v4_dev_silence_100` | `v4_dev_silence_100` (`100` clips, $J_{\text{dev}}$ hallucination safety gate) | `silence` | `CC0-1.0` | First-party deterministic synthetic digital dither, HVAC room-tone, and ambient mic floor (`seeds 2026121000..2026121099`, `human_gt_text=""`) | Generated deterministically by `KoASR-Nano` V4 pipeline (`/data/koasr_vnext/v4/audio_extra/dev_silence_100/`). |

### 1.2 Open-Weight Multi-Teacher Relabeled Audio Sources (V4 Train Only — `0` Clips in $J_{\text{dev}}$)

All sources below have `human_verified = False`, `human_gt_text = None`, and `needs_open_relabel = True` in `v4_train_pool.jsonl`. Legacy pseudo-labels are completely discarded and replaced by our self-hosted `Apache-2.0` / `MIT` multi-teacher ensemble (`03_relabel_and_clean_pairs_v4.py`).

| Canonical `source` | Lang | Exact License | Provenance & Attribution Link |
| :--- | :---: | :--- | :--- |
| `youtube_ccby` | `ko` | `CC-BY-3.0` | Curated Korean tech/science/policy YouTube videos explicitly licensed under **YouTube Creative Commons Attribution (CC BY 3.0)**; per-video URLs, channel IDs, titles, and timestamps archived in `/data/koasr_vnext/manifests/ccby_provenance.jsonl` (excluding all 69 `eval_real_names` holdout `video_id`s). |
| `wikimedia_ccby` | `ko` | `CC-BY-3.0` | Korean interview and public broadcast clips from **Wikimedia Commons** licensed under `CC-BY-3.0`; full file URLs and titles archived in `/data/koasr_vnext/manifests/wikimedia_ccby_provenance.jsonl`. |
| `voa_korean_pd` | `ko` | `Public Domain` | **Voice of America (VOA) Korean Service** (USAGM) broadcasts — U.S. Federal Government works in the worldwide public domain pursuant to `17 U.S.C. § 105`. [voakorea.com](https://www.voakorea.com/) |
| `librivox_korean_pd` | `ko` | `Public Domain` | **LibriVox** volunteer Korean audiobooks dedicated to the Public Domain (`CC0` / Public Domain Mark 1.0) reading public-domain Korean literary works by **Na Do-hyang** (나도향, d. 1926), **Hyun Jin-geon** (현진건, d. 1943), and **Ahn Guk-seon** (안국선, *Geumsu Hoeuirok*, 1908). [librivox.org](https://librivox.org/) |
| `nhatminh_yodas2_tiera` / `nhatminh_yodas2_cs` | `ko` | `CC-BY-3.0` | Korean & Korean-English code-switching subsets derived from **YODAS / YODAS2** Creative Commons (`CC-BY-3.0`) speech shards (incl. `wave7_cs_delta_clean` audio with legacy Soniox text stripped; strictly decontaminated against `eval_texts_nhatminh_holdout.jsonl`). [espnet/yodas2](https://huggingface.co/datasets/espnet/yodas2) |
| `minds14_ko` | `ko` | `CC-BY-4.0` | **PolyAI/minds14 (`ko-KR`)** e-banking spoken queries (`579` clips). Demoted from `HUMAN_VERIFIED_SOURCES` in V4 after forensic audit identified noisy upstream ASR transcripts (`"돈을 출근"`, `"atms 도일출"`); audio retained under `CC-BY-4.0` and relabeled via V4 3-teacher open-weight ensemble. [PolyAI/minds14](https://huggingface.co/datasets/PolyAI/minds14) |
| `x1c_hex_vibecoding` / `x1c_hex_meeting` / `x1c_voxtype_failed` / `x1c_builtin_train_ko_cs` / `x1c_builtin_train_en_accent` / `x1c_hex_vibecoding_delta20261210` (`hex_id 320–396`) | `ko`, `en` | `CC-BY-4.0` (First-Party Owner-Recorded) | First-party ThinkPad X1 Carbon built-in array mic & real dictation recordings authored and owned 100% by the project author (`minpeter`) and released under `CC-BY-4.0`. Chronologically & parent-recording isolated from `device_dev_silver` (`397–461`), `gate_6a_2c_test` (`462–504`), `eval_x1c_builtin_20261208`, and `eval_airpods44`. |

---

## 2. Background Noise, BGM & Synthetic TTS Provenance Rules

1. **MUSAN (`OpenSLR-17`) Per-File License Filter (`0% NC / 0% SA`)**:
   - Upstream **MUSAN** (Snyder et al., 2015; [openslr.org/17](https://www.openslr.org/17/)) aggregates `speech/` (LibriVox/US Gov Public Domain), `noise/` (FreeSound `CC0` / US Gov Public Domain), and `music/` (Jamendo & Western Art Music). Crucially, upstream `music/ANNOTATIONS` includes Jamendo tracks licensed under **`CC-BY-NC` and `CC-BY-SA`**, which are incompatible with `Apache-2.0` commercial training.
   - **Mandatory V4 Filter Rule**: Every noise/BGM mixing script parses the per-directory `ANNOTATIONS` file before loading any waveform and **admits strictly files whose license column is in `{"CC0", "Public Domain", "Public Domain Mark 1.0", "CC-BY", "CC-BY-3.0", "CC-BY-4.0"}`**, rejecting 100% of `NC` and `SA` tracks fail-closed.
2. **Synthetic Multi-Speaker Korean Personal Names (`Qwen3-TTS`, `Apache-2.0`)**:
   - Generated exclusively with self-hosted open-weight **`Qwen/Qwen3-TTS`** (`Apache-2.0`) using built-in / `CC0` voice presets over compositional Korean personal-name and technical prompts filtered through `ZeroLeakageBlocker` (excluding all legacy `vibe_coding_cs` Hangul-transliterated English loanword prompts).

---

## 3. Self-Hosted Open-Weight Models Used for V4 Relabeling & Distillation

Zero third-party hosted APIs (`Soniox`, `ElevenLabs`, `Solar`, `OpenAI`, `DeepSeek API`, `Qwen-Max API`) are used anywhere in V4 training data construction:

| Role | Model Repository | License | Usage in V4 |
| :--- | :--- | :---: | :--- |
| Base Student Architecture | `CohereLabs/cohere-transcribe-2.0-nano` | `Apache-2.0` | 450M parameter initialization checkpoint (`CohereAsrV2`). |
| Primary STT & Online KD Teacher | `CohereLabs/cohere-transcribe-2.0` | `Apache-2.0` | 2.0B Teacher for Phase 1A single-encoder dual (`<|verbatim|>` + `<|clean|>`) decoding, Stage 1/2 Top-64 Logit & 1024-D Projector KD, and Stage 4 10ms alignment distillation. |
| Secondary Orthogonal STT Teacher | `Qwen/Qwen3-ASR-1.7B` | `Apache-2.0` | Phase 1A multi-family acoustic consensus teacher. |
| Tertiary Orthogonal STT Teacher | `Systran/faster-whisper-large-v3` (`openai/whisper-large-v3`) | `MIT` | Phase 1A CTranslate2 Whisper Large-v3 consensus teacher. |
| Optional Tier-2/3 STT Tie-Breaker | `mistralai/voxtral-mini-2602` | `Apache-2.0` | Self-hosted local endpoint (`10.10.10.10:8787`) queried strictly on Tier-2/3 teacher disagreements. |
| LLM Arbitrator & Deletion-Only `<|clean|>` Generator | `Qwen/Qwen3-14B-AWQ` | `Apache-2.0` | Self-hosted on L4 24GB (`vLLM`, `enable_thinking=False`) for Tier-2 transcript arbitration and deletion-only Korean disfluency stripping guarded by `is_word_subsequence` and `deletion_ratio <= 0.45`. |

---

## 4. Strictly Isolated Zero-Shot & Holdout Evaluation Benchmarks (`0%` Train / `0%` $J_{\text{dev}}$)

All evaluation benchmarks below are enforced by `ZeroLeakageBlocker` **both before and after Phase 1 relabeling** (exact normalized text & NFD-Jamo for `len >= 2`, word 5-grams, char 3-gram Jaccard `>= 0.48`, `video_id`, `parent_id`, `client_id`, and `pcm_sha256`):

| Benchmark | Clips | Upstream License | V4 Isolation & Legal Boundary |
| :--- | :---: | :--- | :--- |
| **Google SVQ (`ko_kr`) — `SVQ-6520` & `SVQ-1084`** | `6,520` (`1,084` legacy subset) | `CC-BY-4.0` ([google/svq](https://huggingface.co/datasets/google/svq)) | **100% Held Out in V4 (`0` clips in Train, `0` in Dev)**. Forensic audit (`v3_svq_forensic_audit.json`) proved all 28 speakers and `787/788` prompts overlapped in V3's 80/20 utterance split; V4 evaluates SVQ strictly zero-shot (`0` speaker overlap, `0` prompt overlap). |
| **`KsponSpeech` (`eval_clean`, `eval_other`, & `Gate 6B` Human Disfluency)** | `3,000` + `3,000` (`481` in Gate 6B) | AI Hub Research/Eval Terms | **Strictly Local Zero-Shot Evaluation Only (`0%` AI Hub audio or text in V4 Train/Dev; never redistributed)**. Both orthographic `(A)` and phonetic `(B)` forms of all 6,000 eval transcripts are blocked in `ZeroLeakageBlocker`. |
| **`KoPop-Bench-200`** | `208` | Copyrighted Commercial Audio (Local Eval Only); Public Metadata `CC-BY-4.0` | **Strictly Local Zero-Shot BGM/Vocal Robustness Evaluation Only (`0%` K-Pop audio or lyrics in V4 Train/Dev; no copyrighted audio or lyrics redistributed)**. All `youtube_id`s blocked in `ZeroLeakageBlocker`. |
| **`TeamUNIVA/ko_asr_benchmarks`** | `1,395` (`CV-ko` 564, `FLEURS-ko` 382, `Zeroth test` 449) | `CC0-1.0` / `CC-BY-4.0` | Official public Korean ASR test splits; 100% blocked in `ZeroLeakageBlocker` (including CV19 `test.tsv` `client_id`s). |
| **`thetaone-ai/HiKE`** (EACL 2026) | `1,121` | Benchmark Eval License ([thetaone-ai/HiKE](https://huggingface.co/datasets/thetaone-ai/HiKE)) | Korean-English code-switching evaluation benchmark; 100% text-blocked in `ZeroLeakageBlocker`. |
| **Open ASR Leaderboard (`hf-audio/esb-datasets-test-only-sorted`) & 6-Lang `FLEURS` Test** | `~88,000` + 6 FLEURS test sets | `CC-BY-4.0` / `CC0` / Standard Eval Licenses | Untouched external English & multilingual (`ko_kr`, `en_us`, `fr_fr`, `de_de`, `ja_jp`, `cmn_hans_cn`) confirmation benchmarks; `en_us`, `ja_jp`, and `cmn_hans_cn` test transcripts blocked in `ZeroLeakageBlocker`. |
| **First-Party & Corpus Diagnostic Gates (`Silence-290`, `AirPods-44`, `Real-Names-67+7`, `X1C-20261208`, `X1C-20261210` `462–504`)** | `290` + `44` + `74` + `37` + `43` | `CC-BY-4.0` / `CC-BY-3.0` | Whole `video_id` (all 69 Real-Names videos), whole `parent_id` (stripping `__segXX`), `pcm_sha256`, and transcripts blocked across Train and Dev. |
