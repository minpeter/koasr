# KoASR V5.1.3 (`Nano 450M` & `Pico 300M`) — Data, Teacher & Benchmark Attribution Manifest

> **License & Provenance Guarantee**: Every audio waveform, ground-truth transcript, synthetic prompt, background noise track, and teacher-generated pseudo-label used to train, distill, or select **KoASR-Nano-450M (V5.1.3)** and **KoASR-Pico-300M (V5.1.3)** (`Apache-2.0`) is **100% commercially permissive** (`CC-BY-4.0`, `CC-BY-3.0`, `CC0-1.0`, `Public Domain`, `MIT`, `Apache-2.0`, or first-party author-owned audio released under `CC-BY-4.0`).
> - **0% Non-Commercial (`NC`) or ShareAlike (`SA`) audio/music**
> - **0% AI Hub restricted datasets in training or dev** (`KsponSpeech` and `Gate 6B` are strictly zero-shot local evaluation only)
> - **0% Copyrighted K-Pop in training or dev** (`KoPop-Bench-200` is strictly zero-shot local evaluation only)
> - **0% Google SVQ in training or dev** (`SVQ-6520` is strictly zero-shot evaluation only)
> - **0% Closed/Proprietary Third-Party STT, TTS, or LLM APIs in V5.1.3 public training data** (all pseudo-labels and synthetic speech are generated strictly via self-hosted `Apache-2.0` / `MIT` open-weight models)

---

## 1. Fail-Closed Source → License Allowlist (Train & Leak-Free $J_{\text{dev}}$ Pools)

An explicit fail-closed `SOURCE_LICENSE_ALLOWLIST` is enforced before every training run. Any unknown source or any record carrying an `NC`, `SA`, `PRO`, or restricted tag raises an immediate fatal exception during manifest assembly.

### 1.1 Human-Verified Commercial-Safe Sources (Train + Official $J_{\text{dev}}$ Folds)

| Canonical `source` | Split(s) (`<= 27.5s` Decontaminated) | Lang | Exact License | Label Treatment | Attribution & Upstream Link |
| :--- | :--- | :---: | :--- | :--- | :--- |
| `zeroth_korean_train` | Train (`16,302`) & `zeroth_dev` (`390`, 7 disjoint speakers) | `ko` | `CC-BY-4.0` | Human-verified (`nopnc` read speech; exact monotonic + bipartite speaker/prompt isolation) | **Zeroth-Korean** (OpenSLR-40), created by Lucas Jo (Atlas Guide) & Good Listener. [openslr.org/40](https://www.openslr.org/40/) · [kresnik/zeroth_korean](https://huggingface.co/datasets/kresnik/zeroth_korean) |
| `taps_acoustic` | Train (`3,968`, 40 speakers) & `taps_dev` (`999`, 10 disjoint speakers) | `ko` | `CC-BY-4.0` | Human-verified acoustic condenser mic channel only (**100% of `taps_throat` accelerometer clips excluded**; crossing sentences/5-grams purged from Train) | **TAPS (Throat and Acoustic Pairing Speech Dataset)**. [huggingface.co/datasets/yskim3271/Throat_and_Acoustic_Pairing_Speech_Dataset](https://huggingface.co/datasets/yskim3271/Throat_and_Acoustic_Pairing_Speech_Dataset) |
| `google_fleurs_ko` | Train (`2,304`) & `dev` (`224`) | `ko` | `CC-BY-4.0` | Human-verified punctuated encyclopedic read speech | **Google FLEURS (`ko_kr`)**, Conneau et al. (SLT 2022). [huggingface.co/datasets/google/fleurs](https://huggingface.co/datasets/google/fleurs) |
| `common_voice_19_ko` | Train (`1,269`, 55 clients) & `dev` (`316`, 5 disjoint clients; `0` `client_id` or sentence overlap across `train`/`dev`/`test`) | `ko` | `CC0-1.0` | Human-validated crowd speech (`down_votes == 0` filter; parenthetical Hanja stripped) | **Mozilla Common Voice Corpus 19.0 (`ko`)**, CC0-1.0 public domain dedication. [commonvoice.mozilla.org](https://commonvoice.mozilla.org/) |
| `google_fleurs_en_us` | Train (`2,559`) & `dev` (`379`) | `en` | `CC-BY-4.0` | Human-verified true-case punctuated English replay | **Google FLEURS (`en_us`)**, Conneau et al. (SLT 2022). [huggingface.co/datasets/google/fleurs](https://huggingface.co/datasets/google/fleurs) |
| `google_fleurs_fr_fr` | Train (`1,200`) & `dev` (`120` held-out validation slice) | `fr` | `CC-BY-4.0` | Human-verified French replay added in V5.1.x to prevent European-language drift | **Google FLEURS (`fr_fr`)**, Conneau et al. (SLT 2022). [huggingface.co/datasets/google/fleurs](https://huggingface.co/datasets/google/fleurs) |
| `google_fleurs_de_de` | Train (`1,100`) & `dev` (`120` held-out validation slice) | `de` | `CC-BY-4.0` | Human-verified German replay added in V5.1.x to prevent European-language drift | **Google FLEURS (`de_de`)**, Conneau et al. (SLT 2022). [huggingface.co/datasets/google/fleurs](https://huggingface.co/datasets/google/fleurs) |
| `google_fleurs_ja_jp` | Train (`750`) & `dev` (`240`) | `ja` | `CC-BY-4.0` | Human-verified Japanese replay & $J_{\text{dev}}$ CJK non-regression fold | **Google FLEURS (`ja_jp`)**, Conneau et al. (SLT 2022). [huggingface.co/datasets/google/fleurs](https://huggingface.co/datasets/google/fleurs) |
| `google_fleurs_cmn_hans_cn` | Train (`750`) & `dev` (`240`) | `zh` | `CC-BY-4.0` | Human-verified Simplified Mandarin replay & $J_{\text{dev}}$ CJK non-regression fold | **Google FLEURS (`cmn_hans_cn`)**, Conneau et al. (SLT 2022). [huggingface.co/datasets/google/fleurs](https://huggingface.co/datasets/google/fleurs) |
| `dev_silence_100` | `100` clips ($J_{\text{dev}}$ hallucination safety gate) | `silence` | `CC0-1.0` | First-party deterministic synthetic digital zeros, dither, HVAC room-tone, and ambient mic floor (`human_gt_text=""`) | Generated deterministically by the KoASR pipeline. |

### 1.2 Open-Weight Multi-Teacher Relabeled Audio Sources (Train Only — `0` Clips in $J_{\text{dev}}$)

All sources below have `human_verified = False`, `human_gt_text = None`, and are relabeled exclusively via our self-hosted `Apache-2.0` / `MIT` multi-teacher ensemble (with technical English orthographic normalization applied in V5.1.3 to clean up Hangul-transliterated English acronyms):

| Canonical `source` | Lang | Exact License | Provenance & Attribution Link |
| :--- | :---: | :--- | :--- |
| `youtube_ccby` | `ko` | `CC-BY-3.0` | Curated Korean tech/science/policy YouTube videos explicitly licensed under **YouTube Creative Commons Attribution (CC BY 3.0)** (excluding all 69 `eval_real_names` holdout `video_id`s). |
| `wikimedia_ccby` | `ko` | `CC-BY-3.0` | Korean interview and public broadcast clips from **Wikimedia Commons** licensed under `CC-BY-3.0`. |
| `voa_korean_pd` | `ko` | `Public Domain` | **Voice of America (VOA) Korean Service** (USAGM) broadcasts — U.S. Federal Government works in the worldwide public domain pursuant to `17 U.S.C. § 105`. [voakorea.com](https://www.voakorea.com/) |
| `librivox_korean_pd` | `ko` | `Public Domain` | **LibriVox** volunteer Korean audiobooks dedicated to the Public Domain (`CC0` / Public Domain Mark 1.0) reading public-domain Korean literary works by **Na Do-hyang** (d. 1926), **Hyun Jin-geon** (d. 1943), and **Ahn Guk-seon** (*Geumsu Hoeuirok*, 1908). [librivox.org](https://librivox.org/) |
| `yodas2_tiera` / `yodas2_cs` | `ko` | `CC-BY-3.0` | Korean & Korean–English code-switching subsets derived from **YODAS / YODAS2** Creative Commons (`CC-BY-3.0`) speech shards, strictly decontaminated against all evaluation holdouts. [espnet/yodas2](https://huggingface.co/datasets/espnet/yodas2) |
| `minds14_ko` | `ko` | `CC-BY-4.0` | **PolyAI/minds14 (`ko-KR`)** e-banking spoken queries (`579` clips), relabeled via the open-weight 3-teacher ensemble. [PolyAI/minds14](https://huggingface.co/datasets/PolyAI/minds14) |
| First-party owner-recorded dictation (`x1c_builtin_train`) | `ko`, `en` | `CC-BY-4.0` | First-party built-in microphone dictation recordings (`206` clips) authored and owned 100% by the project author (`minpeter`) and released under `CC-BY-4.0`. Chronologically and parent-recording isolated from all test splits (`Gate 2C`, `Gate 6A`, `AirPods-53`). |

---

## 2. Background Noise, BGM & Open-Weight Synthetic TTS Provenance (V5.1.3)

1. **MUSAN (`OpenSLR-17`) Per-File License Filter (`0% NC / 0% SA`)**:
   - Upstream **MUSAN** (Snyder et al., 2015; [openslr.org/17](https://www.openslr.org/17/)) includes Jamendo music tracks under `CC-BY-NC` and `CC-BY-SA`, which are incompatible with `Apache-2.0` commercial training.
   - **Mandatory Fail-Closed Filter**: Every noise/BGM mixing script parses per-directory `ANNOTATIONS` files before loading any waveform and **admits strictly files licensed under `{"CC0", "Public Domain", "Public Domain Mark 1.0", "CC-BY", "CC-BY-3.0", "CC-BY-4.0"}`** (`929` noise + `327` music tracks admitted, `0` NC/SA/unannotated tracks admitted).
2. **V4 Synthetic Multi-Speaker Korean Personal Names (`5,500` clips, `Apache-2.0`)**:
   - Generated exclusively with self-hosted open-weight **`Qwen/Qwen3-TTS`** (`Apache-2.0`) over compositional Korean personal-name prompts filtered through `ZeroLeakageBlocker` (disjoint from all 240 `Gate 5B` unseen evaluation names).
3. **V5.1.3 Open Bilingual KO–EN Code-Switching & Hotword Corpus (`7,937` clips / `13.32 h`, `100% Apache-2.0`)**:
   - Synthesized entirely on self-hosted GPUs using **3 open-weight `Qwen/Qwen3-TTS-1.7B` (`Apache-2.0`) engines across 80 distinct voices**:
     - `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (`2,700` clips): Zero-shot voice cloning from 48 real `CC-BY-4.0` / `CC0-1.0` Korean speakers (`Zeroth-Korean`, `TAPS`, `Common Voice 19`).
     - `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` (`3,237` clips): 8 built-in studio speakers (`aiden`, `dylan`, `eric`, `ono_anna`, `ryan`, `serena`, `sohee`, `uncle_fu`).
     - `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` (`2,000` clips): 24 diverse bilingual Korean–English speaking personas across developer, office, finance, medical, and everyday dictation domains.
   - Every prompt is checked through `ZeroLeakageBlocker` against `HiKE`, `TeamUNIVA`, `FLEURS`, `Gate 5B`, `Gate 6A`, `Gate 6B`, `AirPods-53`, and `X1C` (`0` overlap).

---

## 3. Self-Hosted Open-Weight Models Used for Relabeling, Synthesis & Distillation

Zero third-party hosted APIs (`Soniox`, `ElevenLabs`, `OpenAI`, `Gemini`, `Solar`, `DeepSeek API`, `Qwen-Max API`) are used anywhere in the `Apache-2.0` (`KoASR-Nano-450M` and `KoASR-Pico-300M`) training pipelines:

| Role | Model Repository | License | Usage in V5.1.3 |
| :--- | :--- | :---: | :--- |
| Base Student Architecture | `CohereLabs/cohere-transcribe-2.0-nano` | `Apache-2.0` | 456M (`24L/4L`) initialization for `KoASR-Nano-450M`; pruned `14L/4L` (`308M`) initialization for `KoASR-Pico-300M`. |
| Primary STT & Online KD Teacher | `CohereLabs/cohere-transcribe-2.0` | `Apache-2.0` | 2.0B teacher for dual (`<|verbatim|>` + `<|clean|>`) decoding, online Top-64 logit & 1024-D projector KD, and Stage 4 10ms alignment distillation. |
| Pico Online Distillation Teacher | `minpeter/koasr-nano-450m` (`V5.1.3`) | `Apache-2.0` | 456M pure `Apache-2.0` online KD teacher for `KoASR-Pico-300M (V5.1.3)`. |
| Secondary & Tertiary STT Teachers | `Qwen/Qwen3-ASR-1.7B`, `openai/whisper-large-v3`, `mistralai/voxtral-mini-2602` | `Apache-2.0` / `MIT` | Self-hosted multi-family acoustic consensus relabeling. |
| Deletion-Only `<|clean|>` Arbitrator | `Qwen/Qwen3-14B-AWQ` | `Apache-2.0` | Self-hosted `vLLM` deletion-only Korean disfluency stripping guarded by `is_word_subsequence` and `deletion_ratio <= 0.45`. |
| Synthetic Speech Generators | `Qwen/Qwen3-TTS-12Hz-1.7B-{Base,CustomVoice,VoiceDesign}` | `Apache-2.0` | Self-hosted synthesis of the 5,500 personal-name clips and 7,937 bilingual KO–EN code-switching clips. |

---

## 4. Strictly Isolated Zero-Shot & Holdout Evaluation Benchmarks (`0%` Train / `0%` $J_{\text{dev}}$)

All evaluation benchmarks below are enforced by `ZeroLeakageBlocker` (exact normalized text & NFD-Jamo for `len >= 2`, word 5-grams, char 3-gram Jaccard `>= 0.48`, `video_id`, `parent_id`, `client_id`, and `pcm_sha256`):

| Benchmark | Clips | Upstream License | Isolation & Legal Boundary |
| :--- | :---: | :--- | :--- |
| **`TeamUNIVA/ko_asr_benchmarks`** (`16k` & `8k`) | `1,395` (`CV-ko` 564, `FLEURS-ko` 382, `Zeroth test` 449) | `CC0-1.0` / `CC-BY-4.0` | Official public Korean ASR test splits; 100% blocked in `ZeroLeakageBlocker`. |
| **`thetaone-ai/HiKE`** (EACL 2026) | `1,121` | Benchmark Eval License ([thetaone-ai/HiKE](https://huggingface.co/datasets/thetaone-ai/HiKE)) | Korean–English code-switching evaluation benchmark; 100% text-blocked in `ZeroLeakageBlocker`. |
| **6-Language `google/fleurs` Test** | `ko_kr`, `en_us`, `ja_jp`, `de_de`, `fr_fr`, `cmn_hans_cn` | `CC-BY-4.0` | Official test splits; all test transcripts blocked in `ZeroLeakageBlocker`. |
| **`KsponSpeech` (`Gate 6B` Human Disfluency)** | `481` (`632` annotated fillers/stutters) | AI Hub Research/Eval Terms | **Strictly local zero-shot evaluation only (`0%` AI Hub audio or text in Train/Dev; never redistributed)**. |
| **Google SVQ (`ko_kr`) — `SVQ-6520`** | `6,520` | `CC-BY-4.0` ([google/svq](https://huggingface.co/datasets/google/svq)) | **100% held out (`0` clips in Train or Dev)** for true zero-shot evaluation. |
| **Hardware, Silence & Hotword Gates (`Silence-290`, `AirPods-53`, `X1C-BuiltIn-37`, `Gate 6A-43`, `Gate 5B-240`)** | `290` + `53` + `37` + `43` + `240` | `CC-BY-4.0` / `CC0-1.0` / `Apache-2.0` | Disjoint speakers, parent recordings, `pcm_sha256`, and unseen target names blocked across Train and Dev. |
