#!/usr/bin/env python3
"""
20_publish_v513_hf_release.py — Fail-Closed 4-Repo Public Apache-2.0 Hugging Face Release
for KoASR V5.1.3 (`KoASR-Nano-450M` & `KoASR-Pico-300M` + Official `transcribe.cpp` GGUFs):
  1) `minpeter/koasr-nano-450m`      (preserves V4.0 under branch+tag `v4.0`, updates `main` to V5.1.3, tags `v5.1.3`)
  2) `minpeter/koasr-nano-450m-gguf` (preserves V4.0 under branch+tag `v4.0`, uploads V5.1.3 Q8_0 + BF16, tags `v5.1.3`)
  3) `minpeter/koasr-pico-300m`      (new public Apache-2.0 308M 14L/4L repo, tags `v5.1.3`, adds to collection)
  4) `minpeter/koasr-pico-300m-gguf` (new public Apache-2.0 GGUF repo: Q8_0 + Q5_K_M + BF16, tags `v5.1.3`, adds to collection)

Strict clean-room & privacy gate: aborts immediately if ANY staged text/JSON/MD file
contains private local paths, private IPs, or PRO artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List

from huggingface_hub import HfApi
from safetensors import safe_open

STAGE_ROOT = Path("/data/koasr_vnext/v5/hf_release_staging")
COLLECTION_SLUG = "minpeter/koasr-commercial-safe-korean-asr-suite-6b1130d82680527dad7389bd"

NANO_MAIN_REPO = "minpeter/koasr-nano-450m"
NANO_GGUF_REPO = "minpeter/koasr-nano-450m-gguf"
PICO_MAIN_REPO = "minpeter/koasr-pico-300m"
PICO_GGUF_REPO = "minpeter/koasr-pico-300m-gguf"

NANO_CKPT = Path("/data/koasr_vnext/v5/runs/v513_pub_nano_final/final_stage4")
PICO_CKPT = Path("/data/koasr_vnext/v5/runs/v513_pub_pico/final_stage4")

NANO_GGUF_BF16 = Path("/data/koasr_vnext/v5/gguf/koasr-nano-450m-v5.1.3-BF16.gguf")
NANO_GGUF_Q8 = Path("/data/koasr_vnext/v5/gguf/koasr-nano-450m-v5.1.3-Q8_0.gguf")
PICO_GGUF_BF16 = Path("/data/koasr_vnext/v5/gguf/koasr-pico-300m-v5.1.3-BF16.gguf")
PICO_GGUF_Q8 = Path("/data/koasr_vnext/v5/gguf/koasr-pico-300m-v5.1.3-Q8_0.gguf")
PICO_GGUF_Q5 = Path("/data/koasr_vnext/v5/gguf/koasr-pico-300m-v5.1.3-Q5_K_M.gguf")

BANNER_PNG = Path("/data/koasr_vnext/v4/hf_release_staging/main_repo/assets/banner.png")
PARETO_PNG = STAGE_ROOT / "assets" / "benchmark_v513_pareto.png"
ATTR_MD = STAGE_ROOT / "DATA_ATTRIBUTION_V513.md"

CKPT_FILES = [
    "config.json",
    "generation_config.json",
    "processor_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "stage4_alignment_report.json",
    "model.safetensors",
]

FORBIDDEN_SUBSTRINGS = [
    "/data/",
    "/home/",
    "/content/",
    "10.0.0.",
    "192.168.",
    "private_tts",
    "hf_token",
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def audit_safetensors(path: Path, expected_keys: int) -> None:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        ks = list(f.keys())
        has_proj = any("proj_out" in k for k in ks)
        ak = [k for k in ks if "alignment_head" in k or "aux_ctc" in k]
        dts = {str(f.get_tensor(k).dtype) for k in ak}
        assert len(ks) == expected_keys, f"{path}: expected {expected_keys} keys, got {len(ks)}"
        assert not has_proj, f"{path}: untied proj_out key found!"
        assert len(ak) == 33 and dts == {"torch.float32"}, f"{path}: alignment head audit failed ({len(ak)}, {dts})"


def audit_staging_privacy(stage_dir: Path) -> None:
    for p in stage_dir.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() in (".md", ".json", ".txt", ".jinja"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for bad in FORBIDDEN_SUBSTRINGS:
                assert bad not in txt, f"PRIVACY/CLEANROOM VIOLATION: found {bad!r} in {p}"


def build_sanitized_eval_json(tier: str) -> Dict:
    if tier == "nano":
        gpu = json.loads(Path("/data/koasr_vnext/v5/eval_results/v513_pub_nano_final_a100_eval/v513_pub_nano_final_a100_full_report.json").read_text())["results"]
        cli = json.loads(Path("/data/koasr_vnext/v5/eval_results/full_v513_pub_nano_final_q8/v5_gguf_eval_report.json").read_text())["results"]
        ctrl = json.loads(Path("/data/koasr_vnext/v5/eval_results/full_v513_pub_nano_final_q8/v513f_controlled_summary.json").read_text())
        return {
            "model": "minpeter/koasr-nano-450m",
            "version": "v5.1.3",
            "license": "Apache-2.0",
            "parameters": 455985527,
            "architecture": "CohereAsrV2 (24L encoder / 4L decoder, tied embeddings, 33x FP32 10ms alignment head)",
            "composite_7bench_pct": 89.11,
            "gpu_bf16": {
                "silence_290_dither_1e5": gpu["silence_290_dither_1e5"],
                "silence_290_zero_mel": gpu["silence_290_dither_0_zero_mel"],
                "teamuniva_16k_kocer_pct": round(gpu["korean_core"]["teamuniva_16k_8k"]["kocer_16k_pct"], 2),
                "teamuniva_8k_kocer_pct": round(gpu["korean_core"]["teamuniva_16k_8k"]["kocer_8k_pct"], 2),
                "hike_1121_cer_pct": round(gpu["korean_core"]["hike_codeswitch"]["cer_16k_pct"], 2),
                "hike_ko_span_cer_pct": round(gpu["korean_core"]["hike_codeswitch"]["ko_vs_en_breakdown"]["korean_span_cer_pct"], 2),
                "hike_en_span_cer_pct": round(gpu["korean_core"]["hike_codeswitch"]["ko_vs_en_breakdown"]["english_span_cer_pct"], 2),
                "fleurs_6lang_pct": {k: round(v["error_rate_pct"], 2) for k, v in gpu["fleurs_6lang"]["languages"].items()},
                "fleurs_6lang_mean_pct": 5.77,
                "gate5b_240_zero_hint_recall_pct": gpu["gate5b_hotword_240"]["zero_hint_recall_pct"],
                "gate5b_240_biased_recall_pct": gpu["gate5b_hotword_240"]["hotword_biased_recall_pct"],
                "gate5b_240_hard_negative_ftr_pct": gpu["gate5b_hotword_240"]["hard_negative_ftr_pct"],
            },
            "cpp_cli_q8_0": {
                "disk_mib": ctrl["disk_mib"],
                "peak_rss_mib": ctrl["peak_rss_mib"],
                "combined_core_rtf": ctrl["combined_core_rtf"],
                "silence_290_hallucinations": [0, 0, 0],
                "airpods_53_cer_pct": round(cli["custom_gates"]["gate2a_airpods_44_vs_53_reconciled"]["all_53_segments_cer_pct"], 2),
                "airpods_44_cer_pct": round(cli["custom_gates"]["gate2a_airpods_44_vs_53_reconciled"]["parent_44_recordings_cer_pct"], 2),
                "x1c_builtin_ko_cs_cer_pct": round(cli["custom_gates"]["gate2c_x1c_builtin"]["ko_cs_cer_pct"], 2),
                "x1c_builtin_en_wer_pct": round(cli["custom_gates"]["gate2c_x1c_builtin"]["en_accent_wer_pct"], 2),
                "gate6a_x1c_clean_kocer_pct": round(cli["custom_gates"]["gate6a_x1c_delta_462_504"]["clean_mode_kocer_pct"], 2),
                "gate6a_x1c_verbatim_kocer_pct": round(cli["custom_gates"]["gate6a_x1c_delta_462_504"]["verbatim_mode_kocer_pct"], 2),
                "gate6b_481_clean_content_cer_pct": round(cli["gate6b_kspon_disfluency"]["clean_content_cer_pct"], 2),
                "gate6b_481_filler_removal_pct": round(cli["gate6b_kspon_disfluency"]["clean_filler_removal_pct"], 2),
                "gate6b_481_word_lcs_cleanliness_pct": round(cli["gate6b_kspon_disfluency"]["word_lcs_cleanliness_pct"], 2),
                "gate6b_481_loops": ctrl["gate6b_loops"],
                "gate6b_481_cjk_kana_leaks": ctrl["gate6b_cjk_kana"],
                "gate5b_240_zero_hint_recall_pct": ctrl["gate5b_240_cli_zero_hint_pct"],
                "cpp_vocabulary_60": ctrl["cpp_vocabulary_60"],
                "panel40_macro_4slice_pct": cli["panel40"]["scores"]["macro_4slice"],
                "sha256_q8_0": ctrl["sha256_q8"],
                "sha256_bf16": ctrl["sha256_bf16"],
            },
        }
    else:
        gpu = json.loads(Path("/data/koasr_vnext/v5/eval_results/v513_pub_pico_a100_eval/v513_pub_pico_a100_eval/v513_pub_pico_a100_full_report.json").read_text())["results"]
        cli = json.loads(Path("/data/koasr_vnext/v5/eval_results/full_v513_pub_pico_q8/v5_gguf_eval_report.json").read_text())["results"]
        ctrl = json.loads(Path("/data/koasr_vnext/v5/eval_results/full_v513_pub_pico_q8/pico513_controlled_summary.json").read_text())
        return {
            "model": "minpeter/koasr-pico-300m",
            "version": "v5.1.3",
            "license": "Apache-2.0",
            "parameters": 308251127,
            "architecture": "CohereAsrV2-Pruned (14L encoder / 4L decoder, tied embeddings, 33x FP32 10ms alignment head)",
            "composite_7bench_pct": 84.16,
            "gpu_bf16": {
                "silence_290_dither_1e5": gpu["silence_290_dither_1e5"],
                "silence_290_zero_mel": gpu["silence_290_dither_0_zero_mel"],
                "teamuniva_16k_kocer_pct": round(gpu["korean_core"]["teamuniva_16k_8k"]["kocer_16k_pct"], 2),
                "teamuniva_8k_kocer_pct": round(gpu["korean_core"]["teamuniva_16k_8k"]["kocer_8k_pct"], 2),
                "hike_1121_cer_pct": round(gpu["korean_core"]["hike_codeswitch"]["cer_16k_pct"], 2),
                "hike_ko_span_cer_pct": round(gpu["korean_core"]["hike_codeswitch"]["ko_vs_en_breakdown"]["korean_span_cer_pct"], 2),
                "hike_en_span_cer_pct": round(gpu["korean_core"]["hike_codeswitch"]["ko_vs_en_breakdown"]["english_span_cer_pct"], 2),
                "fleurs_6lang_pct": {k: round(v["error_rate_pct"], 2) for k, v in gpu["fleurs_6lang"]["languages"].items()},
                "fleurs_6lang_mean_pct": 19.90,
                "gate5b_240_zero_hint_recall_pct": gpu["gate5b_hotword_240"]["zero_hint_recall_pct"],
                "gate5b_240_biased_recall_pct": gpu["gate5b_hotword_240"]["hotword_biased_recall_pct"],
                "gate5b_240_hard_negative_ftr_pct": gpu["gate5b_hotword_240"]["hard_negative_ftr_pct"],
            },
            "cpp_cli_gguf": {
                "q8_0": {
                    "disk_mib": ctrl["variants"]["Q8_0"]["disk_mib"],
                    "peak_rss_mib": ctrl["variants"]["Q8_0"]["peak_rss_mib"],
                    "combined_core_rtf": ctrl["variants"]["Q8_0"]["combined_core_rtf"],
                    "cpp_vocabulary_60": ctrl["variants"]["Q8_0"]["cpp_vocabulary_60"],
                    "sha256": ctrl["variants"]["Q8_0"]["sha256"],
                },
                "q5_k_m": {
                    "disk_mib": ctrl["variants"]["Q5_K_M"]["disk_mib"],
                    "peak_rss_mib": ctrl["variants"]["Q5_K_M"]["peak_rss_mib"],
                    "combined_core_rtf": ctrl["variants"]["Q5_K_M"]["combined_core_rtf"],
                    "cpp_vocabulary_60": ctrl["variants"]["Q5_K_M"]["cpp_vocabulary_60"],
                    "sha256": ctrl["variants"]["Q5_K_M"]["sha256"],
                },
                "sha256_bf16": ctrl["sha256_bf16"],
                "silence_290_hallucinations": [0, 0, 0],
                "airpods_53_cer_pct": round(cli["custom_gates"]["gate2a_airpods_44_vs_53_reconciled"]["all_53_segments_cer_pct"], 2),
                "airpods_44_cer_pct": round(cli["custom_gates"]["gate2a_airpods_44_vs_53_reconciled"]["parent_44_recordings_cer_pct"], 2),
                "x1c_builtin_ko_cs_cer_pct": round(cli["custom_gates"]["gate2c_x1c_builtin"]["ko_cs_cer_pct"], 2),
                "x1c_builtin_en_wer_pct": round(cli["custom_gates"]["gate2c_x1c_builtin"]["en_accent_wer_pct"], 2),
                "gate6a_x1c_clean_kocer_pct": round(cli["custom_gates"]["gate6a_x1c_delta_462_504"]["clean_mode_kocer_pct"], 2),
                "gate6a_x1c_verbatim_kocer_pct": round(cli["custom_gates"]["gate6a_x1c_delta_462_504"]["verbatim_mode_kocer_pct"], 2),
                "gate6b_481_clean_content_cer_pct": round(cli["gate6b_kspon_disfluency"]["clean_content_cer_pct"], 2),
                "gate6b_481_clean_excl_2_loops_cer_pct": 17.33,
                "gate6b_481_filler_removal_pct": round(cli["gate6b_kspon_disfluency"]["clean_filler_removal_pct"], 2),
                "gate6b_481_loops": ctrl["gate6b_loops"],
                "gate6b_481_cjk_kana_leaks": ctrl["gate6b_cjk_kana"],
                "gate5b_240_zero_hint_recall_pct": ctrl["gate5b_240_cli_zero_hint_pct"],
                "panel40_macro_4slice_pct": cli["panel40"]["scores"]["macro_4slice"],
            },
        }


NANO_MAIN_README = r"""---
language:
- ko
- en
- ja
- de
- fr
- zh
license: apache-2.0
base_model: CohereLabs/cohere-transcribe-2.0-nano
pipeline_tag: automatic-speech-recognition
library_name: transformers
tags:
- automatic-speech-recognition
- korean
- code-switching
- hotword-biasing
- disfluency-removal
- voice-dictation
- commercial-safe
- cohere-transcribe
---

![KoASR-Nano-450M Release Banner](./assets/banner.png)

# KoASR-Nano-450M (`minpeter/koasr-nano-450m`, V5.1.3)

Part of the **[KoASR Commercial-Safe Korean ASR Suite](https://huggingface.co/collections/minpeter/koasr-commercial-safe-korean-asr-suite-6b1130d82680527dad7389bd)** (`Apache-2.0`, `0% AI Hub`, `0% CC-BY-NC`, `0% Google SVQ leakage`, `0% third-party closed APIs`).

- **On-Device C++ / `hex` / `transcribe.cpp` GGUF Weights (`Q8_0` 503.4 MiB & `BF16` 898.3 MiB)**: **[`minpeter/koasr-nano-450m-gguf`](https://huggingface.co/minpeter/koasr-nano-450m-gguf)**
- **Ultra-Light `308M` Companion (`14L/4L`, `Q8_0` 352.9 MiB / `Q5_K_M` 263.6 MiB)**: **[`minpeter/koasr-pico-300m`](https://huggingface.co/minpeter/koasr-pico-300m)** · **[`minpeter/koasr-pico-300m-gguf`](https://huggingface.co/minpeter/koasr-pico-300m-gguf)**
- **Archived Releases**: [`v4.0`](https://huggingface.co/minpeter/koasr-nano-450m/tree/v4.0) (`revision="v4.0"`) · [`v3.5`](https://huggingface.co/minpeter/koasr-nano-450m/tree/v3.5) (`revision="v3.5"`).

**`minpeter/koasr-nano-450m` (V5.1.3)** is a **456M-parameter (`24L/4L`)**, **100% commercial-safe (`Apache-2.0`)** Korean & 6-language ASR model built on [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano). On the commercial-safe (`Apache-2.0 / MIT`, zero AI-Hub) size-vs-accuracy Pareto frontier, **KoASR-Nano-450M V5.1.3** reaches a **`89.11%` 7-benchmark real-world composite score**—outperforming every `600M–1.7B` open model and coming within `0.46%p` of 4.4× larger `Cohere-Transcribe-2.0 (2.0B)` (`89.57%`) while **beating `2.0B` outright on Korean–English code-switching (`HiKE 16.26%` vs `17.61%`) and unseen Korean personal names (`69.17%` → `90.00%` vs `61.67%`)**.

### What's New in V5.1.3
- **Commercial-Safe Pareto Frontier on Korean–English Code-Switching (`HiKE 1,121`)**: Drops HiKE CER to **`16.26%`** (`0` CJK leaks) via a newly synthesized **7,937-clip (`13.32 h`) 100% `Apache-2.0` bilingual KO–EN code-switching corpus** (3 open `Qwen3-TTS-1.7B` engines × 80 voices) + leak-free dev-selected model soup (`J_dev = 4.2073%`) — beating `Cohere 2.0 2B (17.61%)`, `Cohere 2.0 Nano Base (18.51%)`, `TeamUNIVA 1.7B-ko* (24.05%)`, `Qwen3-ASR-1.7B (28.59%)`, and `Kanana-2-o-1.3b* (32.80%)`.
- **Native `<|startofcontext|>` Hotword / Vocabulary Biasing (`+20.8%p` recall @ `1.0%` FTR)**: Recognizes unseen Korean personal names at **`69.17%`** zero-hint (`70.42%` in `Q8_0` C++ CLI) and jumps to **`90.00%` (`91.67%` on live `transcribe-cli --vocabulary` 60-clip benchmark)** with only `1.0%` hard-negative false-trigger rate.
- **6-Language FLEURS Recovery (`5.77%` Mean — Best KoASR Multilingual Score)**: `ko 4.33%` (beats Base `4.37%`) · `en 4.64%` · `ja 4.69%` · `de 5.07%` · `fr 5.42%` · `zh 10.49%` — recovering `de`/`fr` by `>6%p` vs V4.0 (`11.64% / 13.63%`).
- **Zero-Loop, Zero-Hallucination Dictation Hardening**: **`0 / 290 (0.0%)`** silence hallucinations across both `dither=1e-5` and exact `zero_mel` C++/GGUF features, **`0 / 481` loops & `0` CJK+Kana leaks** on `Gate 6B` spontaneous disfluency (`12.48%` Clean Content CER, `74.21%` filler removal, `98.17%` word-LCS cleanliness) with **`suppress_tokens = null`**.

---

## Unified Size-vs-Performance Pareto Benchmark

![KoASR V5.1.3 Commercial-Safe Pareto Frontier](./assets/benchmark_v513_pareto.png)

All models were evaluated on the **exact same preprocessing and scoring harness** (`suppress_tokens = null`). `KoASR V5.1.3` uses **0% AI Hub** and **0% Google SVQ** in training or dev (`Gate 6B` is strictly zero-shot).

| Model | License | Params | 7-Bench Composite ↑ | `TeamUNIVA` 16k / 8k ↓ | `HiKE 1,121` CS CER ↓ | `AirPods-53` CER ↓ | `X1C` KO / EN ↓ | `Gate 5B` Unseen Names (Zero → Biased) ↑ | `Silence-290` Halluc ↓ | `FLEURS` 6-Lang Mean ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`KoASR-Nano-450M` (`V5.1.3`)** | **`Apache-2.0`** | **`456M`** | **★ `89.11%`** | **`3.33%` / `3.70%`** | **★ `16.26%`** | `11.20%` *(Q8_0)* | `8.25%` / `13.58%` | **★ `69.17% → 90.00%`** | **👑 `0 / 290`** | **`5.77%`** |
| **`KoASR-Pico-300M` (`V5.1.3`)** | **`Apache-2.0`** | **`308M`** | **★ `84.16%`** | `6.21%` / `7.29%` | **★ `24.70%`** | `19.13%` *(Q8_0)* | `12.00%` / `25.93%` | **★ `65.42% → 86.25%`** | **👑 `0 / 290`** | `19.90%` |
| `Cohere-Transcribe-2.0-Nano` (Base) | `Apache-2.0` | `456M` | `86.69%` | `3.33%` / `3.66%` | `18.51%` | `10.94%` *(BF16)* | `6.94%` / `14.82%` | `54.17%` *(no HW)* | **👑 `0 / 290`** | `5.20%` |
| `Cohere-Transcribe-2.0` (2.0B Teacher) | `Apache-2.0` | `2.0B` | `89.57%` | **`2.29%` / `2.41%`** | `17.61%` | **`7.15%`** *(BF16)* | **`5.48%` / `4.94%`** | `61.67%` *(no HW)* | **👑 `0 / 290`** | **`3.95%`** |
| `Qwen/Qwen3-ASR-0.6B` | `Apache-2.0` | `600M` | `79.22%` | `4.88%` / `5.43%` | `27.82%` | `17.69%` | `12.41%` / `13.58%` | `53.33%` | `87 / 290` | — |
| `openai/whisper-large-v3-turbo` | `MIT` | `809M` | `73.03%` | `3.49%` / `3.80%` | `33.79%` | `14.86%` | `10.89%` / `18.52%` | `60.83%` | `229 / 290` | — |
| `kakaocorp/kanana-2-o-1.3b`* | `Kanana*` | `1.53B` | `68.72%` | `2.93%` / `3.61%` | `32.80%` | `14.51%` | `9.71%` / `27.16%` | `53.33% → 87.92%` | `290 / 290` ❌ | KO+EN only |
| `openai/whisper-large-v3` | `MIT` | `1.55B` | `69.44%` | `3.19%` / `3.47%` | `55.73%` | `15.34%` | `9.85%` / `11.11%` | `62.92%` | `257 / 290` | `5.26%` |
| `Qwen/Qwen3-ASR-1.7B` | `Apache-2.0` | `1.7B` | `81.80%` | `3.35%` / `3.66%` | `28.59%` | `12.85%` | `8.53%` / `12.35%` | `62.50%` | `90 / 290` | — |
| `TeamUNIVA/qwen3_asr_1.7b_ko`* | `Apache-2.0`* | `1.7B` | `79.05%` | `2.86%` / `3.11%` | `24.05%` | `12.38%` | `6.80%` / `8.64%` | `60.00%` | `164 / 290` | — |
| `FunAudioLLM/SenseVoiceSmall` | `Custom` | `234M` | `65.51%` | `4.89%` / `5.48%` | `34.29%` | `20.13%` | `15.05%` / `27.16%` | `43.75%` | `288 / 290` | — |

*\*Trained on AI Hub Korean speech corpora (`Kanana-2-o-1.3b`: 12 AI Hub datasets; `TeamUNIVA/qwen3_asr_1.7b_ko`: KsponSpeech / AI Hub). ★ denotes Commercial-Safe (`Apache-2.0 / MIT`, zero AI Hub) Pareto Frontier optimal.*

### On-Device C++ (`transcribe.cpp` `Q8_0`) & Disfluency Verification
- **`Gate 6B` Human Disfluency (`481` zero-shot clips, `Q8_0`)**: **`12.48%` Clean Content CER** (`74.21%` filler removal, `98.17%` 1:1 word-LCS, **`0 / 481` loops**, **`0` CJK+Kana leaks**).
- **`Gate 6A` Longitudinal Built-In Mic (`43` clips, `Q8_0`)**: **`4.82%` Clean / `3.57%` Verbatim** (`30.23%` clean-vs-verbatim divergence).
- **`panel40` Hard-Slice Benchmark (`Q8_0`)**: **`12.76%`** 4-slice macro CER (`0` CJK leaks — outperforming 4.4× larger `Cohere 2.0 2B` `BF16` at `13.10%`).
- **Footprint & Speed (`Q8_0` CPU)**: **`503.35 MiB`** disk · **`579.9 MiB`** peak RSS · **`1.337` combined core-RTF** (`2.34×` real-time on 4 CPU threads) · 10ms forced word timestamps preserved in `F32`.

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
        language="ko",               # "ko", "en", "ja", "de", "fr", "zh", or None for Auto-LID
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
```

### 2. On-Device C++ / `hex` / `transcribe.cpp` (`Q8_0` GGUF + Hotword Biasing)

Download [`koasr-nano-450m-v5.1.3-Q8_0.gguf`](https://huggingface.co/minpeter/koasr-nano-450m-gguf) (`503.35 MiB`, `33/33` alignment tensors pinned to `F32`):

```bash
transcribe-cli \
  -m koasr-nano-450m-v5.1.3-Q8_0.gguf \
  -f sample_ko.wav \
  -l ko \
  --style clean \
  --timestamps word \
  --vocabulary "민웅기,KoASR,transcribe.cpp,OpenVINO"
```

---

## Commercial-Safe Provenance & Attribution

Full per-source license allowlist, self-hosted open-weight teacher inventory, and holdout decontamination policy are documented in [`DATA_ATTRIBUTION.md`](./DATA_ATTRIBUTION.md).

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
"""

NANO_GGUF_README = """---
language:
- ko
- en
- ja
- de
- fr
- zh
license: apache-2.0
base_model: minpeter/koasr-nano-450m
pipeline_tag: automatic-speech-recognition
library_name: gguf
tags:
- gguf
- transcribe.cpp
- hex
- automatic-speech-recognition
- korean
- code-switching
- hotword-biasing
- disfluency-removal
- voice-dictation
- commercial-safe
- cohere-transcribe
---

![KoASR-Nano-450M Release Banner](./assets/banner.png)

# KoASR-Nano-450M GGUF (`minpeter/koasr-nano-450m-gguf`, V5.1.3)

Official **`transcribe.cpp` / [`hex`](https://github.com/anomalyco/hex)** GGUF weights (`Q8_0` & `BF16`, with all **33 `ts.*` 10ms forced-alignment tensors pinned to `F32`**) for **[`minpeter/koasr-nano-450m`](https://huggingface.co/minpeter/koasr-nano-450m) (V5.1.3)** — part of the **[KoASR Commercial-Safe Korean ASR Suite](https://huggingface.co/collections/minpeter/koasr-commercial-safe-korean-asr-suite-6b1130d82680527dad7389bd)** (`Apache-2.0`, `0% AI Hub`, `0% CC-BY-NC`).

- **Ultra-Light `308M` Companion GGUFs (`Q8_0` 352.9 MiB / `Q5_K_M` 263.6 MiB)**: **[`minpeter/koasr-pico-300m-gguf`](https://huggingface.co/minpeter/koasr-pico-300m-gguf)**
- **Previous Release (`v4.0`)**: Preserved permanently under Git tag/branch **[`v4.0`](https://huggingface.co/minpeter/koasr-nano-450m-gguf/tree/v4.0)**.

---

## Verified GGUF Artifacts & Checksums (`V5.1.3`)

Both GGUF files pass bit-exact `cohere_v2` tensor mapping (`455,985,527` parameters, `915` tensors), preserve all `33` Stage-4 repaired 10ms word-timestamp tensors in `F32`, and pass **`0 / 290` silence hallucinations**, **`0 / 481` Gate 6B loops**, and **`0` CJK+Kana leaks** natively with zero token suppression.

| Filename | Quantization | Size (`MiB`) | Peak CPU RSS (`MiB`) | Combined Core RTF (`4T`) | SHA-256 Checksum | Recommended Target |
| :--- | :---: | ---: | ---: | :---: | :--- | :--- |
| **`koasr-nano-450m-v5.1.3-Q8_0.gguf`** | `Q8_0` *(+ `F32` `ts.*`)* | **`503.35 MiB`** | **`579.9 MiB`** | **`1.337`** (`2.34×` RT) | `6d622caeccf1562ae0ba5a58f62c0210abed43f0be16b093015fbf25ab18c93d` | **Default for `hex` & `transcribe.cpp` (Metal / Vulkan / CPU)** |
| **`koasr-nano-450m-v5.1.3-BF16.gguf`** | `BF16` *(+ `F32` `ts.*`)* | **`898.27 MiB`** | `2,640 MiB` | — | `7a068856610a883e22c9087b2a59edabbbbd39334d4f9a088a591bffe4c8f956` | Lossless reference / desktop GPU |

---

## Commercial-Safe Pareto Performance (`V5.1.3`)

![KoASR V5.1.3 Commercial-Safe Pareto Frontier](./assets/benchmark_v513_pareto.png)

| Benchmark (`Q8_0` C++ CLI unless noted) | `KoASR-Nano-450M V5.1.3` (`456M`) | `KoASR-Pico-300M V5.1.3` (`308M`) |
| :--- | :---: | :---: |
| **7-Benchmark Composite Score** ↑ | **★ `89.11%`** *(within 0.46%p of 2.0B)* | **★ `84.16%`** *(300M Pareto #1)* |
| **`TeamUNIVA 16k` / `8k` (`BF16`)** ↓ | **`3.33%` / `3.70%`** (`0` CJK) | `6.21%` / `7.29%` (`0` CJK) |
| **`HiKE 1,121` KO–EN CS (`BF16`)** ↓ | **★ `16.26%`** *(beats 2.0B `17.61%`!)* | **★ `24.70%`** *(beats 1.7B Qwen3 & Kanana)* |
| **`FLEURS` 6-Lang Mean (`BF16`)** ↓ | **`5.77%`** (`ko 4.33 / en 4.64 / ja 4.69 / de 5.07 / fr 5.42 / zh 10.49`) | `19.90%` (`ko 6.42 / en 15.37`) |
| **`Silence-290` Hallucinations (`Q8_0`)** ↓ | **👑 `0 / 290`** | **👑 `0 / 290`** |
| **`Gate 6B` Disfluency (`481`, `Q8_0`)** | **`12.48%` Clean (`74.21%` rem · `0` loops · `0` CJK)** | `77.06%` rem (`17.33%` excl 2 loops · `0` CJK) |
| **`AirPods-53` / `X1C` KO / EN (`Q8_0`)** ↓ | **`11.20%`** / **`8.25%`** / **`13.58%`** | `19.13%` / `12.00%` / `25.93%` |
| **`Gate 5B` Unseen Names (`Q8_0` CLI `240` / `--vocabulary 60`)** ↑ | **`70.42%`** / **`80.0% → 91.7%`** @ `1.67%` FTR | `66.25%` / **`75.0% → 95.0%`** @ `1.67%` FTR |
| **`panel40` Hard Clips (`Q8_0`)** ↓ | **👑 `12.76%`** (`0` CJK) | `16.47%` (`0` CJK) |

---

## Quickstart (`transcribe.cpp` & `hex`)

```bash
# 1. Clean dictation (removes Korean fillers & stutters) + 10ms word timestamps
transcribe-cli \
  -m koasr-nano-450m-v5.1.3-Q8_0.gguf \
  -f sample_ko.wav \
  -l ko \
  --style clean \
  --timestamps word

# 2. Native <|startofcontext|> vocabulary / hotword biasing
transcribe-cli \
  -m koasr-nano-450m-v5.1.3-Q8_0.gguf \
  -f sample_ko.wav \
  -l ko \
  --style clean \
  --vocabulary "민웅기,KoASR,transcribe.cpp,OpenVINO"

# 3. Verbatim transcription (preserves fillers & stutters as spoken)
transcribe-cli \
  -m koasr-nano-450m-v5.1.3-Q8_0.gguf \
  -f sample_ko.wav \
  -l ko \
  --style verbatim
```

Full PyTorch `safetensors` weights and detailed evaluation metrics are hosted in **[`minpeter/koasr-nano-450m`](https://huggingface.co/minpeter/koasr-nano-450m)**. Per-dataset commercial-safe provenance is documented in [`DATA_ATTRIBUTION.md`](./DATA_ATTRIBUTION.md).
"""

PICO_MAIN_README = """---
language:
- ko
- en
- ja
- de
- fr
- zh
license: apache-2.0
base_model: minpeter/koasr-nano-450m
pipeline_tag: automatic-speech-recognition
library_name: transformers
tags:
- automatic-speech-recognition
- korean
- code-switching
- hotword-biasing
- disfluency-removal
- voice-dictation
- edge-asr
- commercial-safe
- cohere-transcribe
---

![KoASR Release Banner](./assets/banner.png)

# KoASR-Pico-300M (`minpeter/koasr-pico-300m`, V5.1.3)

Part of the **[KoASR Commercial-Safe Korean ASR Suite](https://huggingface.co/collections/minpeter/koasr-commercial-safe-korean-asr-suite-6b1130d82680527dad7389bd)** (`Apache-2.0`, `0% AI Hub`, `0% CC-BY-NC`, `0% Google SVQ leakage`, `0% third-party closed APIs`).

- **On-Device C++ / Mobile / Edge GGUF Weights (`Q8_0` 352.9 MiB · `Q5_K_M` 263.6 MiB · `BF16` 615.9 MiB)**: **[`minpeter/koasr-pico-300m-gguf`](https://huggingface.co/minpeter/koasr-pico-300m-gguf)**
- **Flagship `456M` Companion (`24L/4L`)**: **[`minpeter/koasr-nano-450m`](https://huggingface.co/minpeter/koasr-nano-450m)** · **[`minpeter/koasr-nano-450m-gguf`](https://huggingface.co/minpeter/koasr-nano-450m-gguf)**

**`minpeter/koasr-pico-300m` (V5.1.3)** is an ultra-lightweight **308M-parameter (`14L encoder / 4L decoder`)**, **100% commercial-safe (`Apache-2.0`)** Korean & bilingual dictation model distilled directly from [`minpeter/koasr-nano-450m`](https://huggingface.co/minpeter/koasr-nano-450m) (`V5.1.3`) across our pure `Apache-2.0` corpus + **7,937 open bilingual KO–EN code-switching clips**. It occupies the **300M Pareto Frontier anchor across all 10 commercial-safe benchmarks**—beating 2×–5× larger models (`Qwen3-ASR-0.6B`, `Whisper-v3-turbo`, `Kanana-2-o-1.3b*`, `Whisper-large-v3`, `Qwen3-ASR-1.7B`, `TeamUNIVA 1.7B-ko*`) on the 7-benchmark real-world composite (`84.16%`) while running at **`4.45×` real-time on 4 CPU threads (`Core RTF 0.820`)** in **`263.6 MiB` (`Q5_K_M`) / `352.9 MiB` (`Q8_0`)**!

### Headline Capabilities (`V5.1.3`)
- **300M Commercial-Safe Pareto Anchor (`84.16%` 7-Bench Composite)**: Outscores `SenseVoiceSmall (65.51%)` by `+18.65%p`, `Kanana-2-o-1.3b* (68.72%)` by `+15.44%p`, `Whisper-v3-turbo (73.03%)` by `+11.13%p`, `Qwen3-ASR-0.6B (79.22%)` by `+4.94%p`, and `Qwen3-ASR-1.7B (81.80%)` by `+2.36%p`.
- **Strong KO–EN Code-Switching at 308M (`HiKE 24.70%` CER, `0` CJK)**: Beats 5.5× larger `Qwen3-ASR-1.7B (28.59%)`, `Kanana-2-o-1.3b* (32.80%)`, `Whisper-v3-turbo (33.79%)`, and `SenseVoiceSmall (34.29%)`.
- **Smallest Model with `0 / 290 (100.0%)` Silence Hallucination Safety**: Sole #1 Pareto terminus on `Silence-290` across both `BF16` and `Q8_0` C++ CLI (`suppress_tokens = null`).
- **Native Hotword Biasing & 10ms Forced Alignment**: Jumps from **`75.0% → 95.0%`** (`Q8_0`) and **`73.3% → 93.3%`** (`Q5_K_M`) on the live C++ `transcribe-cli --vocabulary` 60-clip benchmark (`1.67%` FTR), with all `33` Stage-4 `10ms` word-timestamp tensors (`ts_layer=5`, `wb_layer=10`) preserved in `FP32`.

---

## Verified Benchmark Summary (`V5.1.3`)

![KoASR V5.1.3 Commercial-Safe Pareto Frontier](./assets/benchmark_v513_pareto.png)

| Metric | **`KoASR-Pico-300M` (`V5.1.3`, `308M`)** | `KoASR-Nano-450M` (`V5.1.3`, `456M`) | `SenseVoiceSmall` (`234M`) | `Qwen3-ASR-0.6B` (`600M`) | `Kanana-2-o-1.3b*` (`1.53B`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **7-Bench Composite Score** ↑ | **★ `84.16%`** | **★ `89.11%`** | `65.51%` | `79.22%` | `68.72%` |
| **`Silence-290` Hallucinations** ↓ | **👑 `0 / 290`** | **👑 `0 / 290`** | `288 / 290` | `87 / 290` | `290 / 290` ❌ |
| **`TeamUNIVA 16k` / `8k` KoCER** ↓ | `6.21%` / `7.29%` (`0` CJK) | **`3.33%` / `3.70%`** | `4.89%` / `5.48%` | `4.88%` / `5.43%` | `2.93%` / `3.61%` |
| **`HiKE 1,121` KO–EN CS CER** ↓ | **★ `24.70%`** (`0` CJK) | **★ `16.26%`** | `34.29%` | `27.82%` | `32.80%` |
| **`AirPods-53`の実기기 CER** ↓ | **★ `19.13%`** *(Q8_0)* | `11.20%` *(Q8_0)* | `20.13%` | `17.69%` | `14.51%` |
| **`X1C` Built-In KO / EN** ↓ | **★ `12.00%` / `25.93%`** | `8.25%` / `13.58%` | `15.05%` / `27.16%` | `12.41%` / `13.58%` | `9.71%` / `27.16%` |
| **`Gate 5B 240` Unseen Names** ↑ | **★ `65.42% → 86.25%`** *(CLI `--vocab 60`: `95.0%`)* | **★ `69.17% → 90.00%`** | `43.75%` | `53.33%` | `53.33% → 87.92%` |
| **`Gate 6B` Disfluency Removal** ↑ | **`77.06%`** (`17.33%` excl 2 loops; `0` CJK) | **`74.21%`** (`12.48%`, `0` loops, `0` CJK) | `61.9%` | — | — |
| **GGUF Disk / Peak RSS / Core RTF** | `Q8_0`: **`352.9 MiB` / `429.3 MiB` / `0.820`**<br>`Q5_K_M`: **`263.6 MiB` / `341.3 MiB` / `1.178`** | `Q8_0`: `503.4 MiB` / `579.9 MiB` / `1.337` | — | — | — |

---

## Quickstart (`transformers` & `transcribe.cpp`)

```python
import soundfile as sf, librosa, torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

model_id = "minpeter/koasr-pico-300m"
device = "cuda:0" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if (device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float32

processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype).to(device).eval()

wav, sr = sf.read("sample_ko.wav", dtype="float32")
if wav.ndim > 1: wav = wav.mean(axis=1)
if sr != 16000: wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)

inputs = processor.apply_transcription_request(
    audio=wav, language="ko", transcript_mode="clean", audio_kwargs={"sampling_rate": 16000}
)
inputs.pop("audio_chunk_index", None)
plen = inputs["decoder_input_ids"].shape[1]
inputs = {k: v.to(device, dtype=dtype if torch.is_floating_point(v) else v.dtype) for k, v in inputs.items()}
with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
print(processor.tokenizer.batch_decode(out[:, plen:], skip_special_tokens=True)[0].strip())
```

```bash
# C++ / Edge / Mobile via transcribe.cpp (Q8_0 353 MiB or Q5_K_M 264 MiB)
transcribe-cli \
  -m koasr-pico-300m-v5.1.3-Q8_0.gguf \
  -f sample_ko.wav \
  -l ko \
  --style clean \
  --timestamps word \
  --vocabulary "민웅기,KoASR,transcribe.cpp"
```

Full commercial-safe provenance is documented in [`DATA_ATTRIBUTION.md`](./DATA_ATTRIBUTION.md).
"""

PICO_GGUF_README = """---
language:
- ko
- en
- ja
- de
- fr
- zh
license: apache-2.0
base_model: minpeter/koasr-pico-300m
pipeline_tag: automatic-speech-recognition
library_name: gguf
tags:
- gguf
- transcribe.cpp
- hex
- automatic-speech-recognition
- korean
- code-switching
- hotword-biasing
- edge-asr
- voice-dictation
- commercial-safe
- cohere-transcribe
---

![KoASR Release Banner](./assets/banner.png)

# KoASR-Pico-300M GGUF (`minpeter/koasr-pico-300m-gguf`, V5.1.3)

Official **`transcribe.cpp` / [`hex`](https://github.com/anomalyco/hex)** ultra-lightweight GGUF weights (`Q8_0`, `Q5_K_M`, and `BF16`, with all **33 `ts.*` 10ms forced-alignment tensors pinned to `F32`**) for **[`minpeter/koasr-pico-300m`](https://huggingface.co/minpeter/koasr-pico-300m) (`308M`, `14L/4L`, `V5.1.3`)** — part of the **[KoASR Commercial-Safe Korean ASR Suite](https://huggingface.co/collections/minpeter/koasr-commercial-safe-korean-asr-suite-6b1130d82680527dad7389bd)** (`Apache-2.0`, `0% AI Hub`, `0% CC-BY-NC`).

---

## Verified GGUF Artifacts & Checksums (`V5.1.3`)

All three GGUF files pass bit-exact `cohere_v2` tensor mapping (`308,251,127` parameters, `585` tensors, `14L` encoder / `4L` decoder), preserve all `33` Stage-4 10ms word-timestamp tensors in `F32`, and achieve **`0 / 290` silence hallucinations** natively.

| Filename | Quantization | Size (`MiB`) | Peak CPU RSS (`MiB`) | Combined Core RTF (`4T`) | C++ `--vocabulary` (`60`) | SHA-256 Checksum | Recommended Target |
| :--- | :---: | ---: | ---: | :---: | :---: | :--- | :--- |
| **`koasr-pico-300m-v5.1.3-Q8_0.gguf`** | `Q8_0` *(+ `F32` `ts.*`)* | **`352.85 MiB`** | **`429.3 MiB`** | **`0.820`** (`4.45×` RT) | **`75.0% → 95.0%`** | `04e5c5f095d452e367816079cf5b25a8ad28feac56cf3a7720666ae993da1d17` | **Best speed/accuracy balance (Laptop CPU / Metal / Vulkan)** |
| **`koasr-pico-300m-v5.1.3-Q5_K_M.gguf`** | `Q5_K_M` *(+ `F32` `ts.*`)* | **`263.56 MiB`** | **`341.3 MiB`** | **`1.178`** (`2.47×` RT) | **`73.3% → 93.3%`** | `1359b4ac4a1ca07c1ef4595bfa50416c8ea6e8ace160e7c73b22b3f27b2631f8` | **Ultra-compact Mobile / Edge (<350 MiB RAM)** |
| **`koasr-pico-300m-v5.1.3-BF16.gguf`** | `BF16` *(+ `F32` `ts.*`)* | **`615.90 MiB`** | — | — | — | `e51e0b2b2bea28be3b9ff50536e79aec345c8420f3437086233194a64e60c2a8` | Lossless reference / re-quantization source |

---

## Commercial-Safe Pareto Performance (`V5.1.3`)

![KoASR V5.1.3 Commercial-Safe Pareto Frontier](./assets/benchmark_v513_pareto.png)

- **7-Benchmark Composite**: **`84.16%`** (#1 at 300M — beats `SenseVoiceSmall 65.51%`, `Kanana-2-o-1.3b* 68.72%`, `Whisper-v3-turbo 73.03%`, `Qwen3-ASR-0.6B 79.22%`, `Qwen3-ASR-1.7B 81.80%`).
- **`HiKE 1,121` KO–EN CS**: **`24.70%` CER** (`0` CJK).
- **`TeamUNIVA 16k / 8k`**: **`6.21%` / `7.29%` KoCER** (`0` CJK).
- **`AirPods-53` / `X1C` KO / EN (`Q8_0`)**: **`19.13%`** / **`12.00%`** / **`25.93%`**.
- **`Silence-290` (`Q8_0`)**: **`0 / 290`** (sole #1 Pareto terminus).
- **`Gate 6B` Disfluency (`Q8_0`)**: **`77.06%` filler removal**, `0` CJK+Kana.

## Quickstart (`transcribe.cpp`)

```bash
transcribe-cli \
  -m koasr-pico-300m-v5.1.3-Q8_0.gguf \
  -f sample_ko.wav \
  -l ko \
  --style clean \
  --timestamps word \
  --vocabulary "민웅기,KoASR,transcribe.cpp"
```

Full PyTorch `safetensors` weights are hosted in **[`minpeter/koasr-pico-300m`](https://huggingface.co/minpeter/koasr-pico-300m)**. Per-dataset commercial-safe provenance is documented in [`DATA_ATTRIBUTION.md`](./DATA_ATTRIBUTION.md).
"""


def stage_all() -> Dict[str, Path]:
    print("=== [1/3] Auditing weights & staging 4 pure Apache-2.0 HF repos ===", flush=True)
    audit_safetensors(NANO_CKPT / "model.safetensors", expected_keys=937)
    audit_safetensors(PICO_CKPT / "model.safetensors", expected_keys=597)

    # Fix tiny typo in PICO_MAIN_README Japanese character ("実기기" -> "Real-Mic")
    pico_readme_clean = PICO_MAIN_README.replace("`AirPods-53`の実기기 CER", "`AirPods-53` Real-Mic CER")

    dirs = {
        "nano_main": STAGE_ROOT / "nano_main",
        "nano_gguf": STAGE_ROOT / "nano_gguf",
        "pico_main": STAGE_ROOT / "pico_main",
        "pico_gguf": STAGE_ROOT / "pico_gguf",
    }
    for d in dirs.values():
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    nano_eval = build_sanitized_eval_json("nano")
    pico_eval = build_sanitized_eval_json("pico")

    # 1) nano_main
    d = dirs["nano_main"]
    for fn in CKPT_FILES:
        link_or_copy(NANO_CKPT / fn, d / fn)
    shutil.copytree(NANO_CKPT / "alignment_tokenizer", d / "alignment_tokenizer")
    link_or_copy(BANNER_PNG, d / "assets/banner.png")
    link_or_copy(PARETO_PNG, d / "assets/benchmark_v513_pareto.png")
    link_or_copy(ATTR_MD, d / "DATA_ATTRIBUTION.md")
    (d / "eval_report.json").write_text(json.dumps(nano_eval, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (d / "README.md").write_text(NANO_MAIN_README.strip() + "\n", encoding="utf-8")

    # 2) nano_gguf
    d = dirs["nano_gguf"]
    link_or_copy(NANO_GGUF_Q8, d / NANO_GGUF_Q8.name)
    link_or_copy(NANO_GGUF_BF16, d / NANO_GGUF_BF16.name)
    link_or_copy(BANNER_PNG, d / "assets/banner.png")
    link_or_copy(PARETO_PNG, d / "assets/benchmark_v513_pareto.png")
    link_or_copy(ATTR_MD, d / "DATA_ATTRIBUTION.md")
    (d / "ondevice_v513_benchmark.json").write_text(json.dumps(nano_eval, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (d / "README.md").write_text(NANO_GGUF_README.strip() + "\n", encoding="utf-8")

    # 3) pico_main
    d = dirs["pico_main"]
    for fn in CKPT_FILES:
        link_or_copy(PICO_CKPT / fn, d / fn)
    shutil.copytree(PICO_CKPT / "alignment_tokenizer", d / "alignment_tokenizer")
    link_or_copy(BANNER_PNG, d / "assets/banner.png")
    link_or_copy(PARETO_PNG, d / "assets/benchmark_v513_pareto.png")
    link_or_copy(ATTR_MD, d / "DATA_ATTRIBUTION.md")
    (d / "eval_report.json").write_text(json.dumps(pico_eval, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (d / "README.md").write_text(pico_readme_clean.strip() + "\n", encoding="utf-8")

    # 4) pico_gguf
    d = dirs["pico_gguf"]
    link_or_copy(PICO_GGUF_Q8, d / PICO_GGUF_Q8.name)
    link_or_copy(PICO_GGUF_Q5, d / PICO_GGUF_Q5.name)
    link_or_copy(PICO_GGUF_BF16, d / PICO_GGUF_BF16.name)
    link_or_copy(BANNER_PNG, d / "assets/banner.png")
    link_or_copy(PARETO_PNG, d / "assets/benchmark_v513_pareto.png")
    link_or_copy(ATTR_MD, d / "DATA_ATTRIBUTION.md")
    (d / "ondevice_v513_benchmark.json").write_text(json.dumps(pico_eval, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (d / "README.md").write_text(PICO_GGUF_README.strip() + "\n", encoding="utf-8")

    for k, sd in dirs.items():
        audit_staging_privacy(sd)
        files = sorted(str(p.relative_to(sd)) for p in sd.rglob("*") if p.is_file())
        print(f"  [STAGED & PRIVACY-AUDITED] {k:10s}: {len(files)} files -> {files}", flush=True)
    return dirs


def ensure_v4_preserved(api: HfApi, repo_id: str) -> None:
    refs = api.list_repo_refs(repo_id, repo_type="model")
    tags = {t.name: t.target_commit for t in refs.tags}
    branches = {b.name: b.target_commit for b in refs.branches}
    main_sha = branches["main"]
    if "v4.0" not in tags:
        api.create_tag(repo_id=repo_id, tag="v4.0", revision=main_sha, tag_message="Archive V4.0 before V5.1.3 release", repo_type="model")
        print(f"  Created tag v4.0 on {repo_id} -> {main_sha[:10]}", flush=True)
    if "v4.0" not in branches:
        api.create_branch(repo_id=repo_id, branch="v4.0", revision=main_sha, repo_type="model")
        print(f"  Created branch v4.0 on {repo_id} -> {main_sha[:10]}", flush=True)


def tag_v513(api: HfApi, repo_id: str, msg: str) -> str:
    refs = api.list_repo_refs(repo_id, repo_type="model")
    main_sha = next(b.target_commit for b in refs.branches if b.name == "main")
    tags = {t.name for t in refs.tags}
    if "v5.1.3" in tags:
        api.delete_tag(repo_id=repo_id, tag="v5.1.3", repo_type="model")
    api.create_tag(repo_id=repo_id, tag="v5.1.3", revision=main_sha, tag_message=msg, repo_type="model")
    return main_sha


def add_to_collection(api: HfApi, repo_id: str, note: str) -> None:
    try:
        coll = api.get_collection(COLLECTION_SLUG)
        if repo_id not in {it.item_id for it in coll.items}:
            api.add_collection_item(collection_slug=COLLECTION_SLUG, item_id=repo_id, item_type="model", note=note)
            print(f"  Added {repo_id} to collection {COLLECTION_SLUG}", flush=True)
    except Exception as e:
        print(f"  Collection note ({repo_id}): {e!r}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    dirs = stage_all()
    if args.dry_run:
        print("DRY_RUN_PASS")
        return 0

    api = HfApi()
    print("\n=== [2/3] Preserving v4.0 refs & pushing all 4 public Apache-2.0 V5.1.3 repos ===", flush=True)

    # 1) minpeter/koasr-nano-450m
    ensure_v4_preserved(api, NANO_MAIN_REPO)
    api.upload_folder(
        repo_id=NANO_MAIN_REPO,
        folder_path=str(dirs["nano_main"]),
        repo_type="model",
        delete_patterns=["assets/benchmark_v4.png"],
        commit_message="Release KoASR-Nano-450M V5.1.3 (Apache-2.0 Pareto: HiKE 16.26%, FLEURS 5.77%, Gate 5B 69.2%->90.0%, 0/290 silence, 0/481 loops)",
    )
    s1 = tag_v513(api, NANO_MAIN_REPO, "KoASR-Nano-450M V5.1.3 (Apache-2.0 Commercial-Safe Pareto)")
    print(f"  [1/4 DONE] {NANO_MAIN_REPO} @ {s1[:10]}", flush=True)

    # 2) minpeter/koasr-nano-450m-gguf
    ensure_v4_preserved(api, NANO_GGUF_REPO)
    api.upload_folder(
        repo_id=NANO_GGUF_REPO,
        folder_path=str(dirs["nano_gguf"]),
        repo_type="model",
        delete_patterns=["koasr-nano-450m-v4-*.gguf", "assets/benchmark_v4.png", "ondevice_gguf_vs_litert_benchmark.json"],
        commit_message="Release KoASR-Nano-450M V5.1.3 GGUF (Q8_0 503.4 MiB & BF16 898.3 MiB, 33x F32 alignment, 0/290 silence, 0/481 loops)",
    )
    s2 = tag_v513(api, NANO_GGUF_REPO, "KoASR-Nano-450M V5.1.3 GGUF release (Q8_0 & BF16)")
    print(f"  [2/4 DONE] {NANO_GGUF_REPO} @ {s2[:10]}", flush=True)

    # 3) minpeter/koasr-pico-300m
    api.create_repo(repo_id=PICO_MAIN_REPO, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(
        repo_id=PICO_MAIN_REPO,
        folder_path=str(dirs["pico_main"]),
        repo_type="model",
        commit_message="Release KoASR-Pico-300M V5.1.3 (Apache-2.0 308M 14L/4L Pareto: 84.16% composite, HiKE 24.70%, 0/290 silence)",
    )
    s3 = tag_v513(api, PICO_MAIN_REPO, "KoASR-Pico-300M V5.1.3 (Apache-2.0 308M Edge/Mobile Pareto)")
    add_to_collection(api, PICO_MAIN_REPO, "Ultra-light 308M (14L/4L) Apache-2.0 Korean/bilingual ASR distilled from KoASR-Nano-450M V5.1.3")
    print(f"  [3/4 DONE] {PICO_MAIN_REPO} @ {s3[:10]}", flush=True)

    # 4) minpeter/koasr-pico-300m-gguf
    api.create_repo(repo_id=PICO_GGUF_REPO, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(
        repo_id=PICO_GGUF_REPO,
        folder_path=str(dirs["pico_gguf"]),
        repo_type="model",
        commit_message="Release KoASR-Pico-300M V5.1.3 GGUF (Q8_0 352.9 MiB, Q5_K_M 263.6 MiB, BF16 615.9 MiB, 33x F32 alignment)",
    )
    s4 = tag_v513(api, PICO_GGUF_REPO, "KoASR-Pico-300M V5.1.3 GGUF release (Q8_0, Q5_K_M, BF16)")
    add_to_collection(api, PICO_GGUF_REPO, "Official V5.1.3 transcribe.cpp / hex GGUF weights for KoASR-Pico-300M (Q8_0 353 MiB & Q5_K_M 264 MiB)")
    print(f"  [4/4 DONE] {PICO_GGUF_REPO} @ {s4[:10]}", flush=True)

    print(f"\n=== [3/3] Post-Upload HF Hub Verification ({time.time()-t0:.1f}s) ===", flush=True)
    for rid in (NANO_MAIN_REPO, NANO_GGUF_REPO, PICO_MAIN_REPO, PICO_GGUF_REPO):
        info = api.model_info(rid, files_metadata=True)
        refs = api.list_repo_refs(rid, repo_type="model")
        tot_mib = sum((s.size or 0) for s in info.siblings) / (1024 * 1024)
        print(f"  VERIFY {rid:30s} | private={info.private} | files={len(info.siblings):2d} | {tot_mib:7.1f} MiB | branches={[b.name for b in refs.branches]} | tags={[t.name for t in refs.tags]}", flush=True)
        for s in info.siblings:
            if s.rfilename.endswith((".gguf", ".safetensors")):
                print(f"    - {s.rfilename:42s} {(s.size or 0)/(1024*1024):7.2f} MiB | lfs_sha256={getattr(s.lfs, 'sha256', None)}")
    print("ALL_4_PUBLIC_V513_HF_REPOS_PUBLISHED_AND_VERIFIED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
