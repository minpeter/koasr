#!/usr/bin/env python3
"""
04_train_s1_s2_v4.py — KoASR-Nano-450M V4 Stage 1 & Stage 2 Trainer + Ablations A0–A4.

Fixes all Round-1 Council blockers in V3 `20_train_cohere2_nano_v3.py`:
  1. Zero Silent Audio Cropping & Zero Chunking Crash:
     - Rejects raw clips < 0.2s or > 27.5s at load time.
     - Dynamically bounds speed perturbation `min_speed = max(0.95, (dur + pad_s) / 29.4)`
       so post-augmentation audio is strictly <= 29.5s (< 30.0s `fast_path_threshold_s`)
       with ZERO post-aug speech truncation.
     - Asserts `all(c is None for _, c in fe.get("audio_chunk_index", []))` and
       `fe["input_features"].shape[0] == len(batch)` in the collator.
  2. Zero Silent Label Truncation:
     - Validates target length <= 448 tokens (6 prompt + 448 body + 1 EOS = 455 <= 1024)
       at dataset load and asserts `len(t_ids) <= 448` in the collator (never slices `[:248]`/`[:448]`).
  3. Explicit 6-Token Prompt IDs & Full 12-Way Silence Routing + MUSAN License Guard:
     - Dynamically resolves `<|ja|>` and `<|zh|>` (plus `<|fr|>`, `<|de|>`) via `convert_tokens_to_ids`
       and verifies non-unk alongside `<|pnc|>=5`, `<|nopnc|>=6`, `<|verbatim|>=221`, `<|clean|>=222`,
       `<|ko|>=110`, `<|en|>=62`, `<|unklang|>=21`.
     - Routes synthetic hard-silence clips across all 12 (`clean`/`verbatim` x `pnc`/`nopnc` x `ko`/`en`/`unklang`) prompts.
     - Parses MUSAN `music/ANNOTATIONS` fail-closed, admitting strictly `CC0 / Public Domain / CC-BY` tracks
       and rejecting `CC-BY-NC`, `CC-BY-SA`, `CC-BY-ND`, and unlisted files.
  4. `DynamicDurationBatchSampler` + Accumulation-Wide Global Token/Frame Normalization:
     - `max_batch_seconds=120.0`, `min_bs=4`, `max_bs=16`, deterministic `set_epoch(ep)`.
     - Pre-computes exact accumulation-window denominators in `get_batch_samples()` with
       `loss_is_scaled_for_ga = True` so variable-size micro-batches yield identical gradients
       (`max_abs_diff < 1e-5`) to a single combined batch.
  5. Loss, Optimizer & BatchNorm Correctness + Ablations A0–A4:
     - `use_kernels=False` on every `from_pretrained`.
     - Student-only SpecAugment applied strictly inside valid `attention_mask` frames.
     - Frame-masked 1024-D Projector Cosine KD (`sp_mask * encoder._get_output_attention_mask(...)`).
     - Unconditional `ce_weight = max(0.0, 1.0 - kd_alpha - base_kl_beta)` regardless of `teacher_2b`.
     - Language-gated `cjk_gamma`: active ONLY on `{"ko", "en", "silence"}` and strictly `0.0` on `ja`/`zh`.
     - `generation_config.suppress_tokens = None` everywhere.
     - `no_decay` (`wd=0.0`) on all 1D norms, `.bias`, and tied embeddings; in `--ablation A3`,
       keeps `wd=0.0` on 1D norms/biases while setting `wd=0.01` on 2D weights & tied embeddings.
     - `--bn-mode {eval_lock, masked_bn, unmasked_train}` + `--padding-sweep-diagnostic`.
     - WSD (`--lr-schedule wsd`) & `--matched-budget-epochs` logging examples, updates, and GPU-hours.
     - `JDevEvalAndEarlyStopCallback`: corpus-level `J_dev` + 4 hard safety gates + speaker/group-clustered
       paired bootstrap SE early stopping + global-best checkpoint restore + `--rsync-target`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import (
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    Trainer,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

try:
    import kocer as _KOCER_MOD
except Exception:
    _KOCER_MOD = None

RAW_MIN_DUR_S: float = 0.20
RAW_MAX_DUR_S: float = 27.50
POST_AUG_SAFE_DUR_S: float = 29.40
POST_AUG_MAX_DUR_S: float = 29.50
FAST_PATH_THRESHOLD_S: float = 30.00
MAX_TARGET_TOKENS: int = 448
SAMPLE_RATE: int = 16000

_CVSD_8K_SOS = butter(4, [300.0, 3400.0], btype="bandpass", fs=16000.0, output="sos")
_HFP_MSBC_SOS = butter(4, [100.0, 7000.0], btype="bandpass", fs=16000.0, output="sos")
_BT_LPF_SOS = butter(4, 5800.0, btype="lowpass", fs=16000.0, output="sos")

_LATIN_SPAN_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]{1,}\b")
_PURE_HANZI_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_PUNC_CHARS_RE = re.compile(r"[.,?!;:，。？！；：]")
_NORM_ALNUM_KO_RE = re.compile(r"[^0-9a-z가-힣ㄱ-ㅎㅏ-ㅣ\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
_NEGATION_TOKENS = ("안", "못", "마", "말고", "없", "아니", "않", "마세요", "하지마", "말아")

ALL_12_SILENCE_PROMPT_COMBOS: Tuple[Tuple[str, str, Optional[str]], ...] = tuple(
    (t_mode, p_mode, l_code)
    for t_mode in ("clean", "verbatim")
    for p_mode in ("pnc", "nopnc")
    for l_code in ("ko", "en", None)
)

CJK_PENALTY_GATED_LANGS: Set[str] = {"ko", "en", "silence"}

J_DEV_FOLD_WEIGHTS: Dict[str, float] = {
    "fleurs_ko": 0.25,
    "cv19_ko": 0.15,
    "zeroth": 0.15,
    "taps": 0.15,
    "fleurs_en": 0.20,
    "fleurs_ja_zh": 0.10,
}

_EN_NORMALIZER = EnglishTextNormalizer({})


# ---------------------------------------------------------------------------
# 1. Strict Audio, Speed-Perturbation, Token & MUSAN License Guards
# ---------------------------------------------------------------------------


def compute_min_speed_factor(
    dur_s: float,
    pad_s: float = 0.0,
    max_post_aug_s: float = POST_AUG_SAFE_DUR_S,
    min_floor: float = 0.95,
) -> float:
    """
    Lower-bounds resampling speed factor `factor` (`new_len = len / factor`) so
    `(dur_s + pad_s) / factor <= max_post_aug_s < 29.5s` with ZERO audio cropping.
    """
    total_s = max(0.0, float(dur_s) + max(0.0, float(pad_s)))
    return max(float(min_floor), total_s / float(max_post_aug_s))


def sim_speed_perturb(wav: np.ndarray, factor: float) -> np.ndarray:
    if abs(factor - 1.0) < 1e-4 or len(wav) < 3200:
        return wav.astype(np.float32, copy=False)
    new_len = max(int(RAW_MIN_DUR_S * SAMPLE_RATE), int(math.floor(len(wav) / float(factor))))
    old_idx = np.linspace(0.0, len(wav) - 1, num=new_len, dtype=np.float32)
    return np.interp(old_idx, np.arange(len(wav), dtype=np.float32), wav).astype(np.float32)


def apply_safe_time_axis_augment(
    wav: np.ndarray,
    rng: Optional[random.Random] = None,
    speed_prob: float = 0.16,
    onset_trim_prob: float = 0.12,
    onset_pad_prob: float = 0.18,
    np_rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Shared time-axis transform applied BEFORE branching `wav_clean` vs `wav_student`.
    Strictly guarantees `len(out) <= 29.5s * 16000` with ZERO speech cropping.
    """
    py_rng = rng if rng is not None else random
    dur_s = len(wav) / float(SAMPLE_RATE)
    if dur_s > POST_AUG_MAX_DUR_S:
        raise ValueError(f"Input audio duration {dur_s:.3f}s exceeds {POST_AUG_MAX_DUR_S}s; cropping is forbidden.")

    out = wav.astype(np.float32, copy=True)
    r_onset = py_rng.random()
    pad_s = 0.0
    if r_onset < onset_trim_prob and len(out) > 8000:
        # Micro onset trim of leading room silence (15ms..37.5ms)
        trim_n = py_rng.randint(240, 600)
        if len(out) - trim_n >= int(RAW_MIN_DUR_S * SAMPLE_RATE):
            out = out[trim_n:]
    elif r_onset < (onset_trim_prob + onset_pad_prob):
        max_allow_pad_s = max(0.0, POST_AUG_SAFE_DUR_S - (len(out) / float(SAMPLE_RATE)) - 0.05)
        if max_allow_pad_s >= 0.40:
            hi_pad = min(int(1.0 * SAMPLE_RATE), int(max_allow_pad_s * SAMPLE_RATE))
            pad_n = py_rng.randint(6400, max(6400, hi_pad))
            pad_s = pad_n / float(SAMPLE_RATE)
            rms = py_rng.uniform(0.0004, 0.008)
            noise = (
                np_rng.standard_normal(pad_n).astype(np.float32)
                if np_rng is not None
                else np.random.randn(pad_n).astype(np.float32)
            )
            out = np.concatenate([noise * rms, out]).astype(np.float32)

    cur_dur_s = len(out) / float(SAMPLE_RATE)
    if py_rng.random() < speed_prob or cur_dur_s > POST_AUG_SAFE_DUR_S:
        # Note: pass cur_dur_s (which already includes pad_s) with pad_s=0.0
        min_spd = compute_min_speed_factor(cur_dur_s, pad_s=0.0, max_post_aug_s=POST_AUG_SAFE_DUR_S, min_floor=0.95)
        max_spd = max(1.05, min_spd + 0.01)
        spd = py_rng.uniform(min_spd, max_spd)
        out = sim_speed_perturb(out, spd)

    max_allowed_samples = int(POST_AUG_MAX_DUR_S * SAMPLE_RATE)
    if len(out) > max_allowed_samples:
        raise RuntimeError(
            f"Post-aug waveform {len(out)/SAMPLE_RATE:.4f}s exceeded {POST_AUG_MAX_DUR_S}s invariant (pad_s={pad_s:.3f})!"
        )
    return np.clip(out, -1.0, 1.0).astype(np.float32, copy=False)


def validate_training_row_bounds(
    duration_s: float,
    text_clean: str,
    text_verbatim: Optional[str],
    tokenizer: Any,
    is_silence: bool = False,
    min_dur_s: float = RAW_MIN_DUR_S,
    max_dur_s: float = RAW_MAX_DUR_S,
    max_target_tokens: int = MAX_TARGET_TOKENS,
) -> Tuple[bool, str]:
    """
    Strict pre-training admission check:
      - `min_dur_s <= duration_s <= max_dur_s` (0.2s .. 27.5s)
      - Non-silence rows must have non-empty text
      - Tokenized length of BOTH clean and verbatim targets <= `max_target_tokens` (448)
    """
    dur = float(duration_s or 0.0)
    if dur < min_dur_s:
        return False, f"duration_too_short:{dur:.3f}<{min_dur_s}"
    if dur > max_dur_s:
        return False, f"duration_too_long:{dur:.3f}>{max_dur_s}"
    if is_silence:
        return True, "ok_silence"

    tc = (text_clean or "").strip()
    tv = (text_verbatim if text_verbatim is not None else tc).strip()
    if not tc:
        return False, "empty_clean_text"
    ids_c = tokenizer.encode(tc, add_special_tokens=False)
    if len(ids_c) == 0:
        return False, "zero_clean_tokens"
    if len(ids_c) > max_target_tokens:
        return False, f"clean_tokens_exceed_{max_target_tokens}:{len(ids_c)}"
    if tv and tv != tc:
        ids_v = tokenizer.encode(tv, add_special_tokens=False)
        if len(ids_v) > max_target_tokens:
            return False, f"verbatim_tokens_exceed_{max_target_tokens}:{len(ids_v)}"
    return True, "ok"


def load_audio_16k(
    path: str,
    max_raw_s: float = RAW_MAX_DUR_S,
    allow_up_to_post_aug_s: bool = False,
) -> np.ndarray:
    """Loads mono 16kHz float32 audio WITHOUT silent tail cropping."""
    try:
        wav, sr = sf.read(path, dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SAMPLE_RATE:
            g = math.gcd(SAMPLE_RATE, int(sr))
            wav = resample_poly(wav, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
    except Exception:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                path,
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
                "-f",
                "f32le",
                "-",
            ],
            capture_output=True,
            timeout=20,
            check=True,
        )
        wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()

    hard_cap_s = POST_AUG_MAX_DUR_S if allow_up_to_post_aug_s else max_raw_s
    # 0.20s tolerance for Opus 20ms packet trailing padding (max corpus file = 27.600s; 27.70/0.95 = 29.16s <= 29.50s)
    hard_cap_samples = min(int(POST_AUG_MAX_DUR_S * SAMPLE_RATE), int((hard_cap_s + 0.20) * SAMPLE_RATE))
    if len(wav) > hard_cap_samples:
        raise ValueError(
            f"Audio '{path}' has length {len(wav)/SAMPLE_RATE:.3f}s > {hard_cap_s:.2f}s; silent cropping is forbidden!"
        )
    min_samples = int(RAW_MIN_DUR_S * SAMPLE_RATE)
    if len(wav) < min_samples:
        raise ValueError(f"Audio '{path}' has length {len(wav)/SAMPLE_RATE:.3f}s < {RAW_MIN_DUR_S}s!")
    return np.clip(wav, -1.0, 1.0).astype(np.float32, copy=False)


_FORBIDDEN_LICENSE_RE = re.compile(
    r"(?:\bnc\b|non[-\s]*commercial|\bsa\b|share[-\s]*alike|\bnd\b|no[-\s]*deriv|sampling\s*plus)", re.I
)
_ALLOWED_COMMERCIAL_LICENSE_RE = re.compile(
    r"(?:\bcc0\b|public[\s_-]*domain|\bcc[\s_-]*by(?:\s*[-\s]?\d\.\d)?\b|attribution(?:\s+\d\.\d)?\b)",
    re.I,
)
_MUSAN_LICENSE_LINE_RE = re.compile(
    r"(?:license\s*:|creative\s*commons|\bcc[\s_-]*(?:0|by)\b|\battribution\b|public[\s_-]*domain|sampling\s*plus)",
    re.I,
)
_MUSAN_FILE_ID_RE = re.compile(r"^(?:music|noise|speech)-[a-z0-9_-]+$", re.I)


def is_commercial_safe_musan_license(license_str: str) -> bool:
    s = (license_str or "").strip()
    if not s:
        return False
    if _FORBIDDEN_LICENSE_RE.search(s):
        return False
    return bool(_ALLOWED_COMMERCIAL_LICENSE_RE.search(s))


def parse_openslr_musan_license_file(
    license_text: str,
    subdir_root: Path,
) -> Tuple[List[str], List[str]]:
    """
    Parses authentic OpenSLR-17 MUSAN `LICENSE` files (`====...` block format and directory-wide
    Public Domain / CC-BY headers) with fail-closed rejection of `SA`/`NC`/`ND`/`Sampling Plus`/unlisted WAVs.
    """
    all_wavs = {p.stem: str(p) for p in sorted(subdir_root.glob("*.wav"))}
    txt = license_text or ""
    has_any_id = any(_MUSAN_FILE_ID_RE.match(ln.strip()) for ln in txt.splitlines())
    if not has_any_id:
        lic_lns = " | ".join(ln.strip() for ln in txt.splitlines() if _MUSAN_LICENSE_LINE_RE.search(ln))
        if is_commercial_safe_musan_license(lic_lns):
            return list(all_wavs.values()), []
        return [], list(all_wavs.values())

    admitted: List[str] = []
    rejected: List[str] = []
    seen: set[str] = set()
    active_header_lic = ""
    for block in re.split(r"^={5,}\s*$", txt, flags=re.M):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        ids = [ln for ln in lines if _MUSAN_FILE_ID_RE.match(ln)]
        lic_lines = [
            ln
            for ln in lines
            if not _MUSAN_FILE_ID_RE.match(ln)
            and not ln.lower().startswith(("http://", "https://"))
            and _MUSAN_LICENSE_LINE_RE.search(ln)
        ]
        lic_txt = " | ".join(lic_lines)
        if not ids:
            if lic_txt:
                active_header_lic = lic_txt
            continue
        eff_lic = lic_txt if lic_txt else active_header_lic
        safe = is_commercial_safe_musan_license(eff_lic)
        for fid in ids:
            if fid in all_wavs and fid not in seen:
                seen.add(fid)
                (admitted if safe else rejected).append(all_wavs[fid])
    for stem, wp in all_wavs.items():
        if stem not in seen:
            rejected.append(wp)
    return admitted, rejected


def parse_musan_music_annotations(
    annotations_text: str,
    music_root: Optional[Path] = None,
) -> Tuple[List[str], List[str]]:
    """
    Parses MUSAN `ANNOTATIONS` file(s) and strictly separates commercial-safe
    (`CC0`, `Public Domain`, `CC-BY`) track IDs/paths from rejected (`NC`/`SA`/`ND`/unknown) tracks.
    Supports both space/tab-delimited OpenSLR-17 ANNOTATIONS lines and CSV/KV lines.
    """
    admitted: List[str] = []
    rejected: List[str] = []
    for raw_line in (annotations_text or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        lower_l = line.lower()
        if lower_l.startswith("file_id") or lower_l.startswith("filename") or lower_l.startswith("track"):
            continue

        parts = line.split()
        file_id = parts[0].strip()
        lic_part = line[len(parts[0]) :].strip()
        if not file_id:
            continue

        resolved = file_id
        if music_root is not None:
            cand = music_root / (file_id if file_id.endswith(".wav") else f"{file_id}.wav")
            if cand.exists():
                resolved = str(cand)
            else:
                matches = list(music_root.rglob(file_id if file_id.endswith(".wav") else f"{file_id}.wav"))
                if matches:
                    resolved = str(matches[0])
                else:
                    # Unresolvable file on disk -> fail closed
                    rejected.append(file_id)
                    continue

        if is_commercial_safe_musan_license(lic_part):
            admitted.append(resolved)
        else:
            rejected.append(resolved)
    return admitted, rejected


def load_commercial_safe_musan_files(musan_dir: str) -> Tuple[List[str], Dict[str, int]]:
    """
    Loads noise & BGM files from `musan_dir` with fail-closed license enforcement on `music/` and `noise/`:
      - Parses authentic OpenSLR-17 `LICENSE` files when present (falling back to single-line
        license-tagged `ANNOTATIONS`), admitting strictly `CC0 / Public Domain / CC-BY` WAVs
        (`0% CC-BY-NC`, `0% CC-BY-SA`, `0% Sampling Plus`, `0% unlisted`).
    """
    stats = {"noise_admitted": 0, "music_admitted": 0, "music_rejected": 0, "unannotated_music_skipped": 0}
    if not musan_dir or not os.path.isdir(musan_dir):
        return [], stats

    root = Path(musan_dir)
    safe_files: List[str] = []

    # 1) Check if root itself is or contains `music/` and `noise/`
    music_dirs = [root / "music"] if (root / "music").is_dir() else ([] if "music" not in root.name.lower() else [root])
    for mdir in music_dirs:
        lic_files = sorted(mdir.rglob("LICENSE"))
        ann_files = sorted(mdir.rglob("ANNOTATIONS"))
        if lic_files:
            covered_dirs = {lf.parent.resolve() for lf in lic_files}
            for lf in lic_files:
                adm, rej = parse_openslr_musan_license_file(lf.read_text(encoding="utf-8", errors="replace"), lf.parent)
                safe_files.extend(adm)
                stats["music_admitted"] += len(adm)
                stats["music_rejected"] += len(rej)
            for wp in sorted(mdir.rglob("*.wav")):
                if wp.parent.resolve() not in covered_dirs:
                    stats["unannotated_music_skipped"] += 1
        elif not ann_files:
            stats["unannotated_music_skipped"] += len(list(mdir.rglob("*.wav")))
        else:
            for af in ann_files:
                adm, rej = parse_musan_music_annotations(af.read_text(encoding="utf-8", errors="replace"), af.parent)
                safe_files.extend(adm)
                stats["music_admitted"] += len(adm)
                stats["music_rejected"] += len(rej)

    # 2) Non-music point-source noise directory
    if (root / "noise").is_dir():
        ndir = root / "noise"
        lic_files = sorted(ndir.rglob("LICENSE"))
        ann_files = sorted(ndir.rglob("ANNOTATIONS"))
        if lic_files:
            for lf in lic_files:
                adm, _ = parse_openslr_musan_license_file(lf.read_text(encoding="utf-8", errors="replace"), lf.parent)
                safe_files.extend(adm)
                stats["noise_admitted"] += len(adm)
        elif ann_files:
            for af in ann_files:
                adm, _ = parse_musan_music_annotations(af.read_text(encoding="utf-8", errors="replace"), af.parent)
                safe_files.extend(adm)
                stats["noise_admitted"] += len(adm)
        else:
            nwavs = [str(p) for p in sorted(ndir.rglob("*.wav"))]
            safe_files.extend(nwavs)
            stats["noise_admitted"] += len(nwavs)
    elif not music_dirs:
        # Generic non-MUSAN noise folder (ensure no `music` path component slips through unannotated)
        for p in sorted(root.rglob("*.wav")):
            if "music" in [part.lower() for part in p.parts]:
                stats["unannotated_music_skipped"] += 1
            else:
                safe_files.append(str(p))
                stats["noise_admitted"] += 1

    return sorted(set(safe_files)), stats


# ---------------------------------------------------------------------------
# 2. Explicit 6-Token Prompt ID Builder & Script Token Helpers
# ---------------------------------------------------------------------------


def build_v4_prompt_token_table(tokenizer: Any, decoder_start_token_id: int = 13764) -> Dict[str, int]:
    """
    Dynamically resolves and validates all V4 control & language token IDs via
    `tokenizer.convert_tokens_to_ids`, asserting every single ID is valid and non-`<unk>`.
    """
    unk_id = tokenizer.unk_token_id
    required_tokens = [
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|pnc|>",
        "<|nopnc|>",
        "<|verbatim|>",
        "<|clean|>",
        "<|unklang|>",
        "<|ko|>",
        "<|en|>",
        "<|ja|>",
        "<|zh|>",
    ]
    optional_lang_tokens = ["<|fr|>", "<|de|>"]
    table: Dict[str, int] = {"decoder_start": int(decoder_start_token_id)}

    for tok in required_tokens:
        tid = tokenizer.convert_tokens_to_ids(tok)
        if tid is None or not isinstance(tid, int) or tid < 0 or (unk_id is not None and tid == unk_id):
            raise ValueError(f"Required V4 prompt token {tok!r} resolved to invalid/unk ID {tid} (unk={unk_id})!")
        table[tok] = int(tid)

    for tok in optional_lang_tokens:
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and (unk_id is None or tid != unk_id):
            table[tok] = int(tid)

    # Cross-check canonical Cohere Transcribe 2.0 IDs when using real 16,384-vocab tokenizer
    if getattr(tokenizer, "vocab_size", 0) == 16384 and table["<|ko|>"] == 110:
        expected = {
            "<|startofcontext|>": 7,
            "<|startoftranscript|>": 4,
            "<|pnc|>": 5,
            "<|nopnc|>": 6,
            "<|verbatim|>": 221,
            "<|clean|>": 222,
            "<|ko|>": 110,
            "<|en|>": 62,
            "<|unklang|>": 21,
        }
        for k, exp_v in expected.items():
            assert table[k] == exp_v, f"Canonical Cohere token ID mismatch for {k}: got {table[k]}, expected {exp_v}"

    return table


def build_explicit_6token_prompt(
    prompt_table: Dict[str, int],
    lang: Optional[str],
    pnc_mode: str = "pnc",
    transcript_mode: str = "clean",
) -> List[int]:
    """
    Constructs the exact 6-token decoder prefix directly from verified token IDs:
      `[13764 ("▁"), <|startofcontext|>, <|startoftranscript|>, <|pnc|>/<|nopnc|>, <|clean|>/<|verbatim|>, <|lang|>/<|unklang|>]`
    Never calls `apply_transcription_request` (which lacks `<|nopnc|>` support).
    """
    pnc_tok = "<|nopnc|>" if pnc_mode == "nopnc" else "<|pnc|>"
    mode_tok = "<|verbatim|>" if transcript_mode == "verbatim" else "<|clean|>"
    if lang is None or str(lang).strip().lower() in ("", "none", "auto", "unk", "unklang"):
        lang_tok = "<|unklang|>"
    else:
        norm_l = str(lang).strip().lower()
        lang_map = {
            "ko": "<|ko|>",
            "ko_kr": "<|ko|>",
            "korean": "<|ko|>",
            "en": "<|en|>",
            "en_us": "<|en|>",
            "english": "<|en|>",
            "ja": "<|ja|>",
            "ja_jp": "<|ja|>",
            "japanese": "<|ja|>",
            "zh": "<|zh|>",
            "cmn": "<|zh|>",
            "cmn_hans_cn": "<|zh|>",
            "chinese": "<|zh|>",
            "fr": "<|fr|>",
            "fr_fr": "<|fr|>",
            "de": "<|de|>",
            "de_de": "<|de|>",
        }
        lang_tok = lang_map.get(norm_l, f"<|{norm_l}|>")
    if lang_tok not in prompt_table:
        raise KeyError(f"Language token {lang_tok!r} not found in prompt_table={list(prompt_table.keys())}")

    p_ids = [
        prompt_table["decoder_start"],
        prompt_table["<|startofcontext|>"],
        prompt_table["<|startoftranscript|>"],
        prompt_table[pnc_tok],
        prompt_table[mode_tok],
        prompt_table[lang_tok],
    ]
    assert len(p_ids) == 6, f"Expected exact 6-token prompt, got {p_ids}"
    return p_ids


def find_pure_cjk_token_ids(tokenizer: Any) -> List[int]:
    """Identifies pure-Hanzi token IDs (excluding Hangul, Kana, and ASCII) for training-time `cjk_gamma`."""
    vocab = tokenizer.get_vocab()
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    cjk_ids: List[int] = []
    for tok, tid in vocab.items():
        if int(tid) in special_ids:
            continue
        clean_t = tok.replace("▁", "").strip()
        if not clean_t:
            continue
        has_hanzi = any(
            ("\u4e00" <= c <= "\u9fff") or ("\u3400" <= c <= "\u4dbf") or ("\uf900" <= c <= "\ufaff")
            for c in clean_t
        )
        has_other = any(
            ("\uac00" <= c <= "\ud7a3")
            or ("\u3040" <= c <= "\u30ff")
            or ("\u31f0" <= c <= "\u31ff")
            or c.isascii()
            for c in clean_t
        )
        if has_hanzi and not has_other:
            cjk_ids.append(int(tid))
    return sorted(set(cjk_ids))


# ---------------------------------------------------------------------------
# 3. Masked BatchNorm1d (`transformers#51940` Fix) & Student-Only SpecAugment
# ---------------------------------------------------------------------------


class MaskedBatchNorm1d(nn.BatchNorm1d):
    """
    Exact mask-weighted `BatchNorm1d` (`transformers#51940`) with 100% identical
    `state_dict()` parameter & buffer keys (`weight`, `bias`, `running_mean`, `running_var`,
    `num_batches_tracked`) so saved checkpoints load natively into upstream `CohereAsrV2`.
    """

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: Optional[float] = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
        device=None,
        dtype=None,
    ):
        super().__init__(
            num_features=num_features,
            eps=eps,
            momentum=momentum,
            affine=affine,
            track_running_stats=track_running_stats,
            device=device,
            dtype=dtype,
        )
        self._current_valid_mask: Optional[torch.Tensor] = None

    @classmethod
    def from_batchnorm1d(cls, bn: nn.BatchNorm1d) -> "MaskedBatchNorm1d":
        mbn = cls(
            num_features=bn.num_features,
            eps=bn.eps,
            momentum=bn.momentum,
            affine=bn.affine,
            track_running_stats=bn.track_running_stats,
            device=bn.weight.device if bn.affine else None,
            dtype=bn.weight.dtype if bn.affine else None,
        )
        mbn.load_state_dict(bn.state_dict())
        mbn.training = bn.training
        return mbn

    def forward(self, input: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        mask = valid_mask if valid_mask is not None else self._current_valid_mask
        self._current_valid_mask = None

        if mask is None:
            return super().forward(input)

        # Normalize mask to float32 [B, 1, T]
        if mask.ndim == 2:
            m = mask[:, None, :]
        elif mask.ndim == 3:
            m = mask
        elif mask.ndim == 4:
            # conv_mask in CohereAsrV2Encoder is [B, 1, 1, T] bool
            m = mask.squeeze(2)
        else:
            raise ValueError(f"Unexpected mask shape {tuple(mask.shape)} for MaskedBatchNorm1d")

        m_bool = m.to(device=input.device, dtype=torch.bool)
        m_f32 = m_bool.to(dtype=torch.float32)
        in_dtype = input.dtype
        x = input.float() * m_f32

        if self.training or not self.track_running_stats:
            valid_count = m_f32.sum()  # scalar count of valid (b, t) frames
            if valid_count.item() <= 1.0:
                mean = self.running_mean.float()[None, :, None]
                var_biased = self.running_var.float()[None, :, None]
            else:
                denom = valid_count.clamp(min=1.0)
                mean = x.sum(dim=(0, 2), keepdim=True) / denom
                diff = (x - mean) * m_f32
                var_biased = (diff * diff).sum(dim=(0, 2), keepdim=True) / denom
                if self.training and self.track_running_stats:
                    with torch.no_grad():
                        if self.num_batches_tracked is not None:
                            self.num_batches_tracked.add_(1)
                        mom = (
                            1.0 / float(self.num_batches_tracked.item())
                            if self.momentum is None
                            else float(self.momentum)
                        )
                        unbiased_scale = valid_count / (valid_count - 1.0).clamp(min=1.0)
                        var_unbiased = var_biased.squeeze(0).squeeze(-1) * unbiased_scale
                        mean_1d = mean.squeeze(0).squeeze(-1)
                        self.running_mean.mul_(1.0 - mom).add_(mean_1d.to(self.running_mean.dtype), alpha=mom)
                        self.running_var.mul_(1.0 - mom).add_(var_unbiased.to(self.running_var.dtype), alpha=mom)
        else:
            mean = self.running_mean.float()[None, :, None]
            var_biased = self.running_var.float()[None, :, None]

        x_hat = (x - mean) / torch.sqrt(var_biased + self.eps)
        if self.affine:
            x_hat = x_hat * self.weight.float()[None, :, None] + self.bias.float()[None, :, None]
        # Zero padded frames so neither forward values nor backward gradients leak from padding!
        out = (x_hat * m_f32).to(dtype=in_dtype)
        return out


def _install_masked_bn_on_encoder(model: nn.Module) -> int:
    """
    Replaces every `conv.norm` (`nn.BatchNorm1d`) inside `CohereAsrV2EncoderConvolutionModule`
    with `MaskedBatchNorm1d` and registers a forward pre-hook on `conv` to route `attention_mask`
    into `conv.norm._current_valid_mask` (since upstream `conv.forward` calls `self.norm(hidden_states)`).
    """
    encoder = model.model.encoder if hasattr(model, "model") and hasattr(model.model, "encoder") else model
    replaced = 0
    for mod in encoder.modules():
        if hasattr(mod, "depthwise_conv") and hasattr(mod, "norm") and isinstance(mod.norm, nn.BatchNorm1d):
            if not isinstance(mod.norm, MaskedBatchNorm1d):
                mod.norm = MaskedBatchNorm1d.from_batchnorm1d(mod.norm)

            if not getattr(mod, "_v4_masked_bn_hooked", False):

                def _conv_pre_hook(conv_mod: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
                    attn_m = kwargs.get("attention_mask", None)
                    if attn_m is None and len(args) >= 2:
                        attn_m = args[1]
                    if attn_m is not None:
                        if attn_m.dtype == torch.bool:
                            # Upstream line 384: all_masked_rows = torch.all(~attention_mask, dim=2)
                            valid_m = ~torch.all(~attn_m, dim=2) if attn_m.ndim == 4 else attn_m
                        else:
                            valid_m = ~torch.all(~(attn_m == 0.0), dim=2) if attn_m.ndim == 4 else (attn_m != 0)
                        conv_mod.norm._current_valid_mask = valid_m
                    else:
                        conv_mod.norm._current_valid_mask = None

                mod.register_forward_pre_hook(_conv_pre_hook, with_kwargs=True)
                mod._v4_masked_bn_hooked = True  # type: ignore[attr-defined]
            replaced += 1
    return replaced


def configure_encoder_bn_mode(model: nn.Module, bn_mode: str = "eval_lock") -> int:
    """
    Configures Conformer encoder BatchNorm1d behavior:
      - `eval_lock`: permanently locks all `BatchNorm1d` in `.eval()` with `requires_grad=False` (0.0 buffer drift).
      - `masked_bn`: replaces `BatchNorm1d` with exact `MaskedBatchNorm1d` (`transformers#51940`), preserving learned stats.
      - `unmasked_train`: leaves upstream `nn.BatchNorm1d` in `.train()` for ablation `A1`.
    """
    if bn_mode not in ("eval_lock", "masked_bn", "unmasked_train"):
        raise ValueError(f"Unsupported bn_mode={bn_mode!r}")

    if bn_mode == "eval_lock":
        n_bn = 0
        for m in model.modules():
            if isinstance(m, nn.BatchNorm1d):
                m.eval()
                for p in m.parameters():
                    p.requires_grad = False
                n_bn += 1

        if not getattr(model, "_v4_eval_lock_wrapped", False):
            orig_train = model.train

            def _safe_train(mode: bool = True):
                res = orig_train(mode)
                for m in model.modules():
                    if isinstance(m, nn.BatchNorm1d):
                        m.eval()
                return res

            model.train = _safe_train  # type: ignore[method-assign]
            model._v4_eval_lock_wrapped = True  # type: ignore[attr-defined]
        return n_bn

    if bn_mode == "masked_bn":
        return _install_masked_bn_on_encoder(model)

    # unmasked_train (Ablation A1)
    n_bn = 0
    for m in model.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.train(model.training)
            n_bn += 1
    return n_bn


def apply_student_specaugment_masked(
    input_features: torch.Tensor,
    attention_mask: torch.Tensor,
    freq_masks: int = 2,
    max_freq_width: int = 16,
    time_masks: int = 2,
    max_time_width: int = 35,
    max_time_ratio: float = 0.12,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    Applies SpecAugment ONLY to student `input_features` (`[B, T_mel, F]`) and
    strictly within each sample's valid `attention_mask` frames (`0 .. L_b - 1`).
    Padded frames stay 0.0 and `clean_input_features` is never mutated.
    """
    out = input_features.clone()
    bsz, max_t, n_freq = out.shape
    valid_lens = attention_mask.long().sum(dim=-1)

    for b in range(bsz):
        vlen = int(valid_lens[b].item())
        if vlen < 12:
            continue
        for _ in range(freq_masks):
            fw = int(torch.randint(1, max_freq_width + 1, (1,), generator=generator).item())
            if fw < n_freq:
                f0 = int(torch.randint(0, n_freq - fw + 1, (1,), generator=generator).item())
                out[b, :vlen, f0 : f0 + fw] = 0.0
        eff_max_tw = min(max_time_width, max(1, int(vlen * max_time_ratio)))
        for _ in range(time_masks):
            tw = int(torch.randint(1, eff_max_tw + 1, (1,), generator=generator).item())
            if tw < vlen:
                t0 = int(torch.randint(0, vlen - tw + 1, (1,), generator=generator).item())
                out[b, t0 : t0 + tw, :] = 0.0
        # Enforce exact zero outside valid mask
        if vlen < max_t:
            out[b, vlen:, :] = 0.0
    return out


# ---------------------------------------------------------------------------
# 4. Audio Degradation Helpers & V4 Dataset / DynamicDurationBatchSampler / Collator
# ---------------------------------------------------------------------------


def sim_8khz_eval_exact(wav: np.ndarray) -> np.ndarray:
    x = sosfilt(_CVSD_8K_SOS, wav.astype(np.float32, copy=True)).astype(np.float32)
    x8 = resample_poly(x, up=1, down=2).astype(np.float32)
    x = resample_poly(x8, up=2, down=1).astype(np.float32)
    if len(x) > len(wav):
        x = x[: len(wav)]
    elif len(x) < len(wav):
        x = np.pad(x, (0, len(wav) - len(x)))
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def sim_g711_8khz_tel(wav: np.ndarray) -> np.ndarray:
    x = sosfilt(_CVSD_8K_SOS, wav.astype(np.float32, copy=True)).astype(np.float32)
    x8 = resample_poly(x, up=1, down=2).astype(np.float32)
    mu = 255.0
    xc = np.clip(x8, -1.0, 1.0)
    enc = np.sign(xc) * np.log1p(mu * np.abs(xc)) / math.log1p(mu)
    q = np.round((enc + 1.0) * 127.5) / 127.5 - 1.0
    dec = np.sign(q) * ((1.0 + mu) ** np.abs(q) - 1.0) / mu
    x = resample_poly(dec.astype(np.float32), up=2, down=1).astype(np.float32)
    if len(x) > len(wav):
        x = x[: len(wav)]
    elif len(x) < len(wav):
        x = np.pad(x, (0, len(wav) - len(x)))
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def sim_airpods_hfp_msbc(wav: np.ndarray) -> np.ndarray:
    x = sosfilt(_HFP_MSBC_SOS, wav.astype(np.float32, copy=True)).astype(np.float32)
    x = np.round(x * 2048.0) / 2048.0
    if len(x) > 8000 and random.random() < 0.30:
        d_len = random.randint(240, 420)
        d_st = random.randint(1600, len(x) - d_len - 1)
        x[d_st : d_st + d_len] *= 0.05
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    if len(noise) < len(clean):
        reps = (len(clean) // max(1, len(noise))) + 1
        noise = np.tile(noise, reps)
    start = random.randint(0, max(0, len(noise) - len(clean)))
    seg = noise[start : start + len(clean)]
    p_c = float(np.mean(clean**2)) + 1e-8
    p_n = float(np.mean(seg**2)) + 1e-8
    scale = math.sqrt(p_c / (p_n * (10.0 ** (snr_db / 10.0))))
    out = clean + seg * scale
    peak = float(np.max(np.abs(out))) + 1e-8
    if peak > 0.98:
        out = out * (0.98 / peak)
    return out.astype(np.float32)


def make_5kind_hard_silence(
    dur_s: float,
    noise_files: Sequence[str],
    rng: Optional[random.Random] = None,
) -> np.ndarray:
    py_rng = rng if rng is not None else random
    dur_s = min(POST_AUG_MAX_DUR_S, max(RAW_MIN_DUR_S, float(dur_s)))
    n = int(dur_s * SAMPLE_RATE)
    kind = py_rng.randint(0, 4)
    if kind == 0:
        return np.zeros(n, dtype=np.float32)
    if kind == 1:
        rms = py_rng.uniform(0.0005, 0.042)
        return np.clip(np.random.randn(n).astype(np.float32) * rms, -0.95, 0.95)
    if kind == 2:
        t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
        hum = (
            np.sin(2 * math.pi * 60.0 * t) * py_rng.uniform(0.002, 0.025)
            + np.sin(2 * math.pi * 120.0 * t) * py_rng.uniform(0.001, 0.012)
            + np.random.randn(n) * py_rng.uniform(0.001, 0.015)
        ).astype(np.float32)
        if n > 2000:
            c_idx = py_rng.randint(200, min(1600, n - 100))
            hum[c_idx : c_idx + 40] += np.random.randn(40).astype(np.float32) * py_rng.uniform(0.05, 0.25)
        return np.clip(hum, -0.95, 0.95)
    if kind == 3:
        t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
        x = np.random.randn(n).astype(np.float32) * py_rng.uniform(0.001, 0.01)
        f0 = py_rng.choice([440.0, 587.0, 880.0, 1046.5])
        st = py_rng.randint(0, max(1, n // 3))
        ln = min(n - st, py_rng.randint(1200, 4000))
        env = np.exp(-np.linspace(0.0, 4.0, ln, dtype=np.float32))
        x[st : st + ln] += (np.sin(2 * math.pi * f0 * t[:ln]) * env * py_rng.uniform(0.05, 0.2)).astype(np.float32)
        return np.clip(x, -0.95, 0.95)
    if noise_files:
        try:
            ns = load_audio_16k(py_rng.choice(list(noise_files)), max_raw_s=29.0, allow_up_to_post_aug_s=True)
            if len(ns) < n:
                ns = np.tile(ns, (n // max(1, len(ns))) + 1)
            seg = ns[:n]
            rms_cur = float(np.sqrt(np.mean(seg**2))) + 1e-8
            target_rms = py_rng.uniform(0.003, 0.038)
            return np.clip(seg * (target_rms / rms_cur), -0.95, 0.95).astype(np.float32)
        except Exception:
            pass
    return np.clip(np.random.randn(n).astype(np.float32) * py_rng.uniform(0.002, 0.035), -0.95, 0.95)


def resolve_path(row: Dict[str, Any], audio_root: str = "") -> str:
    if audio_root:
        rel = str(row.get("tar_audio_path") or "").strip()
        if rel:
            cand = os.path.join(audio_root, rel)
            if os.path.exists(cand):
                return cand
    ap = str(row.get("audio_path") or row.get("audio_filepath") or "").strip()
    if ap and os.path.exists(ap):
        return ap
    if audio_root and ap:
        for marker in ("/segments_opus/", "/synth_qwen3_tts/", "/v4/audio_extra/"):
            if marker in ap:
                sub = marker.lstrip("/") + ap.split(marker, 1)[1]
                cand = os.path.join(audio_root, sub)
                if os.path.exists(cand):
                    return cand
    return ap


def infer_source_lang(row: Dict[str, Any]) -> str:
    if row.get("_silence"):
        return "silence"
    raw_l = str(row.get("source_lang") or row.get("lang") or "").strip().lower()
    if raw_l in ("ko", "ko_kr", "korean"):
        return "ko"
    if raw_l in ("en", "en_us", "english"):
        return "en"
    if raw_l in ("ja", "ja_jp", "japanese"):
        return "ja"
    if raw_l in ("zh", "cmn", "cmn_hans_cn", "chinese"):
        return "zh"
    if raw_l in ("fr", "fr_fr"):
        return "fr"
    if raw_l in ("de", "de_de"):
        return "de"
    src = str(row.get("source") or "").lower()
    if "fleurs_en" in src or src.endswith("_en") or src.endswith("_en_us"):
        return "en"
    if "fleurs_ja" in src or "ja_jp" in src:
        return "ja"
    if "fleurs_cmn" in src or "fleurs_zh" in src or "cmn_hans" in src:
        return "zh"
    return "ko"


def route_prompt_language(source_lang: str, ablation: str, rng: Optional[random.Random] = None) -> Optional[str]:
    """
    Multi-prompt routing for V4 vs single-tag routing for Ablation `A4`:
      - In `A4`: 100% native language tag (`ko` -> `ko`, `en` -> `en`, `ja` -> `ja`, `zh` -> `zh`).
      - In V4:
          * `en` replay: 50% `<|en|>`, 30% `<|unklang|>` (`None`), 20% `<|ko|>` (keeps English sharp under `<|ko|>` CS!)
          * `ja` / `zh` replay: 70% native `<|ja|>`/`<|zh|>`, 30% `<|unklang|>` (`None`)
          * `ko`: 85% `<|ko|>`, 15% `<|unklang|>` (`None`)
    """
    py_rng = rng if rng is not None else random
    if ablation == "A4":
        return "ko" if source_lang == "silence" else source_lang

    r = py_rng.random()
    if source_lang == "en":
        return "en" if r < 0.50 else (None if r < 0.80 else "ko")
    if source_lang in ("ja", "zh", "fr", "de"):
        return source_lang if r < 0.70 else None
    return "ko" if r < 0.85 else None


class DynamicDurationBatchSampler(Sampler[List[int]]):
    """
    Duration-aware dynamic batch sampler (`max_batch_seconds=120.0`, `min_bs=4`, `max_bs=16`)
    with resumable `set_epoch(epoch)` determinism and optional length bucketing.
    """

    def __init__(
        self,
        durations: Sequence[float],
        max_batch_seconds: float = 120.0,
        min_bs: int = 4,
        max_bs: int = 16,
        window_size: int = 256,
        seed: int = 42,
        bucket_by_length: bool = True,
        drop_last: bool = False,
    ):
        if min_bs < 1 or max_bs < min_bs:
            raise ValueError(f"Invalid batch size bounds min_bs={min_bs}, max_bs={max_bs}")
        self.durations = [max(RAW_MIN_DUR_S, float(d)) for d in durations]
        self.max_batch_seconds = float(max_batch_seconds)
        self.min_bs = int(min_bs)
        self.max_bs = int(max_bs)
        self.window_size = max(int(window_size), self.max_bs)
        self.seed = int(seed)
        self.bucket_by_length = bool(bucket_by_length)
        self.drop_last = bool(drop_last)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _build_batches_for_epoch(self, epoch: int) -> List[List[int]]:
        rng = random.Random(self.seed + epoch * 10007)
        idxs = list(range(len(self.durations)))
        rng.shuffle(idxs)

        ordered: List[int] = []
        if self.bucket_by_length:
            for i in range(0, len(idxs), self.window_size):
                chunk = idxs[i : i + self.window_size]
                chunk.sort(key=lambda k: self.durations[k], reverse=True)
                ordered.extend(chunk)
        else:
            ordered = idxs

        batches: List[List[int]] = []
        cur: List[int] = []
        cur_max_dur = 0.0
        for idx in ordered:
            d = self.durations[idx]
            cand_len = len(cur) + 1
            cand_max = max(cur_max_dur, d)
            # Padded batch audio budget = cand_len * cand_max
            exceeds_sec = (cand_len * cand_max) > self.max_batch_seconds
            if cur and (cand_len > self.max_bs or (len(cur) >= self.min_bs and exceeds_sec)):
                batches.append(cur)
                cur = [idx]
                cur_max_dur = d
            else:
                cur.append(idx)
                cur_max_dur = cand_max

        if cur:
            if len(cur) >= self.min_bs or not self.drop_last:
                if len(cur) < self.min_bs and batches and not self.drop_last:
                    # Rebalance tail items from previous batch if possible so tail >= min_bs
                    prev = batches[-1]
                    needed = self.min_bs - len(cur)
                    if len(prev) - needed >= self.min_bs:
                        moved = prev[-needed:]
                        batches[-1] = prev[:-needed]
                        cur = moved + cur
                batches.append(cur)

        rng.shuffle(batches)
        return batches

    def __iter__(self) -> Iterator[List[int]]:
        return iter(self._build_batches_for_epoch(self.epoch))

    def __len__(self) -> int:
        return len(self._build_batches_for_epoch(self.epoch))


class CohereNanoV4Dataset(Dataset):
    """
    Zero-Regression V4 Dataset:
      - Enforces strict 0.2s..27.5s raw audio and <= 448 target token invariants at load.
      - Forbids `google_svq_*` and `taps_throat` in V4 Train/Dev (fail-closed!).
      - Filters MUSAN `music/` strictly via `ANNOTATIONS` to CC0/PD/CC-BY only.
      - Samples hard-silence clips evenly across ALL 12 prompt combinations.
      - Supports dual `<|clean|>` and `<|verbatim|>` targets (`clean_text` / `verbatim_text`).
    """

    def __init__(
        self,
        manifest_paths: Sequence[str],
        tokenizer: Any,
        synth_manifest: str = "",
        audio_root: str = "",
        rir_dir: str = "",
        musan_dir: str = "",
        clean_prob: float = 0.58,
        silence_ratio: float = 0.048,
        synth_cap: float = 0.08,
        cv_upsample: int = 4,
        cs_upsample: int = 2,
        user_upsample: int = 8,
        real_name_upsample: int = 3,
        ablation: str = "none",
        seed: int = 42,
    ):
        rng = random.Random(seed)
        self.ablation = ablation
        self.clean_prob = float(clean_prob)

        base_rows: List[Dict[str, Any]] = []
        cv_rows: List[Dict[str, Any]] = []
        cs_rows: List[Dict[str, Any]] = []
        user_rows: List[Dict[str, Any]] = []
        name_rows: List[Dict[str, Any]] = []
        reject_counts: Dict[str, int] = defaultdict(int)

        for mp in manifest_paths:
            if not mp or not os.path.exists(mp):
                continue
            with open(mp, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    src = str(r.get("source") or "").lower()
                    if "taps_throat" in src or src.startswith("google_svq"):
                        raise ValueError(f"FATAL V4 zero-leakage violation: forbidden source {src!r} in {mp}!")

                    dur = float(r.get("duration_s") or 0.0)
                    txt_clean = str(
                        r.get("text_clean") or r.get("clean_text") or r.get("text") or r.get("human_gt_text") or ""
                    ).strip()
                    txt_verb = str(r.get("text_verbatim") or r.get("verbatim_text") or txt_clean).strip()

                    ok, reason = validate_training_row_bounds(
                        duration_s=dur,
                        text_clean=txt_clean,
                        text_verbatim=txt_verb,
                        tokenizer=tokenizer,
                        is_silence=False,
                    )
                    if not ok:
                        reject_counts[reason.split(":")[0]] += 1
                        continue

                    ap = resolve_path(r, audio_root)
                    if not ap or not os.path.exists(ap):
                        reject_counts["missing_audio"] += 1
                        continue

                    r["_resolved_path"] = ap
                    r["_clean_text"] = txt_clean
                    r["_verbatim_text"] = txt_verb
                    r["_source_lang"] = infer_source_lang(r)
                    base_rows.append(r)

                    if "common_voice" in src:
                        cv_rows.append(r)
                    if "nhatminh_yodas2_cs" in src or "wave7_cs" in src:
                        cs_rows.append(r)
                    if src.startswith("x1c_") or "train_x1c" in src or "voxtype" in src:
                        user_rows.append(r)
                    if r.get("has_person_name") or r.get("target_names") or r.get("canonical_names"):
                        name_rows.append(r)

        for grp, mult in [
            (cv_rows, cv_upsample),
            (cs_rows, cs_upsample),
            (user_rows, user_upsample),
            (name_rows, real_name_upsample),
        ]:
            if grp and mult > 1:
                for _ in range(mult - 1):
                    base_rows.extend(grp)

        n_synth = 0
        if synth_manifest and os.path.exists(synth_manifest) and synth_cap > 0:
            synth_rows: List[Dict[str, Any]] = []
            with open(synth_manifest, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    dur = float(r.get("duration_s") or 3.5)
                    txt_c = str(r.get("text_clean") or r.get("clean_text") or r.get("text") or "").strip()
                    ok, reason = validate_training_row_bounds(dur, txt_c, txt_c, tokenizer, is_silence=False)
                    if not ok:
                        reject_counts[f"synth_{reason.split(':')[0]}"] += 1
                        continue
                    ap = resolve_path(r, audio_root)
                    if ap and os.path.exists(ap):
                        r["_resolved_path"] = ap
                        r["_clean_text"] = txt_c
                        r["_verbatim_text"] = txt_c
                        r["_source_lang"] = infer_source_lang(r)
                        r["duration_s"] = dur
                        synth_rows.append(r)
            if synth_rows:
                max_s = int(len(base_rows) * synth_cap / max(1e-6, 1.0 - synth_cap))
                rng.shuffle(synth_rows)
                picked = synth_rows[:max_s]
                base_rows.extend(picked)
                n_synth = len(picked)

        # Hard-silence rows distributed evenly across ALL 12 (clean/verbatim x pnc/nopnc x ko/en/unklang) combinations!
        n_sil = int(len(base_rows) * silence_ratio)
        for s_idx in range(n_sil):
            t_mode, p_mode, l_code = ALL_12_SILENCE_PROMPT_COMBOS[s_idx % len(ALL_12_SILENCE_PROMPT_COMBOS)]
            base_rows.append(
                {
                    "_silence": True,
                    "_source_lang": "silence",
                    "duration_s": rng.uniform(0.8, 6.5),
                    "_clean_text": "",
                    "_verbatim_text": "",
                    "pnc_mode": p_mode,
                    "transcript_mode": t_mode,
                    "forced_prompt_lang": l_code,
                }
            )

        rng.shuffle(base_rows)
        self.rows = base_rows
        self.durations = [float(r.get("duration_s") or 3.0) for r in self.rows]
        self.speech_paths = [r["_resolved_path"] for r in self.rows if not r.get("_silence")]
        self.rir_files = [str(p) for p in Path(rir_dir).rglob("*.wav")] if rir_dir and os.path.isdir(rir_dir) else []
        self.noise_files, self.musan_stats = load_commercial_safe_musan_files(musan_dir)
        self.reject_counts = dict(reject_counts)

        print(
            f"[V4 Dataset] total={len(self.rows):,} | speech={len(self.speech_paths):,} | "
            f"synth={n_synth:,} | hard_sil_12way={n_sil:,} | musan={self.musan_stats} | rejected={self.reject_counts}",
            flush=True,
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = self.rows[idx]
        if r.get("_silence"):
            wav = make_5kind_hard_silence(float(r["duration_s"]), self.noise_files)
            return {
                "wav_clean": wav,
                "wav_student": wav,
                "text": "",
                "lang": r.get("forced_prompt_lang", None),
                "source_lang": "silence",
                "pnc_mode": str(r.get("pnc_mode") or "pnc"),
                "transcript_mode": str(r.get("transcript_mode") or "clean"),
                "is_clean_divergent": False,
                "names": [],
                "is_speech": False,
            }

        wav_raw = load_audio_16k(r["_resolved_path"], max_raw_s=RAW_MAX_DUR_S)
        wav_base = apply_safe_time_axis_augment(wav_raw)
        wav_clean = wav_base.copy()

        if random.random() < self.clean_prob:
            wav_stu = wav_base.copy()
            peak = float(np.max(np.abs(wav_stu))) + 1e-8
            wav_stu = np.clip(wav_stu * (random.uniform(0.22, 0.95) / peak), -1.0, 1.0).astype(np.float32)
        else:
            wav_stu = wav_base.copy()
            pi = random.random()
            if pi < 0.36 and self.speech_paths:
                try:
                    bg = load_audio_16k(random.choice(self.speech_paths), max_raw_s=RAW_MAX_DUR_S)
                    wav_stu = mix_at_snr(wav_stu, bg, snr_db=random.uniform(7.0, 16.0))
                except Exception:
                    pass
            elif pi < 0.62 and self.noise_files:
                try:
                    ns = load_audio_16k(
                        random.choice(self.noise_files), max_raw_s=POST_AUG_MAX_DUR_S, allow_up_to_post_aug_s=True
                    )
                    wav_stu = mix_at_snr(wav_stu, ns, snr_db=random.uniform(6.0, 20.0))
                except Exception:
                    pass

            if self.rir_files and random.random() < 0.22:
                try:
                    rir = load_audio_16k(
                        random.choice(self.rir_files), max_raw_s=POST_AUG_MAX_DUR_S, allow_up_to_post_aug_s=True
                    )
                    rir = rir[: min(len(rir), 2 * SAMPLE_RATE)]
                    rir = rir / (np.sqrt(np.sum(rir**2)) + 1e-8)
                    wav_stu = fftconvolve(wav_stu, rir, mode="full")[: len(wav_stu)].astype(np.float32)
                except Exception:
                    pass

            rc = random.random()
            if rc < 0.15:
                wav_stu = sim_8khz_eval_exact(wav_stu)
            elif rc < 0.30:
                wav_stu = sim_g711_8khz_tel(wav_stu)
            elif rc < 0.54:
                wav_stu = sim_airpods_hfp_msbc(wav_stu)
            elif rc < 0.66:
                wav_stu = np.clip(sosfilt(_BT_LPF_SOS, wav_stu).astype(np.float32), -1.0, 1.0)

            peak = float(np.max(np.abs(wav_stu))) + 1e-8
            wav_stu = np.clip(wav_stu * (random.uniform(0.10, 0.95) / peak), -1.0, 1.0).astype(np.float32)

        source_lang = str(r.get("_source_lang") or infer_source_lang(r))
        prompt_lang = route_prompt_language(source_lang, ablation=self.ablation)

        txt_clean = str(r.get("_clean_text") or "").strip()
        txt_verb = str(r.get("_verbatim_text") or txt_clean).strip()
        if r.get("force_transcript_mode") and r.get("transcript_mode") in ("clean", "verbatim"):
            t_mode = str(r["transcript_mode"])
        elif txt_verb and txt_verb != txt_clean:
            t_mode = "verbatim" if random.random() < 0.50 else "clean"
        else:
            t_mode = "verbatim" if random.random() < 0.25 else "clean"

        target_txt = txt_verb if t_mode == "verbatim" else txt_clean
        base_pnc = str(r.get("pnc_mode") or "pnc")
        if base_pnc == "nopnc" or r.get("force_pnc_mode"):
            pnc_mode = base_pnc
        else:
            pnc_mode = "nopnc" if (bool(_PUNC_CHARS_RE.search(target_txt)) and random.random() < 0.20) else "pnc"
        if pnc_mode == "nopnc":
            target_txt = _PUNC_CHARS_RE.sub("", target_txt)
            target_txt = re.sub(r"\s+", " ", target_txt).strip()

        is_clean_divergent = bool(r.get("is_clean_divergent")) or bool(txt_verb and txt_clean and (txt_verb != txt_clean))
        names = list(r.get("canonical_names") or r.get("target_names") or [])
        return {
            "wav_clean": wav_clean,
            "wav_student": wav_stu,
            "text": target_txt,
            "lang": prompt_lang,
            "source_lang": source_lang,
            "pnc_mode": pnc_mode,
            "transcript_mode": t_mode,
            "is_clean_divergent": is_clean_divergent,
            "names": names,
            "is_speech": True,
        }


class CohereNanoV4Collator:
    """
    V4 Collator enforcing:
      - Zero chunking (`assert all(c is None for _, c in fe.get("audio_chunk_index", []))`
        and `fe["input_features"].shape[0] == len(batch)`).
      - Zero silent label slicing (`assert len(t_ids) <= 448`).
      - Explicit 6-token prompt IDs (`<|pnc|>/<|nopnc|>`, `<|clean|>/<|verbatim|>`, `<|lang|>/<|unklang|>`).
      - Row-level `cjk_penalty_mask` (`1.0` for `ko`/`en`/`silence`, strictly `0.0` for `ja`/`zh`).
    """

    def __init__(
        self,
        processor: Any,
        decoder_start_token_id: int = 13764,
        span_boost: float = 2.2,
        max_target_tokens: int = MAX_TARGET_TOKENS,
    ):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.prompt_table = build_v4_prompt_token_table(self.tokenizer, decoder_start_token_id=decoder_start_token_id)
        self.span_boost = float(span_boost)
        self.max_target_tokens = int(max_target_tokens)
        self.pad_id = int(self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 2)
        self.eos_id = int(self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 3)

        self._boost_ids: Set[int] = set()
        for neg in _NEGATION_TOKENS:
            for tid in self.tokenizer.encode(neg, add_special_tokens=False):
                self._boost_ids.add(int(tid))

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        fe_stu = self.processor.feature_extractor(
            [b["wav_student"] for b in batch],
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True,
        )
        fe_cln = self.processor.feature_extractor(
            [b["wav_clean"] for b in batch],
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True,
        )

        for tag, fe in (("student", fe_stu), ("clean", fe_cln)):
            if "audio_chunk_index" in fe and fe["audio_chunk_index"] is not None:
                assert all(
                    c is None for _, c in fe["audio_chunk_index"]
                ), f"Audio chunking triggered in {tag} collator: {fe['audio_chunk_index']}"
            assert fe["input_features"].shape[0] == len(
                batch
            ), f"Expected {len(batch)} rows in {tag} input_features, got {fe['input_features'].shape[0]}"

        dec_seqs: List[List[int]] = []
        lbl_seqs: List[List[int]] = []
        w_seqs: List[List[float]] = []
        speech_flags: List[bool] = []
        cjk_gates: List[float] = []
        allow_token_kd_flags: List[bool] = []

        for b in batch:
            t_mode = str(b.get("transcript_mode") or "clean").strip().lower()
            p_mode = str(b.get("pnc_mode") or "pnc").strip().lower()
            p_ids = build_explicit_6token_prompt(
                self.prompt_table,
                lang=b.get("lang"),
                pnc_mode=p_mode,
                transcript_mode=t_mode,
            )
            txt = str(b.get("text") or "").strip()
            t_ids = self.tokenizer.encode(txt, add_special_tokens=False) if txt else []
            assert (
                len(t_ids) <= self.max_target_tokens
            ), f"Target length {len(t_ids)} exceeds max_target_tokens={self.max_target_tokens}; silent slicing is forbidden!"

            seq = p_ids + t_ids + [self.eos_id]
            dec_in = seq[:-1]
            lbl = ([-100] * (len(p_ids) - 1)) + t_ids + [self.eos_id]

            tw = [0.0] * (len(p_ids) - 1)
            extra_boost_ids: Set[int] = set()
            if txt and self.span_boost > 1.0:
                for m in _LATIN_SPAN_RE.findall(txt):
                    extra_boost_ids.update(self.tokenizer.encode(m, add_special_tokens=False))
                for nm in b.get("names") or []:
                    if nm:
                        extra_boost_ids.update(self.tokenizer.encode(str(nm), add_special_tokens=False))
            for pos, tid in enumerate(t_ids):
                if self.span_boost > 1.0 and (pos < 2 or tid in self._boost_ids or tid in extra_boost_ids):
                    tw.append(self.span_boost)
                else:
                    tw.append(1.0)
            tw.append(1.0)  # EOS

            src_lang = str(b.get("source_lang") or ("ko" if b.get("is_speech", True) else "silence")).lower()
            cjk_gate_val = 1.0 if src_lang in CJK_PENALTY_GATED_LANGS else 0.0

            # Mask 2.0B & Base-Nano token KD on:
            #   (a) divergent Korean `<|clean|>` rows (`Cohere-2.0B` removes 0% of Korean fillers),
            #   (b) `<|nopnc|>` unpunctuated rows (`Cohere-2.0B` & `Base` hardcode `<|pnc|>` and push punctuation),
            #   (c) 12-way hard-silence (`not is_speech`) rows (pure 1.0 * CE onto `<EOS>`).
            if "allow_token_kd" in b:
                allow_kd = bool(b["allow_token_kd"])
            else:
                b_lang_norm = str(b.get("lang") or "").strip().lower()
                is_ko_row = (b_lang_norm == "ko") or (src_lang == "ko")
                is_div = bool(b.get("is_clean_divergent", False))
                is_sp_row = bool(b.get("is_speech", True))
                allow_kd = (
                    is_sp_row
                    and (p_mode != "nopnc")
                    and not (is_ko_row and t_mode == "clean" and is_div)
                )

            dec_seqs.append(dec_in)
            lbl_seqs.append(lbl)
            w_seqs.append(tw)
            speech_flags.append(bool(b.get("is_speech", True)))
            cjk_gates.append(cjk_gate_val)
            allow_token_kd_flags.append(allow_kd)

        max_l = max(len(s) for s in dec_seqs)
        dec_ids = torch.full((len(batch), max_l), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch), max_l), -100, dtype=torch.long)
        tok_weights = torch.zeros((len(batch), max_l), dtype=torch.float32)
        for i, (d, l, w) in enumerate(zip(dec_seqs, lbl_seqs, w_seqs)):
            dec_ids[i, : len(d)] = torch.tensor(d, dtype=torch.long)
            labels[i, : len(l)] = torch.tensor(l, dtype=torch.long)
            tok_weights[i, : len(w)] = torch.tensor(w, dtype=torch.float32)

        dec_attn_mask = (dec_ids != self.pad_id).long()
        return {
            "input_features": fe_stu["input_features"],
            "attention_mask": fe_stu["attention_mask"],
            "clean_input_features": fe_cln["input_features"],
            "clean_attention_mask": fe_cln["attention_mask"],
            "decoder_input_ids": dec_ids,
            "decoder_attention_mask": dec_attn_mask,
            "labels": labels,
            "token_weights": tok_weights,
            "is_speech": torch.tensor(speech_flags, dtype=torch.bool),
            "cjk_penalty_mask": torch.tensor(cjk_gates, dtype=torch.float32),
            "allow_token_kd": torch.tensor(allow_token_kd_flags, dtype=torch.bool),
        }


# ---------------------------------------------------------------------------
# 5. Accumulation-Window Global Normalization, Optimizer Grouping & WSD Schedule
# ---------------------------------------------------------------------------


def annotate_accumulation_window(
    batch_samples: List[Dict[str, Any]],
    encoder: nn.Module,
) -> List[Dict[str, Any]]:
    """
    Computes exact accumulation-window global denominators across all `K` micro-batches
    (`1 <= K <= grad_acc`) so variable-size micro-batch losses sum to the exact same
    token-weighted & valid-encoder-frame-weighted loss as 1 combined global batch!
    """
    if not batch_samples:
        return batch_samples

    total_tok_weight = 0.0
    total_valid_toks = 0.0
    total_cjk_toks = 0.0
    total_proj_frames = 0.0

    for mb in batch_samples:
        lbl = mb["labels"]
        valid_m = (lbl != -100).float()
        total_valid_toks += float(valid_m.sum().item())

        tw = mb.get("token_weights")
        if tw is not None:
            total_tok_weight += float((tw.float() * valid_m).sum().item())
        else:
            total_tok_weight += float(valid_m.sum().item())

        cjk_m = mb.get("cjk_penalty_mask")
        if cjk_m is not None:
            total_cjk_toks += float((valid_m * cjk_m.float()[:, None]).sum().item())
        else:
            total_cjk_toks += float(valid_m.sum().item())

        cln_mask = mb.get("clean_attention_mask", mb.get("attention_mask"))
        if cln_mask is not None:
            enc_lens = encoder._get_subsampling_output_length(cln_mask.sum(-1)).float()
            is_sp = mb.get("is_speech")
            if is_sp is not None:
                enc_lens = enc_lens * is_sp.float().to(enc_lens.device)
            total_proj_frames += float(enc_lens.sum().item())

    num_mbs = float(len(batch_samples))
    for mb in batch_samples:
        mb["window_tok_weight_denom"] = torch.tensor(max(1.0, total_tok_weight), dtype=torch.float32)
        mb["window_valid_tok_denom"] = torch.tensor(max(1.0, total_valid_toks), dtype=torch.float32)
        mb["window_cjk_tok_denom"] = torch.tensor(max(1.0, total_cjk_toks), dtype=torch.float32)
        mb["window_proj_frame_denom"] = torch.tensor(max(1.0, total_proj_frames), dtype=torch.float32)
        mb["window_num_microbatches"] = torch.tensor(num_mbs, dtype=torch.float32)

    return batch_samples


def is_no_decay_param(name: str, param: torch.Tensor) -> bool:
    low = name.lower()
    return param.ndim < 2 or name.endswith(".bias") or ("norm" in low)


def build_optimizer_param_groups(
    model: nn.Module,
    encoder_lr: float,
    decoder_lr: float,
    ablation: str = "none",
    weight_decay: float = 0.01,
) -> List[Dict[str, Any]]:
    """
    Constructs AdamW parameter groups:
      - Standard V4: 4-tier LLRD (`0.25x enc_lr` bottom/mid encoder, `1.0x enc_lr` top encoder + projector,
        `1.0x dec_lr` decoder blocks, `0.15x dec_lr` tied embeddings with `wd=0.0`), splitting every tier
        into `decay` (`wd=0.01`) vs `no_decay` (`wd=0.0` on 1D params, `.bias`, and `norm`).
      - Ablation `A3` (or `A0`): uniform `decoder_lr` across trainable weights, setting `wd=0.01` on 2D weights
        AND tied embeddings (`embed_tokens`/`proj_out`), while strictly preserving `wd=0.0` on 1D norms & biases!
    """
    n_enc_layers = int(getattr(getattr(model.config, "encoder_config", None), "num_hidden_layers", 24))
    top_split_idx = max(1, n_enc_layers - 5) if n_enc_layers >= 6 else max(1, n_enc_layers - 1)  # exact 19 (L19..23) for 24-layer Nano

    if ablation in ("A3", "A0"):
        decay_params: List[nn.Parameter] = []
        no_decay_params: List[nn.Parameter] = []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if is_no_decay_param(n, p):
                no_decay_params.append(p)
            else:
                decay_params.append(p)
        groups: List[Dict[str, Any]] = []
        if decay_params:
            groups.append({"params": decay_params, "lr": decoder_lr, "weight_decay": weight_decay, "group_name": f"{ablation}_decay"})
        if no_decay_params:
            groups.append({"params": no_decay_params, "lr": decoder_lr, "weight_decay": 0.0, "group_name": f"{ablation}_no_decay"})
        return groups

    buckets: Dict[str, List[nn.Parameter]] = defaultdict(list)
    tier_lrs: Dict[str, float] = {
        "enc_mid_decay": encoder_lr * 0.25,
        "enc_mid_nodecay": encoder_lr * 0.25,
        "enc_top_decay": encoder_lr,
        "enc_top_nodecay": encoder_lr,
        "dec_decay": decoder_lr,
        "dec_nodecay": decoder_lr,
        "tied_emb_nodecay": decoder_lr * 0.15,
    }
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        nd = is_no_decay_param(n, p)
        if "embed_tokens" in n or "proj_out" in n:
            buckets["tied_emb_nodecay"].append(p)
        elif n.startswith("model.encoder.layers."):
            idx = int(n.split("model.encoder.layers.")[1].split(".")[0])
            tier = "enc_mid" if idx < top_split_idx else "enc_top"
            buckets[f"{tier}_{'nodecay' if nd else 'decay'}"].append(p)
        elif n.startswith("model.encoder.") or n.startswith("model.multi_modal_projector."):
            buckets[f"enc_top_{'nodecay' if nd else 'decay'}"].append(p)
        else:
            buckets[f"dec_{'nodecay' if nd else 'decay'}"].append(p)

    groups = []
    for gname in (
        "enc_mid_decay",
        "enc_mid_nodecay",
        "enc_top_decay",
        "enc_top_nodecay",
        "dec_decay",
        "dec_nodecay",
        "tied_emb_nodecay",
    ):
        plist = buckets.get(gname, [])
        if plist:
            wd = 0.0 if gname.endswith("nodecay") else weight_decay
            groups.append({"params": plist, "lr": tier_lrs[gname], "weight_decay": wd, "group_name": gname})
    return groups


def build_wsd_scheduler(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    stable_ratio: float = 0.72,
    min_lr_ratio: float = 0.05,
) -> LambdaLR:
    """
    Warmup-Stable-Decay (WSD) LR schedule:
      - `[0, warmup)`: linear warmup `0 -> 1.0`
      - `[warmup, decay_start)`: constant `1.0` plateau (budget-invariant across early stopping!)
      - `[decay_start, total]`: cosine anneal `1.0 -> min_lr_ratio`
    """
    total = max(1, int(num_training_steps))
    warmup = max(0, min(int(num_warmup_steps), total - 1))
    rem = max(1, total - warmup)
    decay_start = warmup + int(round(rem * float(stable_ratio)))
    decay_steps = max(1, total - decay_start)

    def _lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if step < decay_start:
            return 1.0
        prog = min(1.0, float(step - decay_start) / float(decay_steps))
        return float(min_lr_ratio) + 0.5 * (1.0 - float(min_lr_ratio)) * (1.0 + math.cos(math.pi * prog))

    return LambdaLR(optimizer, _lr_lambda)


# ---------------------------------------------------------------------------
# 6. ZeroRegressionNanoV4Trainer
# ---------------------------------------------------------------------------


class ZeroRegressionNanoV4Trainer(Trainer):
    """
    V4 Stage 1 & Stage 2 Trainer:
      - `DynamicDurationBatchSampler` + accumulation-wide global token/frame normalization
      - Student-only masked SpecAugment (never applied to `clean_input_features`)
      - Frame-masked 1024-D Projector Cosine KD
      - Unconditional `ce_weight = max(0.0, 1.0 - kd_alpha - base_kl_beta)`
      - Language-gated `cjk_gamma` (`0.0` on `ja`/`zh`, active on `ko`/`en`/`silence`)
      - True-Base L2-SP & Top-64 Base Reference KL
    """

    def __init__(
        self,
        *args,
        encoder_lr: float = 1.4e-5,
        decoder_lr: float = 3.5e-5,
        l2sp_lambda: float = 1.2e-4,
        kd_alpha: float = 0.45,
        kd_tau: float = 2.0,
        proj_beta: float = 0.15,
        base_kl_beta: float = 0.0,
        cjk_gamma: float = 0.20,
        specaug_prob: float = 0.35,
        ablation: str = "none",
        lr_schedule_mode: str = "wsd",
        teacher_2b: Optional[nn.Module] = None,
        base_ref_nano: Optional[nn.Module] = None,
        true_base_anchor: Optional[Dict[str, torch.Tensor]] = None,
        cjk_token_ids: Optional[List[int]] = None,
        durations: Optional[List[float]] = None,
        max_batch_seconds: float = 120.0,
        min_bs: int = 4,
        max_bs: int = 16,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._init_v4_hyperparams(
            encoder_lr=encoder_lr,
            decoder_lr=decoder_lr,
            l2sp_lambda=l2sp_lambda,
            kd_alpha=kd_alpha,
            kd_tau=kd_tau,
            proj_beta=proj_beta,
            base_kl_beta=base_kl_beta,
            cjk_gamma=cjk_gamma,
            specaug_prob=specaug_prob,
            ablation=ablation,
            lr_schedule_mode=lr_schedule_mode,
            teacher_2b=teacher_2b,
            base_ref_nano=base_ref_nano,
            true_base_anchor=true_base_anchor,
            cjk_token_ids=cjk_token_ids,
            durations=durations,
            max_batch_seconds=max_batch_seconds,
            min_bs=min_bs,
            max_bs=max_bs,
        )

    def _init_v4_hyperparams(
        self,
        *,
        encoder_lr: float = 1.4e-5,
        decoder_lr: float = 3.5e-5,
        l2sp_lambda: float = 1.2e-4,
        kd_alpha: float = 0.45,
        kd_tau: float = 2.0,
        proj_beta: float = 0.15,
        base_kl_beta: float = 0.0,
        cjk_gamma: float = 0.20,
        specaug_prob: float = 0.35,
        ablation: str = "none",
        lr_schedule_mode: str = "wsd",
        teacher_2b: Optional[nn.Module] = None,
        base_ref_nano: Optional[nn.Module] = None,
        true_base_anchor: Optional[Dict[str, torch.Tensor]] = None,
        cjk_token_ids: Optional[List[int]] = None,
        durations: Optional[List[float]] = None,
        max_batch_seconds: float = 120.0,
        min_bs: int = 4,
        max_bs: int = 16,
    ) -> None:
        self.model_accepts_loss_kwargs = False
        # Tell HF Trainer that `compute_loss` already scales each micro-batch by exact window denominators!
        self.loss_is_scaled_for_ga = True

        self.encoder_lr = float(encoder_lr)
        self.decoder_lr = float(decoder_lr)
        self.l2sp_lambda = 0.0 if ablation in ("A0", "A3") else float(l2sp_lambda)
        self.kd_alpha = 0.0 if ablation in ("A0", "A2") else float(kd_alpha)
        self.kd_tau = float(kd_tau)
        self.proj_beta = 0.0 if ablation in ("A0", "A2") else float(proj_beta)
        self.base_kl_beta = 0.0 if ablation == "A0" else float(base_kl_beta)
        self.cjk_gamma = 0.0 if ablation == "A0" else float(cjk_gamma)
        self.specaug_prob = float(specaug_prob)
        self.ablation = str(ablation)
        self.lr_schedule_mode = str(lr_schedule_mode)

        self.teacher_2b = None if ablation in ("A0", "A2") else teacher_2b
        self.base_ref_nano = None if ablation == "A0" else base_ref_nano
        self._anchor = {} if ablation in ("A0", "A3") else (true_base_anchor or {})
        self._durations = durations
        self.max_batch_seconds = float(max_batch_seconds)
        self.min_bs = int(min_bs)
        self.max_bs = int(max_bs)
        self._batch_sampler: Optional[DynamicDurationBatchSampler] = None
        self.examples_seen: int = 0

        self._cjk_ids_tensor: Optional[torch.Tensor] = (
            torch.tensor(cjk_token_ids, dtype=torch.long) if cjk_token_ids else None
        )

    def _load_from_checkpoint(self, resume_from_checkpoint: str, model: Optional[nn.Module] = None) -> None:
        """
        Fixes upstream `transformers` 5.28 `Trainer._load_from_checkpoint` bug:
        `CohereAsrV2ForConditionalGeneration.save_pretrained()` serializes `model.safetensors`
        with reverse `_checkpoint_conversion_mapping` (NeMo keys `self_attn.linear_q`, `conv.batch_norm`,
        `subsampler.conv`), whereas `Trainer._load_from_checkpoint()` calls raw `safetensors.load_file` +
        `load_state_dict(strict=False)`, silently discarding all converted encoder weights!
        Loading via `AutoModelForSpeechSeq2Seq.from_pretrained(..., use_kernels=False)` applies
        `_checkpoint_conversion_mapping` and enforces strict 0-missing / 0-unexpected in-place restore.
        """
        target = model if model is not None else self.model
        body_dtype = next(
            (p.dtype for n, p in target.named_parameters() if not n.startswith("alignment_head.")),
            torch.float32,
        )
        loaded = AutoModelForSpeechSeq2Seq.from_pretrained(
            resume_from_checkpoint, dtype=body_dtype, use_kernels=False
        )
        if hasattr(loaded, "alignment_head"):
            loaded.alignment_head.float()

        with torch.no_grad():
            loaded_sd = loaded.state_dict()
            target_sd = target.state_dict()
            missing = sorted(set(target_sd.keys()) - set(loaded_sd.keys()))
            unexpected = sorted(set(loaded_sd.keys()) - set(target_sd.keys()))
            if missing or unexpected:
                raise RuntimeError(
                    f"Strict checkpoint resume key mismatch from {resume_from_checkpoint}! "
                    f"missing({len(missing)})={missing[:8]}, unexpected({len(unexpected)})={unexpected[:8]}"
                )
            for k, dst in target_sd.items():
                dst.copy_(loaded_sd[k].to(device=dst.device, dtype=dst.dtype))

        if hasattr(target, "alignment_head"):
            target.alignment_head.float()
        if hasattr(target, "tie_weights"):
            target.tie_weights()
        del loaded
        print(
            f"[V4 Strict Resume] Restored {len(target_sd)}/{len(target_sd)} converted tensors from {resume_from_checkpoint} "
            f"(missing=0, unexpected=0)!",
            flush=True,
        )

    @classmethod
    def build_standalone_loss_harness(
        cls,
        model: nn.Module,
        gradient_accumulation_steps: int = 1,
        **v4_kwargs: Any,
    ) -> "ZeroRegressionNanoV4Trainer":
        """Instantiates `ZeroRegressionNanoV4Trainer` for CPU unit testing without `accelerate`."""
        from types import SimpleNamespace

        inst = cls.__new__(cls)
        inst.model = model
        inst.optimizer = None
        inst.lr_scheduler = None
        inst.args = SimpleNamespace(gradient_accumulation_steps=int(gradient_accumulation_steps), seed=42)
        inst._init_v4_hyperparams(**v4_kwargs)
        return inst

    def get_train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")
        if self._durations is None:
            return super().get_train_dataloader()

        self._batch_sampler = DynamicDurationBatchSampler(
            durations=self._durations,
            max_batch_seconds=self.max_batch_seconds,
            min_bs=self.min_bs,
            max_bs=self.max_bs,
            seed=int(self.args.seed),
            bucket_by_length=True,
            drop_last=bool(self.args.dataloader_drop_last),
        )
        num_workers = int(self.args.dataloader_num_workers)
        return DataLoader(
            self.train_dataset,
            batch_sampler=self._batch_sampler,
            collate_fn=self.data_collator,
            num_workers=num_workers,
            pin_memory=bool(self.args.dataloader_pin_memory),
            persistent_workers=bool(self.args.dataloader_persistent_workers and num_workers > 0),
        )

    def get_batch_samples(
        self, epoch_iterator: Iterator, num_batches: int, device: torch.device
    ) -> Tuple[List[Any], Optional[torch.Tensor | int]]:
        batch_samples, num_items_in_batch = super().get_batch_samples(epoch_iterator, num_batches, device)
        if batch_samples:
            raw_model = self.accelerator.unwrap_model(self.model) if hasattr(self, "accelerator") else self.model
            annotate_accumulation_window(batch_samples, raw_model.model.encoder)
        return batch_samples, num_items_in_batch

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer
        groups = build_optimizer_param_groups(
            self.model,
            encoder_lr=self.encoder_lr,
            decoder_lr=self.decoder_lr,
            ablation=self.ablation,
            weight_decay=0.01,
        )
        self.optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-8)
        summary = ", ".join(f"{g['group_name']}:{len(g['params'])}(lr={g['lr']:.1e},wd={g['weight_decay']})" for g in groups)
        print(f"[V4 Optimizer/{self.ablation}] {summary}", flush=True)
        return self.optimizer

    def create_scheduler(self, num_training_steps: int, optimizer: Optional[torch.optim.Optimizer] = None):
        opt = optimizer if optimizer is not None else self.optimizer
        if self.lr_scheduler is None and self.lr_schedule_mode == "wsd":
            warmup = self.args.get_warmup_steps(num_training_steps)
            self.lr_scheduler = build_wsd_scheduler(opt, num_warmup_steps=warmup, num_training_steps=num_training_steps)
            return self.lr_scheduler
        return super().create_scheduler(num_training_steps, optimizer=opt)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # Clone shallow dict so caller inputs aren't unexpectedly emptied during unit tests
        inp = dict(inputs)
        tw = inp.pop("token_weights", None)
        labels = inp.pop("labels")
        clean_feats = inp.pop("clean_input_features", None)
        clean_mask = inp.pop("clean_attention_mask", None)
        is_speech = inp.pop("is_speech", None)
        cjk_row_mask = inp.pop("cjk_penalty_mask", None)
        allow_token_kd = inp.pop("allow_token_kd", None)

        win_tok_w_denom = inp.pop("window_tok_weight_denom", None)
        win_valid_tok_denom = inp.pop("window_valid_tok_denom", None)
        win_cjk_tok_denom = inp.pop("window_cjk_tok_denom", None)
        win_proj_frame_denom = inp.pop("window_proj_frame_denom", None)
        win_num_mbs = inp.pop("window_num_microbatches", None)

        if model.training:
            self.examples_seen += int(labels.size(0))

        if allow_token_kd is not None:
            allow_kd_f = allow_token_kd.to(device=labels.device, dtype=torch.float32)
        else:
            allow_kd_f = torch.ones(labels.size(0), device=labels.device, dtype=torch.float32)
        any_token_kd = bool((allow_kd_f > 0.0).any().item())

        # Apply Student-only SpecAugment strictly within valid attention_mask frames
        stu_feats = inp["input_features"]
        stu_mask = inp["attention_mask"]
        if model.training and self.specaug_prob > 0.0 and random.random() < self.specaug_prob:
            stu_feats = apply_student_specaugment_masked(stu_feats, stu_mask)
            inp["input_features"] = stu_feats

        raw_model = model.module if hasattr(model, "module") else model

        # 1) Frozen Online 2.0B Teacher Forward on CLEAN un-augmented features:
        #    - Token Logit KD runs ONLY when `self.kd_alpha > 0` and `any_token_kd` is True.
        #    - Mode-agnostic 1024-D Projector Cosine KD (`self.proj_beta > 0`) runs on 100% of speech clips
        #      even when all rows in the micro-batch have `allow_token_kd == False`!
        top_idx = None
        p_t = None
        log_p_t = None
        t_proj_captured: List[torch.Tensor] = []
        need_t_kd = (self.kd_alpha > 0.0) and any_token_kd
        need_t_proj = self.proj_beta > 0.0
        if self.teacher_2b is not None and (need_t_kd or need_t_proj) and clean_feats is not None:
            with torch.no_grad():
                if need_t_kd:
                    h_t = None
                    if need_t_proj:
                        h_t = self.teacher_2b.model.multi_modal_projector.register_forward_hook(
                            lambda _m, _in, out: t_proj_captured.append(out.detach())
                        )
                    try:
                        t_out = self.teacher_2b(
                            input_features=clean_feats.to(dtype=self.teacher_2b.dtype),
                            attention_mask=clean_mask,
                            decoder_input_ids=inp["decoder_input_ids"],
                            decoder_attention_mask=inp["decoder_attention_mask"],
                        )
                    finally:
                        if h_t is not None:
                            h_t.remove()
                    t_logits = t_out.logits
                    k_top = min(64, int(t_logits.size(-1)))
                    top_vals, top_idx = torch.topk(t_logits.float(), k=k_top, dim=-1)
                    safe_lbl = labels.clamp(min=0).unsqueeze(-1)
                    has_gt = (top_idx == safe_lbl).any(dim=-1, keepdim=True)
                    gt_val = t_logits.float().gather(-1, safe_lbl)
                    top_idx = torch.where(
                        has_gt.expand_as(top_idx), top_idx, torch.cat([top_idx[..., :-1], safe_lbl], dim=-1)
                    )
                    top_vals = torch.where(
                        has_gt.expand_as(top_vals), top_vals, torch.cat([top_vals[..., :-1], gt_val], dim=-1)
                    )
                    p_t = F.softmax(top_vals / self.kd_tau, dim=-1)
                    log_p_t = F.log_softmax(top_vals / self.kd_tau, dim=-1)
                    del t_out, t_logits, top_vals
                else:
                    # Encoder-only + Projector forward (skips 2.0B decoder completely on divergent `<|clean|>` batches!)
                    t_enc_out = self.teacher_2b.model.encoder(
                        clean_feats.to(dtype=self.teacher_2b.dtype),
                        attention_mask=clean_mask,
                    )
                    t_proj_captured.append(
                        self.teacher_2b.model.multi_modal_projector(t_enc_out.last_hidden_state).detach()
                    )
                    del t_enc_out

        # 2) Student Forward (capturing 1024-D multi_modal_projector output)
        s_proj_captured: List[torch.Tensor] = []
        h_s = None
        if t_proj_captured and self.proj_beta > 0.0:
            h_s = raw_model.model.multi_modal_projector.register_forward_hook(
                lambda _m, _in, out: s_proj_captured.append(out)
            )
        try:
            outputs = model(**inp)
        finally:
            if h_s is not None:
                h_s.remove()

        logits = outputs.logits  # [B, L, V], pre-shifted aligned with `labels`
        logits_f = logits.float()
        tok_loss = F.cross_entropy(
            logits_f.view(-1, logits_f.size(-1)),
            labels.view(-1),
            ignore_index=-100,
            reduction="none",
        ).view(labels.size())
        mask = (labels != -100).float()
        kd_tok_mask = mask * allow_kd_f[:, None]

        valid_tok_denom = (
            win_valid_tok_denom.to(device=logits.device, dtype=torch.float32).clamp(min=1.0)
            if win_valid_tok_denom is not None
            else mask.sum().clamp(min=1.0)
        )

        # Unconditional `base_ce_weight` on `allow_token_kd=True` rows (clean A2 ablation!)
        # AND full `1.0` CE weight on `allow_token_kd=False` divergent Korean `<|clean|>` rows!
        base_ce_weight = max(0.0, 1.0 - self.kd_alpha - self.base_kl_beta)
        row_ce_weight = allow_kd_f * base_ce_weight + (1.0 - allow_kd_f) * 1.0

        if tw is not None:
            w = tw.to(device=tok_loss.device, dtype=torch.float32) * mask
            tw_denom = (
                win_tok_w_denom.to(device=logits.device, dtype=torch.float32).clamp(min=1.0)
                if win_tok_w_denom is not None
                else w.sum().clamp(min=1.0)
            )
            total_loss = (tok_loss * w * row_ce_weight[:, None]).sum() / tw_denom
        else:
            total_loss = (tok_loss * mask * row_ce_weight[:, None]).sum() / valid_tok_denom

        # 3) Online 2.0B Top-64 Logit KD (0.0 contribution on `allow_token_kd == False` rows!)
        if top_idx is not None and p_t is not None and log_p_t is not None and self.kd_alpha > 0.0 and any_token_kd:
            inv_tau = 1.0 / self.kd_tau
            log_z_tau = torch.logsumexp(logits_f * inv_tau, dim=-1, keepdim=True)
            s_log_k = (logits_f.gather(-1, top_idx) * inv_tau) - log_z_tau
            kl_tok = (p_t * (log_p_t - s_log_k)).sum(dim=-1)
            kd_loss = (self.kd_tau**2) * (kl_tok * kd_tok_mask).sum() / valid_tok_denom
            total_loss = total_loss + (self.kd_alpha * kd_loss)

        # 4) Frame-Masked 1024-D Multi-Modal Projector Cosine KD (active on 100% of speech samples!)
        if t_proj_captured and s_proj_captured and self.proj_beta > 0.0:
            tp = t_proj_captured[0]
            sp = s_proj_captured[0]
            t_min = min(tp.size(1), sp.size(1))
            cos = F.cosine_similarity(sp[:, :t_min, :].float(), tp[:, :t_min, :].float(), dim=-1)

            ref_amask = clean_mask if clean_mask is not None else stu_mask
            enc_frame_mask = raw_model.model.encoder._get_output_attention_mask(
                ref_amask, target_length=t_min
            ).float().to(cos.device)
            if is_speech is not None:
                sp_mask = is_speech.to(device=cos.device).float()[:, None] * enc_frame_mask
            else:
                sp_mask = enc_frame_mask

            proj_denom = (
                win_proj_frame_denom.to(device=cos.device, dtype=torch.float32).clamp(min=1.0)
                if win_proj_frame_denom is not None
                else sp_mask.sum().clamp(min=1.0)
            )
            proj_loss = ((1.0 - cos) * sp_mask).sum() / proj_denom
            total_loss = total_loss + (self.proj_beta * proj_loss)

        # 5) Stage-2 Pretrained Base Nano Top-64 KL Anchor (also masked on `allow_token_kd == False` rows!)
        if self.base_kl_beta > 0.0 and self.base_ref_nano is not None and any_token_kd:
            with torch.no_grad():
                ref_feats = (clean_feats if clean_feats is not None else stu_feats).to(dtype=self.base_ref_nano.dtype)
                ref_mask = clean_mask if clean_mask is not None else stu_mask
                ref_out = self.base_ref_nano(
                    input_features=ref_feats,
                    attention_mask=ref_mask,
                    decoder_input_ids=inp["decoder_input_ids"],
                    decoder_attention_mask=inp["decoder_attention_mask"],
                )
                k_ref = min(64, int(ref_out.logits.size(-1)))
                r_top_vals, r_top_idx = torch.topk(ref_out.logits.float(), k=k_ref, dim=-1)
                p_ref = F.softmax(r_top_vals, dim=-1)
                log_p_ref = F.log_softmax(r_top_vals, dim=-1)
                del ref_out, r_top_vals
            log_z_s = torch.logsumexp(logits_f, dim=-1, keepdim=True)
            s_log_r = logits_f.gather(-1, r_top_idx) - log_z_s
            kl_ref = (p_ref * (log_p_ref - s_log_r)).sum(dim=-1)
            total_loss = total_loss + self.base_kl_beta * ((kl_ref * kd_tok_mask).sum() / valid_tok_denom)

        # 6) Language-Gated CJK Token Probability Mass Penalty (`ko`/`en`/`silence` ONLY; strictly `0.0` on `ja`/`zh`!)
        if self.cjk_gamma > 0.0 and self._cjk_ids_tensor is not None and self._cjk_ids_tensor.numel() > 0:
            if self._cjk_ids_tensor.device != logits.device:
                self._cjk_ids_tensor = self._cjk_ids_tensor.to(logits.device)
            if cjk_row_mask is not None:
                cjk_tok_mask = mask * cjk_row_mask.to(device=mask.device, dtype=torch.float32)[:, None]
            else:
                cjk_tok_mask = mask

            if cjk_tok_mask.sum().item() > 0.0:
                log_z1 = torch.logsumexp(logits_f, dim=-1, keepdim=True)
                cjk_logits = logits_f.index_select(-1, self._cjk_ids_tensor)
                cjk_mass = torch.exp(cjk_logits - log_z1).sum(dim=-1)
                cjk_denom = (
                    win_cjk_tok_denom.to(device=logits.device, dtype=torch.float32).clamp(min=1.0)
                    if win_cjk_tok_denom is not None
                    else cjk_tok_mask.sum().clamp(min=1.0)
                )
                cjk_loss = (cjk_mass * cjk_tok_mask).sum() / cjk_denom
                total_loss = total_loss + (self.cjk_gamma * cjk_loss)

        # 7) True-Base L2-SP Regularization (scaled by 1 / window_num_microbatches so K micro-batches == 1 big batch)
        if self.l2sp_lambda > 0.0 and self._anchor:
            reg = torch.tensor(0.0, device=logits.device, dtype=torch.float32)
            for n, p in raw_model.named_parameters():
                if p.requires_grad and n in self._anchor:
                    anc = self._anchor[n]
                    if anc.device != p.device:
                        anc = anc.to(p.device)
                        self._anchor[n] = anc
                    mult = 5.0 if ("embed_tokens" in n or "proj_out" in n) else 1.0
                    reg = reg + mult * torch.sum((p.float() - anc.float()) ** 2)
            mb_scale = (
                1.0 / float(win_num_mbs.item())
                if win_num_mbs is not None and float(win_num_mbs.item()) > 0.0
                else (1.0 / float(max(1, self.args.gradient_accumulation_steps)))
            )
            total_loss = total_loss + (self.l2sp_lambda * mb_scale * reg)

        return (total_loss, outputs) if return_outputs else total_loss


# ---------------------------------------------------------------------------
# 7. Composite `J_dev` Evaluation, Clustered Paired Bootstrap SE & Early Stopping
# ---------------------------------------------------------------------------


def _levenshtein(a: Sequence[Any], b: Sequence[Any]) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la < lb:
        a, b = b, a
        la, lb = lb, la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (0 if ca == cb else 1)))
        prev = cur
    return prev[lb]


def _norm_ko_chars(s: str) -> str:
    return re.sub(r"[^0-9a-z가-힣ㄱ-ㅎㅏ-ㅣ]", "", (s or "").strip().lower())


def _norm_ja_zh_chars(s: str) -> str:
    return _NORM_ALNUM_KO_RE.sub("", (s or "").strip().lower())


def _measure_utterance_errors(fold: str, ref: str, hyp: str, hyp_auto: Optional[str] = None) -> Tuple[float, float]:
    """Returns `(errors, ref_units)` for exact corpus-level error-rate aggregation."""
    if fold == "fleurs_en":
        r_words = _EN_NORMALIZER(ref or "").split()
        if not r_words:
            return 0.0, 0.0
        h1_words = _EN_NORMALIZER(hyp or "").split()
        ed1 = _levenshtein(r_words, h1_words)
        if hyp_auto is not None:
            h2_words = _EN_NORMALIZER(hyp_auto or "").split()
            ed2 = _levenshtein(r_words, h2_words)
            return 0.5 * (ed1 + ed2), float(len(r_words))
        return float(ed1), float(len(r_words))

    if fold == "fleurs_ja_zh":
        rc = _norm_ja_zh_chars(ref)
        hc = _norm_ja_zh_chars(hyp)
        if not rc:
            return 0.0, 0.0
        return float(_levenshtein(rc, hc)), float(len(rc))

    # Korean folds: TeamUNIVA/kocer when available, else normalized character edit distance
    if _KOCER_MOD is not None:
        try:
            m = _KOCER_MOD.measure(ref or "", hyp or "")
            if hasattr(m, "errors") and hasattr(m, "ref_len") and m.ref_len > 0:
                return float(m.errors), float(m.ref_len)
            if isinstance(m, dict) and float(m.get("ref_len", 0)) > 0:
                return float(m["errors"]), float(m["ref_len"])
        except Exception:
            pass
    rc = _norm_ko_chars(ref)
    hc = _norm_ko_chars(hyp)
    if not rc:
        return 0.0, 0.0
    return float(_levenshtein(rc, hc)), float(len(rc))


def classify_dev_fold(row: Dict[str, Any]) -> Optional[str]:
    if not row.get("human_verified", True):
        return None
    src = str(row.get("source") or "").lower()
    if "fleurs_ko" in src:
        return "fleurs_ko"
    if "common_voice" in src or "cv19_ko" in src:
        return "cv19_ko"
    if "zeroth" in src:
        return "zeroth"
    if "taps" in src and "throat" not in src:
        return "taps"
    if "fleurs_en" in src:
        return "fleurs_en"
    if "fleurs_ja" in src or "ja_jp" in src or "fleurs_cmn" in src or "fleurs_zh" in src or "cmn_hans" in src:
        return "fleurs_ja_zh"
    return None


def has_consec_ngram_loop(text: str, min_repeats: int = 5) -> bool:
    words = (text or "").strip().lower().split()
    for n in (1, 2, 3, 4):
        if len(words) < n * min_repeats:
            continue
        i = 0
        while i <= len(words) - n:
            gram = words[i : i + n]
            cnt = 1
            j = i + n
            while j <= len(words) - n and words[j : j + n] == gram:
                cnt += 1
                j += n
            if cnt >= min_repeats:
                return True
            i = j if cnt > 1 else i + 1
    return False


def compute_j_dev_from_records(
    records: Sequence[Dict[str, Any]],
    fold_weights: Optional[Dict[str, float]] = None,
) -> Tuple[float, Dict[str, float]]:
    """
    Computes corpus-level `J_dev` (in percentage points `0..100`) from per-utterance records
    `{"fold": ..., "group_key": ..., "errors": float, "ref_len": float}`.
    """
    weights = fold_weights or J_DEV_FOLD_WEIGHTS
    err_sum: Dict[str, float] = defaultdict(float)
    len_sum: Dict[str, float] = defaultdict(float)
    for r in records:
        f = str(r["fold"])
        err_sum[f] += float(r["errors"])
        len_sum[f] += float(r["ref_len"])

    fold_rates_pct: Dict[str, float] = {}
    active_w_sum = 0.0
    weighted_val = 0.0
    for f, w in weights.items():
        if len_sum.get(f, 0.0) > 0.0:
            rate_pct = 100.0 * err_sum[f] / len_sum[f]
            fold_rates_pct[f] = round(rate_pct, 4)
            weighted_val += w * rate_pct
            active_w_sum += w
    j_dev = (weighted_val / active_w_sum) if active_w_sum > 0.0 else 100.0
    return float(j_dev), fold_rates_pct


def compute_clustered_paired_bootstrap_se(
    curr_records: Sequence[Dict[str, Any]],
    best_records: Sequence[Dict[str, Any]],
    fold_weights: Optional[Dict[str, float]] = None,
    n_boot: int = 1000,
    seed: int = 20261210,
) -> float:
    """
    Computes speaker/group-clustered paired bootstrap standard error `SE_paired`
    (in percentage points) of `Delta_J = J(best) - J(curr)`.
    """
    if not curr_records or not best_records or len(curr_records) != len(best_records):
        return 0.0
    weights = fold_weights or J_DEV_FOLD_WEIGHTS

    # Pre-aggregate per-cluster `(err_curr, err_best, ref_len)` by `(fold, group_key)`
    clusters_by_key: Dict[str, Dict[str, List[float]]] = {}
    for rc, rb in zip(curr_records, best_records):
        gk = str(rc.get("group_key") or rc.get("id") or "g0")
        fold = str(rc["fold"])
        entry = clusters_by_key.setdefault(gk, {})
        agg = entry.setdefault(fold, [0.0, 0.0, 0.0])
        agg[0] += float(rc["errors"])
        agg[1] += float(rb["errors"])
        agg[2] += float(rc["ref_len"])

    cluster_list = list(clusters_by_key.values())
    n_clusters = len(cluster_list)
    if n_clusters < 2:
        return 0.0

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    active_folds = [f for f in weights if any(f in c for c in cluster_list)]
    if not active_folds:
        return 0.0

    # Vectorize cluster array: shape [C, F, 3]
    f_idx_map = {f: i for i, f in enumerate(active_folds)}
    f_w = np.array([weights[f] for f in active_folds], dtype=np.float64)
    f_w = f_w / np.sum(f_w)

    mat = np.zeros((n_clusters, len(active_folds), 3), dtype=np.float64)
    for ci, cdict in enumerate(cluster_list):
        for f, triple in cdict.items():
            fi = f_idx_map[f]
            mat[ci, fi, 0] = triple[0]
            mat[ci, fi, 1] = triple[1]
            mat[ci, fi, 2] = triple[2]

    boot_idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    for b in range(n_boot):
        sampled = mat[boot_idx[b]].sum(axis=0)  # [F, 3]
        denom = np.maximum(sampled[:, 2], 1.0)
        valid_f = sampled[:, 2] > 0.0
        if not np.any(valid_f):
            deltas[b] = 0.0
            continue
        w_eff = f_w * valid_f
        w_eff = w_eff / np.sum(w_eff)
        j_cur_b = 100.0 * np.sum(w_eff * (sampled[:, 0] / denom))
        j_bst_b = 100.0 * np.sum(w_eff * (sampled[:, 1] / denom))
        deltas[b] = j_bst_b - j_cur_b

    return float(np.std(deltas, ddof=1))


@torch.no_grad()
def evaluate_v4_dev_suite(
    model: nn.Module,
    processor: Any,
    dev_rows: Sequence[Dict[str, Any]],
    prompt_table: Dict[str, int],
    audio_root: str = "",
    batch_size: int = 12,
    max_new_tokens: int = 224,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Evaluates `model` on 100% human-verified `dev_rows` + `Dev-Silence-100` + `Dev-NoPnC` check
    with `suppress_tokens = None`.
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    dtype = next((p.dtype for n, p in model.named_parameters() if not n.startswith("alignment_head.")), torch.float32)

    records: List[Dict[str, Any]] = []
    ko_cjk_leaks = 0
    loop_clips = 0
    total_eval_clips = 0

    # Group human-verified dev rows by fold for clean batched decoding
    valid_rows: List[Tuple[str, Dict[str, Any], str]] = []
    for r in dev_rows:
        fold = classify_dev_fold(r)
        if fold is None:
            continue
        ap = resolve_path(r, audio_root)
        ref = str(r.get("human_gt_text") or r.get("text") or "").strip()
        if not ap or not os.path.exists(ap) or not ref:
            continue
        valid_rows.append((fold, r, ap))

    def _decode_batch(wavs: List[np.ndarray], lang: Optional[str], pnc_mode: str = "pnc") -> List[str]:
        fe = processor.feature_extractor(
            wavs, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True, return_attention_mask=True
        )
        feats = fe["input_features"].to(device=device, dtype=dtype)
        amask = fe["attention_mask"].to(device=device)
        p_ids = build_explicit_6token_prompt(prompt_table, lang=lang, pnc_mode=pnc_mode, transcript_mode="clean")
        p_tensor = torch.tensor([p_ids] * feats.size(0), dtype=torch.long, device=device)
        gen = model.generate(
            input_features=feats,
            attention_mask=amask,
            decoder_input_ids=p_tensor,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            suppress_tokens=None,
        )
        hyps = processor.tokenizer.batch_decode(gen[:, len(p_ids) :], skip_special_tokens=True)
        chunk_idx = fe.get("audio_chunk_index")
        if chunk_idx is not None and any(c is not None for _, c in chunk_idx):
            return processor._reassemble_chunk_texts([h.strip() for h in hyps], chunk_idx, " ")
        return [h.strip() for h in hyps]

    for st in range(0, len(valid_rows), batch_size):
        chunk = valid_rows[st : st + batch_size]
        wavs: List[np.ndarray] = []
        kept: List[Tuple[str, Dict[str, Any]]] = []
        for fold, r, ap in chunk:
            try:
                w = load_audio_16k(ap, max_raw_s=POST_AUG_MAX_DUR_S, allow_up_to_post_aug_s=True)
                wavs.append(w)
                kept.append((fold, r))
            except Exception:
                continue
        if not wavs:
            continue

        # Partition by language prompt inside chunk
        for idx_item, (fold, r) in enumerate(kept):
            # Batch contiguous same-fold clips where possible; here group by fold in sub-batches
            pass

        by_fold_idx: Dict[str, List[int]] = defaultdict(list)
        for i_k, (fold, _) in enumerate(kept):
            by_fold_idx[fold].append(i_k)

        for fold, idxs in by_fold_idx.items():
            sub_wavs = [wavs[i] for i in idxs]
            sub_rows = [kept[i][1] for i in idxs]
            if fold == "fleurs_en":
                hyps_en = _decode_batch(sub_wavs, lang="en", pnc_mode="pnc")
                hyps_auto = _decode_batch(sub_wavs, lang=None, pnc_mode="pnc")
                for r, he, ha in zip(sub_rows, hyps_en, hyps_auto):
                    ref = str(r.get("human_gt_text") or r.get("text") or "").strip()
                    err, rlen = _measure_utterance_errors(fold, ref, he, hyp_auto=ha)
                    records.append({"id": r.get("id"), "fold": fold, "group_key": r.get("group_key"), "errors": err, "ref_len": rlen})
                    total_eval_clips += 1
                    if has_consec_ngram_loop(he) or has_consec_ngram_loop(ha):
                        loop_clips += 1
            elif fold == "fleurs_ja_zh":
                # Split ja vs zh
                for r, w_single in zip(sub_rows, sub_wavs):
                    sl = infer_source_lang(r)
                    hyp = _decode_batch([w_single], lang=sl, pnc_mode="pnc")[0]
                    ref = str(r.get("human_gt_text") or r.get("text") or "").strip()
                    err, rlen = _measure_utterance_errors(fold, ref, hyp)
                    records.append({"id": r.get("id"), "fold": fold, "group_key": r.get("group_key"), "errors": err, "ref_len": rlen})
                    total_eval_clips += 1
                    if has_consec_ngram_loop(hyp):
                        loop_clips += 1
            else:
                hyps_ko = _decode_batch(sub_wavs, lang="ko", pnc_mode="pnc")
                for r, hk in zip(sub_rows, hyps_ko):
                    ref = str(r.get("human_gt_text") or r.get("text") or "").strip()
                    err, rlen = _measure_utterance_errors(fold, ref, hk)
                    records.append({"id": r.get("id"), "fold": fold, "group_key": r.get("group_key"), "errors": err, "ref_len": rlen})
                    total_eval_clips += 1
                    if _PURE_HANZI_RE.search(hk):
                        ko_cjk_leaks += 1
                    if has_consec_ngram_loop(hk):
                        loop_clips += 1

    # Hard Gate A: Dev-Silence-100
    sil_rng = random.Random(20261210)
    sil_wavs = [make_5kind_hard_silence(sil_rng.uniform(1.0, 5.5), [], rng=sil_rng) for _ in range(100)]
    sil_halluc = 0
    for i in range(0, 100, batch_size):
        sw = sil_wavs[i : i + batch_size]
        l_tag = ("ko", "en", None)[(i // max(1, batch_size)) % 3]
        outs = _decode_batch(sw, lang=l_tag, pnc_mode="pnc")
        for h in outs:
            if len(re.sub(r"\s+", "", str(h or ""))) > 0:
                sil_halluc += 1

    # Hard Gate D: Dev-NoPnC-PuncRate (< 0.5%) on up to 64 Korean dev clips
    nopnc_probe = [ap for fold, _, ap in valid_rows if fold in ("fleurs_ko", "zeroth", "taps")][:64]
    nopnc_punc_chars = 0
    nopnc_tot_chars = 0
    for i in range(0, len(nopnc_probe), batch_size):
        pw = [load_audio_16k(p, max_raw_s=POST_AUG_MAX_DUR_S, allow_up_to_post_aug_s=True) for p in nopnc_probe[i : i + batch_size]]
        outs = _decode_batch(pw, lang="ko", pnc_mode="nopnc")
        for h in outs:
            stripped = h.replace(" ", "")
            nopnc_tot_chars += len(stripped)
            nopnc_punc_chars += len(_PUNC_CHARS_RE.findall(stripped))
    nopnc_punc_rate_pct = 100.0 * nopnc_punc_chars / max(1, nopnc_tot_chars)

    j_dev, fold_rates = compute_j_dev_from_records(records)
    sil_rate_pct = 100.0 * sil_halluc / 100.0
    loop_rate_pct = 100.0 * loop_clips / max(1, total_eval_clips)
    gates_pass = (
        sil_halluc == 0
        and ko_cjk_leaks == 0
        and loop_clips == 0
        and nopnc_punc_rate_pct < 0.50
    )

    if was_training:
        model.train()

    metrics = {
        "j_dev_pct": round(j_dev, 4),
        "fold_rates_pct": fold_rates,
        "dev_silence_100_rate_pct": round(sil_rate_pct, 3),
        "dev_ko_cjk_leaks": int(ko_cjk_leaks),
        "dev_loop_rate_pct": round(loop_rate_pct, 3),
        "dev_nopnc_punc_rate_pct": round(nopnc_punc_rate_pct, 4),
        "safety_gates_pass": bool(gates_pass),
        "evaluated_clips": int(total_eval_clips),
    }
    return metrics, records


class JDevEvalAndEarlyStopCallback(TrainerCallback):
    """
    Evaluates corpus-level `J_dev` + 4 Hard Safety Gates every `eval_every_epochs` (`0.5` epoch),
    computes speaker/group-clustered paired bootstrap SE (`SE_paired`), stops after `min_epochs`
    when `patience=2` consecutive evaluations fail `J_best - J_cur >= max(0.15, 1.0 * SE_paired)`,
    restores the global-best checkpoint on train end, and runs optional `rsync` backup.
    """

    def __init__(
        self,
        processor: Any,
        dev_manifests: Sequence[str],
        out_dir: Path,
        prompt_table: Dict[str, int],
        audio_root: str = "",
        eval_every_epochs: float = 0.5,
        min_epochs: float = 1.5,
        patience: int = 2,
        min_delta_pct: float = 0.15,
        eval_batch_size: int = 12,
        rsync_target: str = "",
        resume_from_disk: bool = False,
    ):
        self.processor = processor
        self.out_dir = Path(out_dir)
        self.prompt_table = prompt_table
        self.audio_root = audio_root
        self.eval_every_epochs = float(eval_every_epochs)
        self.min_epochs = float(min_epochs)
        self.patience = int(patience)
        self.min_delta_pct = float(min_delta_pct)
        self.eval_batch_size = int(eval_batch_size)
        self.rsync_target = str(rsync_target or "").strip()

        self.dev_rows: List[Dict[str, Any]] = []
        for mp in dev_manifests:
            if mp and os.path.exists(mp):
                with open(mp, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            r = json.loads(line)
                            if r.get("human_verified", True):
                                self.dev_rows.append(r)

        self.next_eval_epoch: float = self.eval_every_epochs
        self.best_j_dev: float = float("inf")
        self.best_gates_ok: bool = False
        self.best_records: Optional[List[Dict[str, Any]]] = None
        self.best_state_cpu: Optional[Dict[str, torch.Tensor]] = None
        self.best_epoch: float = 0.0
        self.bad_evals: int = 0
        self.history: List[Dict[str, Any]] = []

        if resume_from_disk:
            hist_p = self.out_dir / "j_dev_eval_history.jsonl"
            if hist_p.exists():
                for ln in hist_p.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    h = json.loads(ln)
                    self.history.append(h)
                    ep_h = float(h.get("epoch") or 0.0)
                    j_h = float(h.get("j_dev_pct", float("inf")))
                    g_h = bool(h.get("safety_gates_pass", False))
                    if (not math.isfinite(self.best_j_dev)) or (g_h and not self.best_gates_ok) or (
                        g_h == self.best_gates_ok and j_h < self.best_j_dev
                    ):
                        self.best_j_dev = j_h
                        self.best_gates_ok = g_h
                        self.best_epoch = ep_h
                    while self.next_eval_epoch <= ep_h + 1e-4:
                        self.next_eval_epoch += self.eval_every_epochs
            best_dir = self.out_dir / "best_jdev_ckpt"
            if (best_dir / "model.safetensors").exists() or (best_dir / "config.json").exists():
                try:
                    loaded_best = AutoModelForSpeechSeq2Seq.from_pretrained(str(best_dir), use_kernels=False)
                    if hasattr(loaded_best, "alignment_head"):
                        loaded_best.alignment_head.float()
                    self.best_state_cpu = {k: v.detach().cpu().clone() for k, v in loaded_best.state_dict().items()}
                    del loaded_best
                    print(
                        f"[JDev Resume] Preloaded {len(self.best_state_cpu)} converted tensors from {best_dir}",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"[JDev Resume WARN] Could not preload best_jdev_ckpt: {exc}", flush=True)

    def _trigger_rsync(self) -> None:
        if not self.rsync_target:
            return
        try:
            subprocess.run(
                ["rsync", "-az", "--partial", f"{str(self.out_dir).rstrip('/')}/", self.rsync_target],
                timeout=300,
                check=False,
            )
            print(f"[JDev-Rsync] Synced {self.out_dir} -> {self.rsync_target}", flush=True)
        except Exception as exc:
            print(f"[JDev-Rsync WARN] rsync failed: {exc}", flush=True)

    def on_step_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        cur_ep = float(state.epoch or 0.0)
        if not self.dev_rows or cur_ep + 1e-6 < self.next_eval_epoch:
            return control

        while self.next_eval_epoch <= cur_ep + 1e-6:
            self.next_eval_epoch += self.eval_every_epochs

        model = kwargs["model"]
        metrics, records = evaluate_v4_dev_suite(
            model=model,
            processor=self.processor,
            dev_rows=self.dev_rows,
            prompt_table=self.prompt_table,
            audio_root=self.audio_root,
            batch_size=self.eval_batch_size,
        )
        j_cur = float(metrics["j_dev_pct"])
        se_paired = (
            compute_clustered_paired_bootstrap_se(records, self.best_records)
            if self.best_records is not None
            else 0.0
        )
        req_gain = max(self.min_delta_pct, 1.0 * se_paired)
        gain = (self.best_j_dev - j_cur) if math.isfinite(self.best_j_dev) else float("inf")
        gates_ok = bool(metrics["safety_gates_pass"])

        improved_global = (
            (not math.isfinite(self.best_j_dev))
            or (gates_ok and not self.best_gates_ok)
            or (gates_ok == self.best_gates_ok and j_cur < self.best_j_dev)
        )
        stat_significant_gain = (
            math.isinf(gain)
            or (gates_ok and not self.best_gates_ok)
            or (gain >= req_gain and (gates_ok or not self.best_gates_ok))
        )

        if improved_global:
            self.best_j_dev = j_cur
            self.best_gates_ok = gates_ok
            self.best_records = records
            self.best_epoch = cur_ep
            self.best_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_dir = self.out_dir / "best_jdev_ckpt"
            best_dir.mkdir(parents=True, exist_ok=True)
            model.generation_config.suppress_tokens = None
            model.save_pretrained(str(best_dir))
            self.processor.save_pretrained(str(best_dir))

        if stat_significant_gain:
            self.bad_evals = 0
        elif cur_ep >= self.min_epochs:
            self.bad_evals += 1

        rec = {
            "step": int(state.global_step),
            "epoch": round(cur_ep, 3),
            **metrics,
            "best_j_dev_pct": round(self.best_j_dev, 4),
            "se_paired_pct": round(se_paired, 4),
            "required_gain_pct": round(req_gain, 4),
            "observed_gain_pct": None if math.isinf(gain) else round(gain, 4),
            "bad_evals": int(self.bad_evals),
        }
        self.history.append(rec)
        (self.out_dir / "j_dev_eval_history.jsonl").open("a", encoding="utf-8").write(
            json.dumps(rec, ensure_ascii=False) + "\n"
        )
        print(f"[J_dev Eval @ ep={cur_ep:.2f}] {json.dumps(rec, ensure_ascii=False)}", flush=True)
        self._trigger_rsync()

        if cur_ep >= self.min_epochs and self.bad_evals >= self.patience:
            print(
                f"[EarlyStop] Stopping at ep={cur_ep:.2f} (patience={self.patience} reached; best J_dev={self.best_j_dev:.3f}% @ ep={self.best_epoch:.2f})",
                flush=True,
            )
            control.should_training_stop = True

        return control

    def on_train_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        model = kwargs.get("model")
        if (
            model is not None
            and getattr(self, "dev_rows", None)
            and float(state.epoch or 0.0) + 0.05 >= float(getattr(self, "next_eval_epoch", float("inf")))
        ):
            # DynamicDurationBatchSampler epoch step counts can end at e.g. `2.998` or `1.498` (< 3.000 / 1.500);
            # always evaluate the exact WSD-endpoint weights before restoring `best_state_cpu`!
            self.next_eval_epoch = float(state.epoch or 0.0)
            self.on_step_end(args, state, control, **kwargs)

        if model is not None and self.best_state_cpu is not None:
            cur_ep = float(state.epoch or 0.0)
            best_ep = float(getattr(self, "best_epoch", 0.0) or 0.0)
            if cur_ep > best_ep + 0.05 and hasattr(self, "out_dir") and hasattr(self, "processor") and self.processor is not None:
                last_dir = Path(self.out_dir) / "final_wsd_last"
                last_dir.mkdir(parents=True, exist_ok=True)
                model.generation_config.suppress_tokens = None
                model.save_pretrained(str(last_dir))
                self.processor.save_pretrained(str(last_dir))
            with torch.no_grad():
                msd = model.state_dict()
                for k, v in self.best_state_cpu.items():
                    if k in msd:
                        msd[k].copy_(v.to(device=msd[k].device, dtype=msd[k].dtype))
            print(
                f"[JDev Restore] Restored global-best checkpoint (J_dev={self.best_j_dev:.4f}% | gates_ok={getattr(self, 'best_gates_ok', False)} @ ep={best_ep:.2f})",
                flush=True,
            )
        self._trigger_rsync()
        return control


class BatchSamplerEpochCallback(TrainerCallback):
    """Ensures `DynamicDurationBatchSampler.set_epoch` reshuffles every epoch even on plain DataLoader."""

    def __init__(self, trainer_ref_fn: Any):
        self._trainer_ref_fn = trainer_ref_fn

    def on_epoch_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        tr = self._trainer_ref_fn()
        if tr is not None and getattr(tr, "_batch_sampler", None) is not None:
            tr._batch_sampler.set_epoch(int(state.epoch or 0))
        return control


# ---------------------------------------------------------------------------
# 8. Freeze Configuration, 200-Step Padding-Sweep Diagnostic & Step-0 Preflight
# ---------------------------------------------------------------------------


def configure_v4_trainable_params(
    model: nn.Module,
    stage: str,
    bn_mode: str = "eval_lock",
    freeze_bottom_enc: int = 8,
    unfreeze_top_enc: int = 0,
) -> None:
    n_bn = configure_encoder_bn_mode(model, bn_mode=bn_mode)
    # Keep alignment_head strictly in float32 & frozen during Stages 1–3
    if hasattr(model, "alignment_head"):
        model.alignment_head.float()

    n_enc_layers = int(getattr(getattr(model.config, "encoder_config", None), "num_hidden_layers", 24))
    n_align = 0
    n_enc_frozen = 0
    for n, p in model.named_parameters():
        is_bn_param = ".conv.norm." in n or ".batch_norm." in n
        if n.startswith("alignment_head."):
            p.requires_grad = False
            n_align += 1
        elif is_bn_param and bn_mode == "eval_lock":
            p.requires_grad = False
        elif stage == "anneal" and n.startswith("model.encoder."):
            if unfreeze_top_enc > 0 and n.startswith("model.encoder.layers."):
                lidx = int(n.split("model.encoder.layers.")[1].split(".")[0])
                if lidx >= (n_enc_layers - unfreeze_top_enc):
                    p.requires_grad = True
                else:
                    p.requires_grad = False
                    n_enc_frozen += 1
            elif unfreeze_top_enc > 0 and ("out_norm" in n or "final_norm" in n):
                p.requires_grad = True
            else:
                p.requires_grad = False
                n_enc_frozen += 1
        elif stage == "foundation" and n.startswith("model.encoder.subsampler."):
            p.requires_grad = False
            n_enc_frozen += 1
        elif stage == "foundation" and n.startswith("model.encoder.layers."):
            lidx = int(n.split("model.encoder.layers.")[1].split(".")[0])
            if lidx < freeze_bottom_enc:
                p.requires_grad = False
                n_enc_frozen += 1
            else:
                p.requires_grad = True
        else:
            p.requires_grad = True

    tot = sum(p.numel() for p in model.parameters())
    trn = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[V4 Freeze/{stage}|bn={bn_mode}] Trainable: {trn:,} / {tot:,} ({100.0 * trn / max(1, tot):.1f}%) | "
        f"bn_modules={n_bn} | align_fp32_locked={n_align} | enc_frozen={n_enc_frozen}",
        flush=True,
    )


def run_padding_sweep_diagnostic(
    init_model_fn: Callable[[], nn.Module],
    out_path: Path,
    steps: int = 200,
    target_pad_ratios: Sequence[float] = (0.01, 0.10, 0.59),
) -> List[Dict[str, Any]]:
    """
    200-step BatchNorm padding-corruption diagnostic table at ~1%, ~10%, and ~59% batch padding
    comparing `unmasked_train` (`transformers#51940`), `masked_bn`, and `eval_lock`.
    """
    results: List[Dict[str, Any]] = []
    max_mel_frames = 400  # 4.0s at 10ms hop

    for pad_target in target_pad_ratios:
        # 1 longest clip of 400 frames + 3 shorter clips calibrated so overall padded fraction == pad_target
        # pad_ratio = (3 * (T - L_short)) / (4 * T) => L_short = T * (1 - 4/3 * pad_target)
        l_short = max(32, int(round(max_mel_frames * (1.0 - (4.0 / 3.0) * pad_target))))
        actual_pad_ratio = (3.0 * (max_mel_frames - l_short)) / (4.0 * max_mel_frames)

        for mode in ("eval_lock", "masked_bn", "unmasked_train"):
            torch.manual_seed(2026)
            m = init_model_fn()
            device = next(m.parameters()).device
            dtype = next((p.dtype for n, p in m.named_parameters() if not n.startswith("alignment_head.")), torch.float32)
            base_bn = {
                k: v.detach().float().cpu().clone()
                for k, v in m.state_dict().items()
                if ".conv.norm.running_" in k
            }
            configure_encoder_bn_mode(m, bn_mode=mode)
            m.train()

            for s in range(steps):
                feats = torch.randn(4, max_mel_frames, 128, device=device, dtype=dtype)
                amask = torch.zeros(4, max_mel_frames, device=device, dtype=torch.long)
                amask[0, :max_mel_frames] = 1
                amask[1:, :l_short] = 1
                feats = feats * amask[:, :, None].to(dtype)
                with torch.no_grad():
                    _ = m.model.encoder(feats, attention_mask=amask)

            cur_sd = m.state_dict()
            max_var_drift = max(
                (cur_sd[k].float().cpu() - v).abs().max().item()
                for k, v in base_bn.items()
                if "running_var" in k
            )
            max_mean_drift = max(
                (cur_sd[k].float().cpu() - v).abs().max().item()
                for k, v in base_bn.items()
                if "running_mean" in k
            )
            row = {
                "target_padding_pct": round(100.0 * pad_target, 1),
                "actual_padding_pct": round(100.0 * actual_pad_ratio, 2),
                "bn_mode": mode,
                "steps": steps,
                "max_running_mean_drift": round(max_mean_drift, 6),
                "max_running_var_drift": round(max_var_drift, 6),
            }
            results.append(row)
            print(f"[PaddingSweep] {json.dumps(row)}", flush=True)
            del m

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def run_step0_worst_case_preflight(model: nn.Module, processor: Any) -> Dict[str, Any]:
    """Step-0 worst-case VRAM & throughput preflight (`bs=4 x 29.5s` audio + `448`-token labels)."""
    device = next(model.parameters()).device
    dtype = next((p.dtype for n, p in model.named_parameters() if not n.startswith("alignment_head.")), torch.float32)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.time()
    wavs = [np.zeros(int(POST_AUG_MAX_DUR_S * SAMPLE_RATE), dtype=np.float32) for _ in range(4)]
    fe = processor.feature_extractor(
        wavs, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True, return_attention_mask=True
    )
    assert all(c is None for _, c in fe.get("audio_chunk_index", []))
    feats = fe["input_features"].to(device=device, dtype=dtype)
    amask = fe["attention_mask"].to(device=device)
    seq_len = 6 + MAX_TARGET_TOKENS  # 454 pre-shifted positions
    dec_ids = torch.full((4, seq_len), 10, dtype=torch.long, device=device)
    dec_mask = torch.ones((4, seq_len), dtype=torch.long, device=device)

    out = model(
        input_features=feats,
        attention_mask=amask,
        decoder_input_ids=dec_ids,
        decoder_attention_mask=dec_mask,
    )
    dummy_loss = out.logits.float().mean()
    dummy_loss.backward()
    model.zero_grad(set_to_none=True)

    peak_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
    info = {
        "preflight_bs": 4,
        "audio_s": POST_AUG_MAX_DUR_S,
        "target_tokens": MAX_TARGET_TOKENS,
        "peak_vram_gib": round(peak_gb, 3),
        "elapsed_s": round(time.time() - t0, 3),
    }
    print(f"[Step-0 Preflight PASS] {json.dumps(info)}", flush=True)
    return info


# ---------------------------------------------------------------------------
# 9. CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="KoASR-Nano-450M V4 Stage 1 & Stage 2 Trainer + Ablations A0–A4")
    ap.add_argument("--stage", choices=["foundation", "anneal"], default="foundation")
    ap.add_argument("--ablation", choices=["none", "A0", "A1", "A2", "A3", "A4"], default="none")
    ap.add_argument("--bn-mode", choices=["eval_lock", "masked_bn", "unmasked_train"], default="eval_lock")
    ap.add_argument("--lr-schedule", choices=["wsd", "cosine"], default="wsd")
    ap.add_argument("--init-model", default="CohereLabs/cohere-transcribe-2.0-nano")
    ap.add_argument("--pretrained-base-id", default="CohereLabs/cohere-transcribe-2.0-nano")
    ap.add_argument("--teacher-2b-id", default="CohereLabs/cohere-transcribe-2.0")
    ap.add_argument("--manifests", nargs="+", required=True, help="One or more V4 train JSONL manifests")
    ap.add_argument("--dev-manifests", nargs="*", default=[], help="Human-verified v4_dev_pool.jsonl + multilingual dev manifests")
    ap.add_argument("--synth-manifest", default="")
    ap.add_argument("--audio-root", default="")
    ap.add_argument("--rir-dir", default="")
    ap.add_argument("--musan-dir", default="", help="MUSAN root dir (music/ strictly filtered via ANNOTATIONS)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--matched-budget-epochs", type=float, default=0.0, help="Overrides epochs for matched-update A0–A4 comparisons")
    ap.add_argument("--max-batch-seconds", type=float, default=120.0)
    ap.add_argument("--min-bs", type=int, default=4)
    ap.add_argument("--max-bs", type=int, default=16)
    ap.add_argument("--grad-acc", type=int, default=5)
    ap.add_argument("--encoder-lr", type=float, default=1.4e-5)
    ap.add_argument("--decoder-lr", type=float, default=3.5e-5)
    ap.add_argument("--l2sp-lambda", type=float, default=1.2e-4)
    ap.add_argument("--kd-alpha", type=float, default=0.45)
    ap.add_argument("--kd-tau", type=float, default=2.0)
    ap.add_argument("--proj-beta", type=float, default=0.15)
    ap.add_argument("--base-kl-beta", type=float, default=0.0)
    ap.add_argument("--cjk-gamma", type=float, default=0.20)
    ap.add_argument("--span-boost", type=float, default=2.2)
    ap.add_argument("--specaug-prob", type=float, default=0.35)
    ap.add_argument("--synth-cap", type=float, default=0.08)
    ap.add_argument("--cv-upsample", type=int, default=4)
    ap.add_argument("--cs-upsample", type=int, default=2)
    ap.add_argument("--user-upsample", type=int, default=8)
    ap.add_argument("--real-name-upsample", type=int, default=3)
    ap.add_argument("--clean-prob", type=float, default=0.0)
    ap.add_argument("--freeze-bottom-enc", type=int, default=8)
    ap.add_argument("--unfreeze-top-enc", type=int, default=0)
    ap.add_argument("--eval-every-epochs", type=float, default=0.5)
    ap.add_argument("--min-epochs-early-stop", type=float, default=-1.0)
    ap.add_argument("--early-stop-patience", type=int, default=2)
    ap.add_argument("--preserve-alignment-head", action="store_true", help="Keep init_model's existing fp32 alignment_head instead of overwriting from Base")
    ap.add_argument("--padding-sweep-diagnostic", action="store_true", help="Run 200-step BN padding diagnostic at 1%%, 10%%, 59%% padding")
    ap.add_argument("--skip-step0-preflight", action="store_true")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--save-steps", type=int, default=300)
    ap.add_argument("--rsync-target", default="", help="Optional workstation destination rsynced after every J_dev eval")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = (
        (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if torch.cuda.is_available()
        else torch.float32
    )

    bn_mode = "unmasked_train" if args.ablation == "A1" else args.bn_mode
    eff_epochs = float(args.matched_budget_epochs) if args.matched_budget_epochs > 0.0 else float(args.epochs)

    processor = AutoProcessor.from_pretrained(args.pretrained_base_id)

    if args.padding_sweep_diagnostic:
        run_padding_sweep_diagnostic(
            init_model_fn=lambda: AutoModelForSpeechSeq2Seq.from_pretrained(
                args.init_model, dtype=dtype, use_kernels=False
            ).to(device_str),
            out_path=out_dir / "padding_sweep_200step_diagnostic.json",
            steps=200,
        )

    print(f"[Anchor] Loading True Pretrained Base ({args.pretrained_base_id}, use_kernels=False)...", flush=True)
    base_nano = AutoModelForSpeechSeq2Seq.from_pretrained(args.pretrained_base_id, dtype=dtype, use_kernels=False)
    base_nano.alignment_head.float()
    pristine_align_sd = copy.deepcopy(base_nano.alignment_head.state_dict())
    pristine_bn_sd = {
        k: v.clone()
        for k, v in base_nano.state_dict().items()
        if ".conv.norm.running_" in k or ".batch_norm.running_" in k
    }

    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.init_model, dtype=dtype, use_kernels=False).to(device_str)
    model.alignment_head.float()
    model.generation_config.suppress_tokens = None

    # Only restore Base BN stats when `bn_mode == "eval_lock"`; preserve learned BN stats under `masked_bn`!
    if bn_mode == "eval_lock":
        msd = model.state_dict()
        for k, v in pristine_bn_sd.items():
            if k in msd:
                msd[k].copy_(v.to(msd[k].device, msd[k].dtype))

    configure_v4_trainable_params(
        model,
        stage=args.stage,
        bn_mode=bn_mode,
        freeze_bottom_enc=args.freeze_bottom_enc,
        unfreeze_top_enc=args.unfreeze_top_enc,
    )
    if args.grad_ckpt and (args.stage == "foundation" or args.unfreeze_top_enc > 0):
        model.model.encoder.gradient_checkpointing_enable()

    if not args.skip_step0_preflight:
        run_step0_worst_case_preflight(model, processor)

    true_base_anchor: Dict[str, torch.Tensor] = {}
    if args.ablation not in ("A0", "A3") and args.l2sp_lambda > 0.0:
        base_params = dict(base_nano.named_parameters())
        for n, p in model.named_parameters():
            if p.requires_grad and n in base_params:
                true_base_anchor[n] = base_params[n].detach().to(device=device_str, dtype=dtype).clone()

    base_ref_nano = None
    if args.ablation != "A0" and args.base_kl_beta > 0.0:
        if hasattr(base_nano, "alignment_head"):
            del base_nano.alignment_head
        base_ref_nano = base_nano.to(device_str).eval()
        for p in base_ref_nano.parameters():
            p.requires_grad = False
    else:
        del base_nano
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    teacher_2b = None
    if args.ablation not in ("A0", "A2") and args.kd_alpha > 0.0 and args.teacher_2b_id:
        print(f"[2.0B-KD] Loading frozen Online Teacher ({args.teacher_2b_id}, use_kernels=False)...", flush=True)
        teacher_2b = AutoModelForSpeechSeq2Seq.from_pretrained(args.teacher_2b_id, dtype=dtype, use_kernels=False)
        if hasattr(teacher_2b, "alignment_head"):
            del teacher_2b.alignment_head
        teacher_2b = teacher_2b.to(device_str).eval()
        for p in teacher_2b.parameters():
            p.requires_grad = False

    cjk_ids = find_pure_cjk_token_ids(processor.tokenizer)
    c_prob = args.clean_prob if args.clean_prob > 0.0 else (0.58 if args.stage == "foundation" else 0.70)

    ds = CohereNanoV4Dataset(
        manifest_paths=args.manifests,
        tokenizer=processor.tokenizer,
        synth_manifest=args.synth_manifest,
        audio_root=args.audio_root,
        rir_dir=args.rir_dir,
        musan_dir=args.musan_dir,
        clean_prob=c_prob,
        synth_cap=args.synth_cap,
        cv_upsample=args.cv_upsample,
        cs_upsample=args.cs_upsample,
        user_upsample=args.user_upsample,
        real_name_upsample=args.real_name_upsample,
        ablation=args.ablation,
        seed=args.seed,
    )
    dec_start_id = int(getattr(model.config, "decoder_start_token_id", 13764))
    span_boost = 1.0 if args.ablation == "A0" else args.span_boost
    collator = CohereNanoV4Collator(processor, decoder_start_token_id=dec_start_id, span_boost=span_boost)

    trainer_box: List[Optional[ZeroRegressionNanoV4Trainer]] = [None]
    callbacks: List[TrainerCallback] = [BatchSamplerEpochCallback(lambda: trainer_box[0])]
    if args.dev_manifests:
        default_min_ep = (2.5 if args.lr_schedule == "wsd" else 1.5) if args.stage == "foundation" else 0.5
        min_ep = args.min_epochs_early_stop if args.min_epochs_early_stop >= 0.0 else default_min_ep
        callbacks.append(
            JDevEvalAndEarlyStopCallback(
                processor=processor,
                dev_manifests=args.dev_manifests,
                out_dir=out_dir,
                prompt_table=collator.prompt_table,
                audio_root=args.audio_root,
                eval_every_epochs=args.eval_every_epochs,
                min_epochs=min_ep,
                patience=args.early_stop_patience,
                rsync_target=args.rsync_target,
                resume_from_disk=bool(args.resume),
            )
        )

    num_workers = 4 if torch.cuda.is_available() else 0
    targs = TrainingArguments(
        output_dir=str(out_dir / "ckpts"),
        num_train_epochs=eff_epochs,
        per_device_train_batch_size=args.min_bs,
        gradient_accumulation_steps=args.grad_acc,
        learning_rate=args.decoder_lr,
        warmup_steps=80 if args.stage == "foundation" else 40,
        lr_scheduler_type="cosine",
        bf16=(dtype == torch.bfloat16 and torch.cuda.is_available()),
        fp16=(dtype == torch.float16 and torch.cuda.is_available()),
        tf32=torch.cuda.is_available(),
        logging_steps=20,
        save_steps=args.save_steps,
        save_total_limit=2,
        dataloader_num_workers=num_workers,
        dataloader_pin_memory=torch.cuda.is_available(),
        dataloader_persistent_workers=(num_workers > 0),
        remove_unused_columns=False,
        report_to="none",
        max_grad_norm=1.0,
        seed=args.seed,
    )

    trainer = ZeroRegressionNanoV4Trainer(
        model=model,
        args=targs,
        train_dataset=ds,
        data_collator=collator,
        callbacks=callbacks,
        encoder_lr=args.encoder_lr,
        decoder_lr=args.decoder_lr,
        l2sp_lambda=args.l2sp_lambda,
        kd_alpha=args.kd_alpha,
        kd_tau=args.kd_tau,
        proj_beta=args.proj_beta if (args.stage == "foundation" or args.unfreeze_top_enc > 0) else 0.0,
        base_kl_beta=args.base_kl_beta,
        cjk_gamma=args.cjk_gamma,
        specaug_prob=args.specaug_prob,
        ablation=args.ablation,
        lr_schedule_mode=args.lr_schedule,
        teacher_2b=teacher_2b,
        base_ref_nano=base_ref_nano,
        true_base_anchor=true_base_anchor,
        cjk_token_ids=cjk_ids,
        durations=ds.durations,
        max_batch_seconds=args.max_batch_seconds,
        min_bs=args.min_bs,
        max_bs=args.max_bs,
    )
    trainer_box[0] = trainer

    resume_ckpt = None
    if args.resume and (out_dir / "ckpts").exists():
        ckpts = sorted((out_dir / "ckpts").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        if ckpts:
            resume_ckpt = str(ckpts[-1])

    t_start = time.time()
    trainer.train(resume_from_checkpoint=resume_ckpt)
    wall_hours = (time.time() - t_start) / 3600.0

    # Alignment head preservation & strict fp32 guard
    if not args.preserve_alignment_head:
        model.alignment_head.load_state_dict(pristine_align_sd)
    model.alignment_head.float()
    for ak, av in model.alignment_head.state_dict().items():
        assert av.dtype == torch.float32, f"alignment_head.{ak} must be float32, got {av.dtype}!"

    # BN drift assertion ONLY when `bn_mode == "eval_lock"`
    if bn_mode == "eval_lock":
        cur_sd = model.state_dict()
        max_bn_drift = max(
            (cur_sd[k].float().cpu() - v.float().cpu()).abs().max().item()
            for k, v in pristine_bn_sd.items()
            if k in cur_sd
        )
        print(f"[Verify] Max BatchNorm running-stat drift vs Base Nano = {max_bn_drift:.8f} (MUST be 0.0)", flush=True)
        assert max_bn_drift < 1e-6, f"eval_lock BatchNorm drifted by {max_bn_drift}!"

    final_dir = out_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    # V4 invariant: NEVER set suppress_tokens on generation_config
    model.generation_config.suppress_tokens = None
    model.save_pretrained(str(final_dir))
    processor.save_pretrained(str(final_dir))
    gen_cfg_p = final_dir / "generation_config.json"
    if gen_cfg_p.exists():
        gcfg = json.loads(gen_cfg_p.read_text(encoding="utf-8"))
        gcfg["suppress_tokens"] = None
        gen_cfg_p.write_text(json.dumps(gcfg, indent=2) + "\n", encoding="utf-8")

    budget_meta = {
        "stage": args.stage,
        "ablation": args.ablation,
        "bn_mode": bn_mode,
        "lr_schedule": args.lr_schedule,
        "target_epochs": eff_epochs,
        "matched_budget_mode": bool(args.matched_budget_epochs > 0.0),
        "examples_seen": int(trainer.examples_seen),
        "optimizer_updates": int(trainer.state.global_step),
        "gpu_hours": round(wall_hours, 4),
    }
    (final_dir / "training_budget_metrics.json").write_text(
        json.dumps(budget_meta, indent=2) + "\n", encoding="utf-8"
    )
    trainer.state.save_to_json(str(final_dir / "trainer_state.json"))
    print(f"=== [KOASR-NANO-450M V4 {args.stage.upper()} | ablation={args.ablation}] SAVED -> {final_dir} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
