#!/usr/bin/env python3
"""
07_eval_v4_full_suite.py — Unified Authoritative Global + Korean + Custom Benchmark
& Statistical Significance Runner for KoASR-Nano-450M V4.

Supports modular `--suite` execution across:
  1) `esb`: Open ASR Leaderboard (`hf-audio/esb-datasets-test-only-sorted`, 7 datasets),
            routing clips > 29.5s to `bs=1` native chunked inference + `EnglishTextNormalizer`
            corpus WER + 50-clip `fp16` vs `bf16` parity check for T4 offload.
  2) `ksponspeech`: Zero-Shot local `/data/aihub/123/10.한국어음성/KsponSpeech_eval.zip`
            raw 16kHz int16 LE `.pcm` + `KsponSpeech_scripts.zip` (`eval_clean.trn` / `eval_other.trn`),
            dual `(ortho)/(phonetic) -> ortho` + noise-tag stripping, reporting ALL 3 metrics:
            space-included CER, space-free CER, and `kocer`.
  3) `gate6b_kspon_disfluency`: 481 human-annotated multi-speaker disfluency utterances from
            `eval_clean.trn` containing `어/`, `음/`, `아/`, `그/`, `뭐/` and `w+` stutter tags;
            extracts human `verbatim_gt` vs human `clean_gt` (0% LLM circularity) and scores
            `<|verbatim|>` filler preservation, `<|clean|>` filler removal, content-word CER drift,
            and 1:1 word-LCS subsequence cleanliness.
  4) `korean_core`: `TeamUNIVA` 16k & 8k (`kocer` + Raw CER), `thetaone-ai/HiKE` with explicit
            Korean vs English token CER breakdown, and Zero-Shot `Google SVQ-6520` (4 noise envs)
            + `SVQ-1084` legacy subset (`0` SVQ clips in V4 Train/Dev).
  5) `fleurs_6lang`: `google/fleurs` (`ko_kr`, `en_us`, `fr_fr`, `de_de`, `ja_jp`, `cmn_hans_cn`)
            with script-appropriate WER/CER and `suppress_tokens = None` primary.
  6) `custom_gates`: `Silence-290`, `AirPods-44 / 53` reconciled (`44` parent recordings = `42`
            unsegmented gold + `2` segmented long recordings = `53` clip segments), `X1C Built-In`,
            `Gate 6A` `x1c_delta_20261210` (`hex_id 462–504` single-speaker longitudinal),
            `Personal Names 3-Part`, `KoPop-Bench-200` + word-timestamp onset/offset MAE, and
            `FunAudioLLM/SenseVoiceSmall` `rich_transcription_postprocess` wrapper.
  7) `stats`: Per-utterance JSONL dumps -> speaker/video-grouped Bootstrap 95% CIs + paired
            cluster permutation & NIST MAPSSWE p-values with Holm-Bonferroni multiplicity correction.
"""
from __future__ import annotations

import argparse
import atexit
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import io
import json
import math
import multiprocessing
import os
import random
import re
import shutil
import sys
import tempfile
import time
import unicodedata
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
from transformers.models.whisper.english_normalizer import BasicTextNormalizer, EnglishTextNormalizer

try:
    import kocer as _KOCER_MOD
except Exception:
    _KOCER_MOD = None

SCRIPT_DIR = Path(__file__).resolve().parent
_spec_s1 = importlib.util.spec_from_file_location("v4_s1_s2", str(SCRIPT_DIR / "04_train_s1_s2_v4.py"))
assert _spec_s1 and _spec_s1.loader
v4 = importlib.util.module_from_spec(_spec_s1)
sys.modules["v4_s1_s2"] = v4
_spec_s1.loader.exec_module(v4)

_EN_NORM = EnglishTextNormalizer({})
_BASIC_MULTILINGUAL_NORM = BasicTextNormalizer()

_KSPON_DUAL_RE = re.compile(r"\(([^()]+)\)/\(([^()]+)\)")
_KSPON_NOISE_TAG_RE = re.compile(r"(?:^|(?<=\s))[blonu]/(?=\s|$|[.,?!])")
_GATE6B_RAW_FILTER_RE = re.compile(r"\b(?:어|음|아|그|뭐)/|\w\+")
_GATE6B_FILLER_TOK_RE = re.compile(r"^(어|음|아|그|뭐)/([.,?!]*)$")
_TRAILING_SLASH_WORD_RE = re.compile(r"^([가-힣]+)/([.,?!]*)$")
_PURE_HANZI_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_SENSEVOICE_SPECIAL_TAG_RE = re.compile(r"<\|[^|>]+\|>")
_LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9']*")
_KO_SYLLABLE_WORD_RE = re.compile(r"[가-힣]+")

ESB_7_DATASETS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("librispeech", ("test.clean", "test.other")),
    ("ami", ("test",)),
    ("tedlium", ("test",)),
    ("earnings22", ("test",)),
    ("spgispeech", ("test",)),
    ("voxpopuli", ("test",)),
    ("gigaspeech", ("test",)),
)

FLEURS_6_LANGS: Tuple[Tuple[str, str, str], ...] = (
    ("ko_kr", "ko", "kocer"),
    ("en_us", "en", "en_wer"),
    ("fr_fr", "fr", "basic_wer"),
    ("de_de", "de", "basic_wer"),
    ("ja_jp", "ja", "char_cer"),
    ("cmn_hans_cn", "zh", "char_cer"),
)


# ---------------------------------------------------------------------------
# 1. Core String Normalization, Edit Distance, LCS & Metric Primitives
# ---------------------------------------------------------------------------


def levenshtein_seq(a: Sequence[Any], b: Sequence[Any]) -> int:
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


def word_lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    prev = [0] * (len(short) + 1)
    for x in long_:
        cur = [0] * (len(short) + 1)
        for j, y in enumerate(short, start=1):
            cur[j] = prev[j - 1] + 1 if x == y else (prev[j] if prev[j] >= cur[j - 1] else cur[j - 1])
        prev = cur
    return prev[-1]


def is_word_subsequence(sub_words: Sequence[str], full_words: Sequence[str]) -> bool:
    it = iter(full_words)
    return all(w in it for w in sub_words)


def norm_space_included_ko(text: str) -> str:
    s = unicodedata.normalize("NFKC", text or "").lower()
    s = re.sub(r"[^0-9a-z가-힣ㄱ-ㅎㅏ-ㅣ\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def norm_space_free_ko(text: str) -> str:
    s = unicodedata.normalize("NFKC", text or "").lower()
    return re.sub(r"[^0-9a-z가-힣ㄱ-ㅎㅏ-ㅣ]", "", s)


def norm_cjk_kana_chars(text: str) -> str:
    s = unicodedata.normalize("NFKC", text or "").lower()
    return re.sub(r"[^0-9a-z가-힣\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]", "", s)


def measure_kocer_errors(ref: str, hyp: str) -> Tuple[int, int, bool]:
    """Returns `(errors, ref_len, used_kocer_pkg)`."""
    if _KOCER_MOD is not None:
        try:
            m = _KOCER_MOD.measure(ref or "", hyp or "")
            if hasattr(m, "errors") and hasattr(m, "ref_len") and m.ref_len > 0:
                return int(m.errors), int(m.ref_len), True
            if isinstance(m, dict) and int(m.get("ref_len", 0)) > 0:
                return int(m["errors"]), int(m["ref_len"]), True
        except Exception:
            pass
    nr = norm_space_free_ko(ref)
    nh = norm_space_free_ko(hyp)
    if not nr:
        return 0, 0, False
    return levenshtein_seq(nr, nh), len(nr), False


def fallback_rich_transcription_postprocess(text: str) -> str:
    """Fallback SenseVoice tag cleaner matching `funasr.utils.postprocess_utils.rich_transcription_postprocess`."""
    try:
        from funasr.utils.postprocess_utils import rich_transcription_postprocess  # type: ignore

        return str(rich_transcription_postprocess(text)).strip()
    except Exception:
        cleaned = _SENSEVOICE_SPECIAL_TAG_RE.sub(" ", text or "")
        return re.sub(r"\s+", " ", cleaned).strip()


# ---------------------------------------------------------------------------
# 2. KsponSpeech `.pcm` + `(A)/(B)` + Gate 6B (481-Clip Human Disfluency) Parser
# ---------------------------------------------------------------------------


def decode_kspon_pcm_bytes(pcm_bytes: bytes) -> np.ndarray:
    """Decodes raw 16kHz 16-bit signed little-endian `.pcm` audio into float32 `[-1, 1]` (trimming any trailing odd byte)."""
    if len(pcm_bytes) % 2 != 0:
        pcm_bytes = pcm_bytes[:-1]
    if not pcm_bytes:
        return np.zeros(1600, dtype=np.float32)
    pcm_i16 = np.frombuffer(pcm_bytes, dtype="<i2")
    return np.clip(pcm_i16.astype(np.float32) / 32768.0, -1.0, 1.0)


def parse_ksponspeech_trn_line(line: str) -> Tuple[str, str]:
    """
    Parses a `KsponSpeech` `.trn` entry (`path.pcm :: raw_trn`) into `(pcm_rel_path, ortho_clean_text)`:
      1) Resolves dual `(orthographic)/(phonetic) -> orthographic`.
      2) Strips non-speech acoustic noise tags (`b/`, `l/`, `o/`, `n/`, `u/`) and `*`.
      3) Strips filler `/` and stutter `+` markers while preserving standard Korean spacing.
    """
    if " :: " not in line:
        raise ValueError(f"Malformed KsponSpeech .trn line: {line!r}")
    pcm_rel, raw = line.split(" :: ", 1)
    s = raw.strip()
    for _ in range(2):
        s = _KSPON_DUAL_RE.sub(r"\1", s)
    s = _KSPON_NOISE_TAG_RE.sub(" ", s)
    s = s.replace("*", "").replace("+", "")
    toks = [_TRAILING_SLASH_WORD_RE.sub(r"\1\2", t) for t in s.split()]
    # Also strip any lingering trailing slash on interjections
    toks = [t[:-1] if (t.endswith("/") and len(t) > 1) else t for t in toks]
    ortho = re.sub(r"\s+", " ", " ".join(toks)).strip()
    return pcm_rel.strip(), ortho


def is_gate6b_disfluency_trn_raw(raw_transcript: str) -> bool:
    """
    Exact human-annotation filter selecting the `N = 481` multi-speaker disfluency
    utterances in `KsponSpeech eval_clean.trn` (`어/`, `음/`, `아/`, `그/`, `뭐/` or `w+`,
    excluding noisy/unintelligible `*`, `u/`, `n/` clips).
    """
    raw = (raw_transcript or "").strip()
    if "*" in raw or "u/" in raw or "n/" in raw:
        return False
    return bool(_GATE6B_RAW_FILTER_RE.search(raw))


def parse_kspon_human_verbatim_and_clean_gt(raw_transcript: str) -> Dict[str, Any]:
    """
    Extracts exact human `verbatim_gt` vs human `clean_gt` from a `KsponSpeech` `.trn`
    transcript with 0% LLM/teacher circularity:
      - `verbatim_gt`: retains human-annotated fillers (`어/`, `음/`, `아/`, `그/`, `뭐/` -> `어`, ...)
        and stutter false-starts (`좀+ 좀` -> `좀 좀`).
      - `clean_gt`: deletes ONLY explicit human-annotated filler tokens (`어/`, `음/`, `아/`, `그/`, `뭐/`)
        and stutter false-start tokens (`w+`), guaranteeing `is_word_subsequence(clean_words, verbatim_words)`.
    """
    s = (raw_transcript or "").strip()
    for _ in range(2):
        s = _KSPON_DUAL_RE.sub(r"\1", s)
    s = _KSPON_NOISE_TAG_RE.sub(" ", s).replace("*", "")

    verbatim_words: List[str] = []
    clean_words: List[str] = []
    filler_tokens: List[str] = []
    stutter_tokens: List[str] = []

    for tok in s.split():
        m_fill = _GATE6B_FILLER_TOK_RE.match(tok)
        if m_fill:
            f_word = m_fill.group(1)
            punc = m_fill.group(2)
            verbatim_words.append(f_word + punc)
            filler_tokens.append(f_word)
            continue

        if "+" in tok:
            base = tok.replace("+", "")
            base = _TRAILING_SLASH_WORD_RE.sub(r"\1\2", base).rstrip("/")
            if base:
                verbatim_words.append(base)
                stutter_tokens.append(norm_space_free_ko(base) or base)
            continue

        c_tok = _TRAILING_SLASH_WORD_RE.sub(r"\1\2", tok)
        if c_tok.endswith("/") and len(c_tok) > 1:
            c_tok = c_tok[:-1]
        if c_tok:
            verbatim_words.append(c_tok)
            clean_words.append(c_tok)

    # Safety fallback if an utterance consisted solely of stuttered words
    if not clean_words and verbatim_words:
        clean_words = [verbatim_words[-1]]

    assert is_word_subsequence(clean_words, verbatim_words), (
        f"Subsequence invariant violated: clean={clean_words} vs verbatim={verbatim_words}"
    )

    return {
        "verbatim_gt": " ".join(verbatim_words).strip(),
        "clean_gt": " ".join(clean_words).strip(),
        "verbatim_words": verbatim_words,
        "clean_words": clean_words,
        "filler_tokens": filler_tokens,
        "stutter_tokens": stutter_tokens,
        "disfluency_count": len(filler_tokens) + len(stutter_tokens),
    }


def extract_gate6b_kspon_disfluency_pairs(
    scripts_zip_path: str = "/data/aihub/123/10.한국어음성/KsponSpeech_scripts.zip",
    trn_member: str = "eval_clean.trn",
) -> List[Dict[str, Any]]:
    """Loads all `481` Gate-6B human-annotated disfluency pairs from `KsponSpeech_scripts.zip`."""
    items: List[Dict[str, Any]] = []
    with zipfile.ZipFile(scripts_zip_path, "r") as zf:
        lines = zf.read(trn_member).decode("utf-8", errors="replace").splitlines()

    for line in lines:
        if " :: " not in line:
            continue
        pcm_rel, raw = line.split(" :: ", 1)
        if not is_gate6b_disfluency_trn_raw(raw):
            continue
        parsed = parse_kspon_human_verbatim_and_clean_gt(raw)
        utt_id = Path(pcm_rel.strip()).stem
        items.append(
            {
                "utt_id": utt_id,
                "pcm_rel_path": pcm_rel.strip(),
                "group_key": f"kspon_eval_clean::{utt_id[:14]}",
                "raw_trn": raw.strip(),
                **parsed,
            }
        )
    return items


def score_gate6b_predictions(
    items: Sequence[Dict[str, Any]],
    verbatim_hyps: Sequence[str],
    clean_hyps: Sequence[str],
) -> Dict[str, Any]:
    """
    Scores Gate 6B across all 4 capability dimensions:
      1) `<|verbatim|>` human filler/stutter preservation rate (%)
      2) `<|clean|>` human filler/stutter removal rate (%)
      3) Content-word CER (`clean_hyp` vs `clean_gt` and `verbatim_hyp` vs `verbatim_gt`) & drift (pp)
      4) 1:1 word-LCS subsequence cleanliness (`LCS(clean_hyp, verbatim_hyp) / len(clean_hyp)`)
    """
    tot_disf = 0
    preserved_in_verb = 0
    removed_in_clean = 0

    verb_ed, verb_len = 0, 0
    cln_ed, cln_len = 0, 0
    tot_clean_hyp_words = 0
    tot_lcs_matched_words = 0

    for item, vh, ch in zip(items, verbatim_hyps, clean_hyps):
        disf_toks = [norm_space_free_ko(x) for x in (item["filler_tokens"] + item["stutter_tokens"]) if norm_space_free_ko(x)]
        content_norm = [norm_space_free_ko(w) for w in item["clean_words"] if norm_space_free_ko(w)]
        vh_words = [norm_space_free_ko(w) for w in norm_space_included_ko(vh).split() if norm_space_free_ko(w)]
        ch_words = [norm_space_free_ko(w) for w in norm_space_included_ko(ch).split() if norm_space_free_ko(w)]

        # Count excess occurrences of disfluency tokens beyond contentoccurrences!
        content_counts: Dict[str, int] = defaultdict(int)
        for cw in content_norm:
            content_counts[cw] += 1
        vh_counts: Dict[str, int] = defaultdict(int)
        for w in vh_words:
            vh_counts[w] += 1
        ch_counts: Dict[str, int] = defaultdict(int)
        for w in ch_words:
            ch_counts[w] += 1

        req_disf_counts: Dict[str, int] = defaultdict(int)
        for dt in disf_toks:
            req_disf_counts[dt] += 1

        for dt, req_c in req_disf_counts.items():
            tot_disf += req_c
            base_c = content_counts.get(dt, 0)
            verb_extra = max(0, vh_counts.get(dt, 0) - base_c)
            cln_extra = max(0, ch_counts.get(dt, 0) - base_c)
            preserved_in_verb += min(req_c, verb_extra)
            removed_in_clean += max(0, req_c - min(req_c, cln_extra))

        ev, lv, _ = measure_kocer_errors(item["verbatim_gt"], vh)
        ec, lc, _ = measure_kocer_errors(item["clean_gt"], ch)
        verb_ed += ev
        verb_len += lv
        cln_ed += ec
        cln_len += lc

        if ch_words:
            tot_clean_hyp_words += len(ch_words)
            tot_lcs_matched_words += word_lcs_length(ch_words, vh_words)

    verb_cer = 100.0 * verb_ed / max(1, verb_len)
    cln_cer = 100.0 * cln_ed / max(1, cln_len)
    return {
        "utterances": len(items),
        "total_annotated_disfluencies": tot_disf,
        "verbatim_filler_preservation_pct": round(100.0 * preserved_in_verb / max(1, tot_disf), 2),
        "clean_filler_removal_pct": round(100.0 * removed_in_clean / max(1, tot_disf), 2),
        "verbatim_cer_pct": round(verb_cer, 3),
        "clean_content_cer_pct": round(cln_cer, 3),
        "content_cer_drift_pp": round(cln_cer - verb_cer, 3),
        "word_lcs_cleanliness_pct": round(100.0 * tot_lcs_matched_words / max(1, tot_clean_hyp_words), 2),
    }


# ---------------------------------------------------------------------------
# 3. Unified Multi-Engine Inference Wrapper (`Cohere V4`, `Whisper`, `Qwen`, `SenseVoiceSmall`)
# ---------------------------------------------------------------------------


@dataclass
class ASRPred:
    text: str
    words: Optional[List[Dict[str, Any]]] = None
    hit_max_tokens: bool = False


_LITERT_WORKER_STATE: Dict[str, Any] = {}


def _postprocess_litert_qwen_text(raw_text: str) -> str:
    txt = raw_text or ""
    if "<asr_text>" in txt:
        txt = txt.split("<asr_text>", 1)[-1]
    for tok in ("<|im_end|>", "<|endoftext|>"):
        if tok in txt:
            txt = txt.split(tok, 1)[0]
    return txt.strip()


def _init_litert_worker(
    litert_path: str,
    thread_count: int,
    cache_root: str,
    litert_backend: str = "cpu",
    shared_cache_dir: str = "",
) -> None:
    import litert_lm  # type: ignore
    from litert_lm import interfaces  # type: ignore

    pid = os.getpid()
    w_cache = shared_cache_dir if shared_cache_dir else os.path.join(cache_root, f"cache_{pid}")
    w_tmp = os.path.join(cache_root, f"tmp_{pid}")
    os.makedirs(w_cache, exist_ok=True)
    os.makedirs(w_tmp, exist_ok=True)
    if str(litert_backend).strip().lower() == "gpu":
        backend = interfaces.GPU()
    else:
        backend = interfaces.CPU(thread_count=int(thread_count))
    audio_backend = interfaces.CPU(thread_count=int(thread_count))
    eng = litert_lm.Engine(
        litert_path,
        backend=backend,
        audio_backend=audio_backend,
        cache_dir=w_cache,
    )
    sampler = interfaces.SamplerConfig(top_k=1, top_p=1.0, temperature=0.0)
    _LITERT_WORKER_STATE["litert_lm"] = litert_lm
    _LITERT_WORKER_STATE["eng"] = eng
    _LITERT_WORKER_STATE["sampler"] = sampler
    _LITERT_WORKER_STATE["tmp_wav"] = os.path.join(w_tmp, "clip_16k_pcm16.wav")


def _litert_transcribe_short_chunk(arr: np.ndarray) -> str:
    litert_lm = _LITERT_WORKER_STATE["litert_lm"]
    eng = _LITERT_WORKER_STATE["eng"]
    sampler = _LITERT_WORKER_STATE["sampler"]
    wav_p = _LITERT_WORKER_STATE["tmp_wav"]

    x = np.asarray(arr, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if len(x) < 1600:
        x = np.pad(x, (0, 1600 - len(x)))
    x = np.clip(x, -1.0, 1.0)
    os.makedirs(os.path.dirname(wav_p), exist_ok=True)
    sf.write(wav_p, x, 16000, subtype="PCM_16")

    # Official card mandate: pass NO custom chat_template, and create/close a fresh conversation per clip.
    conv = eng.create_conversation(sampler_config=sampler)
    try:
        msg = litert_lm.Message.user(litert_lm.Contents.of(litert_lm.Content.AudioFile(wav_p)))
        resp = conv.send_message(msg)
        if isinstance(resp, dict):
            raw_t = "".join(
                p.get("text", "") for p in resp.get("content", []) if isinstance(p, dict)
            )
        else:
            raw_t = str(resp)
        return _postprocess_litert_qwen_text(raw_t)
    except Exception:
        return ""
    finally:
        try:
            conv.close()
        except Exception:
            pass


def _litert_split_long_audio_28s(arr: np.ndarray, sr: int = 16000) -> List[np.ndarray]:
    max_samples = int(28.5 * sr)
    if len(arr) <= max_samples:
        return [arr]
    target_step = int(25.0 * sr)
    search_rad = int(2.5 * sr)
    win = int(0.05 * sr)
    chunks: List[np.ndarray] = []
    cur = 0
    n = len(arr)
    while cur < n:
        if n - cur <= max_samples:
            rem = arr[cur:]
            if len(rem) >= 1600:
                chunks.append(rem)
            break
        center = cur + target_step
        lo = max(cur + int(10.0 * sr), center - search_rad)
        hi = min(cur + max_samples - win, center + search_rad)
        best_cut = center
        if hi > lo + win:
            best_e = float("inf")
            for pos in range(lo, hi, win):
                seg = arr[pos : pos + win]
                e = float(np.mean(seg * seg))
                if e < best_e:
                    best_e = e
                    best_cut = pos + win // 2
        chunks.append(arr[cur:best_cut])
        cur = best_cut
    return chunks if chunks else [arr[:max_samples]]


def _litert_worker_transcribe_wav(arr: np.ndarray) -> str:
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    parts = [_litert_transcribe_short_chunk(seg) for seg in _litert_split_long_audio_28s(x, 16000)]
    return " ".join(p for p in parts if p).strip()


class UnifiedV4EvalWrapper:
    """
    Unified ASR inference wrapper supporting:
      - `cohere`: explicit 6-token prompt IDs (`<|clean|>/<|verbatim|>`, `<|pnc|>/<|nopnc|>`, `<|lang|>`),
        `use_kernels=False`, `suppress_tokens=None` primary, automatic `bs=1` native chunked inference
        for any clip `> 29.5s`, and 10ms `return_alignment_logits=True` word timestamps.
      - `whisper`: HuggingFace Whisper (`ghost613/whisper-large-v3-turbo-korean`, `seastar105/...`, etc.)
      - `qwen`: `Qwen3ASRModel` (`TeamUNIVA/qwen3_asr_1.7b_ko`, `minpeter/koasr-0.6b`, etc.)
      - `sensevoice`: `FunAudioLLM/SenseVoiceSmall` with `rich_transcription_postprocess`.
      - `litert_lm`: `mlboydaisuke/qwen3_asr_1.7b_ko-LiteRT` (`litert-lm-api==0.17.1` INT8 `.litertlm` CPU).
    """

    def __init__(
        self,
        engine: str,
        model_id: str,
        transcript_mode: str = "clean",
        pnc_mode: str = "pnc",
        allow_suppress_tokens: bool = False,
        dtype_override: Optional[torch.dtype] = None,
        litert_workers: int = 0,
        litert_threads: int = 4,
        litert_backend: str = "cpu",
        litert_cache_dir: str = "",
    ):
        self.engine = engine.strip().lower()
        self.model_id = model_id
        self.transcript_mode = transcript_mode
        self.pnc_mode = pnc_mode
        self.allow_suppress_tokens = bool(allow_suppress_tokens)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if dtype_override is not None:
            self.dtype = dtype_override
        elif self.device.type == "cuda":
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        elif os.environ.get("V4_CPU_BF16") == "1":
            self.dtype = torch.bfloat16
        else:
            self.dtype = torch.float32

        if self.engine == "cohere":
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
                model_id, dtype=self.dtype, use_kernels=False
            ).to(self.device)
            self.model.alignment_head.float()
            if not self.allow_suppress_tokens:
                self.model.generation_config.suppress_tokens = None
            self.model.eval()
            dec_start = int(getattr(self.model.config, "decoder_start_token_id", 13764))
            self.prompt_table = v4.build_v4_prompt_token_table(self.processor.tokenizer, decoder_start_token_id=dec_start)
        elif self.engine == "whisper":
            from transformers import GenerationConfig

            self.processor = AutoProcessor.from_pretrained(model_id)
            self.model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=self.dtype).to(self.device)
            if not getattr(self.model.generation_config, "is_multilingual", False) or not getattr(
                self.model.generation_config, "lang_to_id", None
            ):
                base_gen_id = (
                    "openai/whisper-large-v3-turbo"
                    if int(getattr(self.model.config, "num_mel_bins", 80)) == 128
                    else "openai/whisper-medium"
                )
                self.model.generation_config = GenerationConfig.from_pretrained(base_gen_id)
            self.model.config.forced_decoder_ids = None
            self.model.generation_config.forced_decoder_ids = None
            self.model.eval()
        elif self.engine == "qwen":
            from qwen_asr import Qwen3ASRModel  # type: ignore

            self.model = Qwen3ASRModel.from_pretrained(model_id, dtype=self.dtype, device_map=str(self.device))
            self.model.model.eval()
        elif self.engine == "sensevoice":
            from funasr import AutoModel as FunASRAutoModel  # type: ignore

            hub_src = "hf" if "/" in model_id and not model_id.startswith("iic/") else "ms"
            if hub_src == "hf" and not os.path.exists(model_id):
                from huggingface_hub import snapshot_download

                snap_dir = Path(snapshot_download(model_id))
                for req_f in snap_dir.rglob("requirements*.txt"):
                    req_f.unlink(missing_ok=True)
            self.model = FunASRAutoModel(
                model=model_id,
                hub=hub_src,
                trust_remote_code=True,
                device=str(self.device),
                disable_update=True,
            )
            self._tmp_dir = Path(tempfile.mkdtemp(prefix="sensevoice_v4_"))
        elif self.engine == "litert_lm":
            self.device = torch.device("cpu")
            self.dtype = torch.float32
            if os.path.isfile(model_id) and model_id.endswith(".litertlm"):
                litert_file = model_id
            elif os.path.isdir(model_id):
                cands = sorted(Path(model_id).glob("*.litertlm"))
                if not cands:
                    raise FileNotFoundError(f"No *.litertlm file found in directory {model_id}")
                litert_file = str(cands[0])
            else:
                from huggingface_hub import HfApi, hf_hub_download

                files = HfApi().list_repo_files(model_id)
                lt_files = [f for f in files if f.endswith(".litertlm")]
                if not lt_files:
                    raise FileNotFoundError(f"No *.litertlm file found in HF repo {model_id}")
                litert_file = hf_hub_download(model_id, lt_files[0])
            self.litert_path = str(litert_file)
            self.model_size_bytes = os.path.getsize(self.litert_path)
            self.litert_threads = max(1, int(litert_threads))
            self.litert_backend = str(litert_backend).strip().lower()
            self.litert_cache_dir = str(litert_cache_dir).strip()
            if self.litert_backend == "gpu":
                self.litert_workers = 1
            elif int(litert_workers) > 0:
                self.litert_workers = int(litert_workers)
            else:
                self.litert_workers = min(6, max(1, (os.cpu_count() or 4) // self.litert_threads))
            self._tmp_dir = Path(tempfile.mkdtemp(prefix="litert_lm_v4_"))
            self._litert_pool: Optional[ProcessPoolExecutor] = None
            if self.litert_workers == 1:
                _init_litert_worker(
                    self.litert_path,
                    self.litert_threads,
                    str(self._tmp_dir),
                    self.litert_backend,
                    self.litert_cache_dir,
                )
            else:
                self._litert_pool = ProcessPoolExecutor(
                    max_workers=self.litert_workers,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_init_litert_worker,
                    initargs=(
                        self.litert_path,
                        self.litert_threads,
                        str(self._tmp_dir),
                        self.litert_backend,
                        self.litert_cache_dir,
                    ),
                )
            atexit.register(self._cleanup_litert)
            print(
                f"[LiteRT-LM Init] path={self.litert_path} ({self.model_size_bytes/(1024**3):.2f} GiB) | "
                f"workers={self.litert_workers} x threads={self.litert_threads}",
                flush=True,
            )
        else:
            raise ValueError(f"Unsupported engine {self.engine!r}")

    def _cleanup_litert(self) -> None:
        pool = getattr(self, "_litert_pool", None)
        if pool is not None:
            try:
                pool.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            self._litert_pool = None
        td = getattr(self, "_tmp_dir", None)
        if td is not None and Path(td).exists():
            shutil.rmtree(td, ignore_errors=True)

    @torch.inference_mode()
    def _decode_cohere_short_batch(
        self,
        wavs: List[np.ndarray],
        lang: Optional[str],
        transcript_mode: str,
        pnc_mode: str,
        max_new_tokens: int = 224,
        return_timestamps: bool = False,
    ) -> List[ASRPred]:
        fe = self.processor.feature_extractor(
            wavs, sampling_rate=v4.SAMPLE_RATE, return_tensors="pt", padding=True, return_attention_mask=True
        )
        assert all(c is None for _, c in fe.get("audio_chunk_index", []))
        feats = fe["input_features"].to(device=self.device, dtype=self.dtype)
        amask = fe["attention_mask"].to(device=self.device)
        p_ids = v4.build_explicit_6token_prompt(
            self.prompt_table, lang=lang, pnc_mode=pnc_mode, transcript_mode=transcript_mode
        )
        p_tensor = torch.tensor([p_ids] * feats.size(0), dtype=torch.long, device=self.device)
        sup_arg = {} if self.allow_suppress_tokens else {"suppress_tokens": None}

        if return_timestamps:
            out = self.model.generate(
                input_features=feats,
                attention_mask=amask,
                decoder_input_ids=p_tensor,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                return_alignment_logits=True,
                **sup_arg,
            )
            seqs = out.sequences
        else:
            seqs = self.model.generate(
                input_features=feats,
                attention_mask=amask,
                decoder_input_ids=p_tensor,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                **sup_arg,
            )
            out = None

        plen = len(p_ids)
        eos_id = int(self.processor.tokenizer.eos_token_id or 3)
        txts = [t.strip() for t in self.processor.tokenizer.batch_decode(seqs[:, plen:], skip_special_tokens=True)]

        words_per_row: List[Optional[List[Dict[str, Any]]]] = [None] * len(txts)
        if return_timestamps and out is not None and getattr(out, "alignment_logits", None) is not None:
            try:
                aligned = self.processor.align_word_timestamps(
                    txts, out.alignment_logits, amask.cpu(), language=lang or "ko"
                )
                aligned_list = [aligned] if isinstance(aligned, dict) else list(aligned)
                for idx_a, a_res in enumerate(aligned_list):
                    words_per_row[idx_a] = [
                        {"text": c["text"], "start": float(c["timestamp"][0]), "end": float(c["timestamp"][1])}
                        for c in a_res.get("chunks", [])
                    ]
            except Exception:
                pass

        preds: List[ASRPred] = []
        for row_i, txt in enumerate(txts):
            gen_slice = seqs[row_i, plen:].tolist()
            hit_max = eos_id not in gen_slice
            preds.append(ASRPred(text=txt, words=words_per_row[row_i], hit_max_tokens=hit_max))
        return preds

    @torch.inference_mode()
    def _decode_cohere_long_single(
        self,
        wav: np.ndarray,
        lang: Optional[str],
        transcript_mode: str,
        pnc_mode: str,
        max_new_tokens: int = 256,
        return_timestamps: bool = False,
    ) -> ASRPred:
        """Routes long clips `> 29.5s` through `bs=1` native energy-boundary chunked inference."""
        fe = self.processor.feature_extractor(
            [wav], sampling_rate=v4.SAMPLE_RATE, return_tensors="pt", padding=True, return_attention_mask=True
        )
        chunk_idx = fe.get("audio_chunk_index")
        feats = fe["input_features"].to(device=self.device, dtype=self.dtype)
        amask = fe["attention_mask"].to(device=self.device)
        p_ids = v4.build_explicit_6token_prompt(
            self.prompt_table, lang=lang, pnc_mode=pnc_mode, transcript_mode=transcript_mode
        )
        p_tensor = torch.tensor([p_ids] * feats.size(0), dtype=torch.long, device=self.device)
        sup_arg = {} if self.allow_suppress_tokens else {"suppress_tokens": None}

        if return_timestamps:
            out = self.model.generate(
                input_features=feats,
                attention_mask=amask,
                decoder_input_ids=p_tensor,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                return_alignment_logits=True,
                **sup_arg,
            )
            seqs = out.sequences
        else:
            seqs = self.model.generate(
                input_features=feats,
                attention_mask=amask,
                decoder_input_ids=p_tensor,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                **sup_arg,
            )
            out = None

        plen = len(p_ids)
        eos_id = int(self.processor.tokenizer.eos_token_id or 3)
        hit_max = any(eos_id not in row_s.tolist() for row_s in seqs[:, plen:])
        chunk_txts = [t.strip() for t in self.processor.tokenizer.batch_decode(seqs[:, plen:], skip_special_tokens=True)]
        sep = "" if lang in ("ja", "zh") else " "
        joined_txt = (
            self.processor._reassemble_chunk_texts(chunk_txts, chunk_idx, sep)[0]
            if chunk_idx is not None
            else sep.join(t for t in chunk_txts if t)
        )

        words = None
        if return_timestamps and out is not None and getattr(out, "alignment_logits", None) is not None:
            try:
                ts = self.processor.align_word_timestamps(
                    chunk_txts, out.alignment_logits, amask.cpu(), language=lang or "ko", audio_chunk_index=chunk_idx
                )
                res0 = ts[0] if isinstance(ts, list) else ts
                words = [
                    {"text": c["text"], "start": float(c["timestamp"][0]), "end": float(c["timestamp"][1])}
                    for c in res0.get("chunks", [])
                ]
            except Exception:
                pass
        return ASRPred(text=joined_txt.strip(), words=words, hit_max_tokens=hit_max)

    @torch.inference_mode()
    def transcribe(
        self,
        audio: Sequence[Tuple[np.ndarray, int]],
        language: Optional[str] = "ko",
        context: Optional[Any] = None,
        transcript_mode: Optional[str] = None,
        pnc_mode: Optional[str] = None,
        return_timestamps: bool = False,
    ) -> List[ASRPred]:
        if self.engine == "litert_lm":
            max_chunk_bs = max(24, int(getattr(self, "litert_workers", 1)) * 8)
        elif self.engine == "whisper" and "large-v3" in self.model_id.lower() and "turbo" not in self.model_id.lower():
            max_chunk_bs = 12
        else:
            max_chunk_bs = 16
        if len(audio) > max_chunk_bs:
            out_all: List[ASRPred] = []
            for st_i in range(0, len(audio), max_chunk_bs):
                sub_aud = audio[st_i : st_i + max_chunk_bs]
                sub_ctx = (
                    context[st_i : st_i + max_chunk_bs]
                    if isinstance(context, list) and len(context) == len(audio)
                    else context
                )
                out_all.extend(
                    self.transcribe(
                        sub_aud,
                        language=language,
                        context=sub_ctx,
                        transcript_mode=transcript_mode,
                        pnc_mode=pnc_mode,
                        return_timestamps=return_timestamps,
                    )
                )
            return out_all

        tmode = transcript_mode or self.transcript_mode
        pmode = pnc_mode or self.pnc_mode

        norm_lang: Optional[str] = None
        if language is not None:
            l = str(language).strip().lower()
            lang_aliases = {"korean": "ko", "ko_kr": "ko", "english": "en", "en_us": "en", "fr_fr": "fr", "de_de": "de", "ja_jp": "ja", "cmn_hans_cn": "zh"}
            norm_lang = lang_aliases.get(l, l if l else None)

        if self.engine == "cohere":
            results: List[Optional[ASRPred]] = [None] * len(audio)
            short_indices: List[int] = []
            short_wavs: List[np.ndarray] = []
            max_short_samples = int(v4.POST_AUG_MAX_DUR_S * v4.SAMPLE_RATE)

            for idx, (w, _sr) in enumerate(audio):
                arr = np.asarray(w, dtype=np.float32)
                if len(arr) > max_short_samples:
                    results[idx] = self._decode_cohere_long_single(
                        arr, lang=norm_lang, transcript_mode=tmode, pnc_mode=pmode, return_timestamps=return_timestamps
                    )
                else:
                    short_indices.append(idx)
                    short_wavs.append(arr)

            if short_wavs:
                short_preds = self._decode_cohere_short_batch(
                    short_wavs,
                    lang=norm_lang,
                    transcript_mode=tmode,
                    pnc_mode=pmode,
                    return_timestamps=return_timestamps,
                )
                for idx, pred in zip(short_indices, short_preds):
                    results[idx] = pred

            return [p if p is not None else ASRPred(text="") for p in results]

        if self.engine == "sensevoice":
            try:
                from funasr.utils.postprocess_utils import rich_transcription_postprocess as _sv_post  # type: ignore
            except Exception:
                _sv_post = fallback_rich_transcription_postprocess
            sv_lang = norm_lang if norm_lang in ("ko", "en", "ja", "zh") else "auto"
            paths: List[str] = []
            for idx, (w, _sr) in enumerate(audio):
                arr = np.asarray(w, dtype=np.float32)
                p = str(self._tmp_dir / f"sv_{idx}.wav")
                sf.write(p, arr, v4.SAMPLE_RATE, subtype="PCM_16")
                paths.append(p)
            outs = self.model.generate(input=paths, cache={}, language=sv_lang, use_itn=True, batch_size_s=60)
            return [ASRPred(text=fallback_rich_transcription_postprocess(_sv_post(o.get("text", "")))) for o in outs]

        if self.engine == "qwen":
            q_lang_map = {"ko": "Korean", "en": "English", "ja": "Japanese", "zh": "Chinese", "fr": "French", "de": "German"}
            ql = q_lang_map.get(norm_lang or "", None)
            outs = self.model.transcribe(audio=list(audio), language=ql, context=context)
            return [ASRPred(text=getattr(o, "text", str(o)).strip()) for o in outs]

        if self.engine == "litert_lm":
            arrs_lt = [np.asarray(w, dtype=np.float32) for (w, _sr) in audio]
            if self._litert_pool is not None and len(arrs_lt) > 1:
                txts_lt = list(self._litert_pool.map(_litert_worker_transcribe_wav, arrs_lt))
            elif self._litert_pool is not None and len(arrs_lt) == 1:
                txts_lt = [self._litert_pool.submit(_litert_worker_transcribe_wav, arrs_lt[0]).result()]
            else:
                txts_lt = [_litert_worker_transcribe_wav(a) for a in arrs_lt]
            return [ASRPred(text=t) for t in txts_lt]

        # whisper (true fast greedy batched <=30s path + chunked sliding-window >30s path; avoids 6-temp fallback & T4 4D-mask SDPA OOM)
        w_lang_map = {"ko": "korean", "en": "english", "fr": "french", "de": "german", "ja": "japanese", "zh": "chinese"}
        gkw: Dict[str, Any] = {
            "task": "transcribe",
            "max_new_tokens": 224,
            "do_sample": False,
            "temperature": 0.0,
            "return_timestamps": False,
            "condition_on_prev_tokens": False,
        }
        if norm_lang in w_lang_map:
            gkw["language"] = w_lang_map[norm_lang]

        results_w: List[Optional[ASRPred]] = [None] * len(audio)
        short_idx_w: List[int] = []
        short_arr_w: List[np.ndarray] = []
        max_30s = 30 * v4.SAMPLE_RATE

        for idx_w, (w, _sr) in enumerate(audio):
            arr = np.asarray(w, dtype=np.float32)
            if len(arr) < 1600:
                arr = np.pad(arr, (0, 1600 - len(arr)))
            if len(arr) <= max_30s:
                short_idx_w.append(idx_w)
                short_arr_w.append(arr)
            else:
                step = 28 * v4.SAMPLE_RATE
                segs = [arr[s : s + max_30s] for s in range(0, max(1, len(arr)), step) if len(arr[s : s + max_30s]) >= 1600]
                if not segs:
                    segs = [np.pad(arr, (0, max(0, 1600 - len(arr))))]
                txts: List[str] = []
                for s_st in range(0, len(segs), max_chunk_bs):
                    sub_segs = segs[s_st : s_st + max_chunk_bs]
                    fe = self.processor.feature_extractor(
                        sub_segs, sampling_rate=v4.SAMPLE_RATE, return_tensors="pt", truncation=True, padding="max_length"
                    )
                    feats = fe["input_features"].to(self.device, dtype=self.dtype)
                    gen = self.model.generate(feats, **gkw)
                    txts.extend(t.strip() for t in self.processor.batch_decode(gen, skip_special_tokens=True) if t.strip())
                results_w[idx_w] = ASRPred(text=" ".join(txts).strip())

        if short_arr_w:
            fe_s = self.processor.feature_extractor(
                short_arr_w,
                sampling_rate=v4.SAMPLE_RATE,
                return_tensors="pt",
                truncation=True,
                padding="max_length",
            )
            feats_s = fe_s["input_features"].to(self.device, dtype=self.dtype)
            gen_s = self.model.generate(feats_s, **gkw)
            txts_s = [t.strip() for t in self.processor.batch_decode(gen_s, skip_special_tokens=True)]
            for idx_w, t_s in zip(short_idx_w, txts_s):
                results_w[idx_w] = ASRPred(text=t_s)

        return [p if p is not None else ASRPred(text="") for p in results_w]


# ---------------------------------------------------------------------------
# 4. Benchmark Suites (ESB, KsponSpeech, Gate 6B, Korean Core, FLEURS-6, Custom Gates)
# ---------------------------------------------------------------------------


def dump_utterance_records_jsonl(out_dir: Path, slug: str, records: Sequence[Dict[str, Any]]) -> Path:
    p = out_dir / "utterances" / f"{slug}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return p


def run_esb_50clip_fp16_bf16_parity_check(
    model_id: str,
    sample_wavs: Sequence[np.ndarray],
    sample_refs: Sequence[str],
    chunk_bs: int = 8,
) -> Dict[str, Any]:
    """50-clip `fp16` vs `bf16` parity check before T4 offload (sequential load + chunked batching for 2.0B on 15GB T4)."""
    n = min(50, len(sample_wavs))
    if n == 0 or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        return {"checked_clips": 0, "skipped_reason": "cuda_bf16_not_active_on_host"}

    aud = [(sample_wavs[i], v4.SAMPLE_RATE) for i in range(n)]

    torch.cuda.empty_cache()
    w_bf16 = UnifiedV4EvalWrapper("cohere", model_id, dtype_override=torch.bfloat16)
    hyps_bf: List[str] = []
    for st in range(0, n, chunk_bs):
        hyps_bf.extend(p.text for p in w_bf16.transcribe(aud[st : st + chunk_bs], language="en"))
    del w_bf16
    torch.cuda.empty_cache()

    w_fp16 = UnifiedV4EvalWrapper("cohere", model_id, dtype_override=torch.float16)
    hyps_fp: List[str] = []
    for st in range(0, n, chunk_bs):
        hyps_fp.extend(p.text for p in w_fp16.transcribe(aud[st : st + chunk_bs], language="en"))
    del w_fp16
    torch.cuda.empty_cache()

    ed_bf, ed_fp, tot_w, exact_same = 0, 0, 0, 0
    for ref, hbf, hfp in zip(sample_refs[:n], hyps_bf, hyps_fp):
        rw = _EN_NORM(ref).split()
        bw = _EN_NORM(hbf).split()
        fw = _EN_NORM(hfp).split()
        if bw == fw:
            exact_same += 1
        ed_bf += levenshtein_seq(rw, bw)
        ed_fp += levenshtein_seq(rw, fw)
        tot_w += len(rw)

    wer_bf = 100.0 * ed_bf / max(1, tot_w)
    wer_fp = 100.0 * ed_fp / max(1, tot_w)

    return {
        "checked_clips": n,
        "bf16_wer_pct": round(wer_bf, 3),
        "fp16_wer_pct": round(wer_fp, 3),
        "abs_wer_delta_pp": round(abs(wer_fp - wer_bf), 3),
        "exact_normalized_match_pct": round(100.0 * exact_same / max(1, n), 2),
        "t4_fp16_parity_pass": abs(wer_fp - wer_bf) <= 0.25,
    }


def _list_esb_parquet_files(ds_name: str, split_name: str) -> Tuple[str, List[str]]:
    """
    Resolves exact ungated Hugging Face Hub parquet shard filenames for the 7 Open ASR
    Leaderboard (`ESB`) benchmarks:
      - `tedlium`: `sanchit-gandhi/tedlium-data` (`data/test-*.parquet`)
      - other 6 (`librispeech`, `ami`, `earnings22`, `spgispeech`, `voxpopuli`, `gigaspeech`):
        `hf-audio/esb-datasets-test-only-sorted` (`{ds_name}/{split_name}-*.parquet`)
    """
    from huggingface_hub import HfApi

    api = HfApi()
    if ds_name == "tedlium":
        repo_id = "sanchit-gandhi/tedlium-data"
        info = api.dataset_info(repo_id)
        files = sorted(
            f.rfilename
            for f in info.siblings
            if f.rfilename.startswith("data/test-") and f.rfilename.endswith(".parquet")
        )
    else:
        repo_id = "hf-audio/esb-datasets-test-only-sorted"
        info = api.dataset_info(repo_id)
        prefix = f"{ds_name}/{split_name}-"
        files = sorted(
            f.rfilename
            for f in info.siblings
            if f.rfilename.startswith(prefix) and f.rfilename.endswith(".parquet")
        )
    if not files:
        raise FileNotFoundError(f"No parquet shards found on {repo_id} for {ds_name}/{split_name}!")
    return repo_id, files


def eval_suite_esb(
    wrapper: UnifiedV4EvalWrapper,
    out_dir: Path,
    batch_size: int = 24,
    datasets_filter: Optional[Sequence[str]] = None,
    limit: int = 0,
    run_fp16_parity: bool = True,
    esb_shard_idx: int = 0,
    esb_num_shards: int = 1,
) -> Dict[str, Any]:
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    wanted = set(datasets_filter) if datasets_filter else {d for d, _ in ESB_7_DATASETS}
    summary: Dict[str, Any] = {"datasets": {}}
    parity_wavs: List[np.ndarray] = []
    parity_refs: List[str] = []

    for ds_name, splits in ESB_7_DATASETS:
        if ds_name not in wanted:
            continue
        for sp in splits:
            tag = f"{ds_name}_{sp.replace('.', '_')}"
            repo_id, pq_files = _list_esb_parquet_files(ds_name, sp)

            tot_ed, tot_words, long_routed = 0, 0, 0
            utt_records: List[Dict[str, Any]] = []
            seen_rows = 0
            global_valid_idx = 0

            for rel_pq in pq_files:
                if limit > 0 and seen_rows >= limit:
                    break
                local_pq = hf_hub_download(repo_id, rel_pq, repo_type="dataset")
                pf = pq.ParquetFile(local_pq)
                for rb in pf.iter_batches(batch_size=batch_size * max(1, esb_num_shards)):
                    if limit > 0 and seen_rows >= limit:
                        break
                    rows = rb.to_pylist()
                    auds: List[Tuple[np.ndarray, int]] = []
                    refs: List[str] = []
                    ids: List[str] = []
                    spks: List[str] = []

                    for k_idx, row in enumerate(rows):
                        if limit > 0 and seen_rows >= limit:
                            break
                        ref_raw = str(row.get("text") or "").strip()
                        if not ref_raw or ref_raw.lower() == "ignore_time_segment_in_scoring":
                            continue
                        a_obj = row.get("audio")
                        ab = a_obj.get("bytes") if isinstance(a_obj, dict) else None
                        if not ab:
                            continue
                        cur_v_idx = global_valid_idx
                        global_valid_idx += 1
                        if esb_num_shards > 1 and (cur_v_idx % esb_num_shards) != esb_shard_idx:
                            continue
                        arr, sr = sf.read(io.BytesIO(ab), dtype="float32", always_2d=False)
                        if arr.ndim > 1:
                            arr = arr.mean(axis=1)
                        if int(sr) != v4.SAMPLE_RATE:
                            from scipy.signal import resample_poly

                            g = math.gcd(v4.SAMPLE_RATE, int(sr))
                            arr = resample_poly(arr, v4.SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
                        if len(arr) > int(v4.POST_AUG_MAX_DUR_S * v4.SAMPLE_RATE):
                            long_routed += 1

                        uid = str(row.get("id") or f"{tag}_{cur_v_idx}")
                        spk = str(row.get("speaker_id") or uid.split("-")[0] or uid)
                        auds.append((arr, v4.SAMPLE_RATE))
                        refs.append(ref_raw)
                        ids.append(uid)
                        spks.append(spk)
                        seen_rows += 1

                    if not auds:
                        continue

                    if run_fp16_parity and len(parity_wavs) < 50:
                        for (w_a, _), r_t in zip(auds, refs):
                            if len(parity_wavs) < 50:
                                parity_wavs.append(w_a)
                                parity_refs.append(str(r_t))

                    preds = wrapper.transcribe(auds, language="en")
                    for uid, spk, ref, pred in zip(ids, spks, refs, preds):
                        rw = _EN_NORM(str(ref)).split()
                        hw = _EN_NORM(pred.text).split()
                        if not rw:
                            continue
                        ed = levenshtein_seq(rw, hw)
                        tot_ed += ed
                        tot_words += len(rw)
                        utt_records.append(
                            {
                                "utt_id": str(uid),
                                "suite": "esb",
                                "benchmark": tag,
                                "group_key": f"{tag}::{spk}",
                                "ref": str(ref),
                                "hyp": pred.text,
                                "errors": float(ed),
                                "ref_units": float(len(rw)),
                                "metric_type": "en_wer",
                            }
                        )

                # Free temporary huge parquet shards on constrained /tmp disks (e.g. Kaggle Gigaspeech)
                if os.environ.get("V4_PURGE_ESB_SHARD_AFTER_READ") == "1":
                    try:
                        os.unlink(os.path.realpath(local_pq))
                        if os.path.islink(local_pq):
                            os.unlink(local_pq)
                    except Exception:
                        pass

            wer_pct = round(100.0 * tot_ed / max(1, tot_words), 3)
            dump_utterance_records_jsonl(out_dir, f"esb_{tag}", utt_records)
            summary["datasets"][tag] = {
                "utterances": len(utt_records),
                "wer_pct": wer_pct,
                "long_over_29_5s_bs1_chunked": long_routed,
            }

    if run_fp16_parity and wrapper.engine == "cohere" and parity_wavs:
        orig_dev = wrapper.device
        if orig_dev.type == "cuda":
            wrapper.model.to("cpu")
            torch.cuda.empty_cache()
        try:
            summary["fp16_vs_bf16_50clip_parity"] = run_esb_50clip_fp16_bf16_parity_check(
                wrapper.model_id, parity_wavs, parity_refs
            )
        finally:
            if orig_dev.type == "cuda":
                wrapper.model.to(orig_dev)
    if summary["datasets"]:
        summary["macro_avg_wer_pct"] = round(
            float(np.mean([v["wer_pct"] for v in summary["datasets"].values()])), 3
        )
    return summary


def eval_suite_ksponspeech(
    wrapper: UnifiedV4EvalWrapper,
    out_dir: Path,
    eval_zip_path: str = "/data/aihub/123/10.한국어음성/KsponSpeech_eval.zip",
    scripts_zip_path: str = "/data/aihub/123/10.한국어음성/KsponSpeech_scripts.zip",
    batch_size: int = 24,
    limit: int = 0,
    kspon_shard_idx: int = 0,
    kspon_num_shards: int = 1,
) -> Dict[str, Any]:
    """
    Zero-Shot `KsponSpeech` `eval_clean` (3,000) & `eval_other` (3,000) evaluator
    reporting ALL 3 metrics: space-included CER, space-free CER, and `kocer`.
    """
    res: Dict[str, Any] = {"zero_shot_aihub_train_overlap": 0, "splits": {}}
    with zipfile.ZipFile(scripts_zip_path, "r") as szf, zipfile.ZipFile(eval_zip_path, "r") as azf:
        audio_names = set(azf.namelist())
        for split_name, trn_name in (("eval_clean", "eval_clean.trn"), ("eval_other", "eval_other.trn")):
            lines = szf.read(trn_name).decode("utf-8", errors="replace").splitlines()
            if limit > 0:
                lines = lines[:limit]

            entries: List[Tuple[str, str]] = []
            for ln in lines:
                if " :: " not in ln:
                    continue
                pcm_rel, ortho = parse_ksponspeech_trn_line(ln)
                cand_member = pcm_rel if pcm_rel in audio_names else pcm_rel.split("/", 1)[-1]
                if cand_member in audio_names and ortho:
                    entries.append((cand_member, ortho))
            if kspon_num_shards > 1:
                entries = [e for idx_e, e in enumerate(entries) if (idx_e % kspon_num_shards) == kspon_shard_idx]

            sp_ed, sp_len = 0, 0
            ns_ed, ns_len = 0, 0
            kc_ed, kc_len = 0, 0
            cjk_leaks = 0
            utt_records: List[Dict[str, Any]] = []

            for st in range(0, len(entries), batch_size):
                batch = entries[st : st + batch_size]
                auds = [(decode_kspon_pcm_bytes(azf.read(m_name)), v4.SAMPLE_RATE) for m_name, _ in batch]
                preds = wrapper.transcribe(auds, language="ko")
                for (m_name, ref), pred in zip(batch, preds):
                    uid = Path(m_name).stem
                    hyp = pred.text
                    if _PURE_HANZI_RE.search(hyp):
                        cjk_leaks += 1

                    r_sp, h_sp = norm_space_included_ko(ref), norm_space_included_ko(hyp)
                    if r_sp:
                        sp_ed += levenshtein_seq(r_sp, h_sp)
                        sp_len += len(r_sp)

                    r_ns, h_ns = norm_space_free_ko(ref), norm_space_free_ko(hyp)
                    if r_ns:
                        ns_ed += levenshtein_seq(r_ns, h_ns)
                        ns_len += len(r_ns)

                    ek, lk, _ = measure_kocer_errors(ref, hyp)
                    kc_ed += ek
                    kc_len += lk

                    utt_records.append(
                        {
                            "utt_id": uid,
                            "suite": "ksponspeech",
                            "benchmark": f"ksponspeech_{split_name}",
                            "group_key": f"kspon_{split_name}::{uid[:14]}",
                            "ref": ref,
                            "hyp": hyp,
                            "errors": float(ek),
                            "ref_units": float(lk),
                            "metric_type": "kocer",
                        }
                    )

            dump_utterance_records_jsonl(out_dir, f"ksponspeech_{split_name}", utt_records)
            res["splits"][split_name] = {
                "utterances": len(utt_records),
                "cer_space_included_pct": round(100.0 * sp_ed / max(1, sp_len), 3),
                "cer_space_free_pct": round(100.0 * ns_ed / max(1, ns_len), 3),
                "kocer_pct": round(100.0 * kc_ed / max(1, kc_len), 3),
                "cjk_leaks": cjk_leaks,
            }
    return res


def eval_suite_gate6b_kspon_disfluency(
    wrapper: UnifiedV4EvalWrapper,
    out_dir: Path,
    eval_zip_path: str = "/data/aihub/123/10.한국어음성/KsponSpeech_eval.zip",
    scripts_zip_path: str = "/data/aihub/123/10.한국어음성/KsponSpeech_scripts.zip",
    batch_size: int = 24,
    limit: int = 0,
) -> Dict[str, Any]:
    """
    Gate 6B: 481-clip human-annotated multi-speaker Clean vs Verbatim benchmark
    extracted from `KsponSpeech eval_clean.trn` (0% LLM/teacher circularity).
    """
    items = extract_gate6b_kspon_disfluency_pairs(scripts_zip_path=scripts_zip_path)
    if limit > 0:
        items = items[:limit]

    verbatim_hyps: List[str] = []
    clean_hyps: List[str] = []
    valid_items: List[Dict[str, Any]] = []

    with zipfile.ZipFile(eval_zip_path, "r") as azf:
        audio_names = set(azf.namelist())
        for st in range(0, len(items), batch_size):
            batch = items[st : st + batch_size]
            auds: List[Tuple[np.ndarray, int]] = []
            sub_items: List[Dict[str, Any]] = []
            for it in batch:
                rel = it["pcm_rel_path"]
                m_name = rel if rel in audio_names else rel.split("/", 1)[-1]
                if m_name not in audio_names:
                    continue
                auds.append((decode_kspon_pcm_bytes(azf.read(m_name)), v4.SAMPLE_RATE))
                sub_items.append(it)
            if not auds:
                continue

            pv = wrapper.transcribe(auds, language="ko", transcript_mode="verbatim", pnc_mode="pnc")
            pc = (
                wrapper.transcribe(auds, language="ko", transcript_mode="clean", pnc_mode="pnc")
                if getattr(wrapper, "engine", "cohere") == "cohere"
                else pv
            )
            verbatim_hyps.extend(p.text for p in pv)
            clean_hyps.extend(p.text for p in pc)
            valid_items.extend(sub_items)

    metrics = score_gate6b_predictions(valid_items, verbatim_hyps, clean_hyps)
    utt_records: List[Dict[str, Any]] = []
    for it, vh, ch in zip(valid_items, verbatim_hyps, clean_hyps):
        ec, lc, _ = measure_kocer_errors(it["clean_gt"], ch)
        utt_records.append(
            {
                "utt_id": it["utt_id"],
                "suite": "gate6b_kspon_disfluency",
                "benchmark": "gate6b_clean",
                "group_key": it["group_key"],
                "ref": it["clean_gt"],
                "verbatim_ref": it["verbatim_gt"],
                "hyp": ch,
                "verbatim_hyp": vh,
                "errors": float(ec),
                "ref_units": float(lc),
                "metric_type": "kocer",
            }
        )
    dump_utterance_records_jsonl(out_dir, "gate6b_kspon_disfluency", utt_records)
    return metrics


def compute_hike_ko_en_token_cer_breakdown(refs: Sequence[str], hyps: Sequence[str]) -> Dict[str, float]:
    """Explicit Korean-script vs English-Latin-script character CER breakdown on `thetaone-ai/HiKE`."""
    ko_ed, ko_len = 0, 0
    en_ed, en_len = 0, 0
    for r, h in zip(refs, hyps):
        r_ko = "".join(_KO_SYLLABLE_WORD_RE.findall(r or ""))
        h_ko = "".join(_KO_SYLLABLE_WORD_RE.findall(h or ""))
        if r_ko:
            ko_ed += levenshtein_seq(r_ko, h_ko)
            ko_len += len(r_ko)

        r_en = "".join(w.lower() for w in _LATIN_WORD_RE.findall(r or ""))
        h_en = "".join(w.lower() for w in _LATIN_WORD_RE.findall(h or ""))
        if r_en:
            en_ed += levenshtein_seq(r_en, h_en)
            en_len += len(r_en)

    return {
        "korean_span_cer_pct": round(100.0 * ko_ed / max(1, ko_len), 3),
        "english_span_cer_pct": round(100.0 * en_ed / max(1, en_len), 3),
        "korean_ref_chars": ko_len,
        "english_ref_chars": en_len,
    }


def eval_suite_korean_core(
    wrapper: UnifiedV4EvalWrapper,
    out_dir: Path,
    audio_root: str = "/data/koasr_vnext",
    teamuniva_dir: str = "/data/koasr_vnext/hf_cache/eval_holdout/teamuniva",
    hike_dir: str = "/data/koasr_vnext/hf_cache/eval_holdout/hike",
    svq_1084_manifest: str = "/data/koasr_vnext/manifests/eval_svq_holdout.jsonl",
    svq_6520_manifest: str = "",
    batch_size: int = 24,
    allow_skip_missing: bool = False,
) -> Dict[str, Any]:
    import pyarrow.parquet as pq

    summary: Dict[str, Any] = {}

    def _eval_parquets(pdir: str, tag: str, do_8k: bool) -> Dict[str, Any]:
        root = Path(pdir)
        pfiles = sorted(root.rglob("*.parquet")) if root.exists() else []
        if not pfiles:
            if allow_skip_missing:
                return {"skipped": f"no_parquets_in_{pdir}"}
            raise FileNotFoundError(f"FATAL V4 zero-missing-cell violation: no parquet files found in {pdir} for {tag}!")
        refs, hyps16, hyps8 = [], [], []
        rec16: List[Dict[str, Any]] = []
        for pf in pfiles:
            sub_name = pf.parent.name if pf.parent != root and pf.parent.name != "data" else pf.stem
            rows = pq.read_table(pf).to_pylist()
            for st in range(0, len(rows), batch_size):
                b = rows[st : st + batch_size]
                aud16, aud8, kept = [], [], []
                for idx_r, r in enumerate(b):
                    ab = r.get("audio", {}).get("bytes") if isinstance(r.get("audio"), dict) else None
                    if not ab:
                        continue
                    wav, sr = sf.read(io.BytesIO(ab), dtype="float32", always_2d=False)
                    if wav.ndim > 1:
                        wav = wav.mean(axis=1)
                    if sr != v4.SAMPLE_RATE:
                        from scipy.signal import resample_poly

                        g = math.gcd(v4.SAMPLE_RATE, sr)
                        wav = resample_poly(wav, v4.SAMPLE_RATE // g, sr // g).astype(np.float32)
                    aud16.append((wav, v4.SAMPLE_RATE))
                    if do_8k:
                        aud8.append((v4.sim_8khz_eval_exact(wav), v4.SAMPLE_RATE))
                    kept.append((f"{sub_name}_{st+idx_r}", sub_name, r))
                if not aud16:
                    continue
                p16 = wrapper.transcribe(aud16, language="ko")
                p8 = wrapper.transcribe(aud8, language="ko") if do_8k else p16
                for (uid, grp, r), o16, o8 in zip(kept, p16, p8):
                    ref = str(r.get("text") or r.get("text_itn") or "").strip()
                    if not ref:
                        continue
                    refs.append(ref)
                    hyps16.append(o16.text)
                    if do_8k:
                        hyps8.append(o8.text)
                    ek, lk, _ = measure_kocer_errors(ref, o16.text)
                    spk = str(r.get("speaker_id") or r.get("client_id") or grp)
                    rec16.append(
                        {
                            "utt_id": uid,
                            "suite": "korean_core",
                            "benchmark": tag,
                            "group_key": f"{tag}::{spk}",
                            "ref": ref,
                            "hyp": o16.text,
                            "errors": float(ek),
                            "ref_units": float(lk),
                            "metric_type": "kocer",
                        }
                    )

        dump_utterance_records_jsonl(out_dir, tag, rec16)
        raw_ed = sum(levenshtein_seq(norm_space_free_ko(r), norm_space_free_ko(h)) for r, h in zip(refs, hyps16))
        raw_ln = max(1, sum(len(norm_space_free_ko(r)) for r in refs))
        out_m: Dict[str, Any] = {
            "clips": len(rec16),
            "cer_16k_pct": round(100.0 * raw_ed / raw_ln, 3),
            "kocer_16k_pct": round(100.0 * sum(x["errors"] for x in rec16) / max(1.0, sum(x["ref_units"] for x in rec16)), 3),
            "cjk_leaks_16k": sum(1 for h in hyps16 if _PURE_HANZI_RE.search(h)),
        }
        if do_8k and hyps8:
            ed8 = sum(levenshtein_seq(norm_space_free_ko(r), norm_space_free_ko(h)) for r, h in zip(refs, hyps8))
            kc8 = [measure_kocer_errors(r, h) for r, h in zip(refs, hyps8)]
            out_m["cer_8k_pct"] = round(100.0 * ed8 / raw_ln, 3)
            out_m["kocer_8k_pct"] = round(100.0 * sum(e for e, _, _ in kc8) / max(1, sum(l for _, l, _ in kc8)), 3)
        if tag == "hike":
            out_m["ko_vs_en_breakdown"] = compute_hike_ko_en_token_cer_breakdown(refs, hyps16)
        return out_m

    summary["teamuniva_16k_8k"] = _eval_parquets(teamuniva_dir, "teamuniva_16k", do_8k=True)
    summary["hike_codeswitch"] = _eval_parquets(hike_dir, "hike", do_8k=False)

    # Zero-Shot Google SVQ (`SVQ-1084` subset + full `SVQ-6520` 4-environment benchmark)
    def _eval_svq_jsonl(mpath: str, slug: str) -> Dict[str, Any]:
        if not mpath or not os.path.exists(mpath):
            return {"skipped": f"manifest_not_found:{mpath}"}
        rows = [json.loads(l) for l in Path(mpath).read_text(encoding="utf-8").splitlines() if l.strip()]
        by_env: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        recs: List[Dict[str, Any]] = []
        cjk_leaks = 0
        for st in range(0, len(rows), batch_size):
            b = rows[st : st + batch_size]
            auds, kept = [], []
            for r in b:
                ap = v4.resolve_path(r, audio_root)
                ref = str(r.get("text") or r.get("human_gt_text") or "").strip()
                if ap and os.path.exists(ap) and ref:
                    auds.append((v4.load_audio_16k(ap, max_raw_s=v4.POST_AUG_MAX_DUR_S, allow_up_to_post_aug_s=True), v4.SAMPLE_RATE))
                    kept.append((r, ref))
            if not auds:
                continue
            preds = wrapper.transcribe(auds, language="ko")
            for (r, ref), pred in zip(kept, preds):
                nr, nh = norm_space_free_ko(ref), norm_space_free_ko(pred.text)
                if not nr:
                    continue
                if _PURE_HANZI_RE.search(pred.text):
                    cjk_leaks += 1
                ed = levenshtein_seq(nr, nh)
                env = str(r.get("source") or r.get("environment") or "svq")
                by_env[env].append((ed, len(nr)))
                spk = str(r.get("speaker_id") or r.get("group_key") or r.get("id"))
                recs.append(
                    {
                        "utt_id": str(r.get("id")),
                        "suite": "korean_core",
                        "benchmark": slug,
                        "group_key": f"{slug}::{spk}",
                        "ref": ref,
                        "hyp": pred.text,
                        "errors": float(ed),
                        "ref_units": float(len(nr)),
                        "metric_type": "cer",
                    }
                )
        dump_utterance_records_jsonl(out_dir, slug, recs)
        return {
            "zero_shot_v4_train_overlap": 0,
            "v3_comparison_note": "V4 excludes 100% of Google SVQ from Train/Dev (true zero-shot); V3 SVQ-1084 shared 28/28 speakers and 787/788 prompts with V3 Train.",
            "clips": len(recs),
            "cer_pct": round(100.0 * sum(x["errors"] for x in recs) / max(1.0, sum(x["ref_units"] for x in recs)), 3),
            "cjk_leaks": cjk_leaks,
            "by_environment_cer_pct": {
                env: round(100.0 * sum(e for e, _ in pairs) / max(1, sum(l for _, l in pairs)), 3)
                for env, pairs in sorted(by_env.items())
            },
        }

    summary["zero_shot_svq_1084"] = _eval_svq_jsonl(svq_1084_manifest, "svq_1084")
    # Build full official SVQ-6520 from `tier3_anchors_raw.jsonl` (all 6,520 ko_kr clips across 4 noise conditions)
    eff_6520 = svq_6520_manifest
    if not eff_6520 or not os.path.exists(eff_6520):
        tier3_raw = Path(audio_root) / "manifests" / "tier3_anchors_raw.jsonl"
        if not tier3_raw.exists():
            raise FileNotFoundError(f"FATAL: Missing {tier3_raw} needed for official SVQ-6520 zero-shot evaluation!")
        auto_6520 = out_dir / "auto_svq_6520_combined.jsonl"
        if not auto_6520.exists():
            seen_ids = set()
            combined = []
            for ln in tier3_raw.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if str(r.get("source") or "").startswith("google_svq"):
                    rid = str(r.get("id"))
                    if rid not in seen_ids:
                        seen_ids.add(rid)
                        combined.append(r)
            assert len(combined) == 6520, f"Expected exact 6,520 official SVQ clips, got {len(combined)}!"
            auto_6520.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in combined) + "\n", encoding="utf-8")
        else:
            existing_cnt = sum(1 for ln in auto_6520.read_text(encoding="utf-8").splitlines() if ln.strip())
            assert existing_cnt == 6520, f"Cached {auto_6520} has {existing_cnt} rows instead of exact 6,520!"
        eff_6520 = str(auto_6520)
    summary["zero_shot_svq_6520_full_4env"] = _eval_svq_jsonl(eff_6520, "svq_6520")
    return summary


def _load_fleurs_test_rows_fallback(fleurs_cfg: str, limit: int = 0) -> List[Dict[str, Any]]:
    """Direct `hf_hub_download` tar+tsv loader for `google/fleurs` when `datasets >= 4.0` disables `trust_remote_code`."""
    import csv
    import tarfile
    from huggingface_hub import hf_hub_download

    tsv_p = hf_hub_download("google/fleurs", f"data/{fleurs_cfg}/test.tsv", repo_type="dataset")
    tar_p = hf_hub_download("google/fleurs", f"data/{fleurs_cfg}/audio/test.tar.gz", repo_type="dataset")
    meta_by_fname: Dict[str, Tuple[str, str]] = {}
    with open(tsv_p, "r", encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) >= 3:
                ref_col = row[3].strip() if (len(row) >= 4 and row[3].strip()) else row[2].strip()
                meta_by_fname[os.path.basename(row[1].strip())] = (str(row[0]).strip(), str(ref_col))
    items: List[Dict[str, Any]] = []
    with tarfile.open(tar_p, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            bn = os.path.basename(m.name)
            if bn in meta_by_fname:
                uid, ref_txt = meta_by_fname[bn]
                raw_b = tf.extractfile(m).read()  # type: ignore[union-attr]
                wav, sr = sf.read(io.BytesIO(raw_b), dtype="float32", always_2d=False)
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                items.append({"id": f"{uid}_{bn}", "audio": {"array": wav, "sampling_rate": sr}, "transcription": ref_txt})
                if limit > 0 and len(items) >= limit:
                    break
    return items


def eval_suite_fleurs_6lang(
    wrapper: UnifiedV4EvalWrapper,
    out_dir: Path,
    batch_size: int = 24,
    limit: int = 0,
    langs_filter: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"suppress_tokens_mode": "None_primary", "languages": {}}
    filt = {x.strip().lower() for x in langs_filter if x.strip()} if langs_filter else None
    for fleurs_cfg, lang_tag, metric_kind in FLEURS_6_LANGS:
        if filt and fleurs_cfg.lower() not in filt and lang_tag.lower() not in filt:
            continue
        rows_list: Optional[List[Dict[str, Any]]] = None
        try:
            from datasets import load_dataset  # type: ignore

            ds = load_dataset("google/fleurs", fleurs_cfg, split="test", trust_remote_code=True)
            if limit > 0:
                ds = ds.select(range(min(limit, len(ds))))
        except Exception:
            ds = None
            rows_list = _load_fleurs_test_rows_fallback(fleurs_cfg, limit=limit)

        tot_ed, tot_u = 0, 0
        recs: List[Dict[str, Any]] = []
        n_total = len(rows_list) if rows_list is not None else len(ds)  # type: ignore[arg-type]
        for st in range(0, n_total, batch_size):
            end_i = min(n_total, st + batch_size)
            if rows_list is not None:
                chunk_r = rows_list[st:end_i]
                auds = [(np.asarray(x["audio"]["array"], dtype=np.float32), int(x["audio"]["sampling_rate"])) for x in chunk_r]
                refs = [x["transcription"] for x in chunk_r]
                ids = [x["id"] for x in chunk_r]
            else:
                sub = ds[st:end_i]  # type: ignore[index]
                auds = [(np.asarray(a["array"], dtype=np.float32), int(a["sampling_rate"])) for a in sub["audio"]]
                refs = sub["transcription"]
                ids = sub["id"]
            preds = wrapper.transcribe(auds, language=lang_tag)
            for uid, ref, pred in zip(ids, refs, preds):
                r_str = str(ref)
                h_str = pred.text
                if metric_kind == "kocer":
                    ed, ln, _ = measure_kocer_errors(r_str, h_str)
                elif metric_kind == "en_wer":
                    rw, hw = _EN_NORM(r_str).split(), _EN_NORM(h_str).split()
                    ed, ln = levenshtein_seq(rw, hw), len(rw)
                elif metric_kind == "basic_wer":
                    rw, hw = _BASIC_MULTILINGUAL_NORM(r_str).split(), _BASIC_MULTILINGUAL_NORM(h_str).split()
                    ed, ln = levenshtein_seq(rw, hw), len(rw)
                else:
                    rc, hc = norm_cjk_kana_chars(r_str), norm_cjk_kana_chars(h_str)
                    ed, ln = levenshtein_seq(rc, hc), len(rc)
                if ln == 0:
                    continue
                tot_ed += ed
                tot_u += ln
                recs.append(
                    {
                        "utt_id": f"{fleurs_cfg}_{uid}",
                        "suite": "fleurs_6lang",
                        "benchmark": f"fleurs_{fleurs_cfg}",
                        "group_key": f"fleurs_{fleurs_cfg}::{uid}",
                        "ref": r_str,
                        "hyp": h_str,
                        "errors": float(ed),
                        "ref_units": float(ln),
                        "metric_type": metric_kind,
                    }
                )
        dump_utterance_records_jsonl(out_dir, f"fleurs_{fleurs_cfg}", recs)
        summary["languages"][fleurs_cfg] = {
            "utterances": len(recs),
            "metric": metric_kind,
            "error_rate_pct": round(100.0 * tot_ed / max(1, tot_u), 3),
        }
    return summary


def reconcile_airpods_44_vs_53(
    rows: Sequence[Dict[str, Any]],
    hyps: Sequence[str],
) -> Dict[str, Any]:
    """
    Explicitly reconciles `AirPods-44` (`44` unique parent recordings = `42` unsegmented
    gold human-verified recordings + `2` segmented long recordings `x1c_hex_0116` [5 segs]
    and `x1c_hex_0125` [6 segs]) against the `53`-clip segment evaluation file!
    """
    seg_ed, seg_ln = 0, 0
    gold42_ed, gold42_ln, gold42_cnt = 0, 0, 0
    parent_refs: Dict[str, List[str]] = defaultdict(list)
    parent_hyps: Dict[str, List[str]] = defaultdict(list)

    for r, h in zip(rows, hyps):
        ref = str(r.get("text") or "").strip()
        nr, nh = norm_space_free_ko(ref), norm_space_free_ko(h)
        if nr:
            ed = levenshtein_seq(nr, nh)
            seg_ed += ed
            seg_ln += len(nr)
            if r.get("human_verified") and not r.get("video_id"):
                gold42_ed += ed
                gold42_ln += len(nr)
                gold42_cnt += 1
        pid = str(r.get("video_id") or str(r.get("id")).split("__")[0])
        parent_refs[pid].append(ref)
        parent_hyps[pid].append(h)

    p44_ed, p44_ln = 0, 0
    for pid in sorted(parent_refs.keys()):
        pr = norm_space_free_ko(" ".join(parent_refs[pid]))
        ph = norm_space_free_ko(" ".join(parent_hyps[pid]))
        if pr:
            p44_ed += levenshtein_seq(pr, ph)
            p44_ln += len(pr)

    return {
        "total_segment_clips": len(rows),
        "unique_parent_recordings": len(parent_refs),
        "unsegmented_gold_human_clips": gold42_cnt,
        "all_53_segments_cer_pct": round(100.0 * seg_ed / max(1, seg_ln), 3),
        "parent_44_recordings_cer_pct": round(100.0 * p44_ed / max(1, p44_ln), 3),
        "gold_42_unsegmented_cer_pct": round(100.0 * gold42_ed / max(1, gold42_ln), 3),
    }


def compute_word_timestamp_onset_offset_mae(
    pred_words: Sequence[Dict[str, Any]],
    ref_words: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Computes word-timestamp onset & offset MAE / Median (in ms) across aligned reference words
    `[{"text": str, "start": float, "end": float}, ...]`.
    """
    onset_errs_ms: List[float] = []
    offset_errs_ms: List[float] = []
    p_cursor = 0
    for rw in ref_words:
        rt = norm_space_free_ko(str(rw.get("text") or ""))
        if not rt:
            continue
        matched = None
        for probe in range(p_cursor, min(len(pred_words), p_cursor + 5)):
            pt = norm_space_free_ko(str(pred_words[probe].get("text") or ""))
            if pt and (pt == rt or pt in rt or rt in pt):
                matched = probe
                break
        if matched is not None:
            pw = pred_words[matched]
            onset_errs_ms.append(abs(float(pw["start"]) - float(rw["start"])) * 1000.0)
            if "end" in rw and rw["end"] is not None and "end" in pw and pw["end"] is not None:
                offset_errs_ms.append(abs(float(pw["end"]) - float(rw["end"])) * 1000.0)
            p_cursor = matched + 1

    if not onset_errs_ms:
        return {"matched_words": 0, "onset_mae_ms": None, "offset_mae_ms": None}

    res: Dict[str, Any] = {
        "matched_words": len(onset_errs_ms),
        "onset_mae_ms": round(float(np.mean(onset_errs_ms)), 2),
        "onset_median_ms": round(float(np.median(onset_errs_ms)), 2),
    }
    if offset_errs_ms:
        res["offset_mae_ms"] = round(float(np.mean(offset_errs_ms)), 2)
        res["offset_median_ms"] = round(float(np.median(offset_errs_ms)), 2)
    return res


def eval_suite_custom_gates(
    wrapper: UnifiedV4EvalWrapper,
    out_dir: Path,
    audio_root: str = "/data/koasr_vnext",
    airpods_manifest: str = "/data/koasr_vnext/manifests/eval_airpods44_holdout_cloud.jsonl",
    x1c_builtin_manifest: str = "/data/koasr_vnext/manifests/eval_x1c_builtin_20261208.jsonl",
    gate6a_x1c_delta_manifest: str = "/data/koasr_vnext/v4/manifests/v4_x1c_delta20261210_splits.jsonl",
    names_manifest: str = "/data/koasr_vnext/manifests/eval_real_names_holdout_cloud.jsonl",
    unseen_persona_names_manifest: str = "/data/koasr_vnext/v4/audio_extra/names_tts_5500/eval_unseen_persona_names_240.jsonl",
    svq_manifest: str = "/data/koasr_vnext/manifests/eval_svq_holdout.jsonl",
    kopop_manifest: str = "/data/koasr_vnext/benchmarks/kopop_bench_200/metadata/kopop_bench_200_local.jsonl",
    batch_size: int = 16,
) -> Dict[str, Any]:
    # Reuse legacy 5-gate helpers from 14_eval_vnext_gate_gcp.py where applicable
    legacy_eval_path = Path(audio_root) / "scripts" / "14_eval_vnext_gate_gcp.py"
    ve = None
    if legacy_eval_path.exists():
        spec_ve = importlib.util.spec_from_file_location("ve_legacy", str(legacy_eval_path))
        if spec_ve and spec_ve.loader:
            ve = importlib.util.module_from_spec(spec_ve)
            spec_ve.loader.exec_module(ve)

    res: Dict[str, Any] = {"framing": "development_informed_diagnostic_and_hardware_gates"}

    if ve is not None:
        res["gate1_silence_290"] = ve.eval_silence_and_ctx_gate(wrapper, batch_size=batch_size)
        if os.path.exists(names_manifest):
            res["gate5_personal_names_3part"], _ = ve.eval_personal_names_3part_gate(
                wrapper, [names_manifest], svq_manifest, audio_root=audio_root, batch_size=batch_size
            )
        if os.path.exists(unseen_persona_names_manifest):
            res["gate5b_unseen_persona_names_240"], _ = ve.eval_personal_names_3part_gate(
                wrapper, [unseen_persona_names_manifest], "", audio_root=audio_root, batch_size=batch_size
            )
            up_rows = [
                json.loads(l)
                for l in Path(unseen_persona_names_manifest).read_text(encoding="utf-8").splitlines()
                if l.strip()
            ]
            up_recs: List[Dict[str, Any]] = []
            for st in range(0, len(up_rows), batch_size):
                b = up_rows[st : st + batch_size]
                auds = [
                    (
                        v4.load_audio_16k(
                            v4.resolve_path(r, audio_root),
                            max_raw_s=v4.POST_AUG_MAX_DUR_S,
                            allow_up_to_post_aug_s=True,
                        ),
                        v4.SAMPLE_RATE,
                    )
                    for r in b
                ]
                outs = wrapper.transcribe(auds, language="ko")
                for r, o in zip(b, outs):
                    ek, lk, _ = measure_kocer_errors(str(r.get("text") or ""), o.text)
                    up_recs.append(
                        {
                            "utt_id": str(r["id"]),
                            "suite": "custom_gates",
                            "benchmark": "gate5b_unseen_persona_names_240",
                            "group_key": f"gate5b::{r.get('persona_id') or r['id']}",
                            "ref": str(r.get("text") or ""),
                            "hyp": o.text,
                            "errors": float(ek),
                            "ref_units": float(lk),
                            "metric_type": "kocer",
                        }
                    )
            dump_utterance_records_jsonl(out_dir, "gate5b_unseen_persona_names_240", up_recs)
            res["gate5b_unseen_persona_names_240"]["utterance_kocer_pct"] = round(
                100.0 * sum(x["errors"] for x in up_recs) / max(1.0, sum(x["ref_units"] for x in up_recs)), 3
            )

    # Gate 2A: AirPods-44 / 53 Reconciled
    if os.path.exists(airpods_manifest):
        ap_rows = [json.loads(l) for l in Path(airpods_manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
        ap_hyps: List[str] = []
        ap_recs: List[Dict[str, Any]] = []
        for st in range(0, len(ap_rows), batch_size):
            b = ap_rows[st : st + batch_size]
            auds = [
                (v4.load_audio_16k(v4.resolve_path(r, audio_root), max_raw_s=v4.POST_AUG_MAX_DUR_S, allow_up_to_post_aug_s=True), v4.SAMPLE_RATE)
                for r in b
            ]
            outs = wrapper.transcribe(auds, language="ko")
            for r, o in zip(b, outs):
                ap_hyps.append(o.text)
                nr, nh = norm_space_free_ko(r["text"]), norm_space_free_ko(o.text)
                pid = str(r.get("video_id") or str(r.get("id")).split("__")[0])
                ap_recs.append(
                    {
                        "utt_id": str(r["id"]),
                        "suite": "custom_gates",
                        "benchmark": "airpods44_53",
                        "group_key": f"airpods::{pid}",
                        "ref": r["text"],
                        "hyp": o.text,
                        "errors": float(levenshtein_seq(nr, nh)),
                        "ref_units": float(len(nr)),
                        "metric_type": "cer",
                    }
                )
        dump_utterance_records_jsonl(out_dir, "airpods44_53", ap_recs)
        res["gate2a_airpods_44_vs_53_reconciled"] = reconcile_airpods_44_vs_53(ap_rows, ap_hyps)

    # Gate 2C: X1C Built-In Mic (25 KO/CS + 12 EN-accent)
    if os.path.exists(x1c_builtin_manifest):
        x_rows = [json.loads(l) for l in Path(x1c_builtin_manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
        ko_r = [r for r in x_rows if str(r.get("lang", "")).lower() != "en"]
        en_r = [r for r in x_rows if str(r.get("lang", "")).lower() == "en"]
        ko_aud = [(sf.read(v4.resolve_path(r, audio_root), dtype="float32")[0], v4.SAMPLE_RATE) for r in ko_r]
        en_aud = [(sf.read(v4.resolve_path(r, audio_root), dtype="float32")[0], v4.SAMPLE_RATE) for r in en_r]
        ko_p = [p.text for p in wrapper.transcribe(ko_aud, language="ko")] if ko_aud else []
        en_p = [p.text for p in wrapper.transcribe(en_aud, language="en")] if en_aud else []
        ko_ed = sum(levenshtein_seq(norm_space_free_ko(r["text"]), norm_space_free_ko(h)) for r, h in zip(ko_r, ko_p))
        ko_ln = max(1, sum(len(norm_space_free_ko(r["text"])) for r in ko_r))
        en_ed = sum(levenshtein_seq(_EN_NORM(r["text"]).split(), _EN_NORM(h).split()) for r, h in zip(en_r, en_p))
        en_ln = max(1, sum(len(_EN_NORM(r["text"]).split()) for r in en_r))
        ko_recs = [
            {
                "utt_id": str(r.get("id")),
                "suite": "custom_gates",
                "benchmark": "gate2c_x1c_builtin_ko",
                "group_key": f"x1c_ko::{r.get('id')}",
                "ref": r["text"],
                "hyp": h,
                "errors": float(levenshtein_seq(norm_space_free_ko(r["text"]), norm_space_free_ko(h))),
                "ref_units": float(len(norm_space_free_ko(r["text"]))),
                "metric_type": "cer",
            }
            for r, h in zip(ko_r, ko_p)
            if norm_space_free_ko(r["text"])
        ]
        en_recs = [
            {
                "utt_id": str(r.get("id")),
                "suite": "custom_gates",
                "benchmark": "gate2c_x1c_builtin_en",
                "group_key": f"x1c_en::{r.get('id')}",
                "ref": r["text"],
                "hyp": h,
                "errors": float(levenshtein_seq(_EN_NORM(r["text"]).split(), _EN_NORM(h).split())),
                "ref_units": float(len(_EN_NORM(r["text"]).split())),
                "metric_type": "en_wer",
            }
            for r, h in zip(en_r, en_p)
            if _EN_NORM(r["text"]).split()
        ]
        if ko_recs:
            dump_utterance_records_jsonl(out_dir, "gate2c_x1c_builtin_ko", ko_recs)
        if en_recs:
            dump_utterance_records_jsonl(out_dir, "gate2c_x1c_builtin_en", en_recs)
        res["gate2c_x1c_builtin"] = {
            "ko_cs_clips": len(ko_r),
            "ko_cs_cer_pct": round(100.0 * ko_ed / ko_ln, 3),
            "en_accent_clips": len(en_r),
            "en_accent_wer_pct": round(100.0 * en_ed / en_ln, 3),
        }

    # Gate 6A: X1C Delta 20261210 (`hex_id 462–504`, 43 single-speaker longitudinal clips incl >29.5s long-form)
    if os.path.exists(gate6a_x1c_delta_manifest):
        g6a_rows = [
            json.loads(l)
            for l in Path(gate6a_x1c_delta_manifest).read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        g6a_test = [
            r
            for r in g6a_rows
            if str(r.get("split", "")).lower() in ("test", "gate6a", "eval", "gate_6a_2c_test")
            or (462 <= int(re.sub(r"\D", "", str(r.get("hex_id") or r.get("id") or "0")) or 0) <= 504)
        ]
        if g6a_test:
            auds_6a, valid_6a = [], []
            for r in g6a_test:
                ap = v4.resolve_path(r, audio_root)
                if ap and os.path.exists(ap):
                    w, sr = sf.read(ap, dtype="float32", always_2d=False)
                    if w.ndim > 1:
                        w = w.mean(axis=1)
                    auds_6a.append((w, v4.SAMPLE_RATE))
                    valid_6a.append(r)
            p_cln = [p.text for p in wrapper.transcribe(auds_6a, language="ko", transcript_mode="clean")]
            p_vrb = (
                [p.text for p in wrapper.transcribe(auds_6a, language="ko", transcript_mode="verbatim")]
                if getattr(wrapper, "engine", "cohere") == "cohere"
                else list(p_cln)
            )
            g6a_recs: List[Dict[str, Any]] = []
            ed_c, ln_c, ed_v, ln_v, div_cnt = 0, 0, 0, 0, 0
            for r, hc, hv in zip(valid_6a, p_cln, p_vrb):
                ref_c = str(r.get("text_clean") or r.get("clean_text") or r.get("text") or "")
                ref_v = str(r.get("text_verbatim") or r.get("verbatim_text") or ref_c)
                ec, lc, _ = measure_kocer_errors(ref_c, hc)
                ev, lv, _ = measure_kocer_errors(ref_v, hv)
                ed_c += ec
                ln_c += lc
                ed_v += ev
                ln_v += lv
                if norm_space_free_ko(hc) != norm_space_free_ko(hv):
                    div_cnt += 1
                g6a_recs.append(
                    {
                        "utt_id": str(r.get("id")),
                        "suite": "custom_gates",
                        "benchmark": "gate6a_x1c_delta_462_504",
                        "group_key": f"gate6a::{r.get('id')}",
                        "ref": ref_c,
                        "verbatim_ref": ref_v,
                        "hyp": hc,
                        "verbatim_hyp": hv,
                        "errors": float(ec),
                        "ref_units": float(lc),
                        "metric_type": "kocer",
                    }
                )
            dump_utterance_records_jsonl(out_dir, "gate6a_x1c_delta_462_504", g6a_recs)
            res["gate6a_x1c_delta_462_504"] = {
                "single_speaker_longitudinal_device_adaptation": True,
                "clips": len(valid_6a),
                "clean_mode_kocer_pct": round(100.0 * ed_c / max(1, ln_c), 3),
                "verbatim_mode_kocer_pct": round(100.0 * ed_v / max(1, ln_v), 3),
                "clean_vs_verbatim_divergent_clips": div_cnt,
                "clean_vs_verbatim_divergence_rate_pct": round(100.0 * div_cnt / max(1, len(valid_6a)), 2),
                "verbatim_evaluated_clips": len(p_vrb),
            }

    # KoPop-Bench-200 + Word-Timestamp Onset/Offset MAE check
    if os.path.exists(kopop_manifest):
        kp_rows = [json.loads(l) for l in Path(kopop_manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
        onset_maes: List[float] = []
        kc_ed, kc_ln, loops = 0, 0, 0
        kp_step = max(1, batch_size) if getattr(wrapper, "engine", "cohere") != "cohere" else 1
        for st_k in range(0, len(kp_rows), kp_step):
            b_k = kp_rows[st_k : st_k + kp_step]
            aud_k, gt_k, row_k = [], [], []
            for r in b_k:
                voc_p = r.get("vocals_16k_wav")
                gt_p = r.get("lyrics_gt_txt")
                if not voc_p or not os.path.exists(voc_p) or not gt_p or not os.path.exists(gt_p):
                    continue
                wav, _ = sf.read(voc_p, dtype="float32", always_2d=False)
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                aud_k.append((wav, v4.SAMPLE_RATE))
                gt_k.append(Path(gt_p).read_text(encoding="utf-8").strip())
                row_k.append(r)
            if not aud_k:
                continue
            preds_k = wrapper.transcribe(aud_k, language="ko", return_timestamps=True)
            for r, gt_txt, pred in zip(row_k, gt_k, preds_k):
                ek, lk, _ = measure_kocer_errors(gt_txt, pred.text)
                kc_ed += ek
                kc_ln += lk
                if v4.has_consec_ngram_loop(pred.text) or pred.hit_max_tokens:
                    loops += 1
                if pred.words and r.get("lrc_lines"):
                    ref_w = [
                        {"text": str(ln["text"]).split()[0], "start": float(ln["t"]), "end": None}
                        for ln in r["lrc_lines"]
                        if str(ln.get("text") or "").strip()
                    ]
                    ts_m = compute_word_timestamp_onset_offset_mae(pred.words, ref_w)
                    if ts_m.get("onset_mae_ms") is not None:
                        onset_maes.append(float(ts_m["onset_mae_ms"]))
        res["kopop_bench_200"] = {
            "tracks": len(kp_rows),
            "vocals_ko_corpus_kocer_pct": round(100.0 * kc_ed / max(1, kc_ln), 3),
            "loop_or_max_tok_tracks": loops,
            "mean_lrc_onset_mae_ms": round(float(np.mean(onset_maes)), 2) if onset_maes else None,
        }

    return res


# ---------------------------------------------------------------------------
# 5. Statistical Rigor: Grouped Bootstrap 95% CIs, Paired MAPSSWE & Holm-Bonferroni
# ---------------------------------------------------------------------------


def compute_grouped_bootstrap_ci(
    records: Sequence[Dict[str, Any]],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 20261210,
) -> Dict[str, Any]:
    """
    Computes speaker/video-clustered Bootstrap 95% confidence intervals for corpus-level
    error rate `100 * sum(errors) / sum(ref_units)`.
    """
    if not records:
        return {"utterances": 0, "clusters": 0, "point_pct": None}

    by_cluster: Dict[str, List[float]] = {}
    for r in records:
        gk = str(r.get("group_key") or r.get("utt_id"))
        agg = by_cluster.setdefault(gk, [0.0, 0.0])
        agg[0] += float(r["errors"])
        agg[1] += float(r["ref_units"])

    mat = np.array(list(by_cluster.values()), dtype=np.float64)  # [K, 2]
    point = 100.0 * float(np.sum(mat[:, 0])) / max(1.0, float(np.sum(mat[:, 1])))
    k_clusters = mat.shape[0]
    if k_clusters < 2:
        return {
            "utterances": len(records),
            "clusters": k_clusters,
            "point_pct": round(point, 4),
            "ci95_low_pct": round(point, 4),
            "ci95_high_pct": round(point, 4),
            "se_pct": 0.0,
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k_clusters, size=(n_boot, k_clusters))
    sampled = mat[idx].sum(axis=1)  # [n_boot, 2]
    rates = 100.0 * sampled[:, 0] / np.maximum(sampled[:, 1], 1.0)
    lo = float(np.percentile(rates, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(rates, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "utterances": len(records),
        "clusters": int(k_clusters),
        "point_pct": round(point, 4),
        "ci95_low_pct": round(lo, 4),
        "ci95_high_pct": round(hi, 4),
        "se_pct": round(float(np.std(rates, ddof=1)), 4),
    }


def compute_paired_mapsswe_and_permutation_test(
    records_a: Sequence[Dict[str, Any]],
    records_b: Sequence[Dict[str, Any]],
    n_perm: int = 5000,
    seed: int = 20261210,
) -> Dict[str, Any]:
    """
    Speaker/segment-clustered NIST MAPSSWE (Matched Pairs Sentence-Segment Word Error)
    + cluster sign-flip paired permutation test comparing Model A vs Model B.
    """
    from scipy import stats as sp_stats

    map_a = {str(r["utt_id"]): r for r in records_a}
    map_b = {str(r["utt_id"]): r for r in records_b}
    shared_ids = sorted(set(map_a.keys()) & set(map_b.keys()))
    if not shared_ids:
        raise ValueError("No overlapping utt_id entries between records_a and records_b!")

    # Aggregate errors & ref_units per speaker/video segment cluster `g = 1..K`
    clusters: Dict[str, List[float]] = {}
    for uid in shared_ids:
        ra, rb = map_a[uid], map_b[uid]
        gk = str(ra.get("group_key") or uid)
        agg = clusters.setdefault(gk, [0.0, 0.0, 0.0])  # [err_a, err_b, ref_units]
        agg[0] += float(ra["errors"])
        agg[1] += float(rb["errors"])
        agg[2] += float(ra["ref_units"])

    mat = np.array(list(clusters.values()), dtype=np.float64)  # [K, 3]
    k_seg = mat.shape[0]
    tot_units = max(1.0, float(np.sum(mat[:, 2])))
    rate_a = 100.0 * float(np.sum(mat[:, 0])) / tot_units
    rate_b = 100.0 * float(np.sum(mat[:, 1])) / tot_units
    obs_delta_pct = rate_a - rate_b  # >0 means B has lower error rate than A

    diffs = mat[:, 0] - mat[:, 1]  # segment error count differences d_g = e_{g,A} - e_{g,B}
    if k_seg < 2 or np.allclose(diffs, 0.0):
        return {
            "paired_utterances": len(shared_ids),
            "paired_clusters": int(k_seg),
            "rate_a_pct": round(rate_a, 4),
            "rate_b_pct": round(rate_b, 4),
            "delta_a_minus_b_pp": round(obs_delta_pct, 4),
            "mapsswe_z_stat": 0.0,
            "mapsswe_p_value": 1.0,
            "cluster_perm_p_value": 1.0,
        }

    mean_d = float(np.mean(diffs))
    sd_d = float(np.std(diffs, ddof=1))
    if sd_d <= 1e-12:
        z_stat = float("inf") if mean_d != 0.0 else 0.0
        p_mapsswe = 0.0 if mean_d != 0.0 else 1.0
    else:
        z_stat = mean_d / (sd_d / math.sqrt(k_seg))
        # Exact Normal two-sided MAPSSWE p-value
        p_mapsswe = float(2.0 * sp_stats.norm.sf(abs(z_stat)))

    # Cluster sign-flip paired permutation test on corpus delta
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(n_perm, k_seg))
    perm_sum_diffs = signs @ diffs  # [n_perm]
    obs_sum_diff = abs(float(np.sum(diffs)))
    extreme = int(np.sum(np.abs(perm_sum_diffs) >= (obs_sum_diff - 1e-12)))
    p_perm = float((extreme + 1.0) / (n_perm + 1.0))

    return {
        "paired_utterances": len(shared_ids),
        "paired_clusters": int(k_seg),
        "rate_a_pct": round(rate_a, 4),
        "rate_b_pct": round(rate_b, 4),
        "delta_a_minus_b_pp": round(obs_delta_pct, 4),
        "mapsswe_z_stat": round(z_stat, 4) if math.isfinite(z_stat) else z_stat,
        "mapsswe_p_value": p_mapsswe,
        "cluster_perm_p_value": p_perm,
    }


def apply_holm_bonferroni(
    p_values: Dict[str, float],
    alpha: float = 0.05,
) -> Dict[str, Dict[str, Any]]:
    """
    Step-down Holm-Bonferroni multiplicity correction controlling FWER <= `alpha`:
      `p_adj_(k) = min(1.0, max_{j <= k} (m - j + 1) * p_(j))`
    """
    m = len(p_values)
    if m == 0:
        return {}
    ordered = sorted(p_values.items(), key=lambda kv: float(kv[1]))
    out: Dict[str, Dict[str, Any]] = {}
    running_max = 0.0
    still_rejecting = True

    for rank_idx, (name, raw_p) in enumerate(ordered):
        mult = m - rank_idx
        running_max = max(running_max, float(raw_p) * float(mult))
        adj_p = min(1.0, running_max)
        if adj_p > float(alpha):
            still_rejecting = False
        out[name] = {
            "rank": rank_idx + 1,
            "num_hypotheses": m,
            "raw_p_value": float(raw_p),
            "holm_adjusted_p_value": float(adj_p),
            "significant_at_alpha": bool(still_rejecting),
            "alpha": float(alpha),
        }
    return out


def run_stats_comparison_dir(
    dir_a: Path,
    dir_b: Optional[Path],
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Computes grouped Bootstrap 95% CIs for `dir_a` and paired MAPSSWE + Holm-Bonferroni vs `dir_b`."""
    utt_dir_a = dir_a / "utterances" if (dir_a / "utterances").is_dir() else dir_a
    files_a = sorted(utt_dir_a.glob("*.jsonl"))
    report: Dict[str, Any] = {"bootstrap_95ci_a": {}, "paired_tests_vs_b": {}}

    for fa in files_a:
        bench = fa.stem
        recs_a = [json.loads(l) for l in fa.read_text(encoding="utf-8").splitlines() if l.strip()]
        report["bootstrap_95ci_a"][bench] = compute_grouped_bootstrap_ci(recs_a, alpha=alpha)

    if dir_b is not None and dir_b.exists():
        utt_dir_b = dir_b / "utterances" if (dir_b / "utterances").is_dir() else dir_b
        raw_p_mapsswe: Dict[str, float] = {}
        raw_p_perm: Dict[str, float] = {}
        for fa in files_a:
            fb = utt_dir_b / fa.name
            if not fb.exists():
                continue
            bench = fa.stem
            recs_a = [json.loads(l) for l in fa.read_text(encoding="utf-8").splitlines() if l.strip()]
            recs_b = [json.loads(l) for l in fb.read_text(encoding="utf-8").splitlines() if l.strip()]
            res = compute_paired_mapsswe_and_permutation_test(recs_a, recs_b)
            report["paired_tests_vs_b"][bench] = res
            raw_p_mapsswe[bench] = float(res["mapsswe_p_value"])
            raw_p_perm[bench] = float(res["cluster_perm_p_value"])

        holm_m = apply_holm_bonferroni(raw_p_mapsswe, alpha=alpha)
        holm_p = apply_holm_bonferroni(raw_p_perm, alpha=alpha)
        for bench in report["paired_tests_vs_b"]:
            report["paired_tests_vs_b"][bench]["holm_bonferroni_mapsswe"] = holm_m[bench]
            report["paired_tests_vs_b"][bench]["holm_bonferroni_permutation"] = holm_p[bench]

    return report


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="KoASR-Nano-450M V4 Full Authoritative Benchmark & Significance Suite")
    ap.add_argument(
        "--suite",
        default="all",
        help="all or comma-separated subset of: esb,ksponspeech,gate6b_kspon_disfluency,korean_core,fleurs_6lang,custom_gates,stats",
    )
    ap.add_argument("--engine", choices=["cohere", "whisper", "qwen", "sensevoice", "litert_lm"], default="cohere")
    ap.add_argument("--model-id", default="CohereLabs/cohere-transcribe-2.0-nano")
    ap.add_argument("--litert-workers", type=int, default=0, help="Parallel CPU processes for litert_lm (0 = auto)")
    ap.add_argument("--litert-threads", type=int, default=4, help="CPU threads per litert_lm worker process")
    ap.add_argument("--litert-backend", choices=["cpu", "gpu"], default="cpu", help="Accelerator backend for litert_lm")
    ap.add_argument("--litert-cache-dir", default="", help="Optional persistent cache directory for litert_lm")
    ap.add_argument("--cpu-bf16", action="store_true", help="Use native torch.bfloat16 on CPU (e.g., Xeon AMX BF16)")
    ap.add_argument("--transcript-mode", choices=["clean", "verbatim"], default="clean")
    ap.add_argument("--pnc-mode", choices=["pnc", "nopnc"], default="pnc")
    ap.add_argument("--allow-suppress-tokens", action="store_true", help="Secondary comparison only; V4 primary is suppress_tokens=None")
    ap.add_argument("--audio-root", default="/data/koasr_vnext")
    ap.add_argument("--kspon-eval-zip", default="/data/aihub/123/10.한국어음성/KsponSpeech_eval.zip")
    ap.add_argument("--kspon-scripts-zip", default="/data/aihub/123/10.한국어음성/KsponSpeech_scripts.zip")
    ap.add_argument("--kspon-shard-idx", type=int, default=0)
    ap.add_argument("--kspon-num-shards", type=int, default=1)
    ap.add_argument("--esb-datasets", nargs="*", default=None)
    ap.add_argument("--esb-shard-idx", type=int, default=0)
    ap.add_argument("--esb-num-shards", type=int, default=1)
    ap.add_argument("--fleurs-langs", nargs="*", default=None, help="Optional subset of FLEURS configs/langs (e.g. ko_kr)")
    ap.add_argument("--compare-baseline-dir", default="", help="Optional baseline output dir for paired MAPSSWE + Holm-Bonferroni")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_s = args.suite.strip().lower()
    all_suites = {"esb", "ksponspeech", "gate6b_kspon_disfluency", "korean_core", "fleurs_6lang", "custom_gates", "stats"}
    active = all_suites if raw_s == "all" else {s.strip() for s in raw_s.split(",") if s.strip()}

    t0 = time.time()
    report: Dict[str, Any] = {
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "engine": args.engine,
        "model_id": args.model_id,
        "transcript_mode": args.transcript_mode,
        "pnc_mode": args.pnc_mode,
        "suppress_tokens_primary": None if not args.allow_suppress_tokens else "model_default",
        "results": {},
    }

    need_model = bool(active - {"stats"})
    wrapper = (
        UnifiedV4EvalWrapper(
            engine=args.engine,
            model_id=args.model_id,
            transcript_mode=args.transcript_mode,
            pnc_mode=args.pnc_mode,
            allow_suppress_tokens=args.allow_suppress_tokens,
            dtype_override=(torch.bfloat16 if args.cpu_bf16 and not torch.cuda.is_available() else None),
            litert_workers=args.litert_workers,
            litert_threads=args.litert_threads,
            litert_backend=args.litert_backend,
            litert_cache_dir=args.litert_cache_dir,
        )
        if need_model
        else None
    )

    if "esb" in active and wrapper is not None:
        print("[Suite: ESB 7-Dataset Open ASR Leaderboard]...", flush=True)
        report["results"]["esb"] = eval_suite_esb(
            wrapper,
            out_dir,
            batch_size=args.batch_size,
            datasets_filter=args.esb_datasets,
            limit=args.limit,
            esb_shard_idx=args.esb_shard_idx,
            esb_num_shards=args.esb_num_shards,
        )

    if "ksponspeech" in active and wrapper is not None:
        print("[Suite: Zero-Shot KsponSpeech eval_clean + eval_other]...", flush=True)
        report["results"]["ksponspeech"] = eval_suite_ksponspeech(
            wrapper,
            out_dir,
            eval_zip_path=args.kspon_eval_zip,
            scripts_zip_path=args.kspon_scripts_zip,
            batch_size=args.batch_size,
            limit=args.limit,
            kspon_shard_idx=args.kspon_shard_idx,
            kspon_num_shards=args.kspon_num_shards,
        )

    if "gate6b_kspon_disfluency" in active and wrapper is not None:
        print("[Suite: Gate 6B KsponSpeech 481-Clip Human Disfluency Clean vs Verbatim]...", flush=True)
        report["results"]["gate6b_kspon_disfluency"] = eval_suite_gate6b_kspon_disfluency(
            wrapper,
            out_dir,
            eval_zip_path=args.kspon_eval_zip,
            scripts_zip_path=args.kspon_scripts_zip,
            batch_size=args.batch_size,
            limit=args.limit,
        )

    if "korean_core" in active and wrapper is not None:
        print("[Suite: Korean Core (TeamUNIVA 16k/8k, HiKE KO/EN Breakdown, Zero-Shot SVQ-6520 & SVQ-1084)]...", flush=True)
        report["results"]["korean_core"] = eval_suite_korean_core(
            wrapper, out_dir, audio_root=args.audio_root, batch_size=args.batch_size
        )

    if "fleurs_6lang" in active and wrapper is not None:
        print("[Suite: FLEURS 6-Language Non-Regression]...", flush=True)
        report["results"]["fleurs_6lang"] = eval_suite_fleurs_6lang(
            wrapper, out_dir, batch_size=args.batch_size, limit=args.limit, langs_filter=args.fleurs_langs
        )

    if "custom_gates" in active and wrapper is not None:
        print("[Suite: Custom Diagnostic & Hardware Gates (Silence-290, AirPods-44/53, X1C, Gate 6A, Names, KoPop)]...", flush=True)
        report["results"]["custom_gates"] = eval_suite_custom_gates(
            wrapper, out_dir, audio_root=args.audio_root, batch_size=args.batch_size
        )

    if "stats" in active:
        print("[Suite: Grouped Bootstrap 95% CIs + Paired MAPSSWE & Holm-Bonferroni]...", flush=True)
        base_dir = Path(args.compare_baseline_dir) if args.compare_baseline_dir else None
        report["results"]["stats"] = run_stats_comparison_dir(out_dir, base_dir)

    report["elapsed_s"] = round(time.time() - t0, 2)
    out_json = out_dir / "v4_full_suite_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"=== [V4 FULL SUITE COMPLETE in {report['elapsed_s']}s] -> {out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
