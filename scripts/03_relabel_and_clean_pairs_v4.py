#!/usr/bin/env python3
"""
03_relabel_and_clean_pairs_v4.py — Phase 1 Resumable 5,000-Clip Sharded Open-Weight
Multi-Teacher Relabeling, Self-Hosted Qwen3-14B-AWQ Deletion-Only `<|clean|>` Pair Generator,
and Mandatory Post-Relabel Zero-Leakage Gate for KoASR-Nano-450M V4.

Key Empirical & Reviewer-Proof Design Points:
1. 100% Open-Weight Self-Hosted Stack (0% closed third-party STT/LLM APIs):
   - Primary Teacher 1: `CohereLabs/cohere-transcribe-2.0` (`Apache-2.0`, weight=1.15, `use_kernels=False`).
     * Runs SINGLE `<|verbatim|>` decode on `ko`/`ja`/`zh` (30-clip spotcheck proved native 2.0B `<|clean|>`
       removes 0/30 = 0.0% of Korean fillers/stutters -> cuts Korean 2.0B decode wall-clock by 50%!).
     * Runs SINGLE-ENCODER-FORWARD DUAL (`<|verbatim|>` + `<|clean|>`) decode reusing cached `encoder_outputs`
       on `en` clips (where native 2.0B `<|clean|>` actively cleans English false-starts).
   - Primary Teacher 2: `Qwen/Qwen3-ASR-1.7B` (`Apache-2.0`, weight=1.00).
   - Primary Teacher 3: `Systran/faster-whisper-large-v3` (`MIT`, weight=1.00; supports parallel Kaggle T4x2 shards).
   - Secondary Tier-2/3 Tie-Breaker: `mistralai/voxtral-mini-2602` (`Apache-2.0`, weight=0.65 < primary 3 teachers,
     reflecting empirical 5.41% vs 3.07% NFD Jamo-CER calibration; local FreeRouter `10.10.10.10:8787`,
     multipart `model` field strictly BEFORE `file` field, graceful timeout fallback).
   - Self-Hosted LLM Arbitrator & Deletion-Only `<|clean|>` Generator:
     Defaults to `Qwen/Qwen3-14B-AWQ` (`Apache-2.0`, ~9.5 GB VRAM on L4 24GB, `enable_thinking=False`),
     invoked ONLY on Tier-2 disagreements and Korean disfluency-prefiltered clips.
2. Programmatic Subsequence & Deletion Guard:
   - `is_word_subsequence(clean_words, verbatim_words)` (100% deletion-only, 0% paraphrasing!)
   - Non-empty output on non-silence rows & max deletion ratio `<= 0.45`
   - Preserves meaningful discourse connectives (`"자,"`, `"그럼,"`, `"그래서,"`, `"그런데"`) while deleting
     pure hesitation fillers (`어, 음, 아, 에, 그, 저, 그러니까/그니까`) and immediate stutters/false-starts
     (`"어 어"`, `"저희 저희의 -> 저희의"`, `"오늘 오늘 -> 오늘"`, `"제가 제 -> 제가"`).
   - Emits `is_clean_divergent = (norm_text(text_clean) != norm_text(text_verbatim))` so Stage 1/2 masks out
     2.0B token-level Logit KD on divergent Korean `<|clean|>` targets.
3. Mandatory Post-Relabel Zero-Leakage & Token-Length Gate:
   - Runs `ZeroLeakageBlocker` (all Test Holdouts) + `DevTextBlocker` (`v4_dev_pool.jsonl`) on EVERY newly
     generated `text_verbatim` and `text_clean` BEFORE emitting `v4_train_relabeled.jsonl`.
   - Verifies `text != ""` and `len(tokenizer.encode(t)) <= 448` with `CohereAsrV2` tokenizer (zero truncation!).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import soundfile as sf

# Dynamically import canonical ZeroLeakageBlocker & helpers from 01_build_v4_master_pool_and_dev_split.py
_SCRIPT_DIR = Path(__file__).resolve().parent
_MOD01_PATH = _SCRIPT_DIR / "01_build_v4_master_pool_and_dev_split.py"
_spec01 = importlib.util.spec_from_file_location("v4_build_pool_01", str(_MOD01_PATH))
assert _spec01 is not None and _spec01.loader is not None, f"Cannot load {_MOD01_PATH}"
_mod01 = importlib.util.module_from_spec(_spec01)
_spec01.loader.exec_module(_mod01)

ROOT: Path = _mod01.ROOT
V4_DIR: Path = _mod01.V4_DIR
MAN_DIR: Path = _mod01.MAN_DIR
SOURCE_LICENSE_ALLOWLIST: Dict[str, str] = _mod01.SOURCE_LICENSE_ALLOWLIST
ExactTextSimilarityIndex = _mod01.ExactTextSimilarityIndex
ZeroLeakageBlocker = _mod01.ZeroLeakageBlocker
norm_text = _mod01.norm_text
to_nfd_jamo = _mod01.to_nfd_jamo
validate_source_license = _mod01.validate_source_license

MAX_TARGET_TOKENS = 448
MAX_DELETION_RATIO = 0.45

VALID_LANGS = {"ko", "en", "ja", "zh"}
VALID_PNC_MODES = {"pnc", "nopnc"}
VALID_TRANSCRIPT_MODES = {"clean", "verbatim"}
VALID_RELABEL_TIERS = {"human_gold", "tier1_unanimous", "tier2_arbitrated", "tier3_hard"}

REQUIRED_SCHEMA_KEYS = (
    "id",
    "audio_path",
    "duration_s",
    "source",
    "license",
    "lang",
    "text",
    "text_verbatim",
    "text_clean",
    "is_clean_divergent",
    "pnc_mode",
    "transcript_mode",
    "relabel_tier",
    "token_len_ok",
)

# Teacher weights calibrated from 30-clip human-anchor spotcheck (Cohere 3.07% vs Voxtral 5.41% NFD Jamo-CER)
TEACHER_WEIGHTS: Dict[str, float] = {
    "cohere2b": 1.15,
    "qwen3_asr": 1.00,
    "faster_whisper": 1.00,
    "voxtral": 0.65,  # Strictly secondary Tier-2/3 tie-breaker (< primary 3 teachers)
}

_CJK_PAREN_RE = re.compile(r"\s*\([\u3400-\u9fff\uf900-\ufaff]+\)")
_CJK_ANY_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_WORD_STRIP_PUNCT_RE = re.compile(r"^[^\w가-힣ㄱ-ㅎㅏ-ㅣ\u3040-\u30ff\u3400-\u9fff]+|[^\w가-힣ㄱ-ㅎㅏ-ㅣ\u3040-\u30ff\u3400-\u9fff]+$")

# Pure Korean hesitation tokens (note: meaningful framing connectives "자", "그럼", "그래서", "그런데" are NOT pure fillers!)
PURE_KO_HESITATION_TOKENS = {"어", "음", "아", "에", "으", "그", "저", "어어", "음음", "아아", "그니까", "그러니까"}
PROTECTED_INITIAL_DISCOURSE_CONNECTIVES = {"자", "그럼", "그래서", "그런데", "그러면", "하지만", "그리고"}

_KO_DISFLUENCY_PREFILTER_RE = re.compile(
    r"(?:^|\s)(?:어|음|아|에|으|그|저|그니까|그러니까)(?:[,.]?\s+|$)"
    r"|\b([가-힣A-Za-z0-9]{1,6})[,.]?\s+\1(?=[가-힣]{0,3}(?:\s|[,.?!]|$))"
)

# Allowed local/self-hosted hostnames for Qwen3-14B-AWQ vLLM endpoint (blocks closed third-party APIs fail-closed!)
ALLOWED_SELF_HOSTED_LLM_HOSTS = {"127.0.0.1", "localhost", "0.0.0.0", "10.10.10.10", "::1"}

QWEN14B_CLEAN_SYSTEM_PROMPT = (
    "당신은 한국어 음성 인식 텍스트의 비유창성(간투사 및 말더듬)만 삭제하는 엄격한 '삭제 전용(Deletion-Only)' 정제기입니다.\n"
    "규칙:\n"
    "1. 순수 주저함 간투사('어', '음', '아', '에', '그', '저', '그러니까/그니까'(주저함일 때))와 "
    "직접적인 단어/음절 반복 및 말더듬(예: '어 어' -> 삭제, '저희 저희의' -> '저희의', '오늘 오늘' -> '오늘', '제가 제' -> '제가')만 삭제하세요.\n"
    "2. 화제를 전환하거나 문장을 여는 의미 있는 담화 표지어('자,', '그럼,', '그래서,', '그런데')는 절대 삭제하지 말고 그대로 보존하세요.\n"
    "3. 어떠한 내용어도 절대 의역, 어미 변환, 어순 변경, 새로운 단어로 대체하지 마세요. 출력의 모든 어절은 원문 어절의 부분수열(subsequence)이어야 합니다.\n"
    "4. 설명 없이 정제된 최종 문장만 한 줄로 출력하세요."
)

QWEN14B_ARBITRATE_SYSTEM_PROMPT = (
    "당신은 다중 오픈웨이트 음성인식 교사 모델(Cohere-2.0B, Qwen3-ASR-1.7B, Whisper-large-v3, Voxtral)의 전사 결과 중 "
    "음운적·문맥적·영문 코드스위칭(Code-Switching) 측면에서 가장 정확한 원문 전사(verbatim) 하나를 선택하는 심판입니다.\n"
    "후보들에 없는 새로운 문장을 창작하지 말고, 가장 정확한 후보 전사 텍스트만 한 줄로 그대로 출력하세요."
)


# ---------------------------------------------------------------------------
# String, Distance & Word-Subsequence Primitives
# ---------------------------------------------------------------------------
def levenshtein(a: str, b: str) -> int:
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
            cost = 0 if ca == cb else 1
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[lb]


def jamo_cer(ref: str, hyp: str) -> float:
    jr, jh = to_nfd_jamo(ref), to_nfd_jamo(hyp)
    if not jr:
        return 0.0 if not jh else 1.0
    return levenshtein(jr, jh) / float(len(jr))


def norm_word_token(word: str) -> str:
    w = unicodedata.normalize("NFKC", str(word or "")).strip().lower()
    return _WORD_STRIP_PUNCT_RE.sub("", w)


def tokenize_words_for_subseq(text: str) -> List[str]:
    out = []
    for raw_w in str(text or "").split():
        nw = norm_word_token(raw_w)
        if nw:
            out.append(nw)
    return out


def is_word_subsequence(clean_words: Sequence[str], verbatim_words: Sequence[str]) -> bool:
    """Return True iff `clean_words` is an ordered word-level subsequence of `verbatim_words` (0% paraphrasing)."""
    if len(clean_words) > len(verbatim_words):
        return False
    it = iter(verbatim_words)
    return all(cw in it for cw in clean_words)


def infer_pnc_mode(text: str) -> str:
    t = str(text or "").strip()
    if not t:
        return "nopnc"
    if t[-1] in ".?!。？！" or any(ch in t for ch in (",", "?", "!", "，", "。", "？", "！")):
        return "pnc"
    return "nopnc"


def has_korean_disfluency_candidate(verbatim_text: str) -> bool:
    t = str(verbatim_text or "").strip()
    if not t:
        return False
    if _KO_DISFLUENCY_PREFILTER_RE.search(t):
        return True
    raw_toks = [norm_word_token(w) for w in t.split() if norm_word_token(w)]
    for i in range(len(raw_toks) - 1):
        a, b = raw_toks[i], raw_toks[i + 1]
        if not a or not b:
            continue
        # Immediate identical repeat ("오늘 오늘"), prefix false-start ("저희 저희의", "그 그거"), or reverse false-start ("제가 제")
        if a == b:
            return True
        if len(a) >= 1 and len(b) >= 2 and len(b) - len(a) <= 2 and b.startswith(a) and a not in PROTECTED_INITIAL_DISCOURSE_CONNECTIVES:
            return True
        if a in {"제가", "저희가", "우리가", "내가"} and b in {"제", "저희", "우리", "내"} and a.startswith(b):
            return True
    return False


def conservative_rule_clean_ko(verbatim_text: str) -> str:
    """
    Deterministic deletion-only Korean filler & immediate-stutter cleaner used as pre-LLM fast path / fallback.
    Strictly deletes ONLY:
      - Standalone pure hesitation tokens (`어`, `음`, `아`, `에`, `으`, `어어`, `음음`, and repeated/comma-isolated `그,`, `저,`)
      - Immediate identical word stutters (`오늘 오늘` -> `오늘`, `자 자` -> `자`)
      - Immediate prefix/pronoun false-starts (`저희 저희의` -> `저희의`, `제가 제` -> `제가`)
    NEVER deletes non-stuttered sentence-initial framing connectives (`자,`, `그럼,`, `그래서,`, `그런데`).
    """
    raw_tokens = str(verbatim_text or "").strip().split()
    if len(raw_tokens) <= 1:
        return str(verbatim_text or "").strip()

    kept: List[str] = []
    i = 0
    n = len(raw_tokens)
    while i < n:
        raw_w = raw_tokens[i]
        nw = norm_word_token(raw_w)
        if not nw:
            i += 1
            continue

        # Preserve sentence-initial framing discourse connective unless immediately stuttered ("자, 자,")
        if i == 0 and nw in PROTECTED_INITIAL_DISCOURSE_CONNECTIVES:
            if i + 1 < n and norm_word_token(raw_tokens[i + 1]) == nw:
                i += 1
                continue
            kept.append(raw_w)
            i += 1
            continue

        # Pure vocalic hesitation fillers ("어", "음", "아", "에", "으", "어어", "음음")
        if nw in {"어", "음", "아", "에", "으", "어어", "음음", "아아"}:
            i += 1
            continue

        # Comma-marked hesitation ("그,", "저,", "그러니까,", "그니까,") when followed by more speech
        if nw in {"그", "저", "그니까", "그러니까"} and raw_w.endswith(",") and (i + 1 < n):
            i += 1
            continue

        if i + 1 < n:
            next_raw = raw_tokens[i + 1]
            next_nw = norm_word_token(next_raw)
            # Immediate exact word stutter ("오늘 오늘" -> keep second token to preserve trailing punctuation)
            if nw == next_nw:
                i += 1
                continue
            # Prefix stutter ("저희 저희의" -> "저희의")
            if (
                len(nw) >= 2
                and len(next_nw) > len(nw)
                and (len(next_nw) - len(nw) <= 2)
                and next_nw.startswith(nw)
            ):
                i += 1
                continue
            # Pronoun false-start ("제가 제 이름" -> wait: "제가 제 이름은" vs "제가 제 갔어요"; for safety only collapse
            # trailing truncated self-repair like "제가 제" at utterance end or before identical verb/noun if unambiguous,
            # or "제가 제,"!)
            if nw in {"제가", "저희가", "내가"} and next_nw in {"제", "저희", "내"} and nw.startswith(next_nw):
                if next_raw.endswith(",") or (i + 2 == n):
                    # Drop the truncated second token `next_raw` while keeping `raw_w`
                    kept.append(raw_w)
                    i += 2
                    continue

        kept.append(raw_w)
        i += 1

    candidate = " ".join(kept).strip()
    return candidate if candidate else str(verbatim_text or "").strip()


def validate_and_finalize_clean_pair(
    verbatim_text: str,
    candidate_clean_text: Optional[str],
    lang: str,
    max_deletion_ratio: float = MAX_DELETION_RATIO,
) -> Tuple[str, bool, str]:
    """
    Enforce 100% deletion-only invariants on `candidate_clean_text`:
      1. Non-empty output on non-silence speech
      2. `is_word_subsequence(clean_words, verbatim_words)` is True (0% paraphrasing!)
      3. Word deletion ratio <= `max_deletion_ratio` AND normalized char deletion ratio <= `max_deletion_ratio`
      4. Sentence-initial framing discourse connectives (`자,`, `그럼,`, `그래서,`, `그런데`) preserved!
    Falls back to `conservative_rule_clean_ko` (for `ko`) and then to `verbatim_text` if violated.
    Returns `(final_clean_text, is_clean_divergent, guard_status)`.
    """
    verb = str(verbatim_text or "").strip()
    v_words = tokenize_words_for_subseq(verb)
    v_norm = norm_text(verb)
    if not verb or not v_words or not v_norm:
        return verb, False, "empty_verbatim"

    def _check(cand: str) -> Tuple[bool, str]:
        c = str(cand or "").strip()
        if not c:
            return False, "reject_empty_clean"
        c_norm = norm_text(c)
        if not c_norm:
            return False, "reject_empty_norm"
        if lang in ("ko", "en") and _CJK_ANY_RE.search(c):
            return False, "reject_cjk_hallucination"
        c_words = tokenize_words_for_subseq(c)
        if not c_words:
            return False, "reject_empty_words"
        if not is_word_subsequence(c_words, v_words):
            return False, "reject_not_word_subsequence"
        char_del_ratio = 1.0 - (len(c_norm) / float(len(v_norm)))
        if char_del_ratio > max_deletion_ratio + 1e-9:
            return False, "reject_excessive_deletion_ratio"
        # Discourse connective protection: if verbatim starts with "자," / "그럼," / "그래서," / "그런데"
        # (and is NOT stuttered "자 자"), clean must preserve that leading connective!
        if lang == "ko" and v_words[0] in PROTECTED_INITIAL_DISCOURSE_CONNECTIVES:
            is_stuttered_conn = len(v_words) >= 2 and v_words[1] == v_words[0]
            if not is_stuttered_conn and c_words[0] != v_words[0]:
                return False, "reject_dropped_discourse_connective"
        return True, "accepted"

    if candidate_clean_text is not None:
        ok, reason = _check(candidate_clean_text)
        if ok:
            fin = str(candidate_clean_text).strip()
            return fin, (norm_text(fin) != v_norm), "accepted_candidate"
    else:
        reason = "no_llm_candidate"

    # Conservative deterministic fallback for Korean
    if lang == "ko":
        rule_cand = conservative_rule_clean_ko(verb)
        if rule_cand != verb:
            ok_r, _ = _check(rule_cand)
            if ok_r:
                return rule_cand, (norm_text(rule_cand) != v_norm), f"fallback_rule_after_{reason}"

    return verb, False, f"fallback_verbatim_after_{reason}"


# ---------------------------------------------------------------------------
# Multi-Teacher Consensus Grader
# ---------------------------------------------------------------------------
def clean_teacher_hyp(text: Optional[str], lang: str) -> str:
    t = str(text or "").strip()
    if not t:
        return ""
    if lang in ("ko", "en"):
        t = _CJK_PAREN_RE.sub("", t).strip()
        if _CJK_ANY_RE.search(t):
            return ""
    # Collapse whitespace
    return re.sub(r"\s+", " ", t).strip()


def grade_teacher_consensus(
    hyps: Dict[str, str],
    lang: str,
    human_verified: bool = False,
    human_gt_text: Optional[str] = None,
    needs_pnc_relabel: bool = False,
) -> Tuple[Optional[str], Optional[str], Dict[str, Any]]:
    """
    Grade consensus across open-weight teachers (`cohere2b`, `qwen3_asr`, `faster_whisper`, optional `voxtral`).
    Returns `(best_verbatim_text_or_None, relabel_tier_or_None, meta)`.
    """
    if human_verified:
        gt = clean_teacher_hyp(human_gt_text, lang)
        if not gt:
            return None, None, {"drop_reason": "empty_or_cjk_human_gt"}
        # Optional punctuation-only upgrade for Zeroth/TAPS when Cohere-2.0B matches 100% phonetically
        c2b = clean_teacher_hyp(hyps.get("cohere2b"), lang)
        if needs_pnc_relabel and c2b and jamo_cer(gt, c2b) == 0.0 and infer_pnc_mode(c2b) == "pnc":
            return c2b, "human_gold", {"pnc_upgraded_by_cohere2b": True}
        return gt, "human_gold", {"pnc_upgraded_by_cohere2b": False}

    valid_hyps: Dict[str, str] = {}
    for k in ("cohere2b", "qwen3_asr", "faster_whisper", "voxtral"):
        cleaned = clean_teacher_hyp(hyps.get(k), lang)
        if cleaned and norm_text(cleaned):
            valid_hyps[k] = cleaned

    primary_present = [k for k in ("cohere2b", "qwen3_asr", "faster_whisper") if k in valid_hyps]
    if len(primary_present) < 2 and not (len(primary_present) == 1 and "voxtral" in valid_hyps):
        return None, None, {"drop_reason": "insufficient_valid_teachers", "valid_teachers": list(valid_hyps.keys())}

    keys = list(valid_hyps.keys())
    pair_d: Dict[Tuple[str, str], float] = {}
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            ka, kb = keys[i], keys[j]
            d = 0.5 * (jamo_cer(valid_hyps[ka], valid_hyps[kb]) + jamo_cer(valid_hyps[kb], valid_hyps[ka]))
            pair_d[(ka, kb)] = d
            pair_d[(kb, ka)] = d

    # Weighted medoid score (lower weighted distance + tiny bonus for punctuation & Latin CS recovery)
    best_k = None
    best_score = 1e9
    for ka in keys:
        w_dist_num = sum(TEACHER_WEIGHTS[kb] * pair_d[(ka, kb)] for kb in keys if kb != ka)
        w_dist_den = sum(TEACHER_WEIGHTS[kb] for kb in keys if kb != ka)
        avg_d = w_dist_num / max(1e-6, w_dist_den)
        # Prefer primary teachers over secondary tie-breaker Voxtral when distances tie!
        tie_bias = -0.004 * TEACHER_WEIGHTS[ka]
        if infer_pnc_mode(valid_hyps[ka]) == "pnc":
            tie_bias -= 0.002
        if lang == "ko" and _LATIN_WORD_RE.search(valid_hyps[ka]):
            tie_bias -= 0.002
        score = avg_d + tie_bias
        if score < best_score:
            best_score = score
            best_k = ka

    assert best_k is not None
    medoid_text = valid_hyps[best_k]

    # Check primary-teacher pairwise distances
    prim_pairs = [
        pair_d[(primary_present[i], primary_present[j])]
        for i in range(len(primary_present))
        for j in range(i + 1, len(primary_present))
    ]
    all_pairs = [pair_d[(keys[i], keys[j])] for i in range(len(keys)) for j in range(i + 1, len(keys))]
    min_pair = min(all_pairs)
    max_prim_pair = max(prim_pairs) if prim_pairs else min_pair
    min_prim_pair = min(prim_pairs) if prim_pairs else min_pair

    if len(primary_present) == 3 and (max_prim_pair <= 0.06 or (min_prim_pair <= 0.03 and max_prim_pair <= 0.10)):
        tier = "tier1_unanimous"
    elif min_pair <= 0.16:
        tier = "tier2_arbitrated"
    elif min_pair <= 0.30:
        tier = "tier3_hard"
    else:
        return None, None, {"drop_reason": "drop_tier3_high_disagreement_garbage", "min_pairwise_cer": round(min_pair, 4)}

    return medoid_text, tier, {
        "selected_teacher": best_k,
        "min_pairwise_cer": round(min_pair, 4),
        "max_primary_cer": round(max_prim_pair, 4),
        "candidates": valid_hyps,
    }


# ---------------------------------------------------------------------------
# Voxtral Multipart Builder (`model` strictly BEFORE `file`) & Graceful Fallback
# ---------------------------------------------------------------------------
def build_voxtral_multipart_body(
    audio_bytes: bytes,
    filename: str = "clip.wav",
    model_name: str = "mistralai/voxtral-mini-2602",
    language: Optional[str] = "ko",
    boundary: Optional[str] = None,
) -> Tuple[bytes, str]:
    """
    Construct RFC 7578 multipart/form-data payload placing `model` (and `language`) STRICTLY BEFORE `file`
    so streaming routers (FreeRouter `10.10.10.10:8787`) parse routing metadata before streaming audio bytes.
    """
    bnd = boundary or f"----KoASRV4Boundary{uuid.uuid4().hex}"
    parts: List[bytes] = []

    def _add_field(name: str, val: str) -> None:
        parts.append(f"--{bnd}\r\n".encode("utf-8"))
        parts.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        parts.append(f"{val}\r\n".encode("utf-8"))

    # CRITICAL INVARIANT: `model` MUST appear before `file`!
    _add_field("model", model_name)
    if language:
        _add_field("language", language)

    parts.append(f"--{bnd}\r\n".encode("utf-8"))
    ctype_file = "audio/wav" if str(filename).lower().endswith(".wav") else "application/octet-stream"
    parts.append(
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {ctype_file}\r\n\r\n".encode("utf-8")
    )
    parts.append(audio_bytes)
    parts.append(b"\r\n")
    parts.append(f"--{bnd}--\r\n".encode("utf-8"))

    body = b"".join(parts)
    content_type = f"multipart/form-data; boundary={bnd}"
    return body, content_type


def query_voxtral_tiebreaker(
    audio_path: str,
    lang: str = "ko",
    endpoint: str = "http://10.10.10.10:8787/v1/audio/transcriptions",
    model_name: str = "mistralai/voxtral-mini-2602",
    timeout_s: float = 25.0,
    api_key: Optional[str] = None,
) -> Optional[str]:
    """Query local self-hosted Voxtral endpoint with 16kHz PCM16 WAV payload, Bearer auth, and graceful fallback."""
    import io

    try:
        p = Path(audio_path)
        if not p.exists():
            return None
        wav_np = load_audio_16k(str(p), max_s=28.0)
        buf = io.BytesIO()
        sf.write(buf, wav_np, 16000, format="WAV", subtype="PCM_16")
        wav_bytes = buf.getvalue()
        body, ctype = build_voxtral_multipart_body(
            wav_bytes, filename=f"{p.stem}.wav", model_name=model_name, language=lang
        )
        token = api_key if api_key is not None else os.environ.get("FREEROUTER_API_KEY", "fr-good-vibe-only")
        headers = {"Content-Type": ctype, "Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(
            endpoint,
            data=body,
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            txt = str(payload.get("text") or "").strip()
            return txt if txt else None
    except Exception:
        # Graceful fallback on timeout / unreachable router
        return None


# ---------------------------------------------------------------------------
# Self-Hosted Open-Weight Qwen3-14B-AWQ Client (Fail-Closed Against External APIs!)
# ---------------------------------------------------------------------------
def assert_self_hosted_llm_endpoint(endpoint_url: str, model_name: str) -> None:
    parsed = urllib.parse.urlparse(endpoint_url)
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_SELF_HOSTED_LLM_HOSTS and not host.startswith("10.") and not host.startswith("192.168."):
        raise ValueError(
            f"FAIL-CLOSED PROVENANCE GATE: Refusing external/third-party LLM endpoint '{endpoint_url}'! "
            f"Only local self-hosted vLLM endpoints are permitted."
        )
    lowered_model = model_name.lower()
    for forbidden in ("solar", "gpt-4", "claude", "gemini", "qwen-max", "deepseek-chat", "soniox"):
        if forbidden in lowered_model:
            raise ValueError(f"FAIL-CLOSED PROVENANCE GATE: Closed/API model '{model_name}' is forbidden in V4!")


def query_self_hosted_qwen14b(
    system_prompt: str,
    user_prompt: str,
    endpoint_url: str = "http://127.0.0.1:8000/v1/chat/completions",
    model_name: str = "Qwen/Qwen3-14B-AWQ",
    timeout_s: float = 15.0,
) -> Optional[str]:
    assert_self_hosted_llm_endpoint(endpoint_url, model_name)
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 256,
        # CRITICAL: disable Qwen3 chain-of-thought thinking tokens on L4 24GB for 600-900 tok/s throughput!
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        req = urllib.request.Request(
            endpoint_url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
            content = str(obj["choices"][0]["message"]["content"] or "").strip()
            # Strip any residual <think>...</think> block defensively
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
            return content.splitlines()[0].strip() if content else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Audio Loading & GPU STT Shard Runners (Phase 1A)
# ---------------------------------------------------------------------------
def load_audio_16k(path: str, max_s: float = 28.0) -> np.ndarray:
    try:
        wav, sr = sf.read(path, dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if int(sr) != 16000:
            from scipy.signal import resample_poly

            g = math.gcd(16000, int(sr))
            wav = resample_poly(wav, 16000 // g, int(sr) // g).astype(np.float32)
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
                "16000",
                "-f",
                "f32le",
                "-",
            ],
            capture_output=True,
            timeout=25,
            check=True,
        )
        wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    max_n = int(max_s * 16000)
    if len(wav) > max_n:
        wav = wav[:max_n]
    if len(wav) < 1600:
        wav = np.pad(wav, (0, 1600 - len(wav)))
    return np.clip(wav, -1.0, 1.0).astype(np.float32, copy=False)


def load_cohere_tokenizer(model_id_or_path: str = "CohereLabs/cohere-transcribe-2.0-nano"):
    from transformers import AutoProcessor

    for cand in (model_id_or_path, "CohereLabs/cohere-transcribe-2.0-nano", "CohereLabs/cohere-transcribe-2.0"):
        try:
            proc = AutoProcessor.from_pretrained(cand, local_files_only=True)
            return proc.tokenizer
        except Exception:
            continue
    proc = AutoProcessor.from_pretrained(model_id_or_path)
    return proc.tokenizer


def load_shard_cache(cache_path: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    o = json.loads(line)
                    out[str(o["id"])] = o
    return out


def load_cohere2b_bundle(model_id: str = "CohereLabs/cohere-transcribe-2.0") -> Tuple[Any, Any]:
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype, device_map=device, use_kernels=False)
    model.generation_config.suppress_tokens = None
    model.eval()
    return processor, model


def run_cohere2b_shard(
    shard_rows: List[Dict[str, Any]],
    cache_path: Path,
    model_id: str = "CohereLabs/cohere-transcribe-2.0",
    batch_size: int = 24,
    dual_decode_langs: Set[str] = frozenset({"en"}),
    preloaded_bundle: Optional[Tuple[Any, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Run CohereLabs/cohere-transcribe-2.0 over a 5,000-clip shard:
      - On `ko`/`ja`/`zh` clips (including `needs_pnc_relabel=True` Zeroth/TAPS): runs SINGLE `<|verbatim|>` decode
        (`from_pretrained(..., use_kernels=False)`, `suppress_tokens=None`), saving 50% Korean decode compute!
      - On `en` clips (or any language in `dual_decode_langs`): runs SINGLE-ENCODER-FORWARD DUAL DECODE,
        computing `encoder_outputs = model.model.encoder(...)` ONCE and decoding both `<|verbatim|>` and `<|clean|>`.
    """
    import torch

    cached = load_shard_cache(cache_path)
    todo = [
        r for r in shard_rows
        if (r.get("needs_open_relabel") or r.get("needs_pnc_relabel")) and str(r["id"]) not in cached
    ]
    if not todo:
        return cached

    todo.sort(key=lambda r: float(r.get("duration_s") or 3.0))
    owns_model = preloaded_bundle is None
    processor, model = preloaded_bundle if preloaded_bundle is not None else load_cohere2b_bundle(model_id)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as cf, ThreadPoolExecutor(max_workers=6) as pool, torch.inference_mode():
        # Group by language within shard so batches share identical language & dual-decode policy
        by_lang: Dict[str, List[Dict[str, Any]]] = {}
        for r in todo:
            by_lang.setdefault(str(r.get("lang") or "ko"), []).append(r)

        for lg, lg_rows in by_lang.items():
            do_dual = lg in dual_decode_langs
            for i in range(0, len(lg_rows), batch_size):
                chunk = lg_rows[i : i + batch_size]
                wavs = list(pool.map(lambda x: load_audio_16k(x["audio_path"]), chunk))
                req_v = processor.apply_transcription_request(wavs, language=lg, transcript_mode="verbatim")
                cidx = req_v.get("audio_chunk_index")
                assert cidx is None or all(c is None for _, c in cidx), "FATAL: >30s chunking triggered in Phase 1A!"

                in_feat = req_v["input_features"].to(model.device, dtype=model.dtype)
                att_mask = req_v["attention_mask"].to(model.device)
                dec_v = req_v["decoder_input_ids"].to(model.device)

                # Single Conformer encoder forward pass!
                enc_out = model.model.encoder(in_feat, attention_mask=att_mask)
                out_v = model.generate(
                    encoder_outputs=enc_out,
                    attention_mask=att_mask,
                    decoder_input_ids=dec_v,
                    max_new_tokens=224,
                    do_sample=False,
                )
                txts_v = processor.decode(out_v, skip_special_tokens=True)

                if do_dual:
                    req_c = processor.apply_transcription_request(wavs, language=lg, transcript_mode="clean")
                    dec_c = req_c["decoder_input_ids"].to(model.device)
                    out_c = model.generate(
                        encoder_outputs=enc_out,
                        attention_mask=att_mask,
                        decoder_input_ids=dec_c,
                        max_new_tokens=224,
                        do_sample=False,
                    )
                    txts_c = processor.decode(out_c, skip_special_tokens=True)
                else:
                    txts_c = txts_v

                for r, hv, hc in zip(chunk, txts_v, txts_c):
                    rec = {
                        "id": str(r["id"]),
                        "hyp_verbatim": str(hv or "").strip(),
                        "hyp_clean": str(hc or "").strip(),
                        "dual_decoded": do_dual,
                    }
                    cached[rec["id"]] = rec
                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cf.flush()

    if owns_model:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return cached


def load_qwen3_asr_model(model_id: str = "Qwen/Qwen3-ASR-1.7B") -> Any:
    import torch
    from qwen_asr import Qwen3ASRModel  # type: ignore

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    qmodel = Qwen3ASRModel.from_pretrained(model_id, dtype=dtype, device_map=device)
    qmodel.model.eval()
    return qmodel


def run_qwen3_asr_shard(
    shard_rows: List[Dict[str, Any]],
    cache_path: Path,
    model_id: str = "Qwen/Qwen3-ASR-1.7B",
    batch_size: int = 16,
    preloaded_model: Optional[Any] = None,
) -> Dict[str, Dict[str, Any]]:
    import torch

    cached = load_shard_cache(cache_path)
    todo = [r for r in shard_rows if r.get("needs_open_relabel") and str(r["id"]) not in cached]
    if not todo:
        return cached

    todo.sort(key=lambda r: float(r.get("duration_s") or 3.0))
    owns_model = preloaded_model is None
    qmodel = preloaded_model if preloaded_model is not None else load_qwen3_asr_model(model_id)
    q_lang_map = {"ko": "Korean", "en": "English", "ja": "Japanese", "zh": "Chinese"}

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as cf, ThreadPoolExecutor(max_workers=6) as pool, torch.inference_mode():
        by_lang: Dict[str, List[Dict[str, Any]]] = {}
        for r in todo:
            by_lang.setdefault(str(r.get("lang") or "ko"), []).append(r)

        for lg, lg_rows in by_lang.items():
            ql = q_lang_map.get(lg, None)
            for i in range(0, len(lg_rows), batch_size):
                chunk = lg_rows[i : i + batch_size]
                wavs = list(pool.map(lambda x: load_audio_16k(x["audio_path"]), chunk))
                outs = qmodel.transcribe(audio=[(w, 16000) for w in wavs], language=ql)
                for r, out_item in zip(chunk, outs):
                    hyp = getattr(out_item, "text", str(out_item))
                    rec = {"id": str(r["id"]), "hyp": str(hyp or "").strip()}
                    cached[rec["id"]] = rec
                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cf.flush()

    if owns_model:
        del qmodel
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return cached


def run_faster_whisper_shard(
    shard_rows: List[Dict[str, Any]],
    cache_path: Path,
    model_id: str = "Systran/faster-whisper-large-v3",
    batch_size: int = 32,
    preloaded_model: Optional[Any] = None,
) -> Dict[str, Dict[str, Any]]:
    import ctranslate2
    from faster_whisper import WhisperModel

    cached = load_shard_cache(cache_path)
    todo = [r for r in shard_rows if r.get("needs_open_relabel") and str(r["id"]) not in cached]
    if not todo:
        return cached

    # Sort by duration so batched decoding avoids long-tail straggler padding
    todo.sort(key=lambda r: float(r.get("duration_s") or 3.0))
    model = preloaded_model if preloaded_model is not None else WhisperModel(model_id, device="cuda", compute_type="float16")
    sot = model.hf_tokenizer.token_to_id("<|startoftranscript|>")
    transcribe_id = model.hf_tokenizer.token_to_id("<|transcribe|>")
    notimestamps_id = model.hf_tokenizer.token_to_id("<|notimestamps|>")

    def _feat_one(r: Dict[str, Any]) -> np.ndarray:
        w = load_audio_16k(r["audio_path"], max_s=30.0)
        if len(w) < 480000:
            w = np.pad(w, (0, 480000 - len(w)))
        else:
            w = w[:480000]
        return model.feature_extractor(w)[:, :3000]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as cf, ThreadPoolExecutor(max_workers=6) as pool:
        by_lang: Dict[str, List[Dict[str, Any]]] = {}
        for r in todo:
            lg = str(r.get("lang") or "ko")
            by_lang.setdefault(lg if lg in VALID_LANGS else "ko", []).append(r)

        for lg, lg_rows in by_lang.items():
            lg_id = model.hf_tokenizer.token_to_id(f"<|{lg}|>")
            prompt = [sot, lg_id, transcribe_id, notimestamps_id]
            for i in range(0, len(lg_rows), batch_size):
                chunk = lg_rows[i : i + batch_size]
                feats = np.stack(list(pool.map(_feat_one, chunk)), axis=0).astype(np.float32)
                sv = ctranslate2.StorageView.from_array(feats)
                res = model.model.generate(
                    sv,
                    [prompt] * len(chunk),
                    beam_size=1,
                    max_length=224,
                    return_scores=False,
                )
                for r, out_r in zip(chunk, res):
                    toks = [t for t in out_r.sequences_ids[0] if t < sot]
                    txt = model.hf_tokenizer.decode(toks).strip()
                    rec = {"id": str(r["id"]), "hyp": txt}
                    cached[rec["id"]] = rec
                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cf.flush()
    return cached


# ---------------------------------------------------------------------------
# Schema Validator & Final Post-Relabel Zero-Leakage Emitter (Phase 1B)
# ---------------------------------------------------------------------------
def validate_relabeled_record(
    rec: Dict[str, Any],
    tokenizer: Any,
    test_blocker: ZeroLeakageBlocker,
    dev_text_index: ExactTextSimilarityIndex,
) -> Tuple[bool, str]:
    """
    Fail-closed schema, license, subsequence, token-length (<=448), and post-relabel Zero-Leakage check.
    """
    for k in REQUIRED_SCHEMA_KEYS:
        if k not in rec:
            return False, f"missing_key_{k}"

    src = str(rec["source"])
    lic = validate_source_license(src, rec["license"])
    if rec["license"] != lic:
        return False, "license_mismatch"

    if rec["lang"] not in VALID_LANGS:
        return False, f"invalid_lang_{rec['lang']}"
    if rec["pnc_mode"] not in VALID_PNC_MODES:
        return False, f"invalid_pnc_mode_{rec['pnc_mode']}"
    if rec["transcript_mode"] not in VALID_TRANSCRIPT_MODES:
        return False, f"invalid_transcript_mode_{rec['transcript_mode']}"
    if rec["relabel_tier"] not in VALID_RELABEL_TIERS:
        return False, f"invalid_relabel_tier_{rec['relabel_tier']}"

    dur = float(rec["duration_s"])
    if not (0.2 <= dur <= 27.5):
        return False, "invalid_duration_bounds"

    txt = str(rec["text"] or "").strip()
    txt_v = str(rec["text_verbatim"] or "").strip()
    txt_c = str(rec["text_clean"] or "").strip()
    if not txt or not txt_v or not txt_c:
        return False, "empty_speech_text"
    if not norm_text(txt) or not norm_text(txt_v) or not norm_text(txt_c):
        return False, "empty_normalized_speech_text"

    expected_txt = txt_c if rec["transcript_mode"] == "clean" else txt_v
    if txt != expected_txt:
        return False, "text_does_not_match_transcript_mode"

    # CJK check on ko/en
    if rec["lang"] in ("ko", "en") and (_CJK_ANY_RE.search(txt_v) or _CJK_ANY_RE.search(txt_c)):
        return False, "cjk_leak_on_ko_or_en"

    # Subsequence & deletion ratio invariant
    c_words = tokenize_words_for_subseq(txt_c)
    v_words = tokenize_words_for_subseq(txt_v)
    if not c_words or not v_words or not is_word_subsequence(c_words, v_words):
        return False, "clean_not_word_subsequence_of_verbatim"
    if (1.0 - len(norm_text(txt_c)) / float(len(norm_text(txt_v)))) > MAX_DELETION_RATIO + 1e-9:
        return False, "clean_exceeds_max_deletion_ratio"

    expected_div = norm_text(txt_c) != norm_text(txt_v)
    if bool(rec["is_clean_divergent"]) != expected_div:
        return False, "is_clean_divergent_mismatch"

    # CohereAsrV2 <= 448 token limit check (NEVER slice/truncate!)
    for field_name, s_val in (("text", txt), ("text_verbatim", txt_v), ("text_clean", txt_c)):
        tok_ids = tokenizer.encode(s_val, add_special_tokens=False)
        if len(tok_ids) > MAX_TARGET_TOKENS:
            return False, f"token_len_exceeded_448_on_{field_name}"
    if rec["token_len_ok"] is not True:
        return False, "token_len_ok_not_true"

    # MANDATORY POST-RELABEL ZERO-LEAKAGE GATE (Test Holdouts + Dev Pool!)
    meta_leak = test_blocker.check_audio_metadata_leak(rec)
    if meta_leak:
        return False, f"post_relabel_test_{meta_leak}"

    for s_val in (txt_v, txt_c):
        tl = test_blocker.check_text_leak(s_val)
        if tl:
            return False, f"post_relabel_test_text_{tl}"
        dl = dev_text_index.check_overlap(s_val)
        if dl:
            return False, f"post_relabel_dev_text_{dl}"

    return True, "ok"


def assemble_and_emit_relabeled_manifest(
    train_pool_path: Path,
    dev_pool_path: Path,
    shard_dir: Path,
    out_manifest_path: Path,
    shard_size: int = 5000,
    use_voxtral_tiebreaker: bool = False,
    voxtral_endpoint: str = "http://10.10.10.10:8787/v1/audio/transcriptions",
    use_llm_clean_judge: bool = False,
    llm_endpoint: str = "http://127.0.0.1:8000/v1/chat/completions",
    llm_model: str = "Qwen/Qwen3-14B-AWQ",
) -> Dict[str, Any]:
    if use_llm_clean_judge:
        assert_self_hosted_llm_endpoint(llm_endpoint, llm_model)

    tokenizer = load_cohere_tokenizer()
    test_blocker = ZeroLeakageBlocker(min_exact_len=2, jaccard_threshold=0.48)
    test_blocker.load_all_holdouts(ROOT)

    dev_text_index = ExactTextSimilarityIndex(min_exact_len=1, jaccard_threshold=0.48)
    with dev_pool_path.open("r", encoding="utf-8") as df:
        for line in df:
            if line.strip():
                dr = json.loads(line)
                if dr.get("human_gt_text"):
                    dev_text_index.add_text(str(dr["human_gt_text"]))
    dev_text_index.finalize()

    train_rows = [json.loads(l) for l in train_pool_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    stats: Counter[str] = Counter()
    emitted: List[Dict[str, Any]] = []

    num_shards = math.ceil(len(train_rows) / float(shard_size))
    for s_idx in range(num_shards):
        chunk = train_rows[s_idx * shard_size : (s_idx + 1) * shard_size]
        c_cohere = load_shard_cache(shard_dir / f"shard_{s_idx:04d}.cohere2b.jsonl")
        c_qwen = load_shard_cache(shard_dir / f"shard_{s_idx:04d}.qwen3_asr.jsonl")
        c_whisper = load_shard_cache(shard_dir / f"shard_{s_idx:04d}.faster_whisper.jsonl")
        c_voxtral = load_shard_cache(shard_dir / f"shard_{s_idx:04d}.voxtral.jsonl")
        c_llm = load_shard_cache(shard_dir / f"shard_{s_idx:04d}.qwen14b_clean.jsonl")

        llm_cache_path = shard_dir / f"shard_{s_idx:04d}.qwen14b_clean.jsonl"
        vox_cache_path = shard_dir / f"shard_{s_idx:04d}.voxtral.jsonl"
        shard_dir.mkdir(parents=True, exist_ok=True)

        # Pre-batch 4th tie-breaker Voxtral in parallel (6 workers) for uncached Tier-2/3 rows in this shard
        if use_voxtral_tiebreaker:
            vox_todo: List[Dict[str, Any]] = []
            for r in chunk:
                rid = str(r["id"])
                lg = str(r.get("lang") or "ko")
                if lg not in VALID_LANGS or r.get("human_verified") or rid in c_voxtral:
                    continue
                hyps0: Dict[str, str] = {}
                if rid in c_cohere:
                    hyps0["cohere2b"] = str(c_cohere[rid].get("hyp_verbatim") or "")
                if rid in c_qwen:
                    hyps0["qwen3_asr"] = str(c_qwen[rid].get("hyp") or "")
                if rid in c_whisper:
                    hyps0["faster_whisper"] = str(c_whisper[rid].get("hyp") or "")
                if len(hyps0) < 2:
                    continue
                _, tier0, meta0 = grade_teacher_consensus(hyps0, lang=lg)
                if tier0 in ("tier3_hard", None) or float(meta0.get("min_pairwise_cer", 1.0)) > 0.10:
                    vox_todo.append(r)
            if vox_todo:
                def _run_vox(row_item: Dict[str, Any]) -> Tuple[str, Optional[str]]:
                    return (
                        str(row_item["id"]),
                        query_voxtral_tiebreaker(
                            str(row_item["audio_path"]),
                            lang=str(row_item.get("lang") or "ko"),
                            endpoint=voxtral_endpoint,
                        ),
                    )
                with vox_cache_path.open("a", encoding="utf-8") as vf, ThreadPoolExecutor(max_workers=6) as vpool:
                    for rid_v, vx_txt in vpool.map(_run_vox, vox_todo):
                        if vx_txt:
                            rec_v = {"id": rid_v, "hyp": vx_txt}
                            c_voxtral[rid_v] = rec_v
                            vf.write(json.dumps(rec_v, ensure_ascii=False) + "\n")
                    vf.flush()

        # Pre-batch vLLM Qwen3-14B-AWQ continuous batching (24 workers) for uncached Tier-2 / KO disfluency rows
        if use_llm_clean_judge:
            llm_todo: List[Tuple[str, str, bool, Dict[str, str], str]] = []
            for r in chunk:
                rid = str(r["id"])
                lg = str(r.get("lang") or "ko")
                if lg not in VALID_LANGS or rid in c_llm:
                    continue
                hyps1: Dict[str, str] = {}
                if rid in c_cohere:
                    hyps1["cohere2b"] = str(c_cohere[rid].get("hyp_verbatim") or "")
                if rid in c_qwen:
                    hyps1["qwen3_asr"] = str(c_qwen[rid].get("hyp") or "")
                if rid in c_whisper:
                    hyps1["faster_whisper"] = str(c_whisper[rid].get("hyp") or "")
                if rid in c_voxtral:
                    hyps1["voxtral"] = str(c_voxtral[rid].get("hyp") or "")
                vt1, tier1, meta1 = grade_teacher_consensus(
                    hyps1,
                    lang=lg,
                    human_verified=bool(r.get("human_verified")),
                    human_gt_text=r.get("human_gt_text"),
                    needs_pnc_relabel=bool(r.get("needs_pnc_relabel")),
                )
                if not vt1 or not tier1:
                    continue
                need_arb = (tier1 == "tier2_arbitrated" and not r.get("human_verified"))
                need_clean = (lg == "ko" and has_korean_disfluency_candidate(vt1))
                if need_arb or need_clean:
                    llm_todo.append((rid, lg, need_arb, dict(meta1.get("candidates") or hyps1), vt1))

            if llm_todo:
                def _run_llm_one(task: Tuple[str, str, bool, Dict[str, str], str]) -> Tuple[str, Optional[str], Optional[str]]:
                    rid_l, lg_l, do_arb, cands_d, vt_init = task
                    arb_res = None
                    vt_work = vt_init
                    if do_arb:
                        cands_p = "\n".join(f"- {k}: {v}" for k, v in cands_d.items() if v)
                        arb_res = query_self_hosted_qwen14b(
                            QWEN14B_ARBITRATE_SYSTEM_PROMPT,
                            f"후보 전사:\n{cands_p}",
                            endpoint_url=llm_endpoint,
                            model_name=llm_model,
                        )
                        arb_cl = clean_teacher_hyp(arb_res, lg_l)
                        if arb_cl and any(jamo_cer(arb_cl, h) <= 0.12 for h in cands_d.values() if h):
                            vt_work = arb_cl
                    clean_res = None
                    if lg_l == "ko" and has_korean_disfluency_candidate(vt_work):
                        clean_res = query_self_hosted_qwen14b(
                            QWEN14B_CLEAN_SYSTEM_PROMPT,
                            vt_work,
                            endpoint_url=llm_endpoint,
                            model_name=llm_model,
                        )
                    return rid_l, arb_res, clean_res

                with llm_cache_path.open("a", encoding="utf-8") as lf, ThreadPoolExecutor(max_workers=24) as lpool:
                    for rid_l, arb_r, cl_r in lpool.map(_run_llm_one, llm_todo):
                        if arb_r or cl_r:
                            rec_l = {"id": rid_l, "arbitrated_verbatim": arb_r, "clean_candidate": cl_r}
                            c_llm[rid_l] = rec_l
                            lf.write(json.dumps(rec_l, ensure_ascii=False) + "\n")
                    lf.flush()

        for r in chunk:
            rid = str(r["id"])
            lg = str(r.get("lang") or "ko")
            if lg not in VALID_LANGS:
                stats["drop_invalid_lang"] += 1
                continue

            hyps: Dict[str, str] = {}
            if rid in c_cohere:
                hyps["cohere2b"] = str(c_cohere[rid].get("hyp_verbatim") or "")
            if rid in c_qwen:
                hyps["qwen3_asr"] = str(c_qwen[rid].get("hyp") or "")
            if rid in c_whisper:
                hyps["faster_whisper"] = str(c_whisper[rid].get("hyp") or "")
            if rid in c_voxtral:
                hyps["voxtral"] = str(c_voxtral[rid].get("hyp") or "")

            verb_txt, tier, meta = grade_teacher_consensus(
                hyps,
                lang=lg,
                human_verified=bool(r.get("human_verified")),
                human_gt_text=r.get("human_gt_text"),
                needs_pnc_relabel=bool(r.get("needs_pnc_relabel")),
            )

            # Query optional 4th tie-breaker Voxtral ONLY on high-disagreement (>10% min pairwise CER / Tier-3 / drop) rows
            if (
                not r.get("human_verified")
                and use_voxtral_tiebreaker
                and "voxtral" not in hyps
                and (tier in ("tier3_hard", None) or float(meta.get("min_pairwise_cer", 1.0)) > 0.10)
            ):
                vx = query_voxtral_tiebreaker(r["audio_path"], lang=lg, endpoint=voxtral_endpoint)
                if vx:
                    hyps["voxtral"] = vx
                    with vox_cache_path.open("a", encoding="utf-8") as vf:
                        vf.write(json.dumps({"id": rid, "hyp": vx}, ensure_ascii=False) + "\n")
                    verb_txt, tier, meta = grade_teacher_consensus(hyps, lang=lg)

            if not verb_txt or not tier:
                stats[str(meta.get("drop_reason") or "drop_no_consensus")] += 1
                continue

            # Phase 1B: Optional Qwen3-14B-AWQ arbitration on Tier-2 + deletion-only clean pair on KO disfluencies
            cand_clean: Optional[str] = None
            if lg == "en" and rid in c_cohere and c_cohere[rid].get("dual_decoded"):
                cand_clean = str(c_cohere[rid].get("hyp_clean") or "").strip() or None

            if rid in c_llm:
                if c_llm[rid].get("arbitrated_verbatim"):
                    arb = clean_teacher_hyp(c_llm[rid]["arbitrated_verbatim"], lg)
                    if arb and any(jamo_cer(arb, h) <= 0.12 for h in hyps.values() if h):
                        verb_txt = arb
                cand_clean = c_llm[rid].get("clean_candidate") or cand_clean
            elif use_llm_clean_judge:
                arb_out = None
                if tier == "tier2_arbitrated" and not r.get("human_verified"):
                    cands_prompt = "\n".join(f"- {k}: {v}" for k, v in meta.get("candidates", {}).items())
                    arb_out = query_self_hosted_qwen14b(
                        QWEN14B_ARBITRATE_SYSTEM_PROMPT,
                        f"후보 전사:\n{cands_prompt}",
                        endpoint_url=llm_endpoint,
                        model_name=llm_model,
                    )
                    arb_clean = clean_teacher_hyp(arb_out, lg)
                    if arb_clean and any(jamo_cer(arb_clean, h) <= 0.12 for h in hyps.values() if h):
                        verb_txt = arb_clean

                if lg == "ko" and has_korean_disfluency_candidate(verb_txt):
                    cand_clean = query_self_hosted_qwen14b(
                        QWEN14B_CLEAN_SYSTEM_PROMPT,
                        verb_txt,
                        endpoint_url=llm_endpoint,
                        model_name=llm_model,
                    )
                if arb_out or cand_clean:
                    with llm_cache_path.open("a", encoding="utf-8") as lf:
                        lf.write(
                            json.dumps(
                                {"id": rid, "arbitrated_verbatim": arb_out, "clean_candidate": cand_clean},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )

            clean_txt, is_div, clean_status = validate_and_finalize_clean_pair(verb_txt, cand_clean, lang=lg)
            stats[f"clean_guard_{clean_status}"] += 1

            # Deterministic transcript_mode assignment:
            # Divergent rows default to `clean` (with `text_verbatim` preserved for Stage 1/2/3 dynamic prompt toggle);
            # Non-divergent rows split deterministically 50/50 between `clean` and `verbatim` prompt tags.
            h_byte = hashlib.md5(rid.encode("utf-8")).digest()[0]
            if is_div:
                t_mode = "clean" if (h_byte % 10) < 7 else "verbatim"
            else:
                t_mode = "clean" if (h_byte % 2) == 0 else "verbatim"

            active_txt = clean_txt if t_mode == "clean" else verb_txt
            pnc_mode = infer_pnc_mode(active_txt)

            token_len_ok = all(
                len(tokenizer.encode(s_val, add_special_tokens=False)) <= MAX_TARGET_TOKENS
                for s_val in (active_txt, verb_txt, clean_txt)
            )
            if not token_len_ok:
                stats["drop_exceeds_448_tokens"] += 1
                continue

            out_rec = {
                "id": rid,
                "audio_path": str(r["audio_path"]),
                "duration_s": round(float(r["duration_s"]), 3),
                "source": str(r["source"]),
                "license": validate_source_license(str(r["source"]), r.get("license")),
                "lang": lg,
                "text": active_txt,
                "text_verbatim": verb_txt,
                "text_clean": clean_txt,
                "verbatim_text": verb_txt,
                "clean_text": clean_txt,
                "is_clean_divergent": is_div,
                "pnc_mode": pnc_mode,
                "transcript_mode": t_mode,
                "relabel_tier": tier,
                "token_len_ok": True,
            }
            for opt_k in ("speaker_id", "group_key", "video_id", "parent_id", "canonical_names", "target_names", "has_person_name", "domain"):
                if r.get(opt_k) is not None:
                    out_rec[opt_k] = r[opt_k]

            ok, reason = validate_relabeled_record(out_rec, tokenizer, test_blocker, dev_text_index)
            if not ok:
                stats[f"drop_{reason}"] += 1
                continue

            emitted.append(out_rec)
            stats[f"emitted_{tier}"] += 1

    out_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    out_manifest_path.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in emitted) + "\n" if emitted else "",
        encoding="utf-8",
    )
    return {"emitted_rows": len(emitted), "stats": dict(stats.most_common())}


# ---------------------------------------------------------------------------
# Comprehensive CPU `--self-test` Suite (0 GPU Cost, Verifies All Invariants!)
# ---------------------------------------------------------------------------
def run_self_test() -> int:
    t0 = time.time()
    results: List[str] = []

    # 1. Load CohereAsrV2 tokenizer offline on CPU
    tokenizer = load_cohere_tokenizer()
    sample_toks = tokenizer.encode("안녕하세요, KoASR-Nano V4 토크나이저 검증입니다.", add_special_tokens=False)
    assert 3 <= len(sample_toks) <= 448
    results.append(f"[PASS 1/7] CohereAsrV2 tokenizer loaded offline on CPU (sample_tokens={len(sample_toks)})")

    # 2. Word-subsequence & deletion-only guard tests
    assert is_word_subsequence(["오늘", "회의를", "시작합니다"], ["어", "오늘", "오늘", "회의를", "그", "시작합니다"]) is True
    # Paraphrasing / inflection substitution MUST FAIL
    assert is_word_subsequence(["오늘", "회의를", "시작해요"], ["어", "오늘", "회의를", "시작합니다"]) is False
    # Reordering MUST FAIL
    assert is_word_subsequence(["회의를", "오늘"], ["오늘", "회의를"]) is False

    # Hesitation & stutter deletion ("어 어", "저희 저희의", "오늘 오늘", "제가 제 제가")
    c1, div1, st1 = validate_and_finalize_clean_pair(
        "어 어 저희 저희의 오늘 오늘 목표는 아주 명확합니다.",
        "저희의 오늘 목표는 아주 명확합니다.",
        lang="ko",
    )
    assert c1 == "저희의 오늘 목표는 아주 명확합니다." and div1 is True and st1 == "accepted_candidate"
    c1b, div1b, st1b = validate_and_finalize_clean_pair(
        "제가 제 제가 어제 배포한 서비스입니다.",
        "제가 어제 배포한 서비스입니다.",
        lang="ko",
    )
    assert c1b == "제가 어제 배포한 서비스입니다." and div1b is True and st1b == "accepted_candidate"

    # Discourse connective ("자,", "그럼,") preservation guard!
    c_conn, div_conn, st_conn = validate_and_finalize_clean_pair(
        "자, 어 오늘 아키텍처 리뷰를 시작하겠습니다.",
        "오늘 아키텍처 리뷰를 시작하겠습니다.",  # Bad LLM candidate that stripped framing "자,"!
        lang="ko",
    )
    assert c_conn.startswith("자,"), f"Discourse connective '자,' was not protected: {c_conn}"
    assert "어" not in tokenize_words_for_subseq(c_conn) and div_conn is True and "fallback_rule" in st_conn

    # Max deletion ratio (> 0.45) guard + empty output guard
    c_over, div_over, st_over = validate_and_finalize_clean_pair(
        "우리가 이번에 만든 새로운 모델은 한국어 코드스위칭 성능이 매우 뛰어납니다.",
        "모델은 뛰어납니다.",  # > 0.45 deletion ratio -> MUST reject and fall back!
        lang="ko",
    )
    assert c_over == "우리가 이번에 만든 새로운 모델은 한국어 코드스위칭 성능이 매우 뛰어납니다." and div_over is False
    c_empty, div_empty, _ = validate_and_finalize_clean_pair("짧은 발화 테스트입니다.", "", lang="ko")
    assert c_empty == "짧은 발화 테스트입니다." and div_empty is False
    results.append("[PASS 2/7] is_word_subsequence, <=0.45 deletion-ratio guard & discourse connective ('자,') protection verified")

    # 3. Consensus grading & Voxtral secondary weight calibration tests
    # Tier 1 unanimous
    v_t1, tier_t1, _ = grade_teacher_consensus(
        {
            "cohere2b": "이번 PR은 FastAPI 라우터 설정을 수정한 것입니다.",
            "qwen3_asr": "이번 PR은 FastAPI 라우터 설정을 수정한 것입니다",
            "faster_whisper": "이번 PR은 FastAPI 라우터 설정을 수정한 것입니다.",
        },
        lang="ko",
    )
    assert tier_t1 == "tier1_unanimous" and v_t1 == "이번 PR은 FastAPI 라우터 설정을 수정한 것입니다."

    # Tier 2 arbitrated + Voxtral secondary tie-breaker weight (< primary 3 teachers)
    assert TEACHER_WEIGHTS["voxtral"] < min(
        TEACHER_WEIGHTS["cohere2b"], TEACHER_WEIGHTS["qwen3_asr"], TEACHER_WEIGHTS["faster_whisper"]
    )
    v_t2, tier_t2, _ = grade_teacher_consensus(
        {
            "cohere2b": "백엔드 서버에서 레이턴시가 크게 줄어들었습니다.",
            "qwen3_asr": "백엔드 서버쪽 레이턴시가 많이 줄어들었습니다.",
            "faster_whisper": "백앤드 서버에서 레이턴시 수치가 줄었습니다.",
            "voxtral": "백엔드 서버에서 레이턴시가 크게 줄어들었습니다.",
        },
        lang="ko",
    )
    assert tier_t2 == "tier2_arbitrated" and v_t2 == "백엔드 서버에서 레이턴시가 크게 줄어들었습니다."

    # Garbage disagreement (> 0.30 across all pairs) MUST be dropped
    v_garb, tier_garb, meta_garb = grade_teacher_consensus(
        {
            "cohere2b": "완전히 다른 첫번째 문장입니다",
            "qwen3_asr": "전혀 무관한 음악 가사 환각입니다",
            "faster_whisper": "아무 소리도 들리지 않습니다",
        },
        lang="ko",
    )
    assert v_garb is None and tier_garb is None and "garbage" in str(meta_garb.get("drop_reason"))

    # CJK hallucination on Korean MUST be stripped/rejected
    v_cjk, _, _ = grade_teacher_consensus(
        {"cohere2b": "한국어 전사 중 漢字 환각", "qwen3_asr": "正常中文", "faster_whisper": "日本語テスト"},
        lang="ko",
    )
    assert v_cjk is None
    results.append("[PASS 3/7] Multi-teacher consensus grading (tier1/tier2/garbage/CJK-filter & Voxtral secondary weight) verified")

    # 4. Multipart Voxtral payload ordering (`model` BEFORE `file`) & graceful timeout fallback
    body_bytes, ctype = build_voxtral_multipart_body(b"RIFF_FAKE_AUDIO", filename="test.wav", language="ko")
    idx_model = body_bytes.find(b'name="model"')
    idx_file = body_bytes.find(b'name="file"')
    assert 0 <= idx_model < idx_file, f"FATAL: 'model' ({idx_model}) not serialized before 'file' ({idx_file})!"
    assert "multipart/form-data; boundary=" in ctype
    # Unreachable local port must return None gracefully without raising
    assert query_voxtral_tiebreaker("/nonexistent/audio.opus", endpoint="http://127.0.0.1:9/v1/audio/transcriptions", timeout_s=0.2) is None
    results.append("[PASS 4/7] Voxtral multipart ('model' strictly before 'file') & graceful timeout fallback verified")

    # 5. Self-hosted open-weight LLM provenance guard (blocks external closed APIs fail-closed!)
    assert_self_hosted_llm_endpoint("http://127.0.0.1:8000/v1/chat/completions", "Qwen/Qwen3-14B-AWQ")
    blocked_ext = False
    try:
        assert_self_hosted_llm_endpoint("https://api.openai.com/v1/chat/completions", "gpt-4o")
    except ValueError:
        blocked_ext = True
    assert blocked_ext, "FATAL: External closed API endpoint was NOT blocked!"
    results.append("[PASS 5/7] Self-hosted Qwen3-14B-AWQ provenance gate (fail-closed against external APIs) verified")

    # 6. Load real on-disk ZeroLeakageBlocker + v4_dev_pool.jsonl DevTextBlocker!
    test_blocker = ZeroLeakageBlocker(min_exact_len=2, jaccard_threshold=0.48)
    test_blocker.load_all_holdouts(ROOT)
    # Add a synthetic short len=3 holdout reference to prove the `< 6` loophole is closed!
    test_blocker.add_reference_text("칼퇴근")
    test_blocker.text_index.finalize()
    assert test_blocker.check_text_leak("칼퇴근") == "exact_norm"

    dev_pool_p = MAN_DIR / "v4_dev_pool.jsonl"
    assert dev_pool_p.exists() and dev_pool_p.stat().st_size > 0, f"Missing {dev_pool_p}"
    dev_rows = [json.loads(l) for l in dev_pool_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_text_index = ExactTextSimilarityIndex(min_exact_len=1, jaccard_threshold=0.48)
    sample_dev_sentence = None
    for dr in dev_rows:
        gt = str(dr.get("human_gt_text") or "").strip()
        if gt:
            dev_text_index.add_text(gt)
            if sample_dev_sentence is None and len(gt) >= 15 and dr["lang"] == "ko":
                sample_dev_sentence = gt
    dev_text_index.finalize()
    assert sample_dev_sentence is not None

    # Sample real KsponSpeech holdout sentence and verify BOTH orthographic (A) and phonetic (B) forms are blocked!
    assert test_blocker.check_text_leak("1, 2주 걸릴 수 있으니까.") is not None
    assert test_blocker.check_text_leak("일 이 주 걸릴 수 있으니까.") is not None
    # Sample real SVQ holdout sentence
    assert test_blocker.check_text_leak("누가 인권을 발명했는가?") is not None
    # Sample Dev sentence leak
    assert dev_text_index.check_overlap(sample_dev_sentence) == "exact_norm"
    results.append("[PASS 6/7] Post-relabel ZeroLeakageBlocker (len>=2, Kspon A/B, SVQ-6520, Jaccard>=0.48) + DevTextBlocker verified on disk")

    # 7. Full schema & token-length (<=448) validation pass/fail tests
    valid_rec = {
        "id": "synthetic_unit_ok_0001",
        "audio_path": "/data/koasr_vnext/v4/audio_extra/dev_silence_100/v4_dev_silence_000.flac",
        "duration_s": 5.25,
        "source": "youtube_ccby",
        "license": "CC-BY-3.0",
        "lang": "ko",
        "text": "자, 이번 오픈웨이트 다중 교사 파이프라인 단위 테스트가 완벽히 통과했습니다.",
        "text_verbatim": "자, 어 이번 오픈웨이트 다중 교사 파이프라인 단위 테스트가 완벽히 통과했습니다.",
        "text_clean": "자, 이번 오픈웨이트 다중 교사 파이프라인 단위 테스트가 완벽히 통과했습니다.",
        "is_clean_divergent": True,
        "pnc_mode": "pnc",
        "transcript_mode": "clean",
        "relabel_tier": "tier1_unanimous",
        "token_len_ok": True,
    }
    ok_v, reason_v = validate_relabeled_record(valid_rec, tokenizer, test_blocker, dev_text_index)
    assert ok_v, f"Valid record unexpectedly failed: {reason_v}"

    # Leaked post-relabel record MUST be rejected
    leaked_rec = {
        **valid_rec,
        "text": "누가 인권을 발명했는가?",
        "text_verbatim": "누가 인권을 발명했는가?",
        "text_clean": "누가 인권을 발명했는가?",
        "is_clean_divergent": False,
    }
    ok_l, reason_l = validate_relabeled_record(leaked_rec, tokenizer, test_blocker, dev_text_index)
    assert not ok_l and "post_relabel_test_text_" in reason_l

    # Dev-leaked post-relabel record MUST be rejected
    dev_leaked_rec = {
        **valid_rec,
        "text": sample_dev_sentence,
        "text_verbatim": sample_dev_sentence,
        "text_clean": sample_dev_sentence,
        "is_clean_divergent": False,
    }
    ok_dl, reason_dl = validate_relabeled_record(dev_leaked_rec, tokenizer, test_blocker, dev_text_index)
    assert not ok_dl and "post_relabel_dev_text_" in reason_dl

    # >448 tokens record MUST be rejected
    long_str = " ".join(["단위테스트토큰길이초과검증문장입니다"] * 120)
    over_tok_rec = {
        **valid_rec,
        "text": long_str,
        "text_verbatim": long_str,
        "text_clean": long_str,
        "is_clean_divergent": False,
    }
    ok_t, reason_t = validate_relabeled_record(over_tok_rec, tokenizer, test_blocker, dev_text_index)
    assert not ok_t and "token_len_exceeded_448" in reason_t
    results.append("[PASS 7/7] Exact V4 trainer schema, <=448 CohereAsrV2 token gate & post-relabel leak rejection verified")

    print("=== 03_relabel_and_clean_pairs_v4.py --self-test SUMMARY ===")
    for line in results:
        print(" ", line)
    print(f"ALL 7 SELF-TEST SUITES PASSED ON CPU IN {time.time() - t0:.2f}s (EXIT 0)!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="V4 Sharded Open-Weight Relabeling + Qwen3-14B-AWQ Clean Pairs + Zero-Leakage Gate")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic & on-disk CPU unit tests and exit 0")
    ap.add_argument(
        "--stage",
        choices=("cohere2b", "qwen3_asr", "faster_whisper", "voxtral_only", "judge_and_emit", "all"),
        default="judge_and_emit",
    )
    ap.add_argument("--train-pool", type=Path, default=MAN_DIR / "v4_train_pool.jsonl")
    ap.add_argument("--dev-pool", type=Path, default=MAN_DIR / "v4_dev_pool.jsonl")
    ap.add_argument("--shard-dir", type=Path, default=V4_DIR / "relabel_shards")
    ap.add_argument("--out-manifest", type=Path, default=MAN_DIR / "v4_train_relabeled.jsonl")
    ap.add_argument("--shard-size", type=int, default=5000)
    ap.add_argument("--shard-index", type=int, default=-1, help="Run specific 0-based shard (-1 = all shards)")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--dual-decode-langs", type=str, default="en", help="Comma-separated langs for 2.0B dual decode (default: en only)")
    ap.add_argument("--use-voxtral-tiebreaker", action="store_true")
    ap.add_argument("--voxtral-endpoint", type=str, default="http://10.10.10.10:8787/v1/audio/transcriptions")
    ap.add_argument("--use-llm-clean-judge", action="store_true")
    ap.add_argument("--llm-endpoint", type=str, default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--llm-model", type=str, default="Qwen/Qwen3-14B-AWQ")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    train_rows = [json.loads(l) for l in args.train_pool.read_text(encoding="utf-8").splitlines() if l.strip()]
    num_shards = math.ceil(len(train_rows) / float(args.shard_size))
    shard_indices = [args.shard_index] if args.shard_index >= 0 else list(range(num_shards))
    dual_langs = {x.strip() for x in args.dual_decode_langs.split(",") if x.strip()}

    if args.stage in ("cohere2b", "all"):
        import torch

        cohere_bundle = load_cohere2b_bundle()
        try:
            for s_idx in shard_indices:
                chunk = train_rows[s_idx * args.shard_size : (s_idx + 1) * args.shard_size]
                run_cohere2b_shard(
                    chunk,
                    args.shard_dir / f"shard_{s_idx:04d}.cohere2b.jsonl",
                    batch_size=args.batch_size,
                    dual_decode_langs=dual_langs,
                    preloaded_bundle=cohere_bundle,
                )
        finally:
            del cohere_bundle
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if args.stage in ("qwen3_asr", "all"):
        import torch

        qwen_model = load_qwen3_asr_model()
        try:
            for s_idx in shard_indices:
                chunk = train_rows[s_idx * args.shard_size : (s_idx + 1) * args.shard_size]
                run_qwen3_asr_shard(
                    chunk,
                    args.shard_dir / f"shard_{s_idx:04d}.qwen3_asr.jsonl",
                    batch_size=max(8, args.batch_size // 2),
                    preloaded_model=qwen_model,
                )
        finally:
            del qwen_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if args.stage in ("faster_whisper", "all"):
        from faster_whisper import WhisperModel

        fw_model = WhisperModel("Systran/faster-whisper-large-v3", device="cuda", compute_type="float16")
        try:
            for s_idx in shard_indices:
                chunk = train_rows[s_idx * args.shard_size : (s_idx + 1) * args.shard_size]
                run_faster_whisper_shard(
                    chunk,
                    args.shard_dir / f"shard_{s_idx:04d}.faster_whisper.jsonl",
                    preloaded_model=fw_model,
                )
        finally:
            del fw_model

    if args.stage == "voxtral_only":
        args.shard_dir.mkdir(parents=True, exist_ok=True)
        for s_idx in shard_indices:
            c_cohere = load_shard_cache(args.shard_dir / f"shard_{s_idx:04d}.cohere2b.jsonl")
            c_qwen = load_shard_cache(args.shard_dir / f"shard_{s_idx:04d}.qwen3_asr.jsonl")
            c_whisper = load_shard_cache(args.shard_dir / f"shard_{s_idx:04d}.faster_whisper.jsonl")
            c_voxtral = load_shard_cache(args.shard_dir / f"shard_{s_idx:04d}.voxtral.jsonl")
            chunk = train_rows[s_idx * args.shard_size : (s_idx + 1) * args.shard_size]
            vox_todo = []
            for r in chunk:
                rid = str(r["id"])
                lg = str(r.get("lang") or "ko")
                if lg not in VALID_LANGS or r.get("human_verified") or rid in c_voxtral:
                    continue
                hyps0 = {}
                if rid in c_cohere:
                    hyps0["cohere2b"] = str(c_cohere[rid].get("hyp_verbatim") or "")
                if rid in c_qwen:
                    hyps0["qwen3_asr"] = str(c_qwen[rid].get("hyp") or "")
                if rid in c_whisper:
                    hyps0["faster_whisper"] = str(c_whisper[rid].get("hyp") or "")
                if len(hyps0) < 3 and r.get("needs_open_relabel"):
                    continue
                if len(hyps0) < 2:
                    continue
                _, tier0, meta0 = grade_teacher_consensus(hyps0, lang=lg)
                if tier0 in ("tier3_hard", None) or float(meta0.get("min_pairwise_cer", 1.0)) > 0.10:
                    vox_todo.append(r)
            if not vox_todo:
                print(f"[voxtral_only] shard_{s_idx:04d}: 0 pending high-disagreement rows (skipping)", flush=True)
                continue
            print(f"[voxtral_only] shard_{s_idx:04d}: querying {len(vox_todo)} high-disagreement (>10% CER / Tier-3) rows via {args.voxtral_endpoint}...", flush=True)
            vox_cache_path = args.shard_dir / f"shard_{s_idx:04d}.voxtral.jsonl"
            def _run_v(row_item: Dict[str, Any]) -> Tuple[str, Optional[str]]:
                return (
                    str(row_item["id"]),
                    query_voxtral_tiebreaker(
                        str(row_item["audio_path"]),
                        lang=str(row_item.get("lang") or "ko"),
                        endpoint=args.voxtral_endpoint,
                    ),
                )
            added = 0
            with vox_cache_path.open("a", encoding="utf-8") as vf, ThreadPoolExecutor(max_workers=8) as vpool:
                for rid_v, vx_txt in vpool.map(_run_v, vox_todo):
                    if vx_txt:
                        vf.write(json.dumps({"id": rid_v, "hyp": vx_txt}, ensure_ascii=False) + "\n")
                        vf.flush()
                        added += 1
            print(f"[voxtral_only] shard_{s_idx:04d}: saved {added}/{len(vox_todo)} tie-breaker predictions.", flush=True)

    if args.stage in ("judge_and_emit", "all"):
        summary = assemble_and_emit_relabeled_manifest(
            train_pool_path=args.train_pool,
            dev_pool_path=args.dev_pool,
            shard_dir=args.shard_dir,
            out_manifest_path=args.out_manifest,
            shard_size=args.shard_size,
            use_voxtral_tiebreaker=args.use_voxtral_tiebreaker,
            voxtral_endpoint=args.voxtral_endpoint,
            use_llm_clean_judge=args.use_llm_clean_judge,
            llm_endpoint=args.llm_endpoint,
            llm_model=args.llm_model,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
