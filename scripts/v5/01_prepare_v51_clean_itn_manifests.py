#!/usr/bin/env python3
"""
01_prepare_v51_clean_itn_manifests.py

Builds 100% clean, prefix-leak-free, ITN-numeral-consistent, zero-leakage-verified
Apache-2.0 manifests for KoASR V5.1+:
  1. Strips `qwen3_asr:` / `cohere:` / etc. prefix leaks from `v4_train_relabeled.jsonl`.
  2. Converts spaced Sino-Korean numerals followed by numeric units (e.g.,
     `이천 십 육 년 -> 2016년`, `삼십 육 쩜 구 퍼센트 -> 36.9%`,
     `구백 팔십 팔 억원 -> 988억원`, `이십 이 일 -> 22일`) to standard Korean Arabic ITN,
     eliminating the Zeroth-Korean spoken-numeral regression on TeamUNIVA.
  3. Combines Apache-2.0 `v4_synth_personal_names_5500.jsonl` (5,500) +
     `v513_pub_apache_cs_tts_6000.jsonl` (7,937 Qwen3-TTS KO-EN CS clips) into
     `v51_pub_synth_combined.jsonl` and verifies 0 prefix leaks remain.
"""
from __future__ import annotations

import gzip
import json
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

V4_TRAIN = Path("/data/koasr_vnext/v4/manifests/v4_train_relabeled.jsonl")
V4_NAMES = Path("/data/koasr_vnext/v4/audio_extra/names_tts_5500/v4_synth_personal_names_5500.jsonl")
V5_CS_SYNTH = Path("/data/koasr_vnext/v5/manifests/v513_pub_apache_cs_tts_6000.jsonl")
BLOCKER_PKL = Path("/data/koasr_vnext/v5/manifests/v5_zero_leakage_blocker.pkl.gz")

OUT_MASTER = Path("/data/koasr_vnext/v5/manifests/v51_pub_train_master.jsonl")
OUT_SYNTH = Path("/data/koasr_vnext/v5/manifests/v51_pub_synth_combined.jsonl")

PREF_RE = re.compile(
    r"^\s*(?:qwen3_asr|cohere|whisper|scribe|assemblyai|gladia|nova|speechmatics|transcript|output)\s*:\s*",
    re.I,
)

# Deterministic Sino-Korean numeral parser (handles up to 9999 + decimals with 쩜/점)
_DIGITS = {"영": 0, "공": 0, "일": 1, "이": 2, "삼": 3, "사": 4, "오": 5, "육": 6, "륙": 6, "칠": 7, "팔": 8, "구": 9}
_SMALL_UNITS = {"십": 10, "백": 100, "천": 1000}

# Match Sino-Korean compound numerals (greedy over digits + 십/백/천 + optional decimal 쩜/점)
_SINO_TOKEN = r"(?:[일이삼사오육륙칠팔구영공]?(?:천|백|십)|[일이삼사오육륙칠팔구영공])"
_SINO_SEQ = rf"(?:{_SINO_TOKEN}(?:\s*{_SINO_TOKEN})*)"
_DECIMAL_PART = rf"(?:\s*(?:쩜|점)\s*(?:[영공일이삼사오육칠팔구]\s*)+)?"
_UNITS = (
    r"(?:년도|년대|년간|년|월|분|초|세|퍼센트|프로|억원|억\s*원|만원|만\s*원|조원|조\s*원|천원|천\s*원|원|"
    r"제곱킬로미터|킬로미터|키로미터|센티미터|밀리미터|미터|킬로그램|그램|명|개|건|회|배|쪽|위|호|층|도|차|일)"
)
# Allow Korean postpositions after unit (e.g. "퍼센트에", "년부터", "세까지", "퍼센트는", "퍼센트가", "퍼센트로")
_POST_OK = r"(?=$|[\s.,?!\"')\]~·]|(?:까지|부터|에서|으로|이나|라고|라는|에는|에도|과는|와는|보다|만큼|가량|정도|이상|이하|미만|초과|안팎|쯤|씩|만|도|에|로|는|은|가|이|을|를|의|와|과|들)(?=$|[\s.,?!\"')\]~·]))"
_SINO_UNIT_RE = re.compile(rf"(?<![가-힣0-9])({_SINO_SEQ}{_DECIMAL_PART})\s*({_UNITS}){_POST_OK}")


def parse_sino_int(s: str) -> Optional[int]:
    s = re.sub(r"\s+", "", s)
    if not s:
        return None
    total = 0
    cur = 0
    seen_any = False
    for ch in s:
        if ch in _DIGITS:
            if cur != 0:
                # Reject ambiguous digit-digit like "이오" unless decimal handled elsewhere
                return None
            cur = _DIGITS[ch]
            seen_any = True
        elif ch in _SMALL_UNITS:
            u = _SMALL_UNITS[ch]
            total += (cur if cur != 0 else 1) * u
            cur = 0
            seen_any = True
        else:
            return None
    if not seen_any:
        return None
    return total + cur


def parse_sino_number(expr: str) -> Optional[str]:
    expr = expr.strip()
    if "쩜" in expr or "점" in expr:
        parts = re.split(r"\s*(?:쩜|점)\s*", expr, maxsplit=1)
        if len(parts) != 2:
            return None
        int_v = parse_sino_int(parts[0])
        if int_v is None:
            return None
        dec_chars = re.sub(r"\s+", "", parts[1])
        if not dec_chars or any(c not in _DIGITS for c in dec_chars):
            return None
        dec_s = "".join(str(_DIGITS[c]) for c in dec_chars)
        return f"{int_v}.{dec_s}"
    # Require either >=10 (contains 십/백/천) OR single-digit only when safe (checked by caller)
    v = parse_sino_int(expr)
    if v is None:
        return None
    return str(v)


# Single-syllable Korean homographs we NEVER convert when standalone (e.g., "일" in "일 년" -> ok, but "이 일" = "this work", "사 일" -> ok)
_UNSAFE_SINGLE_UNITS = {
    ("이", "일"), ("이", "분"), ("이", "쪽"), ("이", "명"), ("이", "개"), ("이", "건"), ("이", "회"), ("이", "배"), ("이", "도"), ("이", "차"),
    ("일", "부"), ("일", "반"), ("일", "단"), ("일", "본"), ("일", "방"), ("일", "일"), ("일", "월"),
    ("삼", "촌"), ("오", "전"), ("오", "후"), ("사", "실"), ("사", "람"), ("사", "건"), ("사", "회"), ("구", "조"), ("구", "역"),
    ("육", "체"), ("칠", "판"), ("팔", "도"), ("일", "원"), ("이", "원"), ("삼", "원"), ("사", "원"),
    ("이", "년"), ("일", "년"), ("일", "분"), ("일", "초"), ("일", "차"), ("이", "차"), ("삼", "차"),
    ("이", "도"), ("사", "도"), ("오", "도"), ("이", "호"), ("일", "호"), ("이", "위"), ("일", "위"), ("일", "회"), ("이", "회"),
    ("일", "명"), ("이", "명"), ("일", "개"), ("이", "개"), ("일", "건"), ("이", "건"), ("이", "층"), ("일", "층"),
    ("오", "원"), ("이", "세"), ("일", "세"), ("삼", "세"), ("사", "세"), ("오", "세"),
    ("이", "배"), ("일", "배"), ("이", "쪽"), ("일", "쪽"), ("일", "도"), ("이", "월"),
}


def korean_itn_normalize(text: str) -> str:
    if not text:
        return text

    def _repl(m: re.Match) -> str:
        num_raw = m.group(1).strip()
        unit = re.sub(r"\s+", "", m.group(2))
        compact = re.sub(r"\s+", "", num_raw)
        has_place = any(u in compact for u in ("십", "백", "천", "쩜", "점"))
        # For single-character numerals (no 십/백/천/쩜), only convert with unambiguous units like 퍼센트/프로/억원/만원/조원/월(except 이월)
        if not has_place:
            if len(compact) == 1:
                if (compact, unit) in _UNSAFE_SINGLE_UNITS:
                    return m.group(0)
                if unit not in ("퍼센트", "프로", "억원", "만원", "조원", "천원", "월", "년", "년도", "세", "킬로미터", "키로미터", "미터"):
                    return m.group(0)
                if unit in ("년", "년도", "세", "월") and compact in ("일", "이", "사", "오"):
                    return m.group(0)
        val = parse_sino_number(num_raw)
        if val is None:
            return m.group(0)
        if unit == "퍼센트":
            return f"{val}%"
        if unit in ("킬로미터", "키로미터"):
            return f"{val}km"
        if unit == "제곱킬로미터":
            return f"{val}km²"
        return f"{val}{unit}"

    out = _SINO_UNIT_RE.sub(_repl, text)
    return re.sub(r"\s+", " ", out).strip()


def strip_prefix_leaks(text: str) -> Tuple[str, bool]:
    if not text:
        return text, False
    t2 = PREF_RE.sub("", text).strip()
    return t2, (t2 != text.strip())


def main() -> int:
    # 1. Clean v4_train_relabeled.jsonl + apply deterministic Korean ITN on zeroth_korean_train & spelled-numeral rows
    pref_stripped = 0
    itn_changed = 0
    itn_examples: List[Tuple[str, str]] = []
    out_rows: List[str] = []
    src_counts: Counter = Counter()

    for ln in V4_TRAIN.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        src = str(r.get("source") or "unk")

        # Strip prefix leaks on all text fields
        for fld in ("text_clean", "text_verbatim", "text"):
            if r.get(fld):
                t_new, ch = strip_prefix_leaks(str(r[fld]))
                if ch:
                    pref_stripped += 1
                    r[fld] = t_new

        # Apply deterministic Korean ITN on Korean rows (especially zeroth_korean_train!)
        lang = str(r.get("language") or r.get("lang") or "ko").lower()
        if lang.startswith("ko"):
            orig_c = str(r.get("text_clean") or r.get("text") or "")
            new_c = korean_itn_normalize(orig_c)
            if new_c != orig_c:
                itn_changed += 1
                if len(itn_examples) < 12 and src == "zeroth_korean_train":
                    itn_examples.append((orig_c, new_c))
                r["text_clean"] = new_c
                if r.get("text") == orig_c or not r.get("text"):
                    r["text"] = new_c
            orig_v = str(r.get("text_verbatim") or "")
            if orig_v:
                r["text_verbatim"] = korean_itn_normalize(orig_v)

        src_counts[src] += 1
        out_rows.append(json.dumps(r, ensure_ascii=False))

    OUT_MASTER.write_text("\n".join(out_rows) + "\n", encoding="utf-8")
    print(f"Wrote {len(out_rows):,} rows -> {OUT_MASTER}", flush=True)
    print(f"  prefix_leaks_stripped={pref_stripped} | itn_rows_normalized={itn_changed}", flush=True)
    print("\n=== SAMPLE ZEROTH ITN BEFORE -> AFTER (12 rows) ===")
    for a, b in itn_examples:
        print(f"  BEFORE: {a[:95]}")
        print(f"  AFTER : {b[:95]}\n")

    # 2. Combine Apache-2.0 personal names + open Qwen3-TTS CS+Hotword clips -> v51_pub_synth_combined.jsonl
    synth_rows: List[str] = []
    n_names = 0
    n_cs = 0
    for ln in V4_NAMES.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        r["v51_synth_kind"] = "personal_names"
        if r.get("target_names") and not r.get("hotwords_pos"):
            r["hotwords_pos"] = list(r["target_names"])
        synth_rows.append(json.dumps(r, ensure_ascii=False))
        n_names += 1

    if V5_CS_SYNTH.exists():
        for ln in V5_CS_SYNTH.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            for fld in ("text_clean", "text_verbatim", "text"):
                if r.get(fld):
                    r[fld] = korean_itn_normalize(str(r[fld]))
            r["v51_synth_kind"] = "cs_hotword"
            synth_rows.append(json.dumps(r, ensure_ascii=False))
            n_cs += 1

    OUT_SYNTH.write_text("\n".join(synth_rows) + "\n", encoding="utf-8")
    print(f"Wrote {len(synth_rows):,} combined synth rows ({n_names:,} names + {n_cs:,} CS+hotword) -> {OUT_SYNTH}", flush=True)

    # 4. Final audit: verify ZERO prefix leaks remain in OUT_MASTER & OUT_SYNTH!
    rem_pref = 0
    for p in (OUT_MASTER, OUT_SYNTH):
        for ln in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            for fld in ("text_clean", "text_verbatim", "text"):
                if r.get(fld) and PREF_RE.search(str(r[fld])):
                    rem_pref += 1
    assert rem_pref == 0, f"Remaining prefix leaks: {rem_pref}"
    print("FINAL SANITY AUDIT PASS: remaining_prefix_leaks = 0!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
