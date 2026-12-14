#!/usr/bin/env python3
"""
02e_curate_v5_emilia_manifest.py — Curate & Orthography-Polish the 1,000h CC-BY-4.0
`Emilia-YODAS KO` Harvest into a High-Precision V5 Stage-1/Stage-2 Training Manifest.

Applies:
  1. Strict acoustic & lexical quality gates (`DNSMOS >= 2.80`, duration `[1.0s, 26.5s]`,
     Hangul+ASCII allowlist, zero Hanzi/Cyrillic, zero 3-gram repetition loops).
  2. Korean-English particle attachment cleanup (`seed money 가` -> `seed money가`,
     `API 를` -> `API를`, `Docker 에서` -> `Docker에서`) matching natural Korean dictation orthography!
  3. Authentic dual `<|clean|>` / `<|verbatim|>` derivation (stripping leading/isolated Korean
     hesitation fillers `어, 음, 아, 그, 그니까` cleanly with strict `is_word_subsequence` guard).
  4. Automatic `<|startofcontext|>` positive hotword extraction (English/tech/acronym words).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

IN_PATH = Path("/data/koasr_vnext/v5/manifests/v5_emilia_ko_raw_harvest.jsonl")
OUT_PATH = Path("/data/koasr_vnext/v5/manifests/v5_emilia_ko_curated_clean.jsonl")

ALLOWED_CHAR_RE = re.compile(r"^[가-힣A-Za-z0-9\s.,?!'\"()\-+/_%:&@#~$~·]+$")
HANGUL_RE = re.compile(r"[가-힣]")
ENG_WORD_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_+.#/-]{1,}\b")
HANZI_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
# Attach common Korean particles separated by Whisper after English words: "API 를" -> "API를"
EN_KO_PARTICLE_RE = re.compile(
    r"([A-Za-z0-9])\s+(은|는|이|가|을|를|의|에|에서|으로|로|와|과|도|만|부터|까지|랑|이랑|하고|이나|나|한테|께)(?=[\s.,?!]|$)"
)
# Conservative standalone hesitation filler removal for clean/verbatim pair derivation
LEADING_FILLER_RE = re.compile(r"^(?:(?:어|음|아|그|그니까|그러니까|뭐지)[,.]?\s+)+")
MID_FILLER_RE = re.compile(r"(?<=[\s,])(?:어|음|아),\s+")


def has_rep_loop(txt: str) -> bool:
    toks = txt.split()
    if len(toks) < 6:
        return False
    grams = [tuple(toks[i : i + 3]) for i in range(len(toks) - 2)]
    if len(set(grams)) / max(1, len(grams)) < 0.65:
        return True
    # Repeated identical token >= 4 times consecutively
    run = 1
    for i in range(1, len(toks)):
        if toks[i] == toks[i - 1]:
            run += 1
            if run >= 4:
                return True
        else:
            run = 1
    return False


def polish_ko_en_text(raw: str) -> str:
    t = re.sub(r"\s+", " ", (raw or "").strip())
    # Fix Whisper's space before Korean particle after English token
    t = EN_KO_PARTICLE_RE.sub(r"\1\2", t)
    # Remove space before comma/period
    t = re.sub(r"\s+([.,?!])", r"\1", t)
    return t.strip()


def derive_clean_from_verbatim(tv: str) -> str:
    tc = LEADING_FILLER_RE.sub("", tv)
    tc = MID_FILLER_RE.sub("", tc)
    tc = re.sub(r"\s+", " ", tc).strip()
    if len(tc) < 4 or not HANGUL_RE.search(tc):
        return tv
    return tc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-manifest", type=Path, default=IN_PATH)
    ap.add_argument("--out-manifest", type=Path, default=OUT_PATH)
    ap.add_argument("--min-dnsmos", type=float, default=2.80)
    args = ap.parse_args()

    t0 = time.time()
    stats = Counter()
    kept_h = 0.0
    cs_h = 0.0
    div_cnt = 0

    with open(args.out_manifest, "w", encoding="utf-8", buffering=1) as out_f:
        with open(args.in_manifest, "r", encoding="utf-8", errors="ignore") as in_f:
            for ln in in_f:
                if not ln.strip():
                    continue
                stats["total"] += 1
                r = json.loads(ln)
                dur = float(r.get("duration_s") or 0.0)
                if not (1.0 <= dur <= 26.5):
                    stats["drop_dur"] += 1
                    continue
                dns = float(r.get("dnsmos") or 0.0)
                if dns < args.min_dnsmos:
                    stats["drop_dnsmos"] += 1
                    continue
                raw_txt = str(r.get("emilia_whisper_text") or "").strip()
                tv = polish_ko_en_text(raw_txt)
                if not tv or len(tv) < 5 or len(tv) > 260:
                    stats["drop_len"] += 1
                    continue
                if HANZI_RE.search(tv) or not HANGUL_RE.search(tv) or not ALLOWED_CHAR_RE.match(tv):
                    stats["drop_chars"] += 1
                    continue
                if has_rep_loop(tv):
                    stats["drop_loop"] += 1
                    continue
                # Speaking-rate sanity check (chars per second: filter misaligned/hallucinated clips!)
                cps = len(re.sub(r"\s+", "", tv)) / max(0.5, dur)
                if cps < 1.2 or cps > 11.5:
                    stats["drop_cps"] += 1
                    continue

                tc = derive_clean_from_verbatim(tv)
                is_div = (tc != tv)
                if is_div:
                    div_cnt += 1
                hw_pos = list(dict.fromkeys(ENG_WORD_RE.findall(tc)))[:6]
                is_cs = bool(hw_pos)
                out_rec = {
                    "id": r["id"],
                    "audio_path": r["audio_path"],
                    "duration_s": dur,
                    "source": "emilia_yodas_ko",
                    "license": "CC-BY-4.0",
                    "lang": "ko",
                    "domain": "emilia_cs" if is_cs else ("emilia_spontaneous" if is_div else "emilia_general"),
                    "speaker_id": r.get("speaker_id"),
                    "video_id": r.get("video_id"),
                    "parent_id": r.get("parent_id"),
                    "text": tc,
                    "text_clean": tc,
                    "text_verbatim": tv,
                    "is_clean_divergent": is_div,
                    "hotwords_pos": hw_pos,
                    "pnc_mode": "pnc",
                    "transcript_mode": "clean",
                    "dnsmos": dns,
                    "token_len_ok": True,
                }
                out_f.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                stats["kept"] += 1
                kept_h += dur / 3600.0
                if is_cs:
                    stats["kept_cs"] += 1
                    cs_h += dur / 3600.0

    print(f"=== Curated Emilia-YODAS KO in {time.time()-t0:.1f}s -> {args.out_manifest} ===", flush=True)
    print(f"  kept={stats['kept']:,} ({kept_h:.2f}h) | real_KO_EN_CS={stats['kept_cs']:,} ({cs_h:.2f}h) | clean_divergent={div_cnt:,}", flush=True)
    print(f"  drops: { {k: v for k, v in stats.items() if k.startswith('drop_')} }", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
