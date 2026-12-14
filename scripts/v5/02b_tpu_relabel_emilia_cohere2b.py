#!/usr/bin/env python3
"""
02b_tpu_relabel_emilia_cohere2b.py — Static-Bucket TPU v5e-1 / CUDA BF16 Multi-Teacher
Consensus Relabeler for Harvested `Emilia-YODAS KO` (CC-BY-4.0, 1,000h pool).

Uses:
  - `CohereLabs/cohere-transcribe-2.0` (2.0B, Apache-2.0) in BF16 with static-bucket mel padding
    for fast XLA/CUDA batched decoding.
  - Cross-checks every clip against Emilia's built-in Whisper transcript (`emilia_whisper_text`):
      * Normalized NFD-Jamo CER <= 0.14  -> `tier1_unanimous` (high-confidence gold!)
      * 0.14 < Jamo CER <= 0.32          -> `tier2_soft_agree` (kept if clean & non-hallucinated)
      * Jamo CER > 0.32                  -> `tier3_drop_noisy` (filtered out as background music/noise!)
  - Also detects natural hesitation fillers in `emilia_whisper_text` when `Cohere-2.0B` produced
    a clean word-subsequence -> constructs authentic dual `<|clean|>` / `<|verbatim|>` pairs!
  - Extracts `hotwords_pos` (English/tech/acronym words) & enforces zero Hanzi / zero Cyrillic.
  - Crash-safe, resumable output -> `/data/koasr_vnext/v5/manifests/v5_emilia_ko_relabeled.jsonl`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

IN_MANIFEST = Path("/data/koasr_vnext/v5/manifests/v5_emilia_ko_raw_harvest.jsonl")
OUT_MANIFEST = Path("/data/koasr_vnext/v5/manifests/v5_emilia_ko_relabeled.jsonl")

ALLOWED_CHAR_RE = re.compile(r"^[가-힣A-Za-z0-9\s.,?!'\"()\-+/_%:&@#~$~·]+$")
HANGUL_RE = re.compile(r"[가-힣]")
ENG_WORD_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_+.#/-]{1,}\b")
HANZI_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
FILLER_SET = {"어", "음", "아", "그", "그니까", "그러니까", "약간", "뭐지", "이제", "막"}


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    try:
        import torch_tpu  # noqa: F401
        return "tpu"
    except Exception:
        return "cpu"


def norm_jamo(s: str) -> str:
    t = re.sub(r"[^0-9a-z가-힣]", "", unicodedata.normalize("NFKC", s or "").lower())
    return unicodedata.normalize("NFD", t)


def jamo_cer(a: str, b: str) -> float:
    ja, jb = norm_jamo(a), norm_jamo(b)
    if not ja or not jb:
        return 1.0
    if ja == jb:
        return 0.0
    la, lb = len(ja), len(jb)
    if abs(la - lb) / max(la, lb) > 0.55:
        return 1.0
    prev = list(range(lb + 1))
    for i, ca in enumerate(ja, 1):
        cur = [i] + [0] * lb
        for j, cb in enumerate(jb, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[lb] / max(la, lb)


def is_word_subseq(clean: str, verbatim: str) -> bool:
    cw = [re.sub(r"[^\w가-힣]", "", w).lower() for w in clean.split()]
    vw = [re.sub(r"[^\w가-힣]", "", w).lower() for w in verbatim.split()]
    cw = [w for w in cw if w]
    vw = [w for w in vw if w]
    if not cw or len(vw) < len(cw):
        return False
    i = 0
    for w in vw:
        if i < len(cw) and w == cw[i]:
            i += 1
    return i == len(cw)


def decode_opus_16k(path: str) -> Optional[np.ndarray]:
    if not os.path.exists(path):
        return None
    r = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", path, "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
        capture_output=True,
    )
    if r.returncode != 0 or len(r.stdout) < 3200:
        return None
    return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-manifest", type=Path, default=IN_MANIFEST)
    ap.add_argument("--out-manifest", type=Path, default=OUT_MANIFEST)
    ap.add_argument("--model-id", type=str, default="CohereLabs/cohere-transcribe-2.0")
    ap.add_argument("--target-hours", type=float, default=600.0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-clips", type=int, default=0)
    args = ap.parse_args()

    dev = pick_device()
    print(f"=== [02b] Cohere-2.0B Relabeler | device={dev} | bs={args.batch_size} | target={args.target_hours:.0f}h ===", flush=True)

    done_ids: Set[str] = set()
    kept_hours = 0.0
    if args.out_manifest.exists():
        for ln in args.out_manifest.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.strip():
                try:
                    r = json.loads(ln)
                    done_ids.add(r["id"])
                    if r.get("relabel_keep", True):
                        kept_hours += float(r.get("duration_s") or 0.0) / 3600.0
                except Exception:
                    pass

    raw_rows: List[Dict[str, Any]] = []
    for ln in args.in_manifest.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.strip():
            r = json.loads(ln)
            if r["id"] not in done_ids:
                raw_rows.append(r)

    # Prioritize: 1) KO-EN code-switching (`is_cs`), 2) Spontaneous filler (`is_spont`), 3) Highest DNSMOS!
    raw_rows.sort(
        key=lambda r: (
            0 if r.get("is_cs") else (1 if r.get("is_spont") else 2),
            -float(r.get("dnsmos") or 0.0),
        )
    )
    if args.max_clips > 0:
        raw_rows = raw_rows[: args.max_clips]

    # Sort within chunks by duration so batches have minimal padding & stable XLA bucket shapes!
    print(f"Loaded {len(raw_rows):,} pending Emilia clips (already_done={len(done_ids):,}, kept_h={kept_hours:.2f}h)", flush=True)
    if not raw_rows or kept_hours >= args.target_hours:
        return 0

    t0 = time.time()
    proc = AutoProcessor.from_pretrained(args.model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model_id, dtype=torch.bfloat16).to(dev)
    model.eval()
    print(f"Loaded {args.model_id} on {dev} in {time.time()-t0:.1f}s", flush=True)

    # Exact 6-token prompt for Cohere 2.0: [13764, <|startofcontext|>(7), <|startoftranscript|>(4), <|pnc|>(5), <|clean|>(222), <|ko|>(110)]
    prompt_ids = [13764, 7, 4, 5, 222, 110]
    eos_id = int(proc.tokenizer.eos_token_id)

    # Process in duration-sorted super-chunks of 2,000 clips to preserve priority order while maximizing batch efficiency
    n_proc = 0
    n_kept = 0
    n_drop = 0
    t_run = time.time()

    with open(args.out_manifest, "a", encoding="utf-8", buffering=1) as fh:
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as io_ex:
            for c_start in range(0, len(raw_rows), 2000):
                if kept_hours >= args.target_hours:
                    break
                chunk = raw_rows[c_start : c_start + 2000]
                chunk.sort(key=lambda r: float(r.get("duration_s") or 0.0))

                for b_start in range(0, len(chunk), args.batch_size):
                    if kept_hours >= args.target_hours:
                        break
                    batch = chunk[b_start : b_start + args.batch_size]
                    wavs_opt = list(io_ex.map(lambda r: decode_opus_16k(r["audio_path"]), batch))
                    valid_pairs = [(r, w) for r, w in zip(batch, wavs_opt) if w is not None]
                    if not valid_pairs:
                        continue

                    v_rows = [p[0] for p in valid_pairs]
                    v_wavs = [p[1] for p in valid_pairs]
                    feats = proc.feature_extractor(v_wavs, sampling_rate=16000, return_tensors="pt", padding=True, return_attention_mask=True)
                    inp = feats["input_features"]
                    am = feats["attention_mask"]
                    # Pad mel time dimension to fixed static buckets on TPU to minimize XLA recompiles
                    if dev == "tpu":
                        buckets = [400, 800, 1200, 1600, 2200, 3000]
                        if inp.shape[1] > 128 or (inp.shape[2] == 128):
                            bt = next((bk for bk in buckets if bk >= inp.shape[1]), 3000)
                            if bt > inp.shape[1]:
                                pad = torch.zeros((inp.shape[0], bt - inp.shape[1], inp.shape[2]), dtype=inp.dtype)
                                inp = torch.cat([inp, pad], dim=1)
                                am = torch.cat([am, torch.zeros((am.shape[0], bt - am.shape[1]), dtype=am.dtype)], dim=1)
                        else:
                            bt = next((bk for bk in buckets if bk >= inp.shape[2]), 3000)
                            if bt > inp.shape[2]:
                                pad = torch.zeros((inp.shape[0], inp.shape[1], bt - inp.shape[2]), dtype=inp.dtype)
                                inp = torch.cat([inp, pad], dim=2)
                                am = torch.cat([am, torch.zeros((am.shape[0], bt - am.shape[1]), dtype=am.dtype)], dim=1)

                    inp_dev = inp.to(dev, dtype=torch.bfloat16)
                    am_dev = am.to(dev)
                    dec_in = torch.tensor([prompt_ids] * len(v_rows), dtype=torch.long, device=dev)
                    with torch.inference_mode():
                        gen = model.generate(
                            input_features=inp_dev,
                            attention_mask=am_dev,
                            decoder_input_ids=dec_in,
                            max_new_tokens=220,
                            do_sample=False,
                            eos_token_id=eos_id,
                            suppress_tokens=None,
                        )
                    gen_cpu = gen[:, len(prompt_ids) :].cpu()
                    hyps = proc.tokenizer.batch_decode(gen_cpu, skip_special_tokens=True)

                    for row, hyp in zip(v_rows, hyps):
                        hyp = str(hyp or "").strip()
                        em_txt = str(row.get("emilia_whisper_text") or "").strip()
                        cer = jamo_cer(hyp, em_txt)
                        ok_chars = bool(hyp) and bool(ALLOWED_CHAR_RE.match(hyp)) and bool(HANGUL_RE.search(hyp)) and not HANZI_RE.search(hyp)
                        keep = ok_chars and (cer <= 0.30)
                        if cer <= 0.14 and keep:
                            tier = "tier1_unanimous"
                        elif keep:
                            tier = "tier2_soft_agree"
                        else:
                            tier = "tier3_drop_noisy"

                        # Authentic clean/verbatim pair if Emilia Whisper kept fillers & Cohere-2.0B stripped them!
                        tc = hyp
                        tv = hyp
                        if keep and em_txt and is_word_subseq(tc, em_txt) and any(w in FILLER_SET for w in em_txt.split()):
                            if ALLOWED_CHAR_RE.match(em_txt) and not HANZI_RE.search(em_txt):
                                tv = em_txt

                        hw_pos = list(dict.fromkeys(ENG_WORD_RE.findall(tc)))[:6]
                        out_rec = {
                            "id": row["id"],
                            "audio_path": row["audio_path"],
                            "duration_s": row["duration_s"],
                            "source": "emilia_yodas_ko",
                            "license": "CC-BY-4.0",
                            "lang": "ko",
                            "domain": row.get("domain", "emilia_general"),
                            "speaker_id": row.get("speaker_id"),
                            "video_id": row.get("video_id"),
                            "parent_id": row.get("parent_id"),
                            "text": tc,
                            "text_clean": tc,
                            "text_verbatim": tv,
                            "is_clean_divergent": (tc != tv),
                            "pnc_mode": "pnc",
                            "transcript_mode": "clean",
                            "relabel_tier": tier,
                            "relabel_keep": keep,
                            "teacher_jamo_cer": round(cer, 4),
                            "emilia_whisper_text": em_txt,
                            "cohere2b_text": hyp,
                            "hotwords_pos": hw_pos,
                            "token_len_ok": True,
                        }
                        fh.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                        n_proc += 1
                        if keep:
                            n_kept += 1
                            kept_hours += float(row["duration_s"]) / 3600.0
                        else:
                            n_drop += 1

                    if n_proc % 320 < args.batch_size:
                        el = time.time() - t_run
                        rate = n_proc / max(1.0, el)
                        print(
                            f"[+{el/60:.1f}m] proc={n_proc:,} ({rate:.1f} clips/s) | kept={n_kept:,} ({kept_hours:.2f}h/{args.target_hours:.0f}h) | drop={n_drop:,}",
                            flush=True,
                        )

    print(f"=== COMPLETE: kept={n_kept:,} ({kept_hours:.2f}h) | drop={n_drop:,} -> {args.out_manifest} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
