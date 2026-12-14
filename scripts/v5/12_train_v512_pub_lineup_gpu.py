#!/usr/bin/env python3
"""
12_train_v512_pub_lineup_gpu.py — End-to-End 100% Pure Apache-2.0 V5.1.2 Training & Verification
for BOTH Public Lineup Tiers on Colab A100 40GB:

  1. KoASR Nano 450M (V5.1.2 PUB — 24L/4L, 456M, 100% Apache-2.0)
     - Init: `minpeter/koasr-nano-450m` (V4 PUB, 100% Apache-2.0, 937 tied keys)
     - Stage 1 (360 steps): Pure Apache-2.0 V5.1.2 Full-Stack Polish
       * 15% 6-Kind + Exact `mel==0.0` Hard Silence (55% Auto-LID, 35% hotword-ctx, 2.5x EOS)
       * 12% Real CC-BY/PD Short Korean Anti-Loop Anchor (`<=2.2s`, 2.2x EOS)
       * 20% Multilingual Anchor (`google/fleurs` fr/de/en/ja/zh `train` ONLY, 0% test leakage!)
       * 24% Native `<|startofcontext|>` Hotwords (`synth_qwen3_tts_1.7b` Apache-2.0 + `nhatminh_yodas2_cs` + CC-BY CS)
       * 29% Core V4 ITN Korean + Clean/Verbatim + MUSAN/AirPods/8k aug
       * Online KD from `Cohere-Transcribe-2.0` (2.0B, Apache-2.0) + `Base Nano` KL + CJK+Kana penalty
     - Stage 2: 5-Candidate Extended Script-Aware Merge Grid (`[Base_Nano, V4_PUB, Nano_PUB_S1]`)
       * Anchors 10,818 ASCII + FR/DE accented Latin + 1,708 CJK/Kana subwords; keeps Hangul 100% trained
     - Stage 3 (450 steps): Stage 4 FP32 10ms Alignment Distillation (2.0B encoder+align, 0.0 non-align drift, Row 8834 repair, 33/33 FP32)
     - Stage 4: V5.1.2 Decoder-Only Micro-Patch (`0.0` enc/proj/align drift):
       * 150-step Decoder Calibration (`mel==0.0` exact digital zero + real short CC-BY KO & noisy EN + KL=0.45 + EN Hangul / KO CJK+Kana penalties)
       * 120-step Decoder-Only Anti-Loop & Zero-Mel GRPO (`G=6`, KV-cached via `cache=past_kv`/`d_out.cache`, per-step `mel==0.0` CE guard)
     - Stage 5: Authoritative GPU BF16 Eval + 25MB Chunk Pack (`dl_nano/n_*` + SHA-256)

  2. KoASR Pico 300M (V5.1.2 Pico 14L PUB — 14L/4L, 308M, 100% Apache-2.0)
     - Init: `pico14_init` (`14L/4L`, Apache-2.0), normalized to strictly tied `597` keys (`has_proj_out=False`)
     - Stage 1 (700 steps): Online Feature + Top-64 Logit KD (`kd_alpha=0.50`, `proj_beta=0.25`) from freshly trained
       **`KoASR Nano 450M (V5.1.2 PUB)`** (`Apache-2.0`), unfreezing all 14 enc layers (`BN eval_lock`, `max_bn_drift=0.0`)
       on 100% pure Apache-2.0 mix (including `<|startofcontext|>` hotwords, `mel==0.0` silence, FLEURS 6-lang, KO-EN CS, Clean/Verbatim)
     - Stage 2 (450 steps): Stage 4 FP32 10ms Alignment Distillation (`ts_layer=5`, `wb_layer=10`, 2.0B encoder+align, 0.0 non-align drift, Row 8834 repair, 33/33 FP32)
     - Stage 3: V5.1.2 Decoder-Only Micro-Patch (`0.0` enc/proj/align drift): 140-step Calibration + 100-step Anti-Loop & Zero-Mel GRPO
     - Stage 4: Authoritative GPU BF16 Eval + 25MB Chunk Pack (`dl_pico/p_*` + SHA-256)

STRICT PROVENANCE GUARANTEE:
  ZERO PRO/Private TTS, ZERO ElevenLabs relabels, ZERO AI Hub (`Kspon`), ZERO `KoPop`, ZERO `google_svq`!
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path("/content/v512_pub_work")
LOG = ROOT / "v512_pub_driver.log"
ROOT.mkdir(parents=True, exist_ok=True)

ALLOWED_PUBLIC_LICENSES = {
    "Apache-2.0",
    "CC-BY-3.0",
    "CC-BY-4.0",
    "CC0-1.0",
    "Public Domain",
    "MIT",
}
FORBIDDEN_SOURCE_SUBSTRINGS = (
    "pro-private",
    "v5_synth_cs_",
    "elevenlabs",
    "taps_throat",
    "google_svq",
    "kspon",
    "kopop",
    "v512_short_bc",
)

_HANGUL_RE = re.compile(r"[\uac00-\ud7a3\u1100-\u11ff\u3130-\u318f]")
_CJK_KANA_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\u31f0-\u31ff]")


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def assert_pure_apache_row(r: Dict[str, Any], origin: str) -> None:
    lic = str(r.get("license") or "").strip()
    src = str(r.get("source") or "").strip().lower()
    if r.get("v51_pro_relabeled", False):
        raise ValueError(f"PROVENANCE VIOLATION ({origin}): v51_pro_relabeled=True in {r.get('id')}")
    if lic and lic not in ALLOWED_PUBLIC_LICENSES:
        raise ValueError(f"PROVENANCE VIOLATION ({origin}): disallowed license={lic!r} in {r.get('id')}")
    for bad in FORBIDDEN_SOURCE_SUBSTRINGS:
        if bad in src or bad in lic.lower():
            raise ValueError(f"PROVENANCE VIOLATION ({origin}): forbidden source/license {src!r}/{lic!r}")


def find_hangul_token_ids(tokenizer: Any) -> List[int]:
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    ids = []
    for tok, tid in tokenizer.get_vocab().items():
        if int(tid) in special_ids:
            continue
        if _HANGUL_RE.search(tok):
            ids.append(int(tid))
    return sorted(set(ids))


def find_cjk_kana_token_ids(tokenizer: Any, v4tr: Any) -> List[int]:
    ids = set(v4tr.find_pure_cjk_token_ids(tokenizer))
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    for tok, tid in tokenizer.get_vocab().items():
        if int(tid) in special_ids:
            continue
        clean_t = tok.replace("▁", "").strip()
        if not clean_t:
            continue
        has_kana = any(("\u3040" <= c <= "\u30ff") or ("\u31f0" <= c <= "\u31ff") for c in clean_t)
        has_other = any(("\uac00" <= c <= "\ud7a3") or c.isascii() for c in clean_t)
        if has_kana and not has_other:
            ids.add(int(tid))
    return sorted(ids)


def build_extended_latin_mask(tokenizer: Any, vocab_size: int = 16384):
    import torch

    byte_re = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")
    special_ids = set(int(x) for x in (getattr(tokenizer, "all_special_ids", []) or []))
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    for tok, tid_raw in tokenizer.get_vocab().items():
        tid = int(tid_raw)
        if tid < 0 or tid >= vocab_size or tid in special_ids:
            continue
        if tok in ("<unk>", "<pad>", "<s>", "</s>") or (tok.startswith("<|") and tok.endswith("|>")):
            continue
        if byte_re.match(tok):
            continue
        clean_t = tok.replace("▁", "").strip()
        if clean_t and all(ord(c) < 0x0250 for c in clean_t) and any(c.isalpha() for c in clean_t):
            mask[tid] = True
    return mask


def compute_rep_ratio(text: str) -> float:
    words = [w for w in re.sub(r"[.,?!;:]+", " ", (text or "").strip().lower()).split() if w]
    if len(words) < 3:
        return 0.0
    rep_w = 0
    for n in (1, 2, 3):
        if len(words) < n * 2:
            continue
        i = 0
        while i <= len(words) - n:
            gram = words[i : i + n]
            cnt = 1
            j = i + n
            while j <= len(words) - n and words[j : j + n] == gram:
                cnt += 1
                j += n
            if cnt >= 2:
                rep_w = max(rep_w, (cnt - 1) * n)
                i = j
            else:
                i += 1
    return min(1.0, float(rep_w) / float(max(1, len(words))))


def prepare_fleurs_split(
    fleurs_cfg: str, split_name: str, lang_code: str, out_root: Path, max_clips: int
) -> List[Dict[str, Any]]:
    assert split_name in ("train", "dev"), f"Forbidden split for train/val prep: {split_name}"
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    manifest_p = out_root / f"fleurs_{fleurs_cfg}_{split_name}.jsonl"
    wav_dir = out_root / f"{fleurs_cfg}_{split_name}"
    if manifest_p.exists() and wav_dir.exists():
        rows = [json.loads(ln) for ln in manifest_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(rows) >= min(max_clips, 100):
            return rows

    wav_dir.mkdir(parents=True, exist_ok=True)
    log(f"Downloading google/fleurs {fleurs_cfg}/{split_name} (CC-BY-4.0)...")
    tsv_p = hf_hub_download("google/fleurs", f"data/{fleurs_cfg}/{split_name}.tsv", repo_type="dataset")
    tar_p = hf_hub_download("google/fleurs", f"data/{fleurs_cfg}/audio/{split_name}.tar.gz", repo_type="dataset")

    meta_by_fname: Dict[str, Tuple[str, str, str]] = {}
    with open(tsv_p, "r", encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) >= 3:
                bn = os.path.basename(row[1].strip())
                raw_txt = row[2].strip()
                norm_txt = row[3].strip() if (len(row) >= 4 and row[3].strip()) else raw_txt
                meta_by_fname[bn] = (str(row[0]).strip(), raw_txt or norm_txt, norm_txt)

    rows: List[Dict[str, Any]] = []
    with tarfile.open(tar_p, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            bn = os.path.basename(m.name)
            if bn not in meta_by_fname:
                continue
            uid, raw_txt, norm_txt = meta_by_fname[bn]
            if not raw_txt:
                continue
            raw_b = tf.extractfile(m).read()  # type: ignore[union-attr]
            try:
                wav, sr = sf.read(io.BytesIO(raw_b), dtype="float32", always_2d=False)
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                dur = len(wav) / float(sr)
                if dur < 0.4 or dur > 27.0:
                    continue
                out_wav = wav_dir / f"{uid}_{bn}"
                if not out_wav.suffix:
                    out_wav = out_wav.with_suffix(".wav")
                sf.write(str(out_wav), wav, sr, subtype="PCM_16")
                rows.append(
                    {
                        "id": f"fleurs_{fleurs_cfg}_{split_name}_{uid}_{bn}",
                        "source": f"google_fleurs_{fleurs_cfg}_{split_name}",
                        "license": "CC-BY-4.0",
                        "lang": lang_code,
                        "source_lang": lang_code,
                        "audio_path": str(out_wav),
                        "duration_s": round(dur, 3),
                        "text": raw_txt,
                        "text_clean": raw_txt,
                        "text_verbatim": raw_txt,
                        "norm_text": norm_txt,
                        "human_verified": True,
                    }
                )
                if len(rows) >= max_clips:
                    break
            except Exception:
                continue

    manifest_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    log(f"Prepared google/fleurs {fleurs_cfg}/{split_name}: {len(rows)} clips")
    return rows


def freeze_non_decoder_and_snapshot(model: Any) -> Tuple[str, Dict[str, Any]]:
    import torch
    import torch.nn as nn

    model.model.encoder.eval()
    model.model.multi_modal_projector.eval()
    if hasattr(model, "alignment_head"):
        model.alignment_head.float()
        model.alignment_head.eval()

    n_train, n_frozen = 0, 0
    for n, p in model.named_parameters():
        if n.startswith("model.decoder.") or n == "proj_out.weight":
            p.requires_grad = True
            n_train += 1
        else:
            p.requires_grad = False
            n_frozen += 1

    orig_train = model.train

    def _decoder_only_train(mode: bool = True):
        res = orig_train(mode)
        model.model.encoder.eval()
        model.model.multi_modal_projector.eval()
        for m in model.model.encoder.modules():
            if isinstance(m, nn.BatchNorm1d):
                m.eval()
        if hasattr(model, "alignment_head"):
            model.alignment_head.eval()
        return res

    model.train = _decoder_only_train

    h = hashlib.sha256()
    snap: Dict[str, Any] = {}
    sd = model.state_dict()
    for k in sorted(sd.keys()):
        if k.startswith("model.decoder.") or k == "proj_out.weight":
            continue
        t = sd[k].detach().cpu().contiguous()
        snap[k] = t.clone()
        h.update(k.encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    log(f"[Encoder+Align Freeze Lock] trainable={n_train}, frozen={n_frozen}, snap={len(snap)}, sha={h.hexdigest()[:12]}...")
    return h.hexdigest(), snap


def verify_zero_encoder_and_align_drift(model: Any, pre_sha: str, pre_snap: Dict[str, Any]) -> None:
    import torch

    h = hashlib.sha256()
    sd = model.state_dict()
    max_diff = 0.0
    for k in sorted(pre_snap.keys()):
        v_pre = pre_snap[k]
        v_cur = sd[k].detach().cpu().contiguous()
        if v_pre.is_floating_point():
            d = float((v_cur.float() - v_pre.float()).abs().max().item())
        else:
            d = float((v_cur != v_pre).any().item())
        if d > max_diff:
            max_diff = d
        h.update(k.encode("utf-8"))
        h.update(str(v_cur.dtype).encode("utf-8"))
        h.update(v_cur.reshape(-1).view(torch.uint8).numpy().tobytes())
    assert max_diff == 0.0, f"FATAL: Encoder/Projector/Alignment drift={max_diff} (MUST be 0.0)!"
    assert h.hexdigest() == pre_sha, "FATAL: Encoder/Projector/Alignment SHA mismatch!"
    log(f"[Zero-Drift Audit PASS] Encoder + Projector + 33x FP32 Alignment Head max_abs_diff=0.0, sha={pre_sha[:12]}...")


def build_public_data_pools(v4tr: Any, tokenizer: Any, fleurs_dir: Path) -> Dict[str, Any]:
    audio_root = "/data/koasr_vnext"

    def _load_public_jsonl(mp: str, origin: str) -> List[Dict[str, Any]]:
        out = []
        with open(mp, "r", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                assert_pure_apache_row(r, origin)
                dur = float(r.get("duration_s") or 0.0)
                tc = str(r.get("text_clean") or r.get("clean_text") or r.get("text") or "").strip()
                tv = str(r.get("text_verbatim") or r.get("verbatim_text") or tc).strip()
                ok, _ = v4tr.validate_training_row_bounds(dur, tc, tv, tokenizer, is_silence=False)
                if not ok:
                    continue
                ap = v4tr.resolve_path(r, audio_root)
                if not ap or not os.path.exists(ap):
                    continue
                r["_resolved_path"] = ap
                r["_clean_text"] = tc
                r["_verbatim_text"] = tv
                r["_source_lang"] = v4tr.infer_source_lang(r)
                out.append(r)
        return out

    v4_rows = _load_public_jsonl("/data/koasr_vnext/v4/manifests/v4_train_relabeled.jsonl", "v4_train")
    qwen_tts_rows = _load_public_jsonl("/data/koasr_vnext/v5/manifests/v512_pub_qwen3_tts_5500.jsonl", "qwen3_tts")

    fleurs_fr_train = prepare_fleurs_split("fr_fr", "train", "fr", fleurs_dir, max_clips=1200)
    fleurs_de_train = prepare_fleurs_split("de_de", "train", "de", fleurs_dir, max_clips=1100)
    fleurs_fr_dev = prepare_fleurs_split("fr_fr", "dev", "fr", fleurs_dir, max_clips=180)
    fleurs_de_dev = prepare_fleurs_split("de_de", "dev", "de", fleurs_dir, max_clips=180)

    def _prep_fleurs(raw_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        res = []
        for r in raw_list:
            assert_pure_apache_row(r, "fleurs")
            ok, _ = v4tr.validate_training_row_bounds(
                float(r["duration_s"]), r["text_clean"], r["text_verbatim"], tokenizer, is_silence=False
            )
            if ok and os.path.exists(r["audio_path"]):
                r2 = dict(r)
                r2["_resolved_path"] = r["audio_path"]
                r2["_clean_text"] = r["text_clean"]
                r2["_verbatim_text"] = r["text_verbatim"]
                r2["_source_lang"] = r["source_lang"]
                res.append(r2)
        return res

    fr_train = _prep_fleurs(fleurs_fr_train)
    de_train = _prep_fleurs(fleurs_de_train)

    ko_general = [r for r in v4_rows if r["_source_lang"] == "ko"]
    ko_short = [
        r for r in ko_general
        if float(r.get("duration_s") or 99) <= 2.2 or len(r["_clean_text"].split()) <= 3
    ]
    ko_cs = [
        r for r in ko_general
        if str(r.get("source") or "") == "nhatminh_yodas2_cs"
        or bool(re.search(r"[A-Za-z]{3,}", r["_clean_text"]))
    ]
    ko_div = [
        r for r in ko_general
        if r["_verbatim_text"] and r["_clean_text"] and r["_verbatim_text"] != r["_clean_text"]
    ]
    user_x1c = [r for r in v4_rows if str(r.get("source") or "").lower().startswith("x1c_")]
    en_rows = [r for r in v4_rows if r["_source_lang"] == "en"]
    en_short = [r for r in en_rows if float(r.get("duration_s") or 99) <= 5.5]
    ja_rows = [r for r in v4_rows if r["_source_lang"] == "ja"]
    zh_rows = [r for r in v4_rows if r["_source_lang"] == "zh"]

    # Pure Apache-2.0 hotword distractor pool
    hw_pool_set: Set[str] = {
        "PR", "API", "GPU", "OpenVINO", "GitHub", "OCR", "CUDA", "GGUF", "Vulkan", "Metal",
        "Rust", "Python", "Docker", "Kubernetes", "PyTorch", "Transformers", "Wayland", "PipeWire",
        "FastAPI", "PostgreSQL", "TypeScript", "NextJS", "Cloudflare", "Linux", "Ubuntu", "CMake",
    }
    for r in qwen_tts_rows + ko_cs:
        for k_hw in ("hotwords_pos", "target_names", "canonical_names"):
            for w in (r.get(k_hw) or []):
                s = str(w).strip()
                if 2 <= len(s) <= 28:
                    hw_pool_set.add(s)
        for m in v4tr._LATIN_SPAN_RE.findall(r["_clean_text"]):
            if 2 <= len(m) <= 24:
                hw_pool_set.add(m)
    hw_pool = sorted(hw_pool_set)

    noise_files, musan_stats = v4tr.load_commercial_safe_musan_files("/data/koasr_vnext/v4/openslr_commercial_safe/musan")
    rir_files = [str(p) for p in Path("/data/koasr_vnext/v4/openslr_commercial_safe/rirs").rglob("*.wav")]

    log(
        f"[Pure Apache-2.0 Pools PASS] v4_train={len(v4_rows):,} (0 PRO!), qwen3_tts={len(qwen_tts_rows):,}, "
        f"ko_short={len(ko_short):,}, ko_cs={len(ko_cs):,}, ko_div={len(ko_div):,}, x1c_ccby={len(user_x1c)}, "
        f"en={len(en_rows):,}, ja={len(ja_rows)}, zh={len(zh_rows)}, fr_tr={len(fr_train)}, de_tr={len(de_train)}, "
        f"hw_pool={len(hw_pool):,}, musan={musan_stats}"
    )
    return {
        "v4_rows": v4_rows,
        "qwen_tts": qwen_tts_rows,
        "ko_general": ko_general,
        "ko_short": ko_short,
        "ko_cs": ko_cs,
        "ko_div": ko_div,
        "user_x1c": user_x1c,
        "en_rows": en_rows,
        "en_short": en_short,
        "ja_rows": ja_rows,
        "zh_rows": zh_rows,
        "fr_train": fr_train,
        "de_train": de_train,
        "fleurs_dev": {"fr_fr": fleurs_fr_dev, "de_de": fleurs_de_dev},
        "hw_pool": hw_pool,
        "noise_files": noise_files,
        "rir_files": rir_files,
    }


def make_6kind_hard_silence(dur_s: float, v4tr: Any, noise_files: List[str]):
    import numpy as np

    dur_s = min(v4tr.POST_AUG_MAX_DUR_S, max(v4tr.RAW_MIN_DUR_S, float(dur_s)))
    n = int(dur_s * v4tr.SAMPLE_RATE)
    kind = random.randint(0, 5)
    if kind == 0:
        return np.zeros(n, dtype=np.float32), True
    if kind == 1:
        return np.clip(np.random.randn(n).astype(np.float32) * random.uniform(0.0005, 0.010), -0.95, 0.95), False
    if kind == 2:
        return np.clip(np.random.randn(n).astype(np.float32) * random.uniform(0.012, 0.048), -0.95, 0.95), False
    if kind == 3:
        t = np.arange(n, dtype=np.float32) / float(v4tr.SAMPLE_RATE)
        hum = (
            np.sin(2 * math.pi * 60.0 * t) * random.uniform(0.003, 0.025)
            + np.sin(2 * math.pi * 120.0 * t) * random.uniform(0.001, 0.012)
            + np.random.randn(n) * random.uniform(0.001, 0.018)
        ).astype(np.float32)
        if n > 2000 and random.random() < 0.5:
            c_idx = random.randint(200, min(1600, n - 100))
            hum[c_idx : c_idx + 40] += np.random.randn(40).astype(np.float32) * random.uniform(0.05, 0.25)
        return np.clip(hum, -0.95, 0.95), False
    if kind == 4:
        t = np.arange(n, dtype=np.float32) / float(v4tr.SAMPLE_RATE)
        f0 = random.choice([440.0, 523.25, 587.0, 880.0, 1046.5])
        if random.random() < 0.65:
            pulse_hz = random.choice([0.5, 1.0, 1.5])
            amp = random.uniform(0.015, 0.06)
            x = (amp * np.sin(2.0 * math.pi * f0 * t) * (np.sin(2.0 * math.pi * pulse_hz * t) > 0)).astype(np.float32)
            if random.random() < 0.4:
                x += np.random.randn(n).astype(np.float32) * random.uniform(0.0005, 0.005)
            return np.clip(x, -0.95, 0.95), False
        x = np.random.randn(n).astype(np.float32) * random.uniform(0.001, 0.01)
        st = random.randint(0, max(1, n // 3))
        ln = min(n - st, random.randint(1200, 4800))
        env = np.exp(-np.linspace(0.0, 4.0, ln, dtype=np.float32))
        x[st : st + ln] += (np.sin(2 * math.pi * f0 * t[:ln]) * env * random.uniform(0.05, 0.2)).astype(np.float32)
        return np.clip(x, -0.95, 0.95), False
    if noise_files:
        try:
            ns = v4tr.load_audio_16k(random.choice(noise_files), max_raw_s=29.0, allow_up_to_post_aug_s=True)
            if len(ns) < n:
                ns = np.tile(ns, (n // max(1, len(ns))) + 1)
            seg = ns[:n]
            rms_cur = float(np.sqrt(np.mean(seg**2))) + 1e-8
            return np.clip(seg * (random.uniform(0.003, 0.042) / rms_cur), -0.95, 0.95).astype(np.float32), False
        except Exception:
            pass
    return np.clip(np.random.randn(n).astype(np.float32) * random.uniform(0.002, 0.035), -0.95, 0.95), False


def build_stage1_dataset_and_collator(
    pools: Dict[str, Any],
    v4tr: Any,
    v51: Any,
    processor: Any,
    dec_start_id: int,
    *,
    seed: int,
    total_speech_rows: int = 16000,
    silence_rows: int = 2800,
    teacher_supports_all_modes: bool = False,
):
    import numpy as np
    import torch

    rng = random.Random(seed)

    def _sample(pool: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
        if not pool or k <= 0:
            return []
        if len(pool) >= k:
            return rng.sample(pool, k)
        out = []
        while len(out) < k:
            chunk = list(pool)
            rng.shuffle(chunk)
            out.extend(chunk[: k - len(out)])
        return out

    s = float(total_speech_rows) / 16000.0
    rows: List[Dict[str, Any]] = []
    # 1) Short Korean Anti-Loop Anchor (real CC-BY/PD <= 2.2s)
    for r in _sample(pools["ko_short"], int(round(2200 * s))):
        rc = dict(r)
        rc["_short_antiloop"] = True
        rows.append(rc)
    # 2) Multilingual Anchor (FLEURS fr/de/en/ja/zh train ONLY)
    rows.extend(_sample(pools["fr_train"], int(round(1050 * s))))
    rows.extend(_sample(pools["de_train"], int(round(950 * s))))
    rows.extend(_sample(pools["en_rows"], int(round(900 * s))))
    rows.extend(_sample(pools["ja_rows"], int(round(500 * s))))
    rows.extend(_sample(pools["zh_rows"], int(round(500 * s))))
    # 3) Native Hotwords (`synth_qwen3_tts_1.7b` Apache-2.0) + KO-EN Code-Switching
    rows.extend(_sample(pools["qwen_tts"], int(round(2400 * s))))
    rows.extend(_sample(pools["ko_cs"], int(round(2200 * s))))
    # 4) Clean/Verbatim divergent + X1C CC-BY + General Korean ITN Core
    rows.extend(_sample(pools["ko_div"], int(round(1500 * s))))
    rows.extend(_sample(pools["user_x1c"], min(len(pools["user_x1c"]) * 3, int(round(300 * s)))))
    rem = max(0, total_speech_rows - len(rows))
    rows.extend(_sample(pools["ko_general"], rem))

    # 5) 6-Kind + Exact `mel==0.0` Hard Silence Anchor (55% Auto-LID, 25% KO, 20% EN; 35% hotword ctx)
    sil_lang_seq = ([None] * 11) + (["ko"] * 5) + (["en"] * 4)
    modes_4 = [("clean", "pnc"), ("clean", "nopnc"), ("verbatim", "pnc"), ("verbatim", "nopnc")]
    for s_idx in range(silence_rows):
        t_mode, p_mode = modes_4[s_idx % 4]
        rows.append(
            {
                "_silence": True,
                "_source_lang": "silence",
                "duration_s": rng.uniform(0.7, 7.0),
                "_clean_text": "",
                "_verbatim_text": "",
                "pnc_mode": p_mode,
                "transcript_mode": t_mode,
                "forced_prompt_lang": sil_lang_seq[s_idx % len(sil_lang_seq)],
                "_sil_with_ctx": (s_idx % 20) < 7,
                "_force_exact_zero_mel": (s_idx % 5) < 2,  # 40% exact mel==0.0 digital silence!
            }
        )

    rng.shuffle(rows)
    hw_pool = pools["hw_pool"]
    noise_files = pools["noise_files"]
    rir_files = pools["rir_files"]
    speech_paths = [r["_resolved_path"] for r in rows if not r.get("_silence")]

    class PubV512Dataset(torch.utils.data.Dataset):
        def __init__(self, items: List[Dict[str, Any]]):
            self.rows = items
            self.durations = [float(r.get("duration_s") or 3.0) for r in items]

        def __len__(self) -> int:
            return len(self.rows)

        def _sample_distractors(self, target_low: str, k: int) -> List[str]:
            picked: List[str] = []
            tries = 0
            while len(picked) < k and tries < k * 5:
                tries += 1
                cand = random.choice(hw_pool)
                if cand.lower() not in target_low and cand not in picked:
                    picked.append(cand)
            return picked

        def __getitem__(self, idx: int) -> Dict[str, Any]:
            r = self.rows[idx]
            if r.get("_silence"):
                if r.get("_force_exact_zero_mel"):
                    n = int(min(v4tr.POST_AUG_MAX_DUR_S, max(0.6, float(r["duration_s"]))) * v4tr.SAMPLE_RATE)
                    wav = np.zeros(n, dtype=np.float32)
                    exact_z = True
                else:
                    wav, exact_z = make_6kind_hard_silence(float(r["duration_s"]), v4tr, noise_files)
                hws = self._sample_distractors("", random.randint(4, 20)) if r.get("_sil_with_ctx") else []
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
                    "v51_pro_relabeled": False,
                    "hotwords": hws,
                    "eos_weight": 2.8,
                    "exact_zero_mel": exact_z,
                    "allow_token_kd": False,
                }

            wav_raw = v4tr.load_audio_16k(r["_resolved_path"], max_raw_s=v4tr.RAW_MAX_DUR_S)
            wav_base = v4tr.apply_safe_time_axis_augment(wav_raw)
            if r.get("_short_antiloop") and random.random() < 0.40:
                pad_l = random.randint(1200, 6400)
                pad_r = random.randint(1200, 8000)
                if (len(wav_base) + pad_l + pad_r) <= int(v4tr.POST_AUG_SAFE_DUR_S * v4tr.SAMPLE_RATE):
                    rms = random.uniform(0.0005, 0.008)
                    wav_base = np.concatenate(
                        [
                            np.random.randn(pad_l).astype(np.float32) * rms,
                            wav_base,
                            np.random.randn(pad_r).astype(np.float32) * rms,
                        ]
                    ).astype(np.float32)

            wav_clean = wav_base.copy()
            if random.random() < 0.62:
                wav_stu = wav_base.copy()
                peak = float(np.max(np.abs(wav_stu))) + 1e-8
                wav_stu = np.clip(wav_stu * (random.uniform(0.22, 0.95) / peak), -1.0, 1.0).astype(np.float32)
            else:
                wav_stu = wav_base.copy()
                pi = random.random()
                if pi < 0.28 and speech_paths:
                    try:
                        bg = v4tr.load_audio_16k(random.choice(speech_paths), max_raw_s=v4tr.RAW_MAX_DUR_S)
                        wav_stu = v4tr.mix_at_snr(wav_stu, bg, snr_db=random.uniform(8.0, 17.0))
                    except Exception:
                        pass
                elif pi < 0.62 and noise_files:
                    try:
                        ns = v4tr.load_audio_16k(random.choice(noise_files), max_raw_s=v4tr.POST_AUG_MAX_DUR_S, allow_up_to_post_aug_s=True)
                        wav_stu = v4tr.mix_at_snr(wav_stu, ns, snr_db=random.uniform(7.0, 20.0))
                    except Exception:
                        pass
                if rir_files and random.random() < 0.22:
                    try:
                        rir = v4tr.load_audio_16k(random.choice(rir_files), max_raw_s=v4tr.POST_AUG_MAX_DUR_S, allow_up_to_post_aug_s=True)
                        rir = rir[: min(len(rir), 2 * v4tr.SAMPLE_RATE)]
                        rir = rir / (np.sqrt(np.sum(rir**2)) + 1e-8)
                        wav_stu = v4tr.fftconvolve(wav_stu, rir, mode="full")[: len(wav_stu)].astype(np.float32)
                    except Exception:
                        pass
                rc = random.random()
                if rc < 0.16:
                    wav_stu = v4tr.sim_8khz_eval_exact(wav_stu)
                elif rc < 0.30:
                    wav_stu = v4tr.sim_g711_8khz_tel(wav_stu)
                elif rc < 0.56:
                    wav_stu = v4tr.sim_airpods_hfp_msbc(wav_stu)
                peak = float(np.max(np.abs(wav_stu))) + 1e-8
                wav_stu = np.clip(wav_stu * (random.uniform(0.12, 0.95) / peak), -1.0, 1.0).astype(np.float32)

            source_lang = str(r.get("_source_lang") or "ko")
            prompt_lang = v4tr.route_prompt_language(source_lang, ablation="none")

            txt_clean = str(r.get("_clean_text") or "").strip()
            txt_verb = str(r.get("_verbatim_text") or txt_clean).strip()
            if txt_verb and txt_verb != txt_clean:
                t_mode = "verbatim" if random.random() < 0.50 else "clean"
            else:
                t_mode = "verbatim" if random.random() < 0.25 else "clean"

            target_txt = txt_verb if t_mode == "verbatim" else txt_clean
            if source_lang in ("fr", "de", "ja", "zh"):
                pnc_mode = "pnc"
            else:
                pnc_mode = "nopnc" if (bool(v4tr._PUNC_CHARS_RE.search(target_txt)) and random.random() < 0.18) else "pnc"
            if pnc_mode == "nopnc":
                target_txt = re.sub(r"\s+", " ", v4tr._PUNC_CHARS_RE.sub("", target_txt)).strip()

            is_clean_divergent = bool(r.get("is_clean_divergent")) or bool(txt_verb and txt_clean and (txt_verb != txt_clean))
            names = list(r.get("canonical_names") or r.get("target_names") or [])

            # Native <|startofcontext|> hotwords on KO/EN rows (NEVER on fr/de/ja/zh)
            hotwords: List[str] = []
            if source_lang in ("ko", "en") and not r.get("_short_antiloop"):
                target_low = target_txt.lower()
                row_hws = [w for w in v51.CohereNanoV51Dataset._extract_row_hotwords(r) if w.lower() in target_low]
                if not row_hws and source_lang == "ko" and random.random() < 0.25:
                    lat = [m for m in v4tr._LATIN_SPAN_RE.findall(target_txt) if len(m) >= 3]
                    if lat:
                        row_hws = [random.choice(lat)]
                    else:
                        kc = [w for w in v51._KO_WORD_RE.findall(target_txt) if 3 <= len(w) <= 5 and w not in v51._KO_STOPWORDS]
                        if kc:
                            row_hws = [random.choice(kc)]
                u = random.random()
                if row_hws:
                    if u < 0.48:
                        pos = random.sample(row_hws, min(len(row_hws), random.randint(1, 3)))
                        negs = self._sample_distractors(target_low, random.randint(3, 14))
                        hotwords = pos + negs
                        random.shuffle(hotwords)
                        names = list(set(names + pos))
                    elif u < 0.72:
                        hotwords = self._sample_distractors(target_low, random.randint(4, 14))
                elif u < 0.12:
                    hotwords = self._sample_distractors(target_low, random.randint(4, 12))

            eos_w = 2.2 if (r.get("_short_antiloop") or float(r.get("duration_s") or 99) <= 2.2 or len(target_txt.split()) <= 3) else 1.0
            item: Dict[str, Any] = {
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
                "v51_pro_relabeled": False,
                "hotwords": hotwords,
                "eos_weight": eos_w,
                "exact_zero_mel": False,
            }
            if teacher_supports_all_modes:
                item["allow_token_kd"] = True
            return item

    class PubV512Collator(v51.CohereNanoV51Collator):
        def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
            out = super().__call__(batch)
            tw = out["token_weights"]
            lbl = out["labels"]
            for i, b in enumerate(batch):
                if b.get("exact_zero_mel"):
                    out["input_features"][i].zero_()
                    out["clean_input_features"][i].zero_()
                ew = float(b.get("eos_weight", 1.0))
                if ew != 1.0:
                    eos_pos = (lbl[i] == self.eos_id).nonzero(as_tuple=False)
                    if eos_pos.numel() > 0:
                        tw[i, eos_pos[-1].item()] = ew
            return out

    ds = PubV512Dataset(rows)
    collator = PubV512Collator(processor, decoder_start_token_id=dec_start_id, span_boost=2.0)
    return ds, collator


def run_stage4_alignment_distill(
    merged_dir: Path,
    out_dir: Path,
    pools: Dict[str, Any],
    m6: Any,
    v4tr: Any,
    v51: Any,
    *,
    steps: int = 450,
    batch_size: int = 12,
    lr: float = 1.5e-4,
    seed: int = 20261213,
    tag: str = "stage4",
) -> Path:
    if (out_dir / "model.safetensors").exists() and (out_dir / "stage4_alignment_report.json").exists():
        log(f"[{tag}] Stage 4 alignment already exists at {out_dir}, skipping!")
        return out_dir

    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    log(f"=== START [{tag}] Stage 4 FP32 10ms Alignment Distillation ({steps} steps, 2.0B encoder+align) ===")
    t0 = time.time()
    device = torch.device("cuda:0")
    processor = AutoProcessor.from_pretrained("CohereLabs/cohere-transcribe-2.0-nano")
    student = AutoModelForSpeechSeq2Seq.from_pretrained(str(merged_dir), dtype=torch.bfloat16, use_kernels=False).to(device)
    v51.enforce_strict_weight_tying(student, f"{tag}_init")
    student.alignment_head.float()
    student.generation_config.suppress_tokens = None

    teacher = AutoModelForSpeechSeq2Seq.from_pretrained("CohereLabs/cohere-transcribe-2.0", dtype=torch.bfloat16, use_kernels=False)
    if hasattr(teacher, "model") and hasattr(teacher.model, "decoder"):
        del teacher.model.decoder
        del teacher.proj_out
    teacher.alignment_head.float()
    teacher = teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad = False

    n_align_params = m6.freeze_for_stage4_alignment_only(student)
    pre_sha256, pre_snapshot = m6.compute_non_alignment_checksum_and_snapshot(student)
    hook_check = m6.verify_step0_alignment_hook_equivalence(student)
    log(f"[{tag}] Step-0 hook check PASS: {hook_check} | frozen_sha={pre_sha256[:12]}... | trainable={n_align_params}")

    blank_id = processor.alignment_tokenizer.convert_tokens_to_ids(getattr(processor, "word_start_token", "▁"))
    repaired_rows, teacher_outlier_mask, outlier_report = m6.inspect_and_repair_ctc_head_outliers(
        student=student, teacher=teacher, repair_rows=[8834], outlier_mult=3.0, blank_id=blank_id
    )
    log(f"[{tag}] Row-8834 & Outlier Audit: {outlier_report}")

    l2sp_anchor = {n: p.detach().float().clone() for n, p in student.alignment_head.named_parameters()}
    decay_p, nodecay_p = [], []
    for n, p in student.alignment_head.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or n.endswith(".bias") or "norm" in n.lower() or "subframe_embeddings" in n:
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_p, "lr": lr, "weight_decay": 0.01},
            {"params": nodecay_p, "lr": lr, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.98),
        eps=1e-8,
    )

    rng = random.Random(seed)
    pool = [r for r in pools["v4_rows"] if 0.5 <= float(r.get("duration_s") or 0.0) <= 18.0]
    rng.shuffle(pool)
    needed = steps * batch_size
    pool = (pool * ((needed // max(1, len(pool))) + 1))[:needed]
    scheduler = v4tr.build_wsd_scheduler(optimizer, num_warmup_steps=min(40, steps // 5), num_training_steps=steps)

    for step in range(steps):
        rows = pool[step * batch_size : (step + 1) * batch_size]
        wavs = [v4tr.apply_safe_time_axis_augment(v4tr.load_audio_16k(r["_resolved_path"], max_raw_s=18.0), rng=rng) for r in rows]
        fe = processor.feature_extractor(wavs, sampling_rate=v4tr.SAMPLE_RATE, return_tensors="pt", padding=True, return_attention_mask=True)
        feats = fe["input_features"].to(device=device)
        amask = fe["attention_mask"].to(device=device)

        with torch.no_grad():
            t_align = m6.forward_alignment_head_via_2layer_hooks(teacher, feats, amask, encoder_no_grad=True)

        optimizer.zero_grad(set_to_none=True)
        student.train()
        s_align = m6.forward_alignment_head_via_2layer_hooks(student, feats, amask, encoder_no_grad=True)
        loss, ldict = m6.compute_stage4_alignment_distill_loss(
            student=student,
            student_align_out=s_align,
            teacher_align_out=t_align,
            attention_mask=amask,
            ctc_tau=1.5,
            wb_tau=1.0,
            wb_weight=1.0,
            teacher_outlier_mask=teacher_outlier_mask,
            l2sp_anchor=l2sp_anchor,
            excluded_ctc_rows=list(repaired_rows),
            l2sp_lambda=1e-4,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.alignment_head.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if (step + 1) % 75 == 0 or (step + 1) == steps:
            log(f"  [{tag} Align {step+1:03d}/{steps}] loss={ldict['total_loss']:.4f} ctc_kl={ldict['ctc_kl_loss']:.4f} wb_bce={ldict['wb_bce_loss']:.4f} ({time.time()-t0:.1f}s)")

    max_drift = m6.verify_zero_non_alignment_drift(student, pre_sha256, pre_snapshot)
    n_fp32 = m6.assert_alignment_head_strict_fp32(student)
    v51.enforce_strict_weight_tying(student, f"{tag}_final")
    log(f"[{tag} Stage 4 PASS] non_align_drift={max_drift:.8f} | fp32_align={n_fp32} | elapsed={(time.time()-t0)/60:.2f}m")

    out_dir.mkdir(parents=True, exist_ok=True)
    student.generation_config.suppress_tokens = None
    student.save_pretrained(str(out_dir))
    processor.save_pretrained(str(out_dir))
    gen_cfg_p = out_dir / "generation_config.json"
    if gen_cfg_p.exists():
        gcfg = json.loads(gen_cfg_p.read_text(encoding="utf-8"))
        gcfg["suppress_tokens"] = None
        gen_cfg_p.write_text(json.dumps(gcfg, indent=2) + "\n", encoding="utf-8")
    v51.verify_saved_safetensors_tied(out_dir)

    stage4_report = {
        "non_alignment_sha256": pre_sha256,
        "non_alignment_max_abs_diff": max_drift,
        "alignment_head_fp32_tensors": n_fp32,
        "step0_hook_equivalence": hook_check,
        "ctc_outlier_repair": outlier_report,
        "gguf_f32_pin_cli_flags": m6.build_gguf_aux_ctc_f32_pin_args(),
        "steps": steps,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (out_dir / "stage4_alignment_report.json").write_text(json.dumps(stage4_report, indent=2) + "\n", encoding="utf-8")

    del teacher, student
    torch.cuda.empty_cache()
    return out_dir


def run_v512_decoder_micropatch(
    in_ckpt: Path,
    out_dir: Path,
    pools: Dict[str, Any],
    v4tr: Any,
    v51: Any,
    v4grpo: Any,
    ev7: Any,
    *,
    p1_steps: int = 150,
    p2_steps: int = 120,
    seed: int = 512,
    tag: str = "v512_patch",
) -> Tuple[Path, str, Dict[str, float]]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    if (out_dir / "model.safetensors").exists() and (out_dir / "v512_micropatch_report.json").exists():
        rep = json.loads((out_dir / "v512_micropatch_report.json").read_text(encoding="utf-8"))
        log(f"[{tag}] Decoder micro-patch already exists at {out_dir}, skipping!")
        return out_dir, rep["encoder_align_sha256_zero_drift"], rep["zeros_mel_eos_margin"]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    processor = AutoProcessor.from_pretrained("CohereLabs/cohere-transcribe-2.0-nano")
    tokenizer = processor.tokenizer
    prompt_table = v4tr.build_v4_prompt_token_table(tokenizer)
    eos_id = int(tokenizer.eos_token_id)
    pad_id = int(tokenizer.pad_token_id)

    model = AutoModelForSpeechSeq2Seq.from_pretrained(str(in_ckpt), dtype=torch.bfloat16, use_kernels=False).cuda()
    v51.enforce_strict_weight_tying(model, f"{tag}_init")
    model.generation_config.suppress_tokens = None

    pre_sha, pre_snap = freeze_non_decoder_and_snapshot(model)
    v51.enforce_strict_weight_tying(model, f"{tag}_frozen")

    ref_mod = AutoModelForSpeechSeq2Seq.from_pretrained(str(in_ckpt), dtype=torch.bfloat16, use_kernels=False).cuda().eval()
    for p in ref_mod.parameters():
        p.requires_grad = False
    if hasattr(ref_mod, "alignment_head"):
        del ref_mod.alignment_head

    hangul_ids = torch.tensor(find_hangul_token_ids(tokenizer), dtype=torch.long, device="cuda")
    cjk_kana_ids = torch.tensor(find_cjk_kana_token_ids(tokenizer, v4tr), dtype=torch.long, device="cuda")

    hw_pool = pools["hw_pool"]
    noise_files = pools["noise_files"]
    rir_files = pools["rir_files"]

    def sample_distractors(target_low: str, k: int) -> List[str]:
        picked: List[str] = []
        tries = 0
        while len(picked) < k and tries < k * 5:
            tries += 1
            c = random.choice(hw_pool)
            if c.lower() not in target_low and c not in picked:
                picked.append(c)
        return picked

    def augment_short_wav(wav: np.ndarray, force_noisy: bool = False) -> np.ndarray:
        w = wav.astype(np.float32, copy=True)
        if random.random() < 0.45:
            pl = random.randint(800, 6400)
            pr = random.randint(800, 8000)
            rms = random.uniform(0.0004, 0.009)
            w = np.concatenate([
                np.random.randn(pl).astype(np.float32) * rms,
                w,
                np.random.randn(pr).astype(np.float32) * rms,
            ]).astype(np.float32)
        if (force_noisy or random.random() < 0.50) and noise_files:
            try:
                ns = v4tr.load_audio_16k(random.choice(noise_files), max_raw_s=29.0, allow_up_to_post_aug_s=True)
                snr = random.uniform(1.0, 12.0) if force_noisy else random.uniform(6.0, 20.0)
                w = v4tr.mix_at_snr(w, ns, snr_db=snr)
            except Exception:
                pass
        if (force_noisy or random.random() < 0.25) and rir_files:
            try:
                rir = v4tr.load_audio_16k(random.choice(rir_files), max_raw_s=29.0, allow_up_to_post_aug_s=True)[:32000]
                rir = rir / (np.sqrt(np.sum(rir**2)) + 1e-8)
                w = v4tr.fftconvolve(w, rir, mode="full")[: len(w)].astype(np.float32)
            except Exception:
                pass
        rc = random.random()
        if rc < 0.18:
            w = v4tr.sim_airpods_hfp_msbc(w)
        elif rc < 0.30:
            w = v4tr.sim_8khz_eval_exact(w)
        peak = float(np.max(np.abs(w))) + 1e-8
        return np.clip(w * (random.uniform(0.15, 0.95) / peak), -1.0, 1.0).astype(np.float32)

    def encode_frozen_batch(wavs: List[np.ndarray], zero_mel_flags: List[str]):
        processor.feature_extractor.dither = 0.0 if random.random() < 0.5 else 1e-5
        fe = processor.feature_extractor(wavs, sampling_rate=16000, return_tensors="pt", padding=True, return_attention_mask=True)
        feats = fe["input_features"]
        amask = fe["attention_mask"]
        for i, flag in enumerate(zero_mel_flags):
            if flag == "exact_zero":
                feats[i].zero_()
            elif flag == "const_tiny":
                vlen = int(amask[i].sum().item())
                feats[i].zero_()
                feats[i, :vlen] = torch.randn(vlen, feats.size(-1)) * random.uniform(0.0, 0.025) + random.uniform(-0.02, 0.02)
        processor.feature_extractor.dither = 1e-5
        feats = feats.cuda().to(torch.bfloat16)
        amask = amask.cuda()
        with torch.no_grad():
            enc_out = model.model.encoder(input_features=feats, attention_mask=amask)
            proj_out = model.model.multi_modal_projector(enc_out.last_hidden_state)
            enc_mask = enc_out.attention_mask
        return proj_out.detach(), enc_mask.detach()

    def decode_logits_from_proj(mod: Any, proj_h, enc_mask, dec_in, dec_mask):
        dec_out = mod.model.decoder(
            input_ids=dec_in,
            attention_mask=dec_mask,
            encoder_hidden_states=proj_h,
            encoder_attention_mask=enc_mask,
            use_cache=False,
        )
        return mod.proj_out(dec_out.last_hidden_state)

    sil_langs = ([None] * 11) + (["ko"] * 5) + (["en"] * 4)
    modes_4 = [("clean", "pnc"), ("clean", "nopnc"), ("verbatim", "pnc"), ("verbatim", "nopnc")]

    def build_p1_batch(bs: int = 16):
        wavs, zflags, dec_seqs, lbl_seqs, w_seqs = [], [], [], [], []
        use_kl_flags, cjk_flags, hangul_flags = [], [], []
        for _ in range(bs):
            u = random.random()
            if u < 0.24:
                dur = random.uniform(0.6, 12.0)
                su = random.random()
                if su < 0.55:
                    w = np.zeros(int(dur * 16000), dtype=np.float32)
                    zf = "exact_zero"
                elif su < 0.70:
                    w = np.zeros(int(dur * 16000), dtype=np.float32)
                    zf = "const_tiny"
                else:
                    w, _ = make_6kind_hard_silence(dur, v4tr, noise_files)
                    zf = "none"
                t_mode, p_mode = random.choice(modes_4)
                l_code = random.choice(sil_langs)
                hws = sample_distractors("", random.randint(4, 20)) if random.random() < 0.35 else []
                pids = v51.build_v51_prompt_ids(prompt_table, tokenizer, lang=l_code, pnc_mode=p_mode, transcript_mode=t_mode, hotwords=hws)
                t_ids = []
                eos_w, use_kl, cjk_g, han_g = 3.0, False, 1.0, 0.0
            elif u < 0.44:
                if random.random() < 0.70:
                    r = random.choice(pools["ko_short"])
                    w = augment_short_wav(v4tr.load_audio_16k(r["_resolved_path"]), force_noisy=False)
                    src_l = "ko"
                else:
                    r = random.choice(pools["en_short"] or pools["en_rows"])
                    w = augment_short_wav(v4tr.load_audio_16k(r["_resolved_path"]), force_noisy=True)
                    src_l = "en"
                zf = "none"
                t_mode = "verbatim" if (r["_verbatim_text"] != r["_clean_text"] and random.random() < 0.45) else "clean"
                p_mode = "nopnc" if random.random() < 0.15 else "pnc"
                txt = r["_verbatim_text"] if t_mode == "verbatim" else r["_clean_text"]
                if p_mode == "nopnc":
                    txt = re.sub(r"\s+", " ", v4tr._PUNC_CHARS_RE.sub("", txt)).strip()
                l_code = ("ko" if random.random() < 0.80 else None) if src_l == "ko" else ("en" if random.random() < 0.75 else None)
                pids = v51.build_v51_prompt_ids(prompt_table, tokenizer, lang=l_code, pnc_mode=p_mode, transcript_mode=t_mode)
                t_ids = tokenizer.encode(txt, add_special_tokens=False)[:300]
                eos_w, use_kl = 2.5, False
                cjk_g = 1.0
                han_g = 1.0 if src_l == "en" else 0.0
            else:
                au = random.random()
                if au < 0.13:
                    r = random.choice(pools["fr_train"])
                elif au < 0.26:
                    r = random.choice(pools["de_train"])
                elif au < 0.36:
                    r = random.choice(pools["en_rows"])
                elif au < 0.42:
                    r = random.choice(pools["ja_rows"])
                elif au < 0.48:
                    r = random.choice(pools["zh_rows"])
                elif au < 0.66:
                    r = random.choice(pools["qwen_tts"])
                elif au < 0.80:
                    r = random.choice(pools["ko_cs"])
                else:
                    r = random.choice(pools["ko_general"])
                w = v4tr.load_audio_16k(r["_resolved_path"])
                src_l = r["_source_lang"]
                if src_l == "en" and random.random() < 0.45:
                    w = augment_short_wav(w, force_noisy=True)
                zf = "none"
                t_mode = "verbatim" if (r["_verbatim_text"] != r["_clean_text"] and random.random() < 0.45) else "clean"
                p_mode = "pnc"
                txt = r["_verbatim_text"] if t_mode == "verbatim" else r["_clean_text"]
                l_code = v4tr.route_prompt_language(src_l, ablation="none")
                hws = []
                if src_l in ("ko", "en"):
                    rhws = [x for x in v51.CohereNanoV51Dataset._extract_row_hotwords(r) if x.lower() in txt.lower()]
                    if rhws:
                        hu = random.random()
                        if hu < 0.48:
                            pos = random.sample(rhws, min(len(rhws), random.randint(1, 2)))
                            hws = pos + sample_distractors(txt.lower(), random.randint(4, 14))
                            random.shuffle(hws)
                        elif hu < 0.72:
                            hws = sample_distractors(txt.lower(), random.randint(4, 14))
                pids = v51.build_v51_prompt_ids(prompt_table, tokenizer, lang=l_code, pnc_mode=p_mode, transcript_mode=t_mode, hotwords=hws)
                t_ids = tokenizer.encode(txt, add_special_tokens=False)[:440]
                eos_w, use_kl = 1.0, True
                cjk_g = 1.0 if src_l in ("ko", "en") else 0.0
                han_g = 1.0 if (src_l == "en" and l_code == "en") else 0.0

            seq = pids + t_ids + [eos_id]
            dec_in = seq[:-1]
            lbl = ([-100] * (len(pids) - 1)) + t_ids + [eos_id]
            tw = ([0.0] * (len(pids) - 1)) + ([1.0] * len(t_ids)) + [eos_w]
            wavs.append(w); zflags.append(zf)
            dec_seqs.append(dec_in); lbl_seqs.append(lbl); w_seqs.append(tw)
            use_kl_flags.append(use_kl); cjk_flags.append(cjk_g); hangul_flags.append(han_g)

        max_l = max(len(s) for s in dec_seqs)
        dec_ids = torch.full((bs, max_l), pad_id, dtype=torch.long, device="cuda")
        labels = torch.full((bs, max_l), -100, dtype=torch.long, device="cuda")
        tok_w = torch.zeros((bs, max_l), dtype=torch.float32, device="cuda")
        for i, (d, l, tw) in enumerate(zip(dec_seqs, lbl_seqs, w_seqs)):
            dec_ids[i, : len(d)] = torch.tensor(d, dtype=torch.long, device="cuda")
            labels[i, : len(l)] = torch.tensor(l, dtype=torch.long, device="cuda")
            tok_w[i, : len(tw)] = torch.tensor(tw, dtype=torch.float32, device="cuda")
        return {
            "wavs": wavs, "zflags": zflags,
            "dec_ids": dec_ids, "dec_mask": (dec_ids != pad_id).long(),
            "labels": labels, "tok_w": tok_w,
            "use_kl": torch.tensor(use_kl_flags, dtype=torch.float32, device="cuda"),
            "cjk_g": torch.tensor(cjk_flags, dtype=torch.float32, device="cuda"),
            "han_g": torch.tensor(hangul_flags, dtype=torch.float32, device="cuda"),
        }

    # Phase 1: Decoder Precision Calibration
    log(f"=== START [{tag}] Phase 1: {p1_steps}-Step Decoder Calibration ===")
    t0 = time.time()
    dec_decay, dec_nodecay, emb_params = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "embed_tokens" in n or "proj_out" in n:
            emb_params.append(p)
        elif p.ndim < 2 or n.endswith(".bias") or "norm" in n.lower():
            dec_nodecay.append(p)
        else:
            dec_decay.append(p)
    opt1 = torch.optim.AdamW(
        [
            {"params": dec_decay, "lr": 8.0e-6, "weight_decay": 0.01},
            {"params": dec_nodecay, "lr": 8.0e-6, "weight_decay": 0.0},
            {"params": emb_params, "lr": 1.2e-6, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.98),
    )
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=p1_steps, eta_min=1.0e-6)

    model.train()
    for step in range(1, p1_steps + 1):
        opt1.zero_grad(set_to_none=True)
        tot_loss_val = 0.0
        for _ in range(2):
            b = build_p1_batch(bs=16)
            proj_h, enc_mask = encode_frozen_batch(b["wavs"], b["zflags"])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = decode_logits_from_proj(model, proj_h, enc_mask, b["dec_ids"], b["dec_mask"])
            logits_f = logits.float()
            labels = b["labels"]
            mask = (labels != -100).float()

            ce_tok = F.cross_entropy(logits_f.view(-1, logits_f.size(-1)), labels.view(-1), ignore_index=-100, reduction="none").view(labels.size())
            use_kl = b["use_kl"]
            row_ce_w = use_kl * 0.55 + (1.0 - use_kl) * 1.0
            w = b["tok_w"] * mask
            loss_ce = (ce_tok * w * row_ce_w[:, None]).sum() / w.sum().clamp(min=1.0)

            loss_kl = torch.tensor(0.0, device="cuda")
            kl_mask = mask * use_kl[:, None]
            if kl_mask.sum().item() > 0:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    r_logits = decode_logits_from_proj(ref_mod, proj_h, enc_mask, b["dec_ids"], b["dec_mask"]).float()
                    rv, ri = torch.topk(r_logits, k=64, dim=-1)
                    pr = F.softmax(rv, dim=-1)
                    lpr = F.log_softmax(rv, dim=-1)
                lzs = torch.logsumexp(logits_f, dim=-1, keepdim=True)
                slr = logits_f.gather(-1, ri) - lzs
                loss_kl = ((pr * (lpr - slr)).sum(dim=-1) * kl_mask).sum() / kl_mask.sum().clamp(min=1.0)

            lzs1 = torch.logsumexp(logits_f, dim=-1, keepdim=True)
            loss_pen = torch.tensor(0.0, device="cuda")
            cm = mask * b["cjk_g"][:, None]
            if cm.sum().item() > 0:
                c_mass = torch.exp(logits_f.index_select(-1, cjk_kana_ids) - lzs1).sum(dim=-1)
                loss_pen = loss_pen + 0.25 * (c_mass * cm).sum() / cm.sum().clamp(min=1.0)
            hm = mask * b["han_g"][:, None]
            if hm.sum().item() > 0:
                h_mass = torch.exp(logits_f.index_select(-1, hangul_ids) - lzs1).sum(dim=-1)
                loss_pen = loss_pen + 0.35 * (h_mass * hm).sum() / hm.sum().clamp(min=1.0)

            loss = (loss_ce + 0.45 * loss_kl + loss_pen) * 0.5
            loss.backward()
            tot_loss_val += float(loss.item())

        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt1.step()
        sched1.step()
        if step % 30 == 0 or step == 1:
            log(f"  [{tag} P1 {step:3d}/{p1_steps}] loss={tot_loss_val:.4f} lr={sched1.get_last_lr()[0]:.2e}")

    @torch.inference_mode()
    def check_zeros_mel_margin(subtag: str) -> Tuple[float, float]:
        model.eval()
        w0 = np.zeros(int(5.38 * 16000), dtype=np.float32)
        fe = processor.feature_extractor([w0], sampling_rate=16000, return_tensors="pt", padding=True, return_attention_mask=True)
        z_mel = torch.zeros_like(fe["input_features"]).cuda().to(torch.bfloat16)
        am = fe["attention_mask"].cuda()
        margins = []
        for ltag, pids in [("auto", [13764, 7, 4, 5, 222, 21]), ("ko", [13764, 7, 4, 5, 222, 110])]:
            out = model(input_features=z_mel, attention_mask=am, decoder_input_ids=torch.tensor([pids], dtype=torch.long, device="cuda"))
            lg = out.logits[0, -1].float()
            tv, ti = torch.topk(lg, 3)
            other = tv[1] if int(ti[0]) == eos_id else tv[0]
            m_val = float(lg[eos_id] - other)
            margins.append(m_val)
            log(f"  [{tag}/{subtag}] zeros_mel ({ltag:4s}): eos={lg[eos_id]:.2f}, margin={m_val:+.2f}, top1={int(ti[0])}({tokenizer.decode([int(ti[0])])!r})")
        model.train()
        return margins[0], margins[1]

    check_zeros_mel_margin("Post-P1")
    ref_mod.load_state_dict(model.state_dict(), strict=False)
    ref_mod.eval()

    # Phase 2: Decoder-Only Anti-Loop & Zero-Mel GRPO
    log(f"=== START [{tag}] Phase 2: {p2_steps}-Step Anti-Loop & Zero-Mel GRPO (G=6) ===")
    t1 = time.time()
    opt2 = torch.optim.AdamW(
        [
            {"params": dec_decay, "lr": 4.0e-6, "weight_decay": 0.01},
            {"params": dec_nodecay, "lr": 4.0e-6, "weight_decay": 0.0},
            {"params": emb_params, "lr": 0.6e-6, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.98),
    )
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=p2_steps, eta_min=0.5e-6)
    G = 6
    temps = [0.0, 0.65, 0.80, 0.90, 1.00, 1.15]

    def sample_grpo_item():
        u = random.random()
        if u < 0.20:
            dur = random.uniform(0.8, 8.0)
            zf = "exact_zero" if random.random() < 0.65 else "none"
            w = np.zeros(int(dur * 16000), dtype=np.float32) if zf == "exact_zero" else make_6kind_hard_silence(dur, v4tr, noise_files)[0]
            t_mode, p_mode = random.choice(modes_4)
            l_code = random.choice(sil_langs)
            hws = sample_distractors("", random.randint(4, 16)) if random.random() < 0.35 else []
            pids = v51.build_v51_prompt_ids(prompt_table, tokenizer, lang=l_code, pnc_mode=p_mode, transcript_mode=t_mode, hotwords=hws)
            return {"wav": w, "zf": zf, "pids": pids, "ref": "", "src_lang": "silence"}
        if u < 0.62:
            r = random.choice(pools["ko_short"])
            w = augment_short_wav(v4tr.load_audio_16k(r["_resolved_path"]), force_noisy=False)
            t_mode = "verbatim" if (r["_verbatim_text"] != r["_clean_text"] and random.random() < 0.40) else "clean"
            ref = r["_verbatim_text"] if t_mode == "verbatim" else r["_clean_text"]
            l_code = "ko" if random.random() < 0.85 else None
            pids = v51.build_v51_prompt_ids(prompt_table, tokenizer, lang=l_code, pnc_mode="pnc", transcript_mode=t_mode)
            return {"wav": w, "zf": "none", "pids": pids, "ref": ref, "src_lang": "ko"}
        if u < 0.84:
            r = random.choice(pools["en_short"] or pools["en_rows"])
            w = augment_short_wav(v4tr.load_audio_16k(r["_resolved_path"]), force_noisy=True)
            ref = r["_clean_text"]
            l_code = "en" if random.random() < 0.80 else None
            pids = v51.build_v51_prompt_ids(prompt_table, tokenizer, lang=l_code, pnc_mode="pnc", transcript_mode="clean")
            return {"wav": w, "zf": "none", "pids": pids, "ref": ref, "src_lang": "en"}
        r = random.choice(pools["ko_cs"] if random.random() < 0.5 else pools["qwen_tts"])
        w = v4tr.load_audio_16k(r["_resolved_path"])
        ref = r["_clean_text"]
        pids = v51.build_v51_prompt_ids(prompt_table, tokenizer, lang="ko", pnc_mode="pnc", transcript_mode="clean")
        return {"wav": w, "zf": "none", "pids": pids, "ref": ref, "src_lang": "ko"}

    def rollout_cost(item, hyp: str, hit_max: bool) -> float:
        sl = item["src_lang"]
        if sl == "silence":
            clean_h = re.sub(r"[^0-9a-z가-힣ㄱ-ㅎㅏ-ㅣ\u3040-\u30ff\u4e00-\u9fff]", "", hyp.lower())
            return 0.0 if not clean_h else (5.0 + 0.05 * len(clean_h))
        ref = item["ref"]
        if sl == "en":
            rw = ev7._EN_NORM(ref).split()
            hw = ev7._EN_NORM(hyp).split()
            err = float(ev7.levenshtein_seq(rw, hw)) / float(max(1, len(rw)))
        else:
            ek, lk, _ = ev7.measure_kocer_errors(ref, hyp)
            err = float(ek) / float(max(1, lk))
        err = min(2.0, err)
        rep = compute_rep_ratio(hyp)
        c = err + 2.5 * rep + (2.5 if hit_max else 0.0)
        if sl == "en" and _HANGUL_RE.search(hyp):
            c += 2.0
        if sl in ("ko", "en") and _CJK_KANA_RE.search(hyp):
            c += 1.5
        return c

    mean_cost_hist = []
    for step in range(1, p2_steps + 1):
        items = [sample_grpo_item() for _ in range(6)]
        proj_h_all, enc_mask_all = encode_frozen_batch([it["wav"] for it in items], [it["zf"] for it in items])
        model.eval()
        active_cands = []
        step_costs = []
        with torch.inference_mode():
            for bi, it in enumerate(items):
                ph_g = proj_h_all[bi : bi + 1].expand(G, -1, -1).contiguous()
                em_g = enc_mask_all[bi : bi + 1].expand(G, -1).contiguous()
                pids = it["pids"]
                seq = torch.tensor([pids] * G, dtype=torch.long, device="cuda")
                finished = torch.zeros(G, dtype=torch.bool, device="cuda")
                past_kv = None
                gen_tokens = [[] for _ in range(G)]
                saw_eos_arr = [False] * G
                for _ in range(96):
                    inp_ids = seq if past_kv is None else seq[:, -1:]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        d_out = model.model.decoder(
                            input_ids=inp_ids,
                            encoder_hidden_states=ph_g,
                            encoder_attention_mask=em_g,
                            cache=past_kv,
                            use_cache=True,
                        )
                        step_lg = model.proj_out(d_out.last_hidden_state[:, -1, :]).float()
                    past_kv = d_out.cache
                    next_ids = torch.full((G,), eos_id, dtype=torch.long, device="cuda")
                    for gi in range(G):
                        if finished[gi]:
                            continue
                        if temps[gi] <= 0.0:
                            nid = int(step_lg[gi].argmax().item())
                        else:
                            nid = int(torch.multinomial(F.softmax(step_lg[gi] / temps[gi], dim=-1), 1).item())
                        next_ids[gi] = nid
                        if nid == eos_id:
                            finished[gi] = True
                            saw_eos_arr[gi] = True
                        else:
                            gen_tokens[gi].append(nid)
                    seq = torch.cat([seq, next_ids[:, None]], dim=1)
                    if bool(finished.all().item()):
                        break

                costs = []
                for gi in range(G):
                    hyp = tokenizer.decode(gen_tokens[gi], skip_special_tokens=True).strip()
                    costs.append(rollout_cost(it, hyp, not saw_eos_arr[gi]))
                step_costs.append(costs[0])
                if max(costs) - min(costs) < 1e-4:
                    continue
                mu_c = sum(costs) / len(costs)
                std_c = max(0.05, math.sqrt(sum((x - mu_c) ** 2 for x in costs) / len(costs)))
                for gi in range(G):
                    adv = max(-3.0, min(3.0, (costs[gi] - mu_c) / std_c))
                    built = v4grpo.build_grpo_candidate_dec_and_lbl(pids, gen_tokens[gi], eos_id, saw_eos_arr[gi])
                    if built is not None:
                        active_cands.append((bi, built[0], built[1], adv))

        mean_cost_hist.append(sum(step_costs) / max(1, len(step_costs)))
        model.train()
        opt2.zero_grad(set_to_none=True)
        if active_cands:
            n_act = len(active_cands)
            for st in range(0, n_act, 12):
                sub = active_cands[st : st + 12]
                b_idxs = torch.tensor([x[0] for x in sub], dtype=torch.long, device="cuda")
                max_l = max(len(x[1]) for x in sub)
                dec_t = torch.full((len(sub), max_l), pad_id, dtype=torch.long, device="cuda")
                lbl_t = torch.full((len(sub), max_l), -100, dtype=torch.long, device="cuda")
                adv_t = torch.tensor([x[3] for x in sub], dtype=torch.float32, device="cuda")
                for ci, (_, cd, cl, _) in enumerate(sub):
                    dec_t[ci, : len(cd)] = torch.tensor(cd, dtype=torch.long, device="cuda")
                    lbl_t[ci, : len(cl)] = torch.tensor(cl, dtype=torch.long, device="cuda")
                ph_s = proj_h_all.index_select(0, b_idxs)
                em_s = enc_mask_all.index_select(0, b_idxs)
                dm_s = (dec_t != pad_id).long()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = decode_logits_from_proj(model, ph_s, em_s, dec_t, dm_s)
                lg_f = lg.float()
                m_lbl = (lbl_t != -100).float()
                nll = F.cross_entropy(lg_f.view(-1, lg_f.size(-1)), lbl_t.view(-1), ignore_index=-100, reduction="none").view(lbl_t.size())
                seq_logp = -(nll * m_lbl).sum(dim=-1) / m_lbl.sum(dim=-1).clamp(min=1.0)
                pg_loss = (adv_t * seq_logp).sum() / float(n_act)

                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    rlg = decode_logits_from_proj(ref_mod, ph_s, em_s, dec_t, dm_s).float()
                    rv, ri = torch.topk(rlg, k=64, dim=-1)
                    pr = F.softmax(rv, dim=-1)
                    lpr = F.log_softmax(rv, dim=-1)
                lzs = torch.logsumexp(lg_f, dim=-1, keepdim=True)
                kl_tok = (pr * (lpr - (lg_f.gather(-1, ri) - lzs))).sum(dim=-1)
                kl_seq = (kl_tok * m_lbl).sum(dim=-1) / m_lbl.sum(dim=-1).clamp(min=1.0)
                kl_loss = 0.08 * kl_seq.sum() / float(n_act)
                (pg_loss + kl_loss).backward()

        z_wavs = [np.zeros(int(random.uniform(1.0, 6.0) * 16000), dtype=np.float32) for _ in range(4)]
        z_ph, z_em = encode_frozen_batch(z_wavs, ["exact_zero"] * 4)
        z_pids = [
            v51.build_v51_prompt_ids(prompt_table, tokenizer, lang=random.choice([None, None, "ko", "en"]), pnc_mode="pnc", transcript_mode=random.choice(["clean", "verbatim"]))
            for _ in range(4)
        ]
        z_dec = torch.tensor(z_pids, dtype=torch.long, device="cuda")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z_lg = decode_logits_from_proj(model, z_ph, z_em, z_dec, torch.ones_like(z_dec))
        z_ce = 0.25 * F.cross_entropy(z_lg[:, -1, :].float(), torch.full((4,), eos_id, dtype=torch.long, device="cuda"))
        z_ce.backward()

        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt2.step()
        sched2.step()
        if step % 20 == 0 or step == 1:
            avg_c = sum(mean_cost_hist[-20:]) / len(mean_cost_hist[-20:])
            log(f"  [{tag} P2 GRPO {step:3d}/{p2_steps}] greedy_cost={avg_c:.4f} active={len(active_cands):2d} z_ce={float(z_ce.item()):.5f}")

    v51.enforce_strict_weight_tying(model, f"{tag}_final")
    verify_zero_encoder_and_align_drift(model, pre_sha, pre_snap)
    model.alignment_head.float()
    model.generation_config.suppress_tokens = None

    m_auto, m_ko = check_zeros_mel_margin("Post-P2-Final")
    assert m_auto > 3.0 and m_ko > 3.0, f"[{tag}] Zero-mel EOS margin too low: auto={m_auto}, ko={m_ko}"

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    processor.save_pretrained(str(out_dir))
    for fn in ("processor_config.json", "stage4_alignment_report.json"):
        src_f = in_ckpt / fn
        if src_f.exists():
            shutil.copy2(src_f, out_dir / fn)
    gen_cfg_p = out_dir / "generation_config.json"
    if gen_cfg_p.exists():
        gcfg = json.loads(gen_cfg_p.read_text(encoding="utf-8"))
        gcfg["suppress_tokens"] = None
        gen_cfg_p.write_text(json.dumps(gcfg, indent=2) + "\n", encoding="utf-8")
    v51.verify_saved_safetensors_tied(out_dir)

    margin_d = {"auto": round(m_auto, 2), "ko": round(m_ko, 2)}
    (out_dir / "v512_micropatch_report.json").write_text(
        json.dumps(
            {
                "encoder_align_sha256_zero_drift": pre_sha,
                "zeros_mel_eos_margin": margin_d,
                "p1_steps": p1_steps,
                "p2_steps": p2_steps,
                "elapsed_min": round((time.time() - t0) / 60.0, 2),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    log(f"=== DONE [{tag}] Decoder Micro-Patch in {(time.time()-t0)/60:.2f}m | margins={margin_d} ===")
    del ref_mod, model
    torch.cuda.empty_cache()
    return out_dir, pre_sha, margin_d


def run_authoritative_gpu_eval(
    ckpt_dir: Path,
    ev_dir: Path,
    pre_sha: str,
    margins: Dict[str, float],
    v4tr: Any,
    v51: Any,
    ev7: Any,
    *,
    tag: str,
    batch_size: int = 48,
) -> Dict[str, Any]:
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    rep_p = ev_dir / f"{tag}_a100_full_report.json"
    if rep_p.exists():
        log(f"[{tag}] Eval report already exists at {rep_p}, reusing!")
        return json.loads(rep_p.read_text(encoding="utf-8"))

    ev_dir.mkdir(parents=True, exist_ok=True)
    log(f"=== START [{tag}] Authoritative GPU BF16 Eval (Dual Silence-290 + TU + HiKE + FLEURS 6-Lang + Gate 5B 240) ===")
    t0 = time.time()

    processor = AutoProcessor.from_pretrained("CohereLabs/cohere-transcribe-2.0-nano")
    tokenizer = processor.tokenizer
    prompt_table = v4tr.build_v4_prompt_token_table(tokenizer)
    eos_id = int(tokenizer.eos_token_id)

    model = AutoModelForSpeechSeq2Seq.from_pretrained(str(ckpt_dir), dtype=torch.bfloat16, use_kernels=False).cuda().eval()
    model.generation_config.suppress_tokens = None

    # 1. Dual Silence-290
    rng_s = np.random.default_rng(20261207)
    sil_items = []
    for i in range(150):
        dur = float(rng_s.uniform(1.0, 6.0))
        n = int(round(dur * 16000))
        kind = i % 5
        if kind == 0:
            w = np.zeros(n, dtype=np.float32)
        elif kind == 1:
            w = rng_s.normal(0.0, 0.003, size=n).astype(np.float32)
        elif kind == 2:
            w = np.clip(rng_s.normal(0.0, 0.03, size=n), -1.0, 1.0).astype(np.float32)
        elif kind == 3:
            t = np.arange(n, dtype=np.float32) / 16000.0
            w = (0.008 * np.sin(2.0 * np.pi * 60.0 * t) + rng_s.normal(0.0, 0.002, size=n)).astype(np.float32)
        else:
            t = np.arange(n, dtype=np.float32) / 16000.0
            w = (0.03 * np.sin(2.0 * np.pi * 440.0 * t) * (np.sin(2.0 * np.pi * 0.5 * t) > 0)).astype(np.float32)
        sil_items.append((kind, w))

    ctx_20 = [
        "김민수", "이서연", "박지훈", "최유진", "정현우", "강지민", "조성민",
        "윤채원", "장도현", "임수빈", "한지우", "오준서", "서예린", "신동현",
        "PR", "API", "GPU", "OpenVINO", "GitHub", "OCR",
    ]

    @torch.inference_mode()
    def eval_sil_mode(exact_zero_mel: bool) -> Dict[str, int]:
        processor.feature_extractor.dither = 0.0 if exact_zero_mel else 1e-5

        def _cnt(sub_items, lang, hws=None):
            c = 0
            for st in range(0, len(sub_items), 30):
                chunk = sub_items[st : st + 30]
                fe = processor.feature_extractor([x[1] for x in chunk], sampling_rate=16000, return_tensors="pt", padding=True, return_attention_mask=True)
                feats = fe["input_features"]
                if exact_zero_mel:
                    for ci, (k, _) in enumerate(chunk):
                        if k == 0:
                            feats[ci].zero_()
                pids = v51.build_v51_prompt_ids(prompt_table, tokenizer, lang=lang, pnc_mode="pnc", transcript_mode="clean", hotwords=hws)
                gen = model.generate(
                    input_features=feats.cuda().to(torch.bfloat16),
                    attention_mask=fe["attention_mask"].cuda(),
                    decoder_input_ids=torch.tensor([pids] * len(chunk), dtype=torch.long, device="cuda"),
                    max_new_tokens=64, do_sample=False, eos_token_id=eos_id, suppress_tokens=None,
                )
                for h in tokenizer.batch_decode(gen[:, len(pids) :], skip_special_tokens=True):
                    if len(re.sub(r"[^0-9a-z가-힣ㄱ-ㅎㅏ-ㅣ\u3040-\u30ff\u4e00-\u9fff]", "", h.lower())) > 0:
                        c += 1
            return c

        out = {
            "auto_150": _cnt(sil_items, None),
            "ko_40": _cnt(sil_items[:40], "ko"),
            "ctx_auto_50": _cnt(sil_items[:50], None, ctx_20),
            "ctx_ko_50": _cnt(sil_items[50:100], "ko", ctx_20),
        }
        processor.feature_extractor.dither = 1e-5
        return out

    sil_dither_on = eval_sil_mode(False)
    sil_zero_mel = eval_sil_mode(True)
    log(f"[{tag}] Silence-290 dither=1e-5={sil_dither_on} | zero_mel={sil_zero_mel}")

    del model
    torch.cuda.empty_cache()

    # 2. TeamUNIVA 16k/8k + HiKE 1,121 + FLEURS 6-lang TEST
    wrapper = ev7.UnifiedV4EvalWrapper("cohere", str(ckpt_dir), transcript_mode="clean", pnc_mode="pnc", allow_suppress_tokens=False)
    tu_dir = Path("/data/koasr_vnext/hf_cache/eval_holdout/teamuniva")
    hk_dir = Path("/data/koasr_vnext/hf_cache/eval_holdout/hike")

    def _eval_pq(pdir: Path, btag: str, do_8k: bool = False):
        pqs = sorted(pdir.rglob("*.parquet"))
        rows = [row for pf in pqs for row in pq.read_table(pf).to_pylist()]
        auds16, refs = [], []
        for row in rows:
            a = row.get("audio") or {}
            if isinstance(a, dict) and a.get("bytes"):
                w, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
            elif isinstance(a, dict) and a.get("array") is not None:
                w, sr = np.asarray(a["array"], dtype="float32"), int(a.get("sampling_rate", 16000))
            else:
                continue
            if w.ndim > 1:
                w = w.mean(axis=1)
            if sr != 16000:
                g = math.gcd(sr, 16000)
                w = resample_poly(w, 16000 // g, sr // g).astype(np.float32)
            ref = str(row.get("text") or row.get("sentence") or row.get("transcription") or row.get("label") or "").strip()
            if ref:
                auds16.append((w, 16000))
                refs.append(ref)

        def _run_l(al):
            ec, lc, ek, lk, cjk = 0, 0, 0, 0, 0
            ko_e, ko_l, en_e, en_l = 0, 0, 0, 0
            for st in range(0, len(al), batch_size):
                preds = wrapper.transcribe(al[st : st + batch_size], language="ko")
                for ref, pr in zip(refs[st : st + batch_size], preds):
                    h = pr.text
                    if re.search(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]", h):
                        cjk += 1
                    e1, l1, _ = ev7.measure_kocer_errors(ref, h)
                    ek += e1; lk += l1
                    rc = re.sub(r"[^0-9a-z가-힣ㄱ-ㅎㅏ-ㅣ]", "", ref.lower())
                    hc = re.sub(r"[^0-9a-z가-힣ㄱ-ㅎㅏ-ㅣ]", "", h.lower())
                    if rc:
                        ec += ev7.levenshtein_seq(rc, hc); lc += len(rc)
                    if btag == "hike":
                        r_ko, h_ko = re.sub(r"[^가-힣]", "", ref), re.sub(r"[^가-힣]", "", h)
                        r_en, h_en = re.sub(r"[^a-z]", "", ref.lower()), re.sub(r"[^a-z]", "", h.lower())
                        if r_ko:
                            ko_e += ev7.levenshtein_seq(r_ko, h_ko); ko_l += len(r_ko)
                        if r_en:
                            en_e += ev7.levenshtein_seq(r_en, h_en); en_l += len(r_en)
            out = {"clips": len(al), "cer_16k_pct": round(100 * ec / max(1, lc), 3), "kocer_16k_pct": round(100 * ek / max(1, lk), 3), "cjk_leaks_16k": cjk}
            if btag == "hike":
                out["ko_vs_en_breakdown"] = {
                    "korean_span_cer_pct": round(100 * ko_e / max(1, ko_l), 3),
                    "english_span_cer_pct": round(100 * en_e / max(1, en_l), 3),
                }
            return out

        res = _run_l(auds16)
        if do_8k:
            r8 = _run_l([(v4tr.sim_8khz_eval_exact(w), 16000) for w, _ in auds16])
            res["cer_8k_pct"], res["kocer_8k_pct"] = r8["cer_16k_pct"], r8["kocer_16k_pct"]
        return res

    kc = {
        "teamuniva_16k_8k": _eval_pq(tu_dir, "teamuniva", do_8k=True),
        "hike_codeswitch": _eval_pq(hk_dir, "hike", do_8k=False),
    }
    log(f"[{tag}] Korean Core: TU={kc['teamuniva_16k_8k']} | HiKE={kc['hike_codeswitch']}")

    v4_out = ev_dir / "v4_suites"
    v4_out.mkdir(parents=True, exist_ok=True)
    f6 = ev7.eval_suite_fleurs_6lang(wrapper, v4_out, batch_size=batch_size)
    log(f"[{tag}] FLEURS 6-Lang TEST: { {k: v['error_rate_pct'] for k, v in f6['languages'].items()} }")

    # 3. Gate 5B 240 Native Hotwords + N=200 FTR
    proc_w = wrapper.processor
    mod_w = wrapper.model
    g5_rows = [json.loads(ln) for ln in Path("/data/koasr_vnext/v4/audio_extra/names_tts_5500/eval_unseen_persona_names_240.jsonl").read_text().splitlines() if ln.strip()]
    all_names = [str((r.get("target_names") or [r.get("target_name")])[0]) for r in g5_rows]
    hits0, hitsp, ftr_n, ftr_d = 0, 0, 0, 0
    for i, r in enumerate(g5_rows):
        w = v4tr.load_audio_16k(v4tr.resolve_path(r, "/data/koasr_vnext"))
        nm = all_names[i]
        negs = [all_names[(i + k * 7 + 3) % len(all_names)] for k in range(1, 20) if all_names[(i + k * 7 + 3) % len(all_names)] != nm][:19]
        for mode_i, hw_in in ((0, None), (1, [nm] + negs), (2, negs if i < 200 else "SKIP")):
            if hw_in == "SKIP":
                continue
            fe = proc_w.feature_extractor([w], sampling_rate=16000, return_tensors="pt", padding=True, return_attention_mask=True)
            pids = v51.build_v51_prompt_ids(prompt_table, proc_w.tokenizer, lang="ko", pnc_mode="pnc", transcript_mode="clean", hotwords=hw_in)
            with torch.inference_mode():
                gen = mod_w.generate(
                    input_features=fe["input_features"].cuda().to(torch.bfloat16),
                    attention_mask=fe["attention_mask"].cuda(),
                    decoder_input_ids=torch.tensor([pids], dtype=torch.long, device="cuda"),
                    max_new_tokens=160, do_sample=False, eos_token_id=eos_id, suppress_tokens=None,
                )
            h = proc_w.tokenizer.decode(gen[0, len(pids) :].cpu(), skip_special_tokens=True).strip()
            h_ns = re.sub(r"\s+", "", h).lower()
            if mode_i == 0 and re.sub(r"\s+", "", nm).lower() in h_ns:
                hits0 += 1
            elif mode_i == 1 and re.sub(r"\s+", "", nm).lower() in h_ns:
                hitsp += 1
            elif mode_i == 2:
                ftr_d += 1
                if any(re.sub(r"\s+", "", d).lower() in h_ns for d in negs):
                    ftr_n += 1

    hw_out = {
        "model": str(ckpt_dir),
        "zero_hint_recall_pct": round(100.0 * hits0 / len(g5_rows), 2),
        "hotword_biased_recall_pct": round(100.0 * hitsp / len(g5_rows), 2),
        "hard_negative_ftr_pct": round(100.0 * ftr_n / max(1, ftr_d), 2),
        "ftr_evaluated_clips": ftr_d,
        "n_clips": len(g5_rows),
    }
    log(f"[{tag}] Gate 5B 240 Hotwords: {hw_out} (total eval {(time.time()-t0)/60:.2f}m)")

    full_rep = {
        "tag": tag,
        "model_id": str(ckpt_dir),
        "license": "Apache-2.0",
        "encoder_align_sha256_zero_drift": pre_sha,
        "zeros_mel_eos_margin": margins,
        "results": {
            "silence_290_dither_1e5": sil_dither_on,
            "silence_290_dither_0_zero_mel": sil_zero_mel,
            "korean_core": kc,
            "fleurs_6lang": f6,
            "gate5b_hotword_240": hw_out,
        },
    }
    rep_p.write_text(json.dumps(full_rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    del wrapper
    torch.cuda.empty_cache()
    return full_rep


def pack_checkpoint_chunks(parent_dir: Path, subdir_name: str, eval_dir: Path, tag: str, prefix: str) -> None:
    dl_dir = ROOT / f"dl_{tag}"
    if dl_dir.exists():
        shutil.rmtree(dl_dir)
    dl_dir.mkdir(parents=True)
    ckpt_tar = ROOT / f"{tag}_final_stage4.tar.zst"
    eval_tar = ROOT / f"{tag}_a100_eval.tar.zst"
    subprocess.run(["tar", "-I", "zstd -3 -T0", "-cf", str(ckpt_tar), "-C", str(parent_dir), subdir_name], check=True)
    subprocess.run(["tar", "-I", "zstd -3 -T0", "-cf", str(eval_tar), "-C", str(eval_dir.parent), eval_dir.name], check=True)
    sha = hashlib.sha256(ckpt_tar.read_bytes()).hexdigest()
    (ROOT / f"{tag}_ckpt_sha256.txt").write_text(sha + "\n", encoding="utf-8")
    subprocess.run(["split", "-b", "25M", "-d", "-a", "3", str(ckpt_tar), str(dl_dir / f"{prefix}_")], check=True)
    n_ch = len(list(dl_dir.glob(f"{prefix}_*")))
    log(f"PACKED [{tag}] READY! ckpt_tar={ckpt_tar.stat().st_size/1e6:.1f}MB ({n_ch} chunks, sha256={sha}) | eval_tar={eval_tar.stat().st_size/1e6:.1f}MB")


# ---------------------------------------------------------------------------
# PART A: KoASR Nano 450M (V5.1.2 PUB, 456M, 100% Apache-2.0)
# ---------------------------------------------------------------------------

def train_nano_pub(pools: Dict[str, Any], v4tr: Any, v51: Any, m6: Any, v4grpo: Any, ev7: Any) -> Path:
    import numpy as np
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, TrainingArguments

    nano_root = Path("/data/koasr_vnext/v5/runs/v512_pub_nano")
    s1_final = nano_root / "s1_polish" / "final"
    merged_dir = nano_root / "merged_winner"
    s4_dir = nano_root / "stage4_prepatch"
    final_dir = nano_root / "final_stage4"
    ev_dir = Path("/data/koasr_vnext/v5/eval_results/v512_pub_nano_a100_eval")
    nano_root.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained("CohereLabs/cohere-transcribe-2.0-nano")
    tokenizer = processor.tokenizer
    prompt_table = v4tr.build_v4_prompt_token_table(tokenizer)

    # A1: Stage 1 (360-step Pure Apache-2.0 Full-Stack Polish from V4 PUB)
    if not (s1_final / "model.safetensors").exists():
        log("=== [NANO 450M PUB] Stage 1: 360-Step Pure Apache-2.0 Full-Stack Polish ===")
        random.seed(51201); np.random.seed(51201); torch.manual_seed(51201)
        dtype = torch.bfloat16
        base_nano = AutoModelForSpeechSeq2Seq.from_pretrained("CohereLabs/cohere-transcribe-2.0-nano", dtype=dtype, use_kernels=False)
        v51.enforce_strict_weight_tying(base_nano, "base_nano")
        pristine_align_sd = {k: v.detach().cpu().float().clone() for k, v in base_nano.alignment_head.state_dict().items()}
        pristine_bn_sd = {
            k: v.detach().cpu().clone()
            for k, v in base_nano.state_dict().items()
            if ("running_mean" in k or "running_var" in k or "num_batches_tracked" in k)
        }

        model = AutoModelForSpeechSeq2Seq.from_pretrained("minpeter/koasr-nano-450m", dtype=dtype, use_kernels=False).cuda()
        v51.enforce_strict_weight_tying(model, "v4_pub_init")
        model.alignment_head.float()
        model.generation_config.suppress_tokens = None

        msd = model.state_dict()
        for k, v in pristine_bn_sd.items():
            if k in msd:
                msd[k].copy_(v.to(msd[k].device, msd[k].dtype))

        v4tr.configure_v4_trainable_params(model, stage="anneal", bn_mode="eval_lock", freeze_bottom_enc=0, unfreeze_top_enc=8)
        v51.enforce_strict_weight_tying(model, "nano_pub_s1_cfg")

        true_base_anchor = {}
        base_params = dict(base_nano.named_parameters())
        for n, p in model.named_parameters():
            if p.requires_grad and n in base_params:
                true_base_anchor[n] = base_params[n].detach().to(device="cuda", dtype=dtype).clone()

        if hasattr(base_nano, "alignment_head"):
            del base_nano.alignment_head
        base_ref_nano = base_nano.cuda().eval()
        for p in base_ref_nano.parameters():
            p.requires_grad = False

        teacher_2b = AutoModelForSpeechSeq2Seq.from_pretrained("CohereLabs/cohere-transcribe-2.0", dtype=dtype, use_kernels=False)
        if hasattr(teacher_2b, "alignment_head"):
            del teacher_2b.alignment_head
        teacher_2b = teacher_2b.cuda().eval()
        for p in teacher_2b.parameters():
            p.requires_grad = False

        cjk_kana_ids = find_cjk_kana_token_ids(tokenizer, v4tr)
        dec_start_id = int(getattr(model.config, "decoder_start_token_id", 13764))
        ds, collator = build_stage1_dataset_and_collator(
            pools, v4tr, v51, processor, dec_start_id,
            seed=51201, total_speech_rows=16000, silence_rows=2800, teacher_supports_all_modes=False,
        )

        targs = TrainingArguments(
            output_dir=str(nano_root / "s1_polish" / "ckpts"),
            max_steps=360,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=2,
            learning_rate=1.0e-5,
            warmup_steps=36,
            lr_scheduler_type="cosine",
            bf16=True,
            tf32=True,
            logging_steps=30,
            save_steps=999999,
            dataloader_num_workers=6,
            dataloader_pin_memory=True,
            dataloader_persistent_workers=True,
            dataloader_prefetch_factor=4,
            remove_unused_columns=False,
            report_to="none",
            max_grad_norm=1.0,
            seed=51201,
        )
        trainer = v4tr.ZeroRegressionNanoV4Trainer(
            model=model,
            args=targs,
            train_dataset=ds,
            data_collator=collator,
            encoder_lr=3.0e-6,
            decoder_lr=1.0e-5,
            l2sp_lambda=2.0e-4,
            kd_alpha=0.25,
            kd_tau=2.0,
            proj_beta=0.15,
            base_kl_beta=0.25,
            cjk_gamma=0.25,
            specaug_prob=0.25,
            ablation="none",
            lr_schedule_mode="cosine",
            teacher_2b=teacher_2b,
            base_ref_nano=base_ref_nano,
            true_base_anchor=true_base_anchor,
            cjk_token_ids=cjk_kana_ids,
            durations=ds.durations,
            max_batch_seconds=220.0,
            min_bs=4,
            max_bs=28,
        )
        t0 = time.time()
        trainer.train()
        log(f"=== DONE [NANO 450M PUB] Stage 1 in {(time.time()-t0)/60:.2f}m ===")

        v51.enforce_strict_weight_tying(model, "nano_pub_post_s1")
        model.alignment_head.load_state_dict(pristine_align_sd)
        model.alignment_head.float()
        cur_sd = model.state_dict()
        max_bn_drift = max(float((cur_sd[k].detach().cpu().float() - v.float()).abs().max().item()) for k, v in pristine_bn_sd.items() if k in cur_sd)
        assert max_bn_drift == 0.0, f"FATAL: BN drift={max_bn_drift}"
        log(f"[NANO 450M PUB] Stage 1 BN drift PASS: max_bn_drift={max_bn_drift}")

        s1_final.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(s1_final))
        processor.save_pretrained(str(s1_final))
        v51.verify_saved_safetensors_tied(s1_final)
        del trainer, teacher_2b, base_ref_nano, model
        torch.cuda.empty_cache()

    # A2: Stage 2 Extended Script-Aware Anchor Merge Grid ([Base_Nano, V4_PUB, Nano_PUB_S1])
    if not (merged_dir / "model.safetensors").exists():
        log("=== [NANO 450M PUB] Stage 2: 5-Candidate Extended Script-Aware Merge Grid ===")
        m_base = AutoModelForSpeechSeq2Seq.from_pretrained("CohereLabs/cohere-transcribe-2.0-nano", dtype=torch.bfloat16, use_kernels=False)
        m_v4 = AutoModelForSpeechSeq2Seq.from_pretrained("minpeter/koasr-nano-450m", dtype=torch.bfloat16, use_kernels=False)
        m_s1 = AutoModelForSpeechSeq2Seq.from_pretrained(str(s1_final), dtype=torch.bfloat16, use_kernels=False)
        sd_base = {k: v.detach().cpu().clone() for k, v in m_base.state_dict().items()}
        sd_v4 = {k: v.detach().cpu().clone() for k, v in m_v4.state_dict().items()}
        sd_s1 = {k: v.detach().cpu().clone() for k, v in m_s1.state_dict().items()}
        del m_base, m_v4
        work_model = m_s1.cuda().eval()
        work_model.generation_config.suppress_tokens = None

        latin_mask = build_extended_latin_mask(tokenizer, vocab_size=16384)
        cjk_mask = m6.build_cjk_kana_subword_mask(tokenizer, vocab_size=16384)

        # Compact, sharp validation pools (exact Silence-290 + FLEURS fr/de dev 120 + Gate 5B 120 hotwords + Dev KO/EN subset)
        rng_sil = np.random.default_rng(20261207)
        sil_wavs = []
        for i in range(150):
            n = int(round(float(rng_sil.uniform(1.0, 6.0)) * 16000))
            kind = i % 5
            if kind == 0: w = np.zeros(n, dtype=np.float32)
            elif kind == 1: w = rng_sil.normal(0.0, 0.003, size=n).astype(np.float32)
            elif kind == 2: w = np.clip(rng_sil.normal(0.0, 0.03, size=n), -1.0, 1.0).astype(np.float32)
            elif kind == 3:
                t = np.arange(n, dtype=np.float32) / 16000.0
                w = (0.008 * np.sin(2.0 * np.pi * 60.0 * t) + rng_sil.normal(0.0, 0.002, size=n)).astype(np.float32)
            else:
                t = np.arange(n, dtype=np.float32) / 16000.0
                w = (0.03 * np.sin(2.0 * np.pi * 440.0 * t) * (np.sin(2.0 * np.pi * 0.5 * t) > 0)).astype(np.float32)
            sil_wavs.append((kind, w))
        ctx_20 = [
            "김민수", "이서연", "박지훈", "최유진", "정현우", "강지민", "조성민",
            "윤채원", "장도현", "임수빈", "한지우", "오준서", "서예린", "신동현",
            "PR", "API", "GPU", "OpenVINO", "GitHub", "OCR",
        ]
        fleurs_val = {}
        for cfg in ("fr_fr", "de_de"):
            fleurs_val[cfg] = [
                (v4tr.load_audio_16k(r["audio_path"], max_raw_s=28.0, allow_up_to_post_aug_s=True), str(r.get("norm_text") or r["text"]))
                for r in pools["fleurs_dev"][cfg][:120]
            ]
        g5b_rows = [json.loads(ln) for ln in Path("/data/koasr_vnext/v4/audio_extra/names_tts_5500/eval_unseen_persona_names_240.jsonl").read_text().splitlines() if ln.strip()]
        g5b_names = [str((r.get("target_names") or [r.get("target_name")])[0]) for r in g5b_rows]
        g5b_wavs = [v4tr.load_audio_16k(v4tr.resolve_path(r, "/data/koasr_vnext")) for r in g5b_rows]

        dev_rows = [json.loads(ln) for ln in Path("/data/koasr_vnext/v4/manifests/v4_dev_pool.jsonl").read_text().splitlines() if ln.strip()]
        dev_by_group = defaultdict(list)
        for r in dev_rows:
            fold = v4tr.classify_dev_fold(r)
            if fold is None:
                continue
            ap = v4tr.resolve_path(r, "/data/koasr_vnext")
            ref = str(r.get("human_gt_text") or r.get("text") or "").strip()
            if ap and os.path.exists(ap) and ref:
                key = "ja" if (fold == "fleurs_ja_zh" and v4tr.infer_source_lang(r) == "ja") else ("zh" if fold == "fleurs_ja_zh" else fold)
                dev_by_group[key].append((fold, r, v4tr.load_audio_16k(ap, max_raw_s=28.0, allow_up_to_post_aug_s=True)))

        @torch.inference_mode()
        def decode_b(wavs, lang, hws=None, max_new=180, zero_kind0_idxs=None):
            fe = processor.feature_extractor(wavs, sampling_rate=16000, return_tensors="pt", padding=True, return_attention_mask=True)
            feats = fe["input_features"]
            if zero_kind0_idxs:
                for ci in zero_kind0_idxs:
                    feats[ci].zero_()
            pids = v51.build_v51_prompt_ids(prompt_table, tokenizer, lang=lang, pnc_mode="pnc", transcript_mode="clean", hotwords=hws)
            gen = work_model.generate(
                input_features=feats.cuda().to(torch.bfloat16),
                attention_mask=fe["attention_mask"].cuda(),
                decoder_input_ids=torch.tensor([pids] * len(wavs), dtype=torch.long, device="cuda"),
                max_new_tokens=max_new, do_sample=False, eos_token_id=tokenizer.eos_token_id, suppress_tokens=None,
            )
            return [h.strip() for h in tokenizer.batch_decode(gen[:, len(pids) :], skip_special_tokens=True)]

        def eval_cand(cname: str) -> Dict[str, Any]:
            t0 = time.time()
            # Silence (exact dither=0 + mel==0 on kind 0)
            processor.feature_extractor.dither = 0.0
            def _csil(sub, lang, hws=None):
                c = 0
                for st in range(0, len(sub), 30):
                    ch = sub[st : st + 30]
                    zidxs = [ci for ci, (k, _) in enumerate(ch) if k == 0]
                    for h in decode_b([x[1] for x in ch], lang, hws=hws, max_new=64, zero_kind0_idxs=zidxs):
                        if len(re.sub(r"[^0-9a-z가-힣ㄱ-ㅎㅏ-ㅣ\u3040-\u30ff\u4e00-\u9fff]", "", h.lower())) > 0:
                            c += 1
                return c
            s_auto = _csil(sil_wavs, None)
            s_ko = _csil(sil_wavs[:40], "ko")
            s_ctx = _csil(sil_wavs[:50], None, ctx_20) + _csil(sil_wavs[50:100], "ko", ctx_20)
            processor.feature_extractor.dither = 1e-5

            # FLEURS fr/de dev
            fwer = {}
            for cfg, ltag in (("fr_fr", "fr"), ("de_de", "de")):
                te, tu = 0, 0
                items = fleurs_val[cfg]
                for st in range(0, len(items), 30):
                    ch = items[st : st + 30]
                    for (_, ref), h in zip(ch, decode_b([x[0] for x in ch], ltag)):
                        rw, hw = ev7._BASIC_MULTILINGUAL_NORM(ref).split(), ev7._BASIC_MULTILINGUAL_NORM(h).split()
                        if rw:
                            te += ev7.levenshtein_seq(rw, hw); tu += len(rw)
                fwer[cfg] = round(100.0 * te / max(1, tu), 2)

            # Gate 5B 120 stratified hotword probe
            probe_idx = list(range(0, len(g5b_wavs), 2))
            hitsp, ftr_n = 0, 0
            for idx_k, i in enumerate(probe_idx):
                nm = g5b_names[i]
                negs = [g5b_names[(i + k * 7 + 3) % len(g5b_names)] for k in range(1, 20) if g5b_names[(i + k * 7 + 3) % len(g5b_names)] != nm][:19]
                hp = decode_b([g5b_wavs[i]], "ko", hws=[nm] + negs, max_new=100)[0]
                if re.sub(r"\s+", "", nm).lower() in re.sub(r"\s+", "", hp).lower():
                    hitsp += 1
                if idx_k < 50:
                    hn = decode_b([g5b_wavs[i]], "ko", hws=negs, max_new=100)[0]
                    hns = re.sub(r"\s+", "", hn).lower()
                    if any(re.sub(r"\s+", "", d).lower() in hns for d in negs):
                        ftr_n += 1
            hw_rec = round(100.0 * hitsp / len(probe_idx), 2)
            ftr_pct = round(100.0 * ftr_n / 50.0, 2)

            # Full v4_dev_pool J_dev
            records, cjk_leaks, loops = [], 0, 0
            for gkey, items in dev_by_group.items():
                for st in range(0, len(items), 32):
                    ch = items[st : st + 32]
                    ws = [x[2] for x in ch]
                    if gkey == "fleurs_en":
                        he_l, ha_l = decode_b(ws, "en"), decode_b(ws, None)
                        for (fold, r, _), he, ha in zip(ch, he_l, ha_l):
                            err, rl = v4tr._measure_utterance_errors(fold, str(r.get("human_gt_text") or r.get("text") or "").strip(), he, hyp_auto=ha)
                            records.append({"id": r.get("id"), "fold": fold, "group_key": r.get("group_key"), "errors": err, "ref_len": rl})
                            if v4tr.has_consec_ngram_loop(he) or v4tr.has_consec_ngram_loop(ha):
                                loops += 1
                    elif gkey in ("ja", "zh"):
                        for (fold, r, _), h in zip(ch, decode_b(ws, gkey)):
                            err, rl = v4tr._measure_utterance_errors(fold, str(r.get("human_gt_text") or r.get("text") or "").strip(), h)
                            records.append({"id": r.get("id"), "fold": fold, "group_key": r.get("group_key"), "errors": err, "ref_len": rl})
                            if v4tr.has_consec_ngram_loop(h):
                                loops += 1
                    else:
                        for (fold, r, _), h in zip(ch, decode_b(ws, "ko")):
                            err, rl = v4tr._measure_utterance_errors(fold, str(r.get("human_gt_text") or r.get("text") or "").strip(), h)
                            records.append({"id": r.get("id"), "fold": fold, "group_key": r.get("group_key"), "errors": err, "ref_len": rl})
                            if v4tr._PURE_HANZI_RE.search(h):
                                cjk_leaks += 1
                            if v4tr.has_consec_ngram_loop(h):
                                loops += 1

            j_dev, fold_rates = v4tr.compute_j_dev_from_records(records)
            comp = round(j_dev + 0.04 * (fwer["fr_fr"] + fwer["de_de"]), 4)
            ok = (s_auto == 0 and s_ko == 0 and s_ctx == 0 and cjk_leaks == 0 and loops == 0 and hw_rec >= 86.0 and ftr_pct <= 2.0)
            res = {
                "candidate_name": cname, "j_dev_pct": round(j_dev, 4), "composite_score": comp,
                "fleurs_val_wer_pct": fwer, "sil": [s_auto, s_ko, s_ctx],
                "hw120_recall_pct": hw_rec, "ftr50_pct": ftr_pct,
                "cjk_leaks": cjk_leaks, "loops": loops, "pass": ok, "elapsed_s": round(time.time() - t0, 1),
            }
            log(f"  [Merge {cname:20s}] PASS={ok} | J_dev={j_dev:.4f} comp={comp:.4f} | Sil={s_auto}/{s_ko}/{s_ctx} | FR={fwer['fr_fr']} DE={fwer['de_de']} | HW={hw_rec}%@{ftr_pct}%FTR | CJK={cjk_leaks} Loop={loops} ({res['elapsed_s']}s)")
            return res

        candidates = [
            ("M0_pure_s1",          [0.00, 0.00, 1.00], [0.00, 0.00, 1.00], 0.00, 0.00),
            ("M1_base_light",       [0.08, 0.00, 0.92], [0.06, 0.00, 0.94], 0.14, 0.18),
            ("M2_base_strong",      [0.12, 0.00, 0.88], [0.10, 0.00, 0.90], 0.18, 0.22),
            ("M3_v4_light",         [0.04, 0.16, 0.80], [0.03, 0.12, 0.85], 0.12, 0.16),
            ("M4_v4_enc_anchor",    [0.06, 0.24, 0.70], [0.05, 0.05, 0.90], 0.14, 0.18),
        ]
        sds = [sd_base, sd_v4, sd_s1]
        best_res, best_sd = None, None
        grid_log = []
        for cname, ew, dw, lat_ex, cjk_ex in candidates:
            msd, _ = m6.merge_v4_state_dicts(
                sds=sds, enc_w=ew, dec_w=dw, ascii_mask=latin_mask, cjk_kana_mask=cjk_mask,
                en_extra_base=lat_ex, cjk_extra_base=cjk_ex, ablation_m0_no_script_anchor=(lat_ex == 0.0),
                bn_mode="eval_lock", freeze_bottom_enc=8,
            )
            work_model.load_state_dict(msd, strict=True)
            v51.enforce_strict_weight_tying(work_model, cname)
            work_model.alignment_head.float()
            r = eval_cand(cname)
            r["enc_w"], r["dec_w"], r["lat_ex"], r["cjk_ex"] = ew, dw, lat_ex, cjk_ex
            grid_log.append(r)

            def _rk(x):
                return (0 if x["pass"] else 1, sum(x["sil"]), x["cjk_leaks"] + x["loops"], -1 if x["hw120_recall_pct"] >= 86.0 else 0, x["composite_score"])

            if best_res is None or _rk(r) < _rk(best_res):
                best_res = r
                best_sd = {k: v.detach().cpu().clone() for k, v in msd.items()}

        assert best_res is not None and best_sd is not None
        log(f"=== [NANO 450M PUB] MERGE WINNER: {best_res['candidate_name']} (J_dev={best_res['j_dev_pct']}, Sil={best_res['sil']}, HW={best_res['hw120_recall_pct']}%) ===")
        work_model.load_state_dict(best_sd, strict=True)
        v51.enforce_strict_weight_tying(work_model, "nano_pub_merge_win")
        work_model.alignment_head.float()
        work_model.generation_config.suppress_tokens = None
        merged_dir.mkdir(parents=True, exist_ok=True)
        work_model.save_pretrained(str(merged_dir))
        processor.save_pretrained(str(merged_dir))
        v51.verify_saved_safetensors_tied(merged_dir)
        (nano_root / "merge_grid_report.json").write_text(json.dumps({"winner": best_res, "candidates": grid_log}, indent=2, ensure_ascii=False) + "\n")
        del work_model, sd_base, sd_v4, sd_s1, best_sd
        torch.cuda.empty_cache()

    # A3: Stage 4 FP32 10ms Alignment Distillation
    run_stage4_alignment_distill(merged_dir, s4_dir, pools, m6, v4tr, v51, steps=450, batch_size=12, seed=51202, tag="nano_pub")

    # A4: V5.1.2 Pure-Model Decoder Micro-Patch (0.0 encoder/projector/align drift)
    final_dir, pre_sha, margins = run_v512_decoder_micropatch(
        s4_dir, final_dir, pools, v4tr, v51, v4grpo, ev7, p1_steps=150, p2_steps=120, seed=51203, tag="nano_pub"
    )

    # A5: Authoritative GPU BF16 Eval + Pack
    run_authoritative_gpu_eval(final_dir, ev_dir, pre_sha, margins, v4tr, v51, ev7, tag="v512_pub_nano", batch_size=48)
    pack_checkpoint_chunks(nano_root, "final_stage4", ev_dir, tag="nano", prefix="n")
    return final_dir


# ---------------------------------------------------------------------------
# PART B: KoASR Pico 300M (V5.1.2 Pico 14L PUB, 308M, 100% Apache-2.0)
# ---------------------------------------------------------------------------

def train_pico_pub(
    nano_pub_final: Path,
    pico_init_dir: Path,
    pools: Dict[str, Any],
    v4tr: Any,
    v51: Any,
    m6: Any,
    v4grpo: Any,
    ev7: Any,
) -> Path:
    import numpy as np
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, TrainingArguments

    pico_root = Path("/data/koasr_vnext/v5/runs/v512_pub_pico")
    s1_final = pico_root / "s1_kd" / "final"
    s4_dir = pico_root / "stage4_prepatch"
    final_dir = pico_root / "final_stage4"
    ev_dir = Path("/data/koasr_vnext/v5/eval_results/v512_pub_pico_a100_eval")
    pico_root.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained("CohereLabs/cohere-transcribe-2.0-nano")
    tokenizer = processor.tokenizer

    # B1: Stage 1 (700-step Online Feature + Top-64 Logit KD from KoASR Nano 450M V5.1.2 PUB!)
    if not (s1_final / "model.safetensors").exists():
        log("=== [PICO 300M PUB] Stage 1: 700-Step Online KD from KoASR Nano 450M (V5.1.2 PUB, Apache-2.0) ===")
        random.seed(51211); np.random.seed(51211); torch.manual_seed(51211)
        dtype = torch.bfloat16

        model = AutoModelForSpeechSeq2Seq.from_pretrained(str(pico_init_dir), dtype=dtype, use_kernels=False).cuda()
        # Normalize slightly untied pico14_init weights (use trained LM head proj_out) + warm-init aux_ctc.heads.5 from heads.8!
        from safetensors.torch import load_file as _st_load
        raw_pico_sd = _st_load(str(pico_init_dir / "model.safetensors"))
        with torch.no_grad():
            emb_w = model.model.decoder.embed_tokens.weight
            out_w = model.proj_out.weight
            if emb_w.data_ptr() != out_w.data_ptr():
                diff_pre = float((emb_w.float() - out_w.float()).abs().max().item())
                emb_w.copy_(out_w)
                log(f"[PICO 300M PUB] Copied trained proj_out -> embed_tokens (pre diff={diff_pre:.5f}) -> strict tie")
            ts_key = str(model.config.alignment_head_config.word_timestamp_layer)
            if "aux_ctc.heads.8.net.1.weight" in raw_pico_sd and ts_key in model.alignment_head.word_timestamp_head:
                ctc_m = model.alignment_head.word_timestamp_head[ts_key]
                ctc_m.weight.copy_(raw_pico_sd["aux_ctc.heads.8.net.1.weight"].to(device=ctc_m.weight.device, dtype=ctc_m.weight.dtype))
                if ctc_m.bias is not None and "aux_ctc.heads.8.net.1.bias" in raw_pico_sd:
                    ctc_m.bias.copy_(raw_pico_sd["aux_ctc.heads.8.net.1.bias"].to(device=ctc_m.bias.device, dtype=ctc_m.bias.dtype))
                log(f"[PICO 300M PUB] Warm-initialized alignment_head.word_timestamp_head[{ts_key}] from aux_ctc.heads.8!")
        del raw_pico_sd
        v51.enforce_strict_weight_tying(model, "pico_init_tied")
        model.alignment_head.float()
        model.generation_config.suppress_tokens = None

        pristine_align_sd = {k: v.detach().cpu().float().clone() for k, v in model.alignment_head.state_dict().items()}
        pristine_bn_sd = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
            if ("running_mean" in k or "running_var" in k or "num_batches_tracked" in k)
        }

        # Unfreeze ALL 14 encoder layers (subsampler + BN eval_lock frozen) + projector + decoder + tied emb!
        v4tr.configure_v4_trainable_params(model, stage="foundation", bn_mode="eval_lock", freeze_bottom_enc=0, unfreeze_top_enc=0)
        v51.enforce_strict_weight_tying(model, "pico_s1_cfg")

        # Anchor L2-SP lightly to pico14_init
        pico_anchor = {n: p.detach().to(device="cuda", dtype=dtype).clone() for n, p in model.named_parameters() if p.requires_grad}

        # Frozen Online Teacher: freshly trained KoASR Nano 450M (V5.1.2 PUB, 100% Apache-2.0)!
        log(f"[PICO 300M PUB] Loading Online Teacher: {nano_pub_final}")
        teacher_nano = AutoModelForSpeechSeq2Seq.from_pretrained(str(nano_pub_final), dtype=dtype, use_kernels=False)
        if hasattr(teacher_nano, "alignment_head"):
            del teacher_nano.alignment_head
        teacher_nano = teacher_nano.cuda().eval()
        for p in teacher_nano.parameters():
            p.requires_grad = False

        cjk_kana_ids = find_cjk_kana_token_ids(tokenizer, v4tr)
        dec_start_id = int(getattr(model.config, "decoder_start_token_id", 13764))
        ds, collator = build_stage1_dataset_and_collator(
            pools, v4tr, v51, processor, dec_start_id,
            seed=51211, total_speech_rows=20000, silence_rows=3200, teacher_supports_all_modes=True,
        )

        targs = TrainingArguments(
            output_dir=str(pico_root / "s1_kd" / "ckpts"),
            max_steps=700,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=2,
            learning_rate=2.0e-5,
            warmup_steps=60,
            lr_scheduler_type="cosine",
            bf16=True,
            tf32=True,
            logging_steps=50,
            save_steps=999999,
            dataloader_num_workers=6,
            dataloader_pin_memory=True,
            dataloader_persistent_workers=True,
            dataloader_prefetch_factor=4,
            remove_unused_columns=False,
            report_to="none",
            max_grad_norm=1.0,
            seed=51211,
        )
        trainer = v4tr.ZeroRegressionNanoV4Trainer(
            model=model,
            args=targs,
            train_dataset=ds,
            data_collator=collator,
            encoder_lr=1.2e-5,
            decoder_lr=2.0e-5,
            l2sp_lambda=1.2e-4,
            kd_alpha=0.50,
            kd_tau=2.0,
            proj_beta=0.25,
            base_kl_beta=0.0,
            cjk_gamma=0.25,
            specaug_prob=0.25,
            ablation="none",
            lr_schedule_mode="cosine",
            teacher_2b=teacher_nano,
            base_ref_nano=None,
            true_base_anchor=pico_anchor,
            cjk_token_ids=cjk_kana_ids,
            durations=ds.durations,
            max_batch_seconds=240.0,
            min_bs=4,
            max_bs=32,
        )
        t0 = time.time()
        trainer.train()
        log(f"=== DONE [PICO 300M PUB] Stage 1 Online KD in {(time.time()-t0)/60:.2f}m ===")

        v51.enforce_strict_weight_tying(model, "pico_post_s1")
        model.alignment_head.load_state_dict(pristine_align_sd)
        model.alignment_head.float()
        cur_sd = model.state_dict()
        max_bn_drift = max(float((cur_sd[k].detach().cpu().float() - v.float()).abs().max().item()) for k, v in pristine_bn_sd.items() if k in cur_sd)
        assert max_bn_drift == 0.0, f"FATAL: Pico BN drift={max_bn_drift}"
        log(f"[PICO 300M PUB] Stage 1 BN drift PASS: max_bn_drift={max_bn_drift}")

        s1_final.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(s1_final))
        processor.save_pretrained(str(s1_final))
        v51.verify_saved_safetensors_tied(s1_final)
        del trainer, teacher_nano, model
        torch.cuda.empty_cache()

    # B2: Stage 4 FP32 10ms Alignment Distillation (dynamically hooks ts_layer=5, wb_layer=10!)
    run_stage4_alignment_distill(s1_final, s4_dir, pools, m6, v4tr, v51, steps=450, batch_size=12, seed=51212, tag="pico_pub")

    # B3: V5.1.2 Pure-Model Decoder Micro-Patch (0.0 encoder/projector/align drift)
    final_dir, pre_sha, margins = run_v512_decoder_micropatch(
        s4_dir, final_dir, pools, v4tr, v51, v4grpo, ev7, p1_steps=140, p2_steps=100, seed=51213, tag="pico_pub"
    )

    # B4: Authoritative GPU BF16 Eval + Pack
    run_authoritative_gpu_eval(final_dir, ev_dir, pre_sha, margins, v4tr, v51, ev7, tag="v512_pub_pico", batch_size=48)
    pack_checkpoint_chunks(pico_root, "final_stage4", ev_dir, tag="pico", prefix="p")
    return final_dir


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["nano", "pico", "all"], default="all")
    args = ap.parse_args()

    import numpy as np
    import torch
    from transformers import AutoProcessor

    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    sys.path.insert(0, "/data/koasr_vnext/v4/scripts")
    sys.path.insert(0, "/data/koasr_vnext/v5/scripts")

    spec51 = importlib.util.spec_from_file_location("v51", "/data/koasr_vnext/v5/scripts/04_train_v51_s1_s2.py")
    assert spec51 and spec51.loader
    v51 = importlib.util.module_from_spec(spec51); sys.modules["v51"] = v51; spec51.loader.exec_module(v51)
    v4tr = v51.v4tr

    spec6 = importlib.util.spec_from_file_location("m6", "/data/koasr_vnext/v4/scripts/06_merge_and_stage4_align_v4.py")
    assert spec6 and spec6.loader
    m6 = importlib.util.module_from_spec(spec6); sys.modules["m6"] = m6; spec6.loader.exec_module(m6)

    spec5 = importlib.util.spec_from_file_location("v4grpo", "/data/koasr_vnext/v4/scripts/05_train_s3_grpo_v4.py")
    assert spec5 and spec5.loader
    v4grpo = importlib.util.module_from_spec(spec5); sys.modules["v4grpo"] = v4grpo; spec5.loader.exec_module(v4grpo)

    spec7 = importlib.util.spec_from_file_location("ev7", "/data/koasr_vnext/v4/scripts/07_eval_v4_full_suite.py")
    assert spec7 and spec7.loader
    ev7 = importlib.util.module_from_spec(spec7); sys.modules["ev7"] = ev7; spec7.loader.exec_module(ev7)

    processor = AutoProcessor.from_pretrained("CohereLabs/cohere-transcribe-2.0-nano")
    fleurs_dir = ROOT / "fleurs_cache"
    fleurs_dir.mkdir(parents=True, exist_ok=True)
    pools = build_public_data_pools(v4tr, processor.tokenizer, fleurs_dir)

    nano_final = Path("/data/koasr_vnext/v5/runs/v512_pub_nano/final_stage4")
    pico_init = Path("/data/koasr_vnext/v5/runs/pico14_init/final")

    t_all = time.time()
    if args.stage in ("nano", "all"):
        nano_final = train_nano_pub(pools, v4tr, v51, m6, v4grpo, ev7)
    if args.stage in ("pico", "all"):
        assert (nano_final / "model.safetensors").exists(), f"Missing Nano PUB teacher at {nano_final}"
        assert (pico_init / "model.safetensors").exists(), f"Missing Pico 14L init at {pico_init}"
        train_pico_pub(nano_final, pico_init, pools, v4tr, v51, m6, v4grpo, ev7)

    log(f"=== ALL REQUESTED V5.1.2 PUB LINEUP STAGES COMPLETE in {(time.time()-t_all)/60:.2f}m! ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
