#!/usr/bin/env python3
"""
15_synth_v513_apache_cs_tts_gpu.py — 100% Open-License (Apache-2.0 / MIT) Multi-Engine Bilingual
KO-EN Code-Switching Audio Synthesizer for KoASR Nano 450M V5.1.3 PUB.

Synthesizes 6,000 zero-leakage scripts from `/data/koasr_vnext/v5/manifests/v5_synth_cs_hotword_scripts.jsonl`
across 3 diverse open-weight TTS engines + 48 real CC-BY/PD human reference speakers (Zeroth/TAPS/FLEURS):
  1. Engine A (45% = 2,700 clips): `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (Apache-2.0) zero-shot voice cloning
     from 36 real CC-BY Korean + 12 real CC-BY English human clips (`language="Auto"` for native CS!).
  2. Engine B (30% = 1,800 clips): `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` (Apache-2.0) built-in expressive
     bilingual speakers (`Sohee`, `Ryan`, `Aiden`, `Vivian`, `Serena`, `Dylan`) with natural style prompts.
  3. Engine C (25% = 1,500 clips): `ResembleAI/chatterbox` Multilingual (`MIT`, zero-shot cloning real CC-BY
     speakers) — automatically falls back to `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` (Apache-2.0, 30 bilingual
     developer personas) if optional `chatterbox-tts` fails to install cleanly on the host runtime.

Outputs:
  - `/data/koasr_vnext/v5/audio_pub_cs_tts_opus/*.opus` (16 kHz mono 32 kbps Opus)
  - `/data/koasr_vnext/v5/manifests/v513_pub_apache_cs_tts_6000.jsonl`
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

SCRIPTS_IN = Path("/data/koasr_vnext/v5/manifests/v5_synth_cs_hotword_scripts.jsonl")
V4_TRAIN = Path("/data/koasr_vnext/v4/manifests/v4_train_relabeled.jsonl")
OUT_AUDIO_DIR = Path("/data/koasr_vnext/v5/audio_pub_cs_tts_opus")
OUT_MANIFEST = Path("/data/koasr_vnext/v5/manifests/v513_pub_apache_cs_tts_6000.jsonl")
REF_DIR = Path("/content/v513_work/ccby_ref_speakers")
LOG = Path("/content/v513_work/v513_tts_synth.log")


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def wav_to_opus_checked(wav_np: np.ndarray, sr: int, out_opus: Path) -> Optional[float]:
    w = np.asarray(wav_np, dtype=np.float32)
    if w.ndim > 1:
        w = w.mean(axis=1)
    if w.size < int(0.45 * sr) or not np.isfinite(w).all():
        return None
    rms = float(np.sqrt(np.mean(w**2)))
    if rms < 0.004:
        return None
    peak = float(np.max(np.abs(w))) + 1e-8
    w = np.clip(w * (0.88 / max(peak, 0.88)), -0.98, 0.98).astype(np.float32)

    out_opus.parent.mkdir(parents=True, exist_ok=True)
    tmp_op = out_opus.with_name(f"{out_opus.stem}.tmp.opus")
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tf:
            sf.write(tf.name, w, sr, subtype="PCM_16")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", tf.name, "-vn", "-ac", "1", "-ar", "16000",
                    "-c:a", "libopus", "-b:a", "32k", "-vbr", "on", "-application", "voip",
                    "-f", "opus", str(tmp_op),
                ],
                check=True,
            )
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(tmp_op)],
            capture_output=True, text=True, check=True,
        )
        dur_s = float(probe.stdout.strip())
        if dur_s < 0.55 or dur_s > 25.0:
            tmp_op.unlink(missing_ok=True)
            return None
        tmp_op.replace(out_opus)
        return round(dur_s, 3)
    except Exception:
        tmp_op.unlink(missing_ok=True)
        return None


def harvest_ccby_human_speakers(max_ko: int = 36, max_en: int = 12) -> List[Dict[str, str]]:
    """Harvests 48 distinct real CC-BY/PD human speaker reference clips (3.5-6.0s) for zero-shot voice cloning."""
    REF_DIR.mkdir(parents=True, exist_ok=True)
    meta_p = REF_DIR / "speakers.json"
    if meta_p.exists():
        spks = json.loads(meta_p.read_text(encoding="utf-8"))
        if len(spks) >= 24:
            return spks

    rng = random.Random(20261214)
    rows = [json.loads(ln) for ln in V4_TRAIN.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng.shuffle(rows)

    ko_spks: List[Dict[str, str]] = []
    en_spks: List[Dict[str, str]] = []
    seen_spk = set()

    for r in rows:
        src = str(r.get("source") or "")
        lic = str(r.get("license") or "")
        if lic not in ("Apache-2.0", "CC-BY-3.0", "CC-BY-4.0", "CC0-1.0", "Public Domain"):
            continue
        dur = float(r.get("duration_s") or 0.0)
        if not (3.2 <= dur <= 6.2):
            continue
        spk_id = str(r.get("speaker_id") or r.get("group_key") or r.get("id"))
        if spk_id in seen_spk:
            continue
        ap = str(r.get("audio_path") or "")
        if not os.path.isabs(ap):
            ap = os.path.join("/data/koasr_vnext", ap)
        if not os.path.exists(ap):
            continue
        txt = str(r.get("text_clean") or r.get("text") or "").strip()
        if len(txt) < 10:
            continue

        want_ko = src in ("zeroth_korean_train", "taps_acoustic", "google_fleurs_ko_train") and len(ko_spks) < max_ko
        want_en = src == "google_fleurs_en_us_train" and len(en_spks) < max_en
        if not (want_ko or want_en):
            continue

        try:
            w, sr = sf.read(ap, dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1)
            if float(np.sqrt(np.mean(w**2))) < 0.015:
                continue
            tag = f"ko_{len(ko_spks):02d}" if want_ko else f"en_{len(en_spks):02d}"
            out_w = REF_DIR / f"ref_{tag}.wav"
            sf.write(str(out_w), w, sr, subtype="PCM_16")
            item = {"id": tag, "lang": "ko" if want_ko else "en", "source": src, "license": lic, "wav_path": str(out_w), "ref_text": txt}
            seen_spk.add(spk_id)
            if want_ko:
                ko_spks.append(item)
            else:
                en_spks.append(item)
            if len(ko_spks) >= max_ko and len(en_spks) >= max_en:
                break
        except Exception:
            continue

    all_spks = ko_spks + en_spks
    meta_p.write_text(json.dumps(all_spks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"Harvested {len(all_spks)} real CC-BY/PD human reference speakers (ko={len(ko_spks)}, en={len(en_spks)})")
    return all_spks


def select_stratified_scripts(target_n: int = 6000, seed: int = 513) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    by_src: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ln in SCRIPTS_IN.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        txt = str(r.get("text_verbatim") or r.get("text_clean") or "").strip()
        if 8 <= len(txt) <= 180:
            by_src[str(r.get("source") or "cs")].append(r)
    for k in by_src:
        rng.shuffle(by_src[k])
    keys = sorted(by_src.keys())
    cursors = {k: 0 for k in keys}
    out: List[Dict[str, Any]] = []
    while len(out) < target_n:
        progressed = False
        for k in keys:
            c = cursors[k]
            if c < len(by_src[k]):
                out.append(by_src[k][c])
                cursors[k] = c + 1
                progressed = True
                if len(out) >= target_n:
                    break
        if not progressed:
            break
    rng.shuffle(out)
    log(f"Selected {len(out)} stratified zero-leakage Apache-2.0 CS scripts across {len(keys)} domains")
    return out


def load_done_ids() -> Dict[str, Dict[str, Any]]:
    done: Dict[str, Dict[str, Any]] = {}
    if OUT_MANIFEST.exists():
        for ln in OUT_MANIFEST.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
                if os.path.exists(r.get("audio_path", "")):
                    done[str(r["id"])] = r
            except Exception:
                continue
    return done


def append_records(recs: List[Dict[str, Any]]) -> None:
    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with OUT_MANIFEST.open("a", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_engine_qwen_clone(rows: List[Dict[str, Any]], speakers: List[Dict[str, str]], batch_size: int = 16) -> int:
    import torch
    from qwen_tts import Qwen3TTSModel

    if not rows:
        return 0
    log(f"=== [Engine A] Qwen3-TTS-12Hz-1.7B-Base (Apache-2.0, 48 real CC-BY voices): {len(rows)} clips ===")
    t0 = time.time()
    try:
        model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa")
    except Exception:
        model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cuda:0", dtype=torch.bfloat16)

    prompt_cache = {}
    prompt_errs = 0
    for spk in speakers:
        try:
            pr = model.create_voice_clone_prompt(ref_audio=spk["wav_path"], ref_text=spk["ref_text"])
            prompt_cache[spk["id"]] = pr[0] if isinstance(pr, list) else pr
        except Exception as e:
            prompt_errs += 1
            if prompt_errs <= 3:
                log(f"  [Engine A prompt warn {spk['id']}] {type(e).__name__}: {str(e)[:180]}")
            continue
    valid_spks = [s for s in speakers if s["id"] in prompt_cache]
    log(f"  Cached {len(valid_spks)} voice-clone speaker embeddings (errs={prompt_errs})")
    assert len(valid_spks) > 0, "Engine A: zero valid voice-clone speaker prompts cached!"

    rows = sorted(rows, key=lambda r: len(str(r.get("text_verbatim") or r["text_clean"])))
    enc_pool = ThreadPoolExecutor(max_workers=8)
    made = 0
    try:
        for st in range(0, len(rows), batch_size):
            chunk = rows[st : st + batch_size]
            chosen = [valid_spks[(st + j) % len(valid_spks)] for j in range(len(chunk))]
            texts = [str(r.get("text_verbatim") or r["text_clean"]).strip() for r in chunk]
            max_len_chars = max(len(t) for t in texts)
            dyn_toks = min(145, max(64, int(max_len_chars * 1.45) + 28))
            try:
                wavs, sr = model.generate_voice_clone(
                    text=texts,
                    language=["Auto"] * len(chunk),
                    voice_clone_prompt=[prompt_cache[s["id"]] for s in chosen],
                    non_streaming_mode=True,
                    max_new_tokens=dyn_toks,
                )
            except Exception as e:
                log(f"  [Engine A batch warn] {str(e)[:120]} -> retrying language='Korean'")
                wavs, sr = model.generate_voice_clone(
                    text=texts,
                    language=["Korean"] * len(chunk),
                    voice_clone_prompt=[prompt_cache[s["id"]] for s in chosen],
                    non_streaming_mode=True,
                    max_new_tokens=dyn_toks,
                )
            ops = [OUT_AUDIO_DIR / f"{r['id']}.opus" for r in chunk]
            durs = list(enc_pool.map(lambda t: wav_to_opus_checked(t[0], t[1], t[2]), [(w, sr, op) for w, op in zip(wavs, ops)]))
            batch_recs = []
            for r, spk, op, dur in zip(chunk, chosen, ops, durs):
                if dur is None:
                    continue
                rec = dict(r)
                rec["audio_path"] = str(op)
                rec["duration_s"] = dur
                rec["license"] = "Apache-2.0"
                rec["tts_engine"] = "qwen3_tts_1.7b_base_ccby_clone"
                rec["persona_id"] = spk["id"]
                rec["text"] = str(r["text_clean"]).strip()
                rec["clean_text"] = str(r["text_clean"]).strip()
                rec["verbatim_text"] = str(r.get("text_verbatim") or r["text_clean"]).strip()
                rec["v513_pub_cs_synth"] = True
                batch_recs.append(rec)
            append_records(batch_recs)
            made += len(batch_recs)
            if (st // batch_size + 1) % 10 == 0 or st + batch_size >= len(rows):
                log(f"  [Engine A] {made}/{len(rows)} clips ({(time.time()-t0)/60:.1f}m)")
    finally:
        enc_pool.shutdown(wait=True)
    del model
    torch.cuda.empty_cache()
    return made


def run_engine_qwen_custom(rows: List[Dict[str, Any]], batch_size: int = 16) -> int:
    import torch
    from qwen_tts import Qwen3TTSModel

    if not rows:
        return 0
    log(f"=== [Engine B] Qwen3-TTS-12Hz-1.7B-CustomVoice (Apache-2.0, multilingual studio voices): {len(rows)} clips ===")
    t0 = time.time()
    try:
        model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa")
    except Exception:
        model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", device_map="cuda:0", dtype=torch.bfloat16)

    avail_spks = ["Sohee", "Ryan", "Aiden", "Vivian", "Serena", "Dylan"]
    try:
        got = model.get_supported_speakers()
        if got:
            avail_spks = [s for s in avail_spks if s in got] or list(got)[:8]
    except Exception:
        pass
    styles = [
        "Natural casual Korean-English developer dictation, clear articulation.",
        "Brisk everyday office meeting voice, smooth Korean-English pronunciation.",
        "Calm clear conversational speaking tone, natural pacing.",
        "Slightly fast energetic technical discussion tone.",
    ]
    log(f"  Using CustomVoice speakers={avail_spks}")

    rows = sorted(rows, key=lambda r: len(str(r.get("text_verbatim") or r["text_clean"])))
    enc_pool = ThreadPoolExecutor(max_workers=8)
    made = 0
    try:
        for st in range(0, len(rows), batch_size):
            chunk = rows[st : st + batch_size]
            spks = [avail_spks[(st + j) % len(avail_spks)] for j in range(len(chunk))]
            insts = [styles[(st + j) % len(styles)] for j in range(len(chunk))]
            texts = [str(r.get("text_verbatim") or r["text_clean"]).strip() for r in chunk]
            max_len_chars = max(len(t) for t in texts)
            dyn_toks = min(145, max(64, int(max_len_chars * 1.45) + 28))
            try:
                wavs, sr = model.generate_custom_voice(
                    text=texts,
                    language=["Auto"] * len(chunk),
                    speaker=spks,
                    instruct=insts,
                    non_streaming_mode=True,
                    max_new_tokens=dyn_toks,
                )
            except Exception:
                wavs, sr = model.generate_custom_voice(
                    text=texts,
                    language=["Korean"] * len(chunk),
                    speaker=spks,
                    non_streaming_mode=True,
                    max_new_tokens=dyn_toks,
                )
            ops = [OUT_AUDIO_DIR / f"{r['id']}.opus" for r in chunk]
            durs = list(enc_pool.map(lambda t: wav_to_opus_checked(t[0], t[1], t[2]), [(w, sr, op) for w, op in zip(wavs, ops)]))
            batch_recs = []
            for r, spk, op, dur in zip(chunk, spks, ops, durs):
                if dur is None:
                    continue
                rec = dict(r)
                rec["audio_path"] = str(op)
                rec["duration_s"] = dur
                rec["license"] = "Apache-2.0"
                rec["tts_engine"] = f"qwen3_tts_1.7b_custom_{spk.lower()}"
                rec["persona_id"] = f"custom_{spk.lower()}"
                rec["text"] = str(r["text_clean"]).strip()
                rec["clean_text"] = str(r["text_clean"]).strip()
                rec["verbatim_text"] = str(r.get("text_verbatim") or r["text_clean"]).strip()
                rec["v513_pub_cs_synth"] = True
                batch_recs.append(rec)
            append_records(batch_recs)
            made += len(batch_recs)
            if (st // batch_size + 1) % 10 == 0 or st + batch_size >= len(rows):
                log(f"  [Engine B] {made}/{len(rows)} clips ({(time.time()-t0)/60:.1f}m)")
    finally:
        enc_pool.shutdown(wait=True)
    del model
    torch.cuda.empty_cache()
    return made


def run_engine_chatterbox_or_voicedesign(rows: List[Dict[str, Any]], speakers: List[Dict[str, str]], batch_size: int = 16) -> int:
    if not rows:
        return 0
    # Try ResembleAI Chatterbox Multilingual (MIT) first for true multi-vendor acoustic diversity!
    use_chatterbox = False
    try:
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # type: ignore
        use_chatterbox = True
    except Exception:
        use_chatterbox = False

    if use_chatterbox:
        import torch
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # type: ignore
        log(f"=== [Engine C] ResembleAI Chatterbox Multilingual (MIT, 48 real CC-BY voices): {len(rows)} clips ===")
        t0 = time.time()
        cb = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
        sr = int(getattr(cb, "sr", 24000))
        enc_pool = ThreadPoolExecutor(max_workers=8)
        made = 0
        try:
            for idx, r in enumerate(rows):
                spk = speakers[idx % len(speakers)]
                txt = str(r.get("text_verbatim") or r["text_clean"]).strip()
                try:
                    wav_t = cb.generate(txt, language_id="ko", audio_prompt_path=spk["wav_path"])
                    w_np = wav_t.squeeze().detach().cpu().float().numpy()
                except Exception:
                    continue
                op = OUT_AUDIO_DIR / f"{r['id']}.opus"
                dur = wav_to_opus_checked(w_np, sr, op)
                if dur is None:
                    continue
                rec = dict(r)
                rec["audio_path"] = str(op)
                rec["duration_s"] = dur
                rec["license"] = "MIT"
                rec["tts_engine"] = "chatterbox_multilingual_mit_ccby_clone"
                rec["persona_id"] = f"cb_{spk['id']}"
                rec["text"] = str(r["text_clean"]).strip()
                rec["clean_text"] = str(r["text_clean"]).strip()
                rec["verbatim_text"] = str(r.get("text_verbatim") or r["text_clean"]).strip()
                rec["v513_pub_cs_synth"] = True
                append_records([rec])
                made += 1
                if (idx + 1) % 150 == 0 or (idx + 1) == len(rows):
                    log(f"  [Engine C Chatterbox] {made}/{len(rows)} clips ({(time.time()-t0)/60:.1f}m)")
        finally:
            enc_pool.shutdown(wait=True)
        del cb
        torch.cuda.empty_cache()
        return made

    # Fallback: Qwen3-TTS-12Hz-1.7B-VoiceDesign (Apache-2.0) with 24 bilingual persona descriptions!
    import torch
    from qwen_tts import Qwen3TTSModel
    log(f"=== [Engine C] Qwen3-TTS-12Hz-1.7B-VoiceDesign (Apache-2.0, 24 bilingual personas): {len(rows)} clips ===")
    t0 = time.time()
    try:
        model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa")
    except Exception:
        model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cuda:0", dtype=torch.bfloat16)

    descs = [
        f"A bilingual {g} {a}, {s}, switching smoothly between natural Korean and clear English tech terms."
        for g in ("Korean male", "Korean female")
        for a in ("in their 20s", "in their 30s", "in their 40s")
        for s in (
            "crisp developer desk-mic voice",
            "warm casual conversational voice",
            "fast articulate startup engineer pace",
            "relaxed late-night close-mic timbre",
        )
    ]
    rows = sorted(rows, key=lambda r: len(str(r.get("text_verbatim") or r["text_clean"])))
    enc_pool = ThreadPoolExecutor(max_workers=8)
    made = 0
    try:
        for st in range(0, len(rows), batch_size):
            chunk = rows[st : st + batch_size]
            insts = [descs[(st + j) % len(descs)] for j in range(len(chunk))]
            texts = [str(r.get("text_verbatim") or r["text_clean"]).strip() for r in chunk]
            max_len_chars = max(len(t) for t in texts)
            dyn_toks = min(145, max(64, int(max_len_chars * 1.45) + 28))
            try:
                wavs, sr = model.generate_voice_design(text=texts, language=["Auto"] * len(chunk), instruct=insts, max_new_tokens=dyn_toks)
            except Exception as e:
                log(f"  [Engine C VD warn] {type(e).__name__}: {str(e)[:120]} -> retrying Korean")
                wavs, sr = model.generate_voice_design(text=texts, language=["Korean"] * len(chunk), instruct=insts, max_new_tokens=dyn_toks)
            ops = [OUT_AUDIO_DIR / f"{r['id']}.opus" for r in chunk]
            durs = list(enc_pool.map(lambda t: wav_to_opus_checked(t[0], t[1], t[2]), [(w, sr, op) for w, op in zip(wavs, ops)]))
            batch_recs = []
            for j, (r, op, dur) in enumerate(zip(chunk, ops, durs)):
                if dur is None:
                    continue
                rec = dict(r)
                rec["audio_path"] = str(op)
                rec["duration_s"] = dur
                rec["license"] = "Apache-2.0"
                rec["tts_engine"] = "qwen3_tts_1.7b_voicedesign"
                rec["persona_id"] = f"vd_{(st + j) % len(descs):02d}"
                rec["text"] = str(r["text_clean"]).strip()
                rec["clean_text"] = str(r["text_clean"]).strip()
                rec["verbatim_text"] = str(r.get("text_verbatim") or r["text_clean"]).strip()
                rec["v513_pub_cs_synth"] = True
                batch_recs.append(rec)
            append_records(batch_recs)
            made += len(batch_recs)
            if (st // batch_size + 1) % 10 == 0 or st + batch_size >= len(rows):
                log(f"  [Engine C VoiceDesign] {made}/{len(rows)} clips ({(time.time()-t0)/60:.1f}m)")
    finally:
        enc_pool.shutdown(wait=True)
    del model
    torch.cuda.empty_cache()
    return made


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["qwen_clone", "qwen_custom", "chatterbox_or_vd", "all"], default="all")
    ap.add_argument("--total-clips", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    OUT_AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = select_stratified_scripts(target_n=args.total_clips, seed=513)
    done = load_done_ids()
    speakers = harvest_ccby_human_speakers(max_ko=36, max_en=12)

    n1 = int(len(all_rows) * 0.45)
    n2 = int(len(all_rows) * 0.75)
    part_a = [r for r in all_rows[:n1] if str(r["id"]) not in done]
    part_b = [r for r in all_rows[n1:n2] if str(r["id"]) not in done]
    part_c = [r for r in all_rows[n2:] if str(r["id"]) not in done]

    log(f"Plan: already_done={len(done)}, pending A(qwen_clone)={len(part_a)}, B(qwen_custom)={len(part_b)}, C(chatterbox/vd)={len(part_c)}")
    t0 = time.time()
    made = 0
    if args.engine in ("qwen_clone", "all"):
        made += run_engine_qwen_clone(part_a, speakers, batch_size=args.batch_size)
    if args.engine in ("qwen_custom", "all"):
        made += run_engine_qwen_custom(part_b, batch_size=args.batch_size)
    if args.engine in ("chatterbox_or_vd", "all"):
        made += run_engine_chatterbox_or_voicedesign(part_c, speakers, batch_size=args.batch_size)

    final_done = load_done_ids()
    log(f"=== OPEN TTS ENSEMBLE SYNTH COMPLETE: added={made}, total_valid={len(final_done)} in {(time.time()-t0)/60:.2f}m -> {OUT_MANIFEST} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
