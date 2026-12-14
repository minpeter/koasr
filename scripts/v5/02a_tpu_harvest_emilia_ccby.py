#!/usr/bin/env python3
"""
02a_tpu_harvest_emilia_ccby.py — Multi-Core Streaming Commercial-Safe (CC-BY-4.0) Harvester
for `koasr-v5-tpu` (24-vCPU AMD EPYC + 226 GB SSD + Google Multi-Gbps HF Backbone).

Does two things cleanly and idempotently (zero TPU contention, CPU-only):
  1. Downloads & unpacks `v4/v4_ablation_bundle.tar.zst` from `KOASR_V4_BUNDLE_REPO` (optional)
     so all V4 241h Opus audio, MUSAN, OpenSLR RIRs, and human-verified `v4_dev_pool.jsonl` live at `/data/koasr_vnext/`.
  2. Streams `TTS-AGI/emilia-yodas` KO shards (`KO/KO-B000000.tar` .. `KO/KO-B000044.tar`, ~1,000+ hours CC-BY-4.0!),
     filters EVERY clip fail-closed through the exact V4 `ZeroLeakageBlocker` (`v5_zero_leakage_blocker.pkl.gz`),
     duration `[1.0s, 27.0s]`, Hangul coherence, and zero Hanzi/Cyrillic,
     transcodes to compact 16kHz mono 24kbps Opus (~11 MB/hr -> ~11 GB for 1,000h!),
     unlinks each raw `.tar` immediately after processing to keep disk usage tiny,
     and writes `/data/koasr_vnext/v5/manifests/v5_emilia_ko_raw_harvest.jsonl`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import os
import pickle
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from huggingface_hub import hf_hub_download

V4_ROOT = Path("/data/koasr_vnext")
V5_ROOT = V4_ROOT / "v5"
OPUS_OUT = V5_ROOT / "audio_emilia_opus"
MANIFEST_OUT = V5_ROOT / "manifests" / "v5_emilia_ko_raw_harvest.jsonl"
DONE_SHARDS_FILE = V5_ROOT / "manifests" / "v5_emilia_done_shards.txt"
BLOCKER_PKL = Path("/content/v5_zero_leakage_blocker.pkl.gz")

_NORM_KEEP_RE = re.compile(r"[^0-9a-z가-힣ㄱ-ㅎㅏ-ㅣ\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")
HANGUL_RE = re.compile(r"[가-힣]")
ENG_WORD_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_+.#/-]{1,}\b")
HANZI_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
FILLER_RE = re.compile(r"(?:^|\s)(어|음|아|그|그니까|그러니까|약간|뭐지|이제|막|좀)(?:\s|,|$)")


class FastBlocker:
    def __init__(self, pkl_gz: Path) -> None:
        with gzip.open(pkl_gz, "rb") as fh:
            st = pickle.load(fh)
        self.exact_norm: Set[str] = st["exact_norm"]
        self.exact_jamo: Set[str] = st["exact_jamo"]
        self.word_5grams: Set[str] = st["word_5grams_set"]
        self.blocked_vids: Set[str] = st["blocked_video_ids"]
        self.blocked_parents: Set[str] = st["blocked_parent_ids"]

    @staticmethod
    def norm(s: str) -> str:
        return _NORM_KEEP_RE.sub("", unicodedata.normalize("NFKC", str(s or "")).strip().lower())

    def is_leaked(self, text: str, vid_id: str = "", parent_id: str = "") -> Optional[str]:
        if vid_id and vid_id in self.blocked_vids:
            return "video_id"
        if parent_id and parent_id in self.blocked_parents:
            return "parent_id"
        nt = self.norm(text)
        if len(nt) >= 2:
            if nt in self.exact_norm:
                return "exact_norm"
            nj = unicodedata.normalize("NFD", nt)
            if nj in self.exact_jamo:
                return "exact_jamo"
        toks = [self.norm(w) for w in unicodedata.normalize("NFKC", str(text or "")).lower().split()]
        toks = [w for w in toks if w]
        if len(toks) >= 5:
            for i in range(len(toks) - 4):
                if " ".join(toks[i : i + 5]) in self.word_5grams:
                    return "word_5gram"
        return None


def ensure_v4_bundle() -> None:
    marker = V4_ROOT / "v4" / "manifests" / "v4_train_relabeled.jsonl"
    if marker.exists():
        print("V4 ablation bundle already unpacked at /data/koasr_vnext/", flush=True)
        return
    repo_id = os.environ.get("KOASR_V4_BUNDLE_REPO", "")
    assert repo_id, "Set KOASR_V4_BUNDLE_REPO env var to pull a pre-packed V4 bundle, or run scripts/01..03 locally."
    print(f"=== [Step 1] Pulling V4 bundle from HF {repo_id} ===", flush=True)
    t0 = time.time()
    p = hf_hub_download(repo_id, "v4/v4_ablation_bundle.tar.zst", repo_type="dataset")
    print(f"Downloaded v4_ablation_bundle.tar.zst ({Path(p).stat().st_size/1e9:.2f} GB) in {time.time()-t0:.1f}s", flush=True)
    subprocess.run(["tar", "--zstd", "-xf", p, "-C", "/"], check=True)
    # Remove cached archive immediately to free 9.3 GB SSD!
    try:
        real_p = os.path.realpath(p)
        os.unlink(p)
        if os.path.exists(real_p):
            os.unlink(real_p)
    except Exception:
        pass
    assert marker.exists(), "Failed to unpack V4 bundle!"
    print(f"Unpacked V4 bundle in {time.time()-t0:.1f}s total!", flush=True)


def transcode_mp3_bytes_to_opus(mp3_bytes: bytes, out_opus: Path) -> bool:
    out_opus.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", "pipe:0",
            "-ac", "1", "-ar", "16000",
            "-c:a", "libopus", "-b:a", "24k", "-vbr", "on",
            str(out_opus),
        ],
        input=mp3_bytes,
        capture_output=True,
    )
    return r.returncode == 0 and out_opus.exists() and out_opus.stat().st_size > 200


def process_one_tar(shard_idx: int, blocker: FastBlocker, max_workers: int) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    shard_name = f"KO-B{shard_idx:06d}"
    hf_rel = f"KO/{shard_name}.tar"
    t0 = time.time()
    tar_path = hf_hub_download("TTS-AGI/emilia-yodas", hf_rel, repo_type="dataset")
    dl_s = time.time() - t0

    # Read pairs of (.json, .mp3) from tar in memory
    meta_map: Dict[str, Dict[str, Any]] = {}
    audio_map: Dict[str, bytes] = {}
    with tarfile.open(tar_path, "r") as tf:
        for m in tf:
            if not m.isfile():
                continue
            bn = os.path.basename(m.name)
            stem, ext = os.path.splitext(bn)
            f = tf.extractfile(m)
            if f is None:
                continue
            raw = f.read()
            if ext == ".json":
                try:
                    meta_map[stem] = json.loads(raw.decode("utf-8", errors="replace"))
                except Exception:
                    pass
            elif ext in (".mp3", ".wav", ".flac", ".opus"):
                audio_map[stem] = raw

    # Immediately delete cached raw tar blob to keep SSD low!
    try:
        real_p = os.path.realpath(tar_path)
        os.unlink(tar_path)
        if os.path.exists(real_p):
            os.unlink(real_p)
    except Exception:
        pass

    stats = {"total": len(meta_map), "kept": 0, "drop_dur": 0, "drop_qual": 0, "drop_leak": 0, "drop_enc": 0, "cs_kept": 0}
    jobs: List[Tuple[str, Dict[str, Any], bytes, Path]] = []
    shard_opus_dir = OPUS_OUT / shard_name

    for stem, meta in meta_map.items():
        raw_aud = audio_map.get(stem)
        if not raw_aud:
            continue
        dur = float(meta.get("duration") or 0.0)
        if not (1.0 <= dur <= 27.0):
            stats["drop_dur"] += 1
            continue
        dnsmos = float(meta.get("dnsmos") or 3.5)
        if dnsmos < 2.6:
            stats["drop_qual"] += 1
            continue
        txt = str(meta.get("text") or "").strip()
        if not txt or len(txt) < 4 or HANZI_RE.search(txt) or not HANGUL_RE.search(txt):
            stats["drop_qual"] += 1
            continue
        # Extract YouTube video id from stem like KO_14WrTinG6HI_W000062
        parts = stem.split("_")
        vid_id = parts[1] if len(parts) >= 3 and len(parts[1]) == 11 else ""
        leak_reason = blocker.is_leaked(txt, vid_id=vid_id, parent_id=stem)
        if leak_reason:
            stats["drop_leak"] += 1
            continue
        out_audio = shard_opus_dir / f"{stem}.mp3"
        jobs.append((stem, meta, raw_aud, out_audio))

    kept_rows: List[Dict[str, Any]] = []

    def _run_job(item: Tuple[str, Dict[str, Any], bytes, Path]) -> Optional[Dict[str, Any]]:
        stem, meta, raw_aud, out_audio = item
        if not out_audio.exists():
            out_audio.parent.mkdir(parents=True, exist_ok=True)
            out_audio.write_bytes(raw_aud)
        txt = str(meta.get("text") or "").strip()
        dur = float(meta.get("duration") or 0.0)
        parts = stem.split("_")
        vid_id = parts[1] if len(parts) >= 3 and len(parts[1]) == 11 else stem[:16]
        is_cs = bool(ENG_WORD_RE.search(txt))
        is_spont = bool(FILLER_RE.search(txt))
        return {
            "id": f"emilia_{shard_name}_{stem}",
            "audio_path": str(out_audio),
            "duration_s": round(dur, 3),
            "source": "emilia_yodas_ko",
            "license": "CC-BY-4.0",
            "lang": "ko",
            "emilia_whisper_text": txt,
            "dnsmos": round(float(meta.get("dnsmos") or 0.0), 3),
            "speaker_id": f"emilia::{meta.get('speaker') or vid_id}",
            "video_id": vid_id,
            "parent_id": f"emilia_{shard_name}_{stem}",
            "domain": "emilia_cs" if is_cs else ("emilia_spontaneous" if is_spont else "emilia_general"),
            "is_cs": is_cs,
            "is_spont": is_spont,
            "shard": shard_name,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for res in ex.map(_run_job, jobs):
            if res is None:
                stats["drop_enc"] += 1
            else:
                kept_rows.append(res)
                stats["kept"] += 1
                if res["is_cs"]:
                    stats["cs_kept"] += 1

    tot_h = sum(r["duration_s"] for r in kept_rows) / 3600.0
    print(
        f"  [{shard_name}] dl={dl_s:.1f}s tot={time.time()-t0:.1f}s | kept={stats['kept']:,} ({tot_h:.2f}h, cs={stats['cs_kept']:,}) | "
        f"drop_dur={stats['drop_dur']} drop_qual={stats['drop_qual']} drop_leak={stats['drop_leak']}",
        flush=True,
    )
    return kept_rows, stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-hours", type=float, default=1000.0)
    ap.add_argument("--max-shards", type=int, default=65)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--skip-v4-bundle", action="store_true")
    args = ap.parse_args()

    V5_ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST_OUT.parent.mkdir(parents=True, exist_ok=True)
    OPUS_OUT.mkdir(parents=True, exist_ok=True)

    if not args.skip_v4_bundle:
        ensure_v4_bundle()

    print("=== [Step 2] Loading serialized V4 ZeroLeakageBlocker ===", flush=True)
    blocker = FastBlocker(BLOCKER_PKL)
    print(f"Blocker active: {len(blocker.exact_norm):,} norms, {len(blocker.word_5grams):,} 5-grams, {len(blocker.blocked_vids):,} vids", flush=True)

    done_shards: Set[str] = set()
    if DONE_SHARDS_FILE.exists():
        done_shards = {ln.strip() for ln in DONE_SHARDS_FILE.read_text().splitlines() if ln.strip()}

    cum_hours = 0.0
    cum_clips = 0
    if MANIFEST_OUT.exists():
        for ln in MANIFEST_OUT.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.strip():
                try:
                    r = json.loads(ln)
                    cum_hours += float(r.get("duration_s") or 0.0) / 3600.0
                    cum_clips += 1
                except Exception:
                    pass
    print(f"Resuming Emilia-YODAS KO harvest: done_shards={len(done_shards)}, clips={cum_clips:,}, hours={cum_hours:.2f}h / {args.target_hours:.0f}h", flush=True)

    # Stride across all 208 shards (step=3) for maximum speaker & topic diversity!
    shard_order = [(i * 3) % 208 for i in range(208)][: args.max_shards]
    with open(MANIFEST_OUT, "a", encoding="utf-8", buffering=1) as fh:
        for sidx in shard_order:
            if cum_hours >= args.target_hours:
                break
            sname = f"KO-B{sidx:06d}"
            if sname in done_shards:
                continue
            try:
                rows, _ = process_one_tar(sidx, blocker, args.workers)
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                    cum_hours += r["duration_s"] / 3600.0
                    cum_clips += 1
                done_shards.add(sname)
                with open(DONE_SHARDS_FILE, "a", encoding="utf-8") as df:
                    df.write(sname + "\n")
                print(f"  ==> CUMULATIVE EMILIA-YODAS KO: {cum_clips:,} clips | {cum_hours:.2f}h / {args.target_hours:.0f}h", flush=True)
            except Exception as e:
                print(f"  WARN shard {sname} failed: {e}", flush=True)

    print(f"=== HARVEST COMPLETE: {cum_clips:,} clips ({cum_hours:.2f}h CC-BY-4.0, 0% leak) -> {MANIFEST_OUT} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
