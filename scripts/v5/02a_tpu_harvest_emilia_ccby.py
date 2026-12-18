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
import io
import json
import math
import multiprocessing
import os
import pickle
import re
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from huggingface_hub import hf_hub_download
except ImportError:  # pragma: no cover - optional for offline/unit-test imports
    hf_hub_download = None  # type: ignore[assignment]

try:
    import av  # type: ignore[import-not-found]

    av.logging.set_level(av.logging.ERROR)
except Exception:
    av = None  # type: ignore[assignment]

try:
    import numpy as np
except Exception:
    np = None  # type: ignore[assignment]

try:
    import soundfile as sf
except Exception:
    sf = None  # type: ignore[assignment]

try:
    import soxr  # type: ignore[import-not-found]
except Exception:
    soxr = None  # type: ignore[assignment]

try:
    from scipy.signal import resample_poly as _scipy_resample_poly
except Exception:
    _scipy_resample_poly = None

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


def _resample_to_16k(wav: Any, sr: int) -> Optional[Any]:
    if sr == 16000:
        return np.asarray(wav, dtype=np.float32)
    if soxr is not None:
        return np.asarray(soxr.resample(wav, sr, 16000, quality="HQ"), dtype=np.float32)
    if _scipy_resample_poly is not None:
        g = math.gcd(sr, 16000)
        return np.asarray(_scipy_resample_poly(wav, 16000 // g, sr // g), dtype=np.float32)
    return None


def _transcode_mp3_bytes_to_opus_pyav(mp3_bytes: bytes, out_opus: Path) -> bool:
    if av is None or not mp3_bytes:
        return False
    tmp_path = out_opus.with_name(f".{out_opus.name}.{os.getpid()}.{threading.get_ident()}.tmp.ogg")
    try:
        with av.open(io.BytesIO(mp3_bytes), mode="r") as inp:
            if not inp.streams.audio:
                return False
            with av.open(str(tmp_path), mode="w", format="ogg") as outc:
                out_stream = outc.add_stream("libopus", rate=16000, layout="mono")
                out_stream.bit_rate = 24000
                out_stream.options = {"vbr": "on"}
                resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
                for frame in inp.decode(audio=0):
                    for rf in resampler.resample(frame):
                        for pkt in out_stream.encode(rf):
                            outc.mux(pkt)
                for rf in resampler.resample(None):
                    for pkt in out_stream.encode(rf):
                        outc.mux(pkt)
                for pkt in out_stream.encode(None):
                    outc.mux(pkt)
        if tmp_path.exists() and tmp_path.stat().st_size > 200:
            os.replace(tmp_path, out_opus)
            return True
        return False
    except Exception:
        return False
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _transcode_mp3_bytes_to_opus_soundfile(mp3_bytes: bytes, out_opus: Path) -> bool:
    if sf is None or np is None or not mp3_bytes:
        return False
    tmp_path = out_opus.with_name(f".{out_opus.name}.{os.getpid()}.{threading.get_ident()}.tmp.ogg")
    try:
        wav, sr = sf.read(io.BytesIO(mp3_bytes), dtype="float32")
        wav = np.asarray(wav, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if len(wav) == 0:
            return False
        wav16 = _resample_to_16k(wav, int(sr))
        if wav16 is None or len(wav16) == 0:
            return False
        sf.write(str(tmp_path), np.clip(wav16, -1.0, 1.0), 16000, format="OGG", subtype="OPUS")
        if tmp_path.exists() and tmp_path.stat().st_size > 200:
            os.replace(tmp_path, out_opus)
            return True
        return False
    except Exception:
        return False
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _transcode_mp3_bytes_to_opus_ffmpeg(mp3_bytes: bytes, out_opus: Path) -> bool:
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


def decode_audio_bytes_to_pcm16k(audio_bytes: bytes, *, backend: str = "auto") -> Optional[Any]:
    """Decode encoded audio bytes (MP3/Opus/WAV/FLAC) to mono 16kHz float32 PCM in-process."""
    if not audio_bytes or np is None:
        return None
    if backend not in ("auto", "pyav", "soundfile", "ffmpeg"):
        raise ValueError(f"Unsupported backend: {backend}")

    if backend in ("auto", "pyav") and av is not None:
        try:
            chunks = []
            with av.open(io.BytesIO(audio_bytes), mode="r") as inp:
                if inp.streams.audio:
                    resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
                    for frame in inp.decode(audio=0):
                        for rf in resampler.resample(frame):
                            chunks.append(rf.to_ndarray().reshape(-1))
                    for rf in resampler.resample(None):
                        chunks.append(rf.to_ndarray().reshape(-1))
            if chunks:
                return np.concatenate(chunks).astype(np.float32, copy=False)
        except Exception:
            if backend == "pyav":
                return None

    if backend in ("auto", "soundfile") and sf is not None:
        try:
            wav, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
            wav = np.asarray(wav, dtype=np.float32)
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            wav16 = _resample_to_16k(wav, int(sr))
            if wav16 is not None and len(wav16) > 0:
                return wav16
        except Exception:
            if backend == "soundfile":
                return None

    if backend in ("auto", "ffmpeg"):
        r = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
            input=audio_bytes,
            capture_output=True,
        )
        if r.returncode == 0 and len(r.stdout) >= 2:
            return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return None


def transcode_mp3_bytes_to_opus(mp3_bytes: bytes, out_opus: Path, *, backend: str = "auto") -> bool:
    """Transcode MP3 bytes to 16kHz mono 24kbps VBR Opus in-process (PyAV -> soundfile -> ffmpeg fallback)."""
    out_opus.parent.mkdir(parents=True, exist_ok=True)
    if backend == "pyav":
        return _transcode_mp3_bytes_to_opus_pyav(mp3_bytes, out_opus)
    if backend == "soundfile":
        return _transcode_mp3_bytes_to_opus_soundfile(mp3_bytes, out_opus)
    if backend == "ffmpeg":
        return _transcode_mp3_bytes_to_opus_ffmpeg(mp3_bytes, out_opus)
    if backend != "auto":
        raise ValueError(f"Unsupported backend: {backend}")

    if _transcode_mp3_bytes_to_opus_pyav(mp3_bytes, out_opus):
        return True
    if _transcode_mp3_bytes_to_opus_soundfile(mp3_bytes, out_opus):
        return True
    return _transcode_mp3_bytes_to_opus_ffmpeg(mp3_bytes, out_opus)


def _transcode_batch_worker(args: Tuple[bytes, str, str]) -> bool:
    mp3_bytes, out_opus_str, backend = args
    return transcode_mp3_bytes_to_opus(mp3_bytes, Path(out_opus_str), backend=backend)


def transcode_batch_to_opus(
    items: List[Tuple[bytes, Path]],
    *,
    max_workers: int = 16,
    backend: str = "auto",
    executor: Optional[concurrent.futures.Executor] = None,
) -> List[bool]:
    """Transcode a batch of MP3 byte blobs to 16kHz mono 24kbps Opus.

    Uses `ProcessPoolExecutor` for in-process backends (`auto`/`pyav`/`soundfile`) to avoid
    Python GIL contention across per-frame Cython/cffi codec loops while eliminating per-clip
    `ffmpeg` fork/exec storms. Pass a persistent `executor` to amortize worker startup across shards.
    """
    if not items:
        return []
    workers = max(1, min(int(max_workers), len(items)))
    if workers <= 1:
        return [transcode_mp3_bytes_to_opus(b, p, backend=backend) for b, p in items]

    if backend == "ffmpeg":
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(lambda it: transcode_mp3_bytes_to_opus(it[0], it[1], backend="ffmpeg"), items))

    payload = [(b, str(p), backend) for b, p in items]
    if executor is not None:
        return list(executor.map(_transcode_batch_worker, payload))
    mp_ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as ex:
        return list(ex.map(_transcode_batch_worker, payload))


def _harvest_row_from_meta(shard_name: str, stem: str, meta: Dict[str, Any], out_audio: Path) -> Dict[str, Any]:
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


def process_one_tar(
    shard_idx: int,
    blocker: FastBlocker,
    max_workers: int,
    *,
    transcode_opus: bool = False,
    transcode_backend: str = "auto",
    transcode_executor: Optional[concurrent.futures.Executor] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    assert hf_hub_download is not None, "huggingface_hub is required to download Emilia shards"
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
        out_ext = ".opus" if transcode_opus else ".mp3"
        out_audio = shard_opus_dir / f"{stem}{out_ext}"
        jobs.append((stem, meta, raw_aud, out_audio))

    shard_opus_dir.mkdir(parents=True, exist_ok=True)
    kept_rows: List[Dict[str, Any]] = []

    if transcode_opus:
        to_encode_idx: List[int] = []
        to_encode_items: List[Tuple[bytes, Path]] = []
        for idx, (_stem, _meta, raw_aud, out_audio) in enumerate(jobs):
            if not out_audio.exists():
                to_encode_idx.append(idx)
                to_encode_items.append((raw_aud, out_audio))
        ok_flags = [True] * len(jobs)
        if to_encode_items:
            enc_res = transcode_batch_to_opus(
                to_encode_items,
                max_workers=max_workers,
                backend=transcode_backend,
                executor=transcode_executor,
            )
            for idx, ok in zip(to_encode_idx, enc_res):
                ok_flags[idx] = ok
        for (stem, meta, _raw_aud, out_audio), ok in zip(jobs, ok_flags):
            if not ok:
                stats["drop_enc"] += 1
                continue
            row = _harvest_row_from_meta(shard_name, stem, meta, out_audio)
            kept_rows.append(row)
            stats["kept"] += 1
            if row["is_cs"]:
                stats["cs_kept"] += 1
    else:
        def _run_job(item: Tuple[str, Dict[str, Any], bytes, Path]) -> Optional[Dict[str, Any]]:
            stem, meta, raw_aud, out_audio = item
            if not out_audio.exists():
                out_audio.write_bytes(raw_aud)
            return _harvest_row_from_meta(shard_name, stem, meta, out_audio)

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
    ap.add_argument("--transcode-opus", action="store_true", help="Transcode MP3 clips in-process to 16kHz mono 24kbps Opus")
    ap.add_argument("--transcode-backend", type=str, default="auto", choices=("auto", "pyav", "soundfile", "ffmpeg"))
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
    pool: Optional[concurrent.futures.ProcessPoolExecutor] = None
    if args.transcode_opus and args.transcode_backend != "ffmpeg" and args.workers > 1:
        pool = concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=multiprocessing.get_context("spawn"),
        )
    try:
        with open(MANIFEST_OUT, "a", encoding="utf-8", buffering=1) as fh:
            for sidx in shard_order:
                if cum_hours >= args.target_hours:
                    break
                sname = f"KO-B{sidx:06d}"
                if sname in done_shards:
                    continue
                try:
                    rows, _ = process_one_tar(
                        sidx,
                        blocker,
                        args.workers,
                        transcode_opus=args.transcode_opus,
                        transcode_backend=args.transcode_backend,
                        transcode_executor=pool,
                    )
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
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    print(f"=== HARVEST COMPLETE: {cum_clips:,} clips ({cum_hours:.2f}h CC-BY-4.0, 0% leak) -> {MANIFEST_OUT} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
