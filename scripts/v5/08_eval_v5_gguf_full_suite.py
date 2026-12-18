#!/usr/bin/env python3
"""
08_eval_v5_gguf_full_suite.py — High-Throughput Parallel `transcribe-cli --batch`
Authoritative Multi-Suite Evaluator for KoASR V5 GGUFs (100% exact V4 harness metrics!).

Plugs a 6x4-thread `TranscribeCliGGUFWrapper` directly into `07_eval_v4_full_suite.py`'s
exact evaluators:
  - `panel40` (40-Clip Real-World Hard Panel vs ElevenLabs Scribe v2 12.37% & V4 13.79%)
  - `gate6b_kspon_disfluency` (481 human-annotated multi-speaker disfluency utterances)
  - `custom_gates` (Gate 1 Silence-290, Gate 5B 240 Zero-Hint, AirPods-53, X1C)
  - `korean_core` (TeamUNIVA 16k/8k, full HiKE 3,335, Zero-Shot SVQ-1084 & SVQ-6520)
  - `ksponspeech` (Zero-Shot local KsponSpeech eval_clean 3,000 + eval_other 3,000)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

try:
    import soxr  # type: ignore[import-not-found]
except Exception:
    soxr = None  # type: ignore[assignment]

CLI_BIN = os.environ.get("TRANSCRIBE_CLI_BIN", "./transcribe.cpp/build/bin/transcribe-cli")
HANZI_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")

_EV7_MODULE: Any = None


def _get_ev7() -> Any:
    global _EV7_MODULE
    if _EV7_MODULE is not None:
        return _EV7_MODULE
    candidates = [
        Path("/data/koasr_vnext/v4/scripts/07_eval_v4_full_suite.py"),
        Path(__file__).resolve().parent.parent / "07_eval_v4_full_suite.py",
    ]
    ev7_path = next((p for p in candidates if p.exists()), candidates[0])
    if str(ev7_path.parent) not in sys.path:
        sys.path.insert(0, str(ev7_path.parent))
    spec = importlib.util.spec_from_file_location("ev7", str(ev7_path))
    assert spec and spec.loader, f"Failed to load {ev7_path}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ev7"] = mod
    spec.loader.exec_module(mod)
    _EV7_MODULE = mod
    return mod


def _prepare_single_wav(
    idx: int,
    item: Any,
    tmp_dir: Path,
    *,
    resampler: str = "scipy",
) -> str:
    if isinstance(item, (str, Path)):
        w, sr = sf.read(str(item), dtype="float32")
    else:
        w, sr = item
    w = np.asarray(w, dtype=np.float32)
    if w.ndim > 1:
        w = w.mean(axis=-1)
    sr_i = int(sr)
    if sr_i != 16000 and len(w) > 0:
        if resampler in ("soxr", "auto") and soxr is not None:
            w = soxr.resample(w, sr_i, 16000, quality="HQ").astype(np.float32)
        else:
            g = gcd(sr_i, 16000)
            w = resample_poly(w, 16000 // g, sr_i // g).astype(np.float32)
    if len(w) == 0:
        w = np.zeros(1600, dtype=np.float32)
    wp = str(tmp_dir / f"u_{idx:06d}.wav")
    sf.write(wp, np.clip(w, -1.0, 1.0), 16000, subtype="PCM_16")
    return wp


def prepare_wav_batch(
    audios: Sequence[Any],
    tmp_dir: Path,
    *,
    max_workers: Optional[int] = None,
    resampler: str = "scipy",
) -> List[str]:
    """Prepare 16kHz mono PCM_16 temp WAVs in deterministic input order using parallel threads.

    `scipy.signal.resample_poly` (`upfirdn`), `soxr.resample`, and `libsndfile` all release the GIL
    in C, so `ThreadPoolExecutor` scales across cores without pickling large in-memory numpy arrays.
    With `resampler="scipy"` (default), output WAV bytes are bit-for-bit identical to the serial path.
    """
    if resampler not in ("scipy", "soxr", "auto"):
        raise ValueError(f"Unsupported resampler: {resampler}")
    n = len(audios)
    if n == 0:
        return []
    workers = max_workers if max_workers is not None else min(16, os.cpu_count() or 4)
    workers = max(1, min(int(workers), n))
    if workers <= 1:
        return [_prepare_single_wav(idx, item, tmp_dir, resampler=resampler) for idx, item in enumerate(audios)]

    def _job(pair: Tuple[int, Any]) -> str:
        idx, item = pair
        return _prepare_single_wav(idx, item, tmp_dir, resampler=resampler)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_job, enumerate(audios)))


@dataclass
class SimplePred:
    text: str
    words: Optional[List[Dict[str, Any]]] = None


class TranscribeCliGGUFWrapper:
    """Drop-in wrapper matching UnifiedV4EvalWrapper.transcribe(...) via parallel transcribe-cli --batch."""

    def __init__(
        self,
        gguf_path: str,
        *,
        transcript_mode: str = "clean",
        n_workers: int = 6,
        threads_per_worker: int = 4,
        prep_workers: Optional[int] = None,
        resampler: str = "scipy",
    ) -> None:
        self.gguf_path = str(gguf_path)
        self.engine = "cohere"  # Enables BOTH clean & verbatim modes in Gate 6B!
        self.transcript_mode = transcript_mode
        self.n_workers = max(1, int(n_workers))
        self.threads_per_worker = max(1, int(threads_per_worker))
        self.prep_workers = prep_workers
        self.resampler = resampler

    def _run_chunk(self, wav_paths: List[str], language: Optional[str], style: str) -> List[str]:
        if not wav_paths:
            return []
        list_file = wav_paths[0] + ".list"
        Path(list_file).write_text("\n".join(wav_paths) + "\n", encoding="utf-8")
        cmd = [
            CLI_BIN,
            "-m", self.gguf_path,
            "--batch", list_file,
            "--batch-jsonl",
            "--threads", str(self.threads_per_worker),
            "--style", style,
            "--timestamps", "none",
            "-q",
        ]
        if language and language not in ("auto", "none", "unk"):
            cmd.extend(["-l", language])
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        by_path: Dict[str, str] = {}
        ordered: List[str] = []
        for ln in r.stdout.splitlines():
            ln = ln.strip()
            if not ln or not ln.startswith("{"):
                continue
            try:
                d = json.loads(ln)
                if d.get("type") == "batch_header":
                    continue
                txt = str(d.get("text") or "").strip()
                fp = str(d.get("file") or d.get("path") or "")
                if fp:
                    by_path[fp] = txt
                ordered.append(txt)
            except Exception:
                pass
        if len(by_path) == len(wav_paths):
            return [by_path[p] for p in wav_paths]
        if len(ordered) == len(wav_paths):
            return ordered
        return [by_path.get(p, "") for p in wav_paths]

    def transcribe(
        self,
        audios: Optional[Sequence[Tuple[np.ndarray, int]]] = None,
        *,
        audio: Optional[Sequence[Tuple[np.ndarray, int]]] = None,
        language: Optional[str] = "ko",
        transcript_mode: Optional[str] = None,
        pnc_mode: str = "pnc",
        timestamps: bool = False,
        **kwargs: Any,
    ) -> List[SimplePred]:
        if audios is None:
            audios = audio
        if not audios:
            return []
        if isinstance(audios, tuple) and len(audios) == 2 and isinstance(audios[0], np.ndarray):
            audios = [audios]  # type: ignore[list-item]
        style = (transcript_mode or self.transcript_mode or "clean").lower()
        if style not in ("clean", "verbatim"):
            style = "clean"
        tmp_dir = Path(tempfile.mkdtemp(prefix="v5_cli_eval_"))
        try:
            wav_paths = prepare_wav_batch(
                audios,
                tmp_dir,
                max_workers=self.prep_workers,
                resampler=self.resampler,
            )

            n_w = min(self.n_workers, max(1, len(wav_paths) // 2))
            if n_w <= 1:
                texts = self._run_chunk(wav_paths, language, style)
            else:
                chunks = [wav_paths[i::n_w] for i in range(n_w)]
                with ThreadPoolExecutor(max_workers=n_w) as ex:
                    futs = [ex.submit(self._run_chunk, ch, language, style) for ch in chunks]
                    chunk_res = [f.result() for f in futs]
                texts = [""] * len(wav_paths)
                for w_i, res_list in enumerate(chunk_res):
                    for j, txt in enumerate(res_list):
                        texts[w_i + j * n_w] = txt
            return [SimplePred(text=t) for t in texts]
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def eval_panel40(wrapper: TranscribeCliGGUFWrapper, out_dir: Path) -> Dict[str, Any]:
    aud = json.loads(Path("/data/koasr_vnext/v5/audition/v5_phase0b_teacher_audition.json").read_text(encoding="utf-8"))
    panel = aud["panel_meta"]
    wav_dir = Path("/data/koasr_vnext/v5/audition/wavs_40")
    wav_by_uid = {p.stem.split("__", 1)[1]: p for p in wav_dir.glob("*.wav")}
    auds = []
    for it in panel:
        w, sr = sf.read(str(wav_by_uid[it["utt_id"]]), dtype="float32")
        auds.append((w, sr))
    preds = wrapper.transcribe(auds, language="ko", transcript_mode="clean")
    by_sl: Dict[str, List[float]] = {}
    hyps = {}
    cjk = 0
    for it, pr in zip(panel, preds):
        sl = it["slice"]
        ref = it["clean_ref"] if sl == "gate6b_disfluency" else it["ref"]
        h = pr.text
        hyps[it["utt_id"]] = h
        if HANZI_RE.search(h):
            cjk += 1
        ek, lk, _ = _get_ev7().measure_kocer_errors(ref, h)
        agg = by_sl.setdefault(sl, [0.0, 0.0])
        agg[0] += float(ek)
        agg[1] += float(lk)
    sc = {sl: round(100.0 * e / max(1.0, l), 2) for sl, (e, l) in by_sl.items()}
    sc["macro_4slice"] = round(sum(sc.values()) / max(1, len(sc)), 2)
    sc["cjk_leaks"] = cjk
    return {"scores": sc, "hyps": hyps}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--suites", type=str, default="panel40,gate6b,custom_gates,korean_core,ksponspeech")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--prep-workers", type=int, default=None)
    ap.add_argument("--resampler", type=str, default="scipy", choices=("scipy", "soxr", "auto"))
    args = ap.parse_args()

    ev7 = _get_ev7()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    active = {s.strip().lower() for s in args.suites.split(",") if s.strip()}
    wrapper = TranscribeCliGGUFWrapper(
        str(args.gguf),
        transcript_mode="clean",
        n_workers=args.workers,
        threads_per_worker=args.threads,
        prep_workers=args.prep_workers,
        resampler=args.resampler,
    )
    t0 = time.time()
    out_p = args.out_dir / "v5_gguf_eval_report.json"
    if out_p.exists():
        try:
            report = json.loads(out_p.read_text(encoding="utf-8"))
        except Exception:
            report = {}
    else:
        report = {}
    report.setdefault("results", {})
    report["evaluated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report["engine"] = "transcribe_cli_gguf"
    report["gguf_path"] = str(args.gguf)
    report["disk_mib"] = round(args.gguf.stat().st_size / (1024 * 1024), 2)

    def _save() -> None:
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if "panel40" in active:
        ts = time.time()
        p40 = eval_panel40(wrapper, args.out_dir)
        report["results"]["panel40"] = p40
        _save()
        print(f"  [panel40 ({time.time()-ts:.1f}s)] {p40['scores']}", flush=True)

    if "gate6b" in active or "gate6b_kspon_disfluency" in active:
        ts = time.time()
        g6 = ev7.eval_suite_gate6b_kspon_disfluency(wrapper, args.out_dir, batch_size=240)
        report["results"]["gate6b_kspon_disfluency"] = g6
        _save()
        print(f"  [gate6b ({time.time()-ts:.1f}s)] {g6}", flush=True)

    if "custom_gates" in active:
        ts = time.time()
        cg = ev7.eval_suite_custom_gates(
            wrapper,
            args.out_dir,
            batch_size=120,
            names_manifest="/data/koasr_vnext/v4/audio_extra/names_tts_5500/eval_unseen_persona_names_240.jsonl",
            airpods_manifest="/data/koasr_vnext/manifests/eval_airpods44_holdout_cloud.jsonl",
            kopop_manifest="",  # skip kopop onset_mae since timestamps=none
        )
        report["results"]["custom_gates"] = cg
        _save()
        print(f"  [custom_gates ({time.time()-ts:.1f}s)] sil={cg.get('gate1_silence_290')} | g5b={cg.get('gate5b_names_240')} | ap={cg.get('airpods44_53')}", flush=True)

    if "korean_core" in active:
        ts = time.time()
        kc = ev7.eval_suite_korean_core(wrapper, args.out_dir, batch_size=240)
        report["results"]["korean_core"] = kc
        _save()
        print(
            f"  [korean_core ({time.time()-ts:.1f}s)] "
            f"TU16k={kc.get('teamuniva_16k_8k', {}).get('16k', {}).get('kocer_pct')}% | "
            f"HiKE={kc.get('hike_codeswitch', {}).get('16k', {}).get('kocer_pct')}% | "
            f"SVQ6520={kc.get('zero_shot_svq_6520_full_4env', {}).get('overall', {}).get('kocer_pct')}%",
            flush=True,
        )

    if "ksponspeech" in active:
        ts = time.time()
        ks_clean = ev7.eval_suite_ksponspeech(wrapper, args.out_dir, batch_size=600)
        report["results"]["ksponspeech_clean"] = ks_clean
        _save()
        wrapper.transcript_mode = "verbatim"
        ks_verb = ev7.eval_suite_ksponspeech(wrapper, args.out_dir / "verbatim", batch_size=600)
        wrapper.transcript_mode = "clean"
        report["results"]["ksponspeech_verbatim"] = ks_verb
        _save()
        print(f"  [ksponspeech ({time.time()-ts:.1f}s)] clean={ks_clean.get('splits')} | verb={ks_verb.get('splits')}", flush=True)

    _save()
    print(f"=== [08_eval_v5_gguf] DONE in {(time.time()-t0)/60:.2f}m -> {out_p} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
