#!/usr/bin/env python3
"""
13_bench_v512_lineup_pareto_and_vocab.py — Controlled Side-by-Side CPU Footprint & Live C++
`transcribe-cli --vocabulary` Native Hotword Benchmark across the Full KoASR V5.1.2 3-Tier Lineup:
  1. KoASR Nano 450M Pro  (V5.1.2 PRO, 24L/4L, 456M, Q8_0,  503.35 MiB)
  2. KoASR Nano 450M      (V5.1.2 PUB, 24L/4L, 456M, Q8_0,  503.35 MiB, Apache-2.0)
  3. KoASR Pico 300M      (V5.1.2 PUB, 14L/4L, 308M, Q8_0,  352.85 MiB, Apache-2.0)
  4. KoASR Pico 300M Q5KM (V5.1.2 PUB, 14L/4L, 308M, Q5_K_M, 263.56 MiB, Apache-2.0)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import soundfile as sf
from scipy.signal import resample_poly

try:
    import soxr  # type: ignore[import-not-found]
except Exception:
    soxr = None  # type: ignore[assignment]

CLI_BIN = os.environ.get("TRANSCRIBE_CLI_BIN", "./transcribe.cpp/build/bin/transcribe-cli")
OUT_JSON = Path("/data/koasr_vnext/v5/eval_results/v512_lineup_controlled_pareto_and_vocab.json")

MODELS = [
    ("nano_450m_pro_q8", "KoASR Nano 450M Pro (Q8_0)", "/data/koasr_vnext/v5/gguf/koasr-v512-dropin-pro-q8_0.gguf", "Private PRO", "24L/4L (456M)", "Q8_0"),
    ("nano_450m_pub_q8", "KoASR Nano 450M (Q8_0)", "/data/koasr_vnext/v5/gguf/koasr-nano-450m-v512-q8_0.gguf", "Apache-2.0", "24L/4L (456M)", "Q8_0"),
    ("pico_300m_pub_q8", "KoASR Pico 300M (Q8_0)", "/data/koasr_vnext/v5/gguf/koasr-pico-300m-v512-q8_0.gguf", "Apache-2.0", "14L/4L (308M)", "Q8_0"),
    ("pico_300m_pub_q5km", "KoASR Pico 300M (Q5_K_M)", "/data/koasr_vnext/v5/gguf/koasr-pico-300m-v512-q5_k_m.gguf", "Apache-2.0", "14L/4L (308M)", "Q5_K_M"),
]

SPEED_CLIPS = [
    ("airpods_4p67s", "/data/koasr_vnext/segments_opus/x1c_hex_0087.opus"),
    ("x1c_7p25s", "/data/koasr_vnext/segments_opus/x1c_user_vibecoding_delta_20261210/audio/x1c_hex_vibecoding_delta20261210/x1c_hex_0466.opus"),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_clip(path_str: str, fallback_key: str) -> str:
    if os.path.exists(path_str):
        return path_str
    man = Path("/data/koasr_vnext/manifests/eval_airpods44_holdout_cloud.jsonl")
    for ln in man.read_text(encoding="utf-8").splitlines():
        if fallback_key in ln:
            r = json.loads(ln)
            for k in ("audio_path", "path"):
                v = r.get(k)
                if v:
                    cand = v if os.path.isabs(v) else os.path.join("/data/koasr_vnext", v)
                    if os.path.exists(cand):
                        return cand
    raise FileNotFoundError(path_str)


def prep_wav16(src_path: str, dst_path: Path, *, use_soxr: bool = False) -> float:
    w, sr = sf.read(src_path, dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=1)
    if sr != 16000:
        if use_soxr and soxr is not None:
            w = soxr.resample(w, sr, 16000, quality="HQ").astype("float32")
        else:
            g = math.gcd(sr, 16000)
            w = resample_poly(w, 16000 // g, sr // g).astype("float32")
    sf.write(str(dst_path), w, 16000, subtype="PCM_16")
    return round(len(w) / 16000.0, 3)


def _run_cli_batch(
    gguf: str,
    wav_paths: Sequence[str],
    *,
    vocab_list: Optional[Sequence[str]] = None,
    threads: int = 2,
    cli_bin: Optional[str] = None,
) -> Dict[str, str]:
    """Run one `transcribe-cli --batch --batch-jsonl` pass, loading the GGUF once for all wav_paths."""
    unique_paths = list(dict.fromkeys(str(p) for p in wav_paths))
    if not unique_paths:
        return {}
    with tempfile.TemporaryDirectory(prefix="v512_vocab_batch_") as td:
        list_file = Path(td) / "batch.list"
        list_file.write_text("\n".join(unique_paths) + "\n", encoding="utf-8")
        cmd = [
            cli_bin or CLI_BIN,
            "-m", gguf,
            "--batch", str(list_file),
            "--batch-jsonl",
            "--threads", str(threads),
            "-l", "ko",
            "--style", "clean",
            "--timestamps", "none",
            "-q",
        ]
        if vocab_list:
            cmd += ["--vocabulary", ", ".join(vocab_list)]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")

    by_path: Dict[str, str] = {}
    ordered: List[str] = []
    for ln in r.stdout.splitlines():
        ln = ln.strip()
        if not ln or not ln.startswith("{"):
            continue
        try:
            d = json.loads(ln)
        except Exception:
            continue
        if d.get("type") == "batch_header":
            continue
        txt = str(d.get("text") or "").strip()
        fp = str(d.get("file") or d.get("path") or "")
        if fp:
            by_path[fp] = txt
        ordered.append(txt)
    if len(by_path) == len(unique_paths):
        return by_path
    if len(ordered) == len(unique_paths):
        return dict(zip(unique_paths, ordered))
    return {p: by_path.get(p, "") for p in unique_paths}


def build_pooled_vocab_items(
    clip_entries: Sequence[Tuple[Path, str]],
    all_names: Sequence[str],
    *,
    pool_size: int = 20,
) -> List[Tuple[Path, str, List[str], List[str]]]:
    """Partition clips into disjoint fixed-size vocabulary pools so `--batch` shares 1 GGUF load per pool.

    Every clip gets a `pos_vocab` of exact size `pool_size` (its target + `pool_size - 1` distractors)
    and a disjoint `neg_vocab` of exact size `pool_size - 1` containing zero occurrences of its target.
    """
    slice_unique = list(dict.fromkeys(nm for _, nm in clip_entries))
    slice_set = set(slice_unique)
    extra_pool = [n for n in dict.fromkeys(all_names) if n not in slice_set]
    extra_idx = 0

    pools: List[List[str]] = []
    for start in range(0, len(slice_unique), pool_size):
        chunk = list(slice_unique[start : start + pool_size])
        while len(chunk) < pool_size and extra_idx < len(extra_pool):
            chunk.append(extra_pool[extra_idx])
            extra_idx += 1
        pools.append(chunk)

    name_to_pool: Dict[str, int] = {}
    for g_idx, pool in enumerate(pools):
        for nm in pool:
            name_to_pool.setdefault(nm, g_idx)

    fallback_neg = extra_pool[extra_idx : extra_idx + pool_size - 1]
    if len(fallback_neg) < pool_size - 1:
        fallback_neg = extra_pool[: pool_size - 1]

    items: List[Tuple[Path, str, List[str], List[str]]] = []
    for wp, nm in clip_entries:
        g_idx = name_to_pool[nm]
        pos_vocab = list(pools[g_idx])
        if len(pools) > 1:
            neg_pool = pools[(g_idx + 1) % len(pools)]
            neg_vocab = [d for d in neg_pool if d != nm][: pool_size - 1]
        elif fallback_neg:
            neg_vocab = [d for d in fallback_neg if d != nm][: pool_size - 1]
        else:
            neg_vocab = [d for d in pos_vocab if d != nm][: pool_size - 1]
        items.append((wp, nm, pos_vocab, neg_vocab))
    return items


def bench_cpu_single(gguf: str, wav_path: Path, dur_s: float) -> Dict[str, object]:
    cmd = [
        "/usr/bin/time", "-f", "WALL=%e USER=%U SYS=%S MAXRSS_KB=%M",
        CLI_BIN, "-m", gguf, "--threads", "4", "-l", "ko", "--style", "clean", "-q", str(wav_path),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    m = re.search(r"WALL=([0-9.]+)\s+USER=([0-9.]+)\s+SYS=([0-9.]+)\s+MAXRSS_KB=(\d+)", r.stderr)
    wall = float(m.group(1)) if m else 0.0
    user = float(m.group(2)) if m else 0.0
    sys_t = float(m.group(3)) if m else 0.0
    rss_mib = round(int(m.group(4)) / 1024.0, 2) if m else 0.0
    cpu_s = round(user + sys_t, 3)
    txt_m = re.search(r"text:\s*(.+)", r.stdout)
    words_m = re.search(r"words:\s*(\d+)", r.stdout)
    return {
        "rc": r.returncode,
        "dur_s": dur_s,
        "wall_s": round(wall, 3),
        "cpu_s": cpu_s,
        "cpu_core_rtf": round(cpu_s / max(0.01, dur_s), 3),
        "est_4t_speed_x_from_cpu": round(dur_s / max(0.01, cpu_s / 3.4), 2),
        "wall_speed_x": round(dur_s / max(0.01, wall), 2),
        "rss_mib": rss_mib,
        "n_word_timestamps": int(words_m.group(1)) if words_m else 0,
        "text": txt_m.group(1).strip() if txt_m else "",
    }


def bench_cpp_vocabulary_60(
    gguf: str,
    wav_items: Sequence[Tuple[Any, ...]],
    *,
    n_workers: int = 4,
    threads_per_worker: int = 2,
    cli_bin: Optional[str] = None,
) -> Dict[str, object]:
    """Run zero-hint, biased (+target), and FTR (-target) hotword eval via grouped `transcribe-cli --batch`.

    Accepts either 4-tuples `(wav_path, target_name, pos_vocab, neg_vocab)` (e.g. from `build_pooled_vocab_items`,
    requiring only 7 cold GGUF loads for 60 clips instead of 180) or legacy 3-tuples `(wav_path, target_name, negs)`.
    """
    normalized: List[Tuple[str, str, Tuple[str, ...], Tuple[str, ...]]] = []
    grouped_paths: Dict[Tuple[str, ...], List[str]] = defaultdict(list)

    for item in wav_items:
        if len(item) == 4:
            wp, nm, pos_vocab, neg_vocab = item
            pos_key = tuple(pos_vocab)
            neg_key = tuple(neg_vocab)
        elif len(item) == 3:
            wp, nm, negs = item
            pos_key = tuple([nm] + list(negs))
            neg_key = tuple(negs)
        else:
            raise ValueError(f"Expected 3-tuple or 4-tuple item, got len={len(item)}")
        wp_s = str(wp)
        normalized.append((wp_s, str(nm), pos_key, neg_key))
        grouped_paths[()].append(wp_s)
        grouped_paths[pos_key].append(wp_s)
        grouped_paths[neg_key].append(wp_s)

    # Deduplicate wav paths per vocabulary group and schedule largest batches first (LPT)
    batch_jobs: List[Tuple[Tuple[str, ...], List[str]]] = [
        (vkey, list(dict.fromkeys(paths))) for vkey, paths in grouped_paths.items()
    ]
    batch_jobs.sort(key=lambda kv: (-len(kv[1]), kv[0]))

    def _run_job(job: Tuple[Tuple[str, ...], List[str]]) -> Tuple[Tuple[str, ...], Dict[str, str]]:
        vkey, paths = job
        res_map = _run_cli_batch(
            gguf,
            paths,
            vocab_list=list(vkey) if vkey else None,
            threads=threads_per_worker,
            cli_bin=cli_bin,
        )
        return vkey, res_map

    results_by_vocab: Dict[Tuple[str, ...], Dict[str, str]] = {}
    max_w = max(1, min(int(n_workers), len(batch_jobs)))
    if max_w <= 1:
        for job in batch_jobs:
            vkey, res_map = _run_job(job)
            results_by_vocab[vkey] = res_map
    else:
        with ThreadPoolExecutor(max_workers=max_w) as ex:
            for vkey, res_map in ex.map(_run_job, batch_jobs):
                results_by_vocab[vkey] = res_map

    n = len(normalized)
    h0_hits = 0
    hp_hits = 0
    ft_hits = 0
    for wp_s, nm, pos_key, neg_key in normalized:
        nm_ns = re.sub(r"\s+", "", nm).lower()
        neg_ns = [re.sub(r"\s+", "", d).lower() for d in neg_key]
        h0 = re.sub(r"\s+", "", results_by_vocab.get((), {}).get(wp_s, "")).lower()
        hp = re.sub(r"\s+", "", results_by_vocab.get(pos_key, {}).get(wp_s, "")).lower()
        hn = re.sub(r"\s+", "", results_by_vocab.get(neg_key, {}).get(wp_s, "")).lower()
        if nm_ns in h0:
            h0_hits += 1
        if nm_ns in hp:
            hp_hits += 1
        if any(d in hn for d in neg_ns):
            ft_hits += 1

    denom = max(1, n)
    return {
        "n_clips": n,
        "cli_spawns": len(batch_jobs),
        "zero_hint_hits": h0_hits,
        "zero_hint_recall_pct": round(100.0 * h0_hits / denom, 2),
        "biased_hits": hp_hits,
        "biased_recall_pct": round(100.0 * hp_hits / denom, 2),
        "gain_pp": round(100.0 * (hp_hits - h0_hits) / denom, 2),
        "ftr_hits": ft_hits,
        "ftr_pct": round(100.0 * ft_hits / denom, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-mode", choices=("pooled", "per-clip"), default="pooled")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="v512_lineup_bench_"))
    speed_wavs = [(tag, tmp / f"{tag}.wav", prep_wav16(resolve_clip(p, "x1c_hex_0087"), tmp / f"{tag}.wav")) for tag, p in SPEED_CLIPS]

    # Stratified 60-clip Gate 5B slice (every 4th clip across all 240 unseen personas!)
    g5_rows = [
        json.loads(ln)
        for ln in Path("/data/koasr_vnext/v4/audio_extra/names_tts_5500/eval_unseen_persona_names_240.jsonl").read_text().splitlines()
        if ln.strip()
    ]
    all_names = [str((r.get("target_names") or [r.get("target_name")])[0]) for r in g5_rows]
    prep_jobs: List[Tuple[int, str, Path, str]] = []
    for i in range(0, len(g5_rows), 4):
        r = g5_rows[i]
        ap_path = r["audio_path"]
        if not os.path.isabs(ap_path):
            ap_path = os.path.join("/data/koasr_vnext", ap_path)
        prep_jobs.append((i, ap_path, tmp / f"g5_{i:03d}.wav", all_names[i]))

    def _prep_one(job: Tuple[int, str, Path, str]) -> Tuple[int, Path, str]:
        idx, src_p, dst_p, nm = job
        prep_wav16(src_p, dst_p)
        return idx, dst_p, nm

    prep_workers = min(len(prep_jobs), os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=max(1, prep_workers)) as ex:
        prepared = list(ex.map(_prep_one, prep_jobs))

    if args.vocab_mode == "pooled":
        vocab_items: List[Tuple[Any, ...]] = list(
            build_pooled_vocab_items([(wp, nm) for _, wp, nm in prepared], all_names, pool_size=20)
        )
    else:
        vocab_items = []
        for i, wp, nm in prepared:
            negs = [all_names[(i + k * 7 + 3) % len(all_names)] for k in range(1, 20) if all_names[(i + k * 7 + 3) % len(all_names)] != nm][:19]
            vocab_items.append((wp, nm, negs))

    out: Dict[str, object] = {"models": {}}
    for key, label, gguf_str, lic, arch, qtype in MODELS:
        gp = Path(gguf_str)
        assert gp.exists(), f"Missing {gp}"
        disk_mib = round(gp.stat().st_size / (1024 * 1024), 2)
        sha = sha256_file(gp)
        runs = {tag: bench_cpu_single(gguf_str, wp, dur) for tag, wp, dur in speed_wavs}
        tot_dur = sum(v["dur_s"] for v in runs.values())
        tot_cpu = sum(v["cpu_s"] for v in runs.values())
        peak_rss = max(v["rss_mib"] for v in runs.values())
        t0 = time.time()
        vocab_res = bench_cpp_vocabulary_60(
            gguf_str,
            vocab_items,
            n_workers=args.workers,
            threads_per_worker=args.threads,
        )
        entry = {
            "label": label,
            "gguf_path": gguf_str,
            "license": lic,
            "arch": arch,
            "quant": qtype,
            "disk_mib": disk_mib,
            "sha256": sha,
            "peak_rss_mib": peak_rss,
            "total_dur_s": round(tot_dur, 3),
            "total_cpu_s": round(tot_cpu, 3),
            "cpu_core_rtf": round(tot_cpu / tot_dur, 3),
            "speed_runs": runs,
            "cpp_vocabulary_60": vocab_res,
            "vocab_elapsed_s": round(time.time() - t0, 1),
        }
        out["models"][key] = entry
        print(
            f"[{key:20s}] disk={disk_mib:6.2f}MiB | RSS={peak_rss:6.2f}MiB | CPU_s={tot_cpu:5.2f}s (core_rtf={entry['cpu_core_rtf']:.3f}) | "
            f"C++ --vocabulary 60: {vocab_res['zero_hint_recall_pct']}% -> {vocab_res['biased_recall_pct']}% (+{vocab_res['gain_pp']}%p @ {vocab_res['ftr_pct']}% FTR)",
            flush=True,
        )

    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"SAVED -> {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
