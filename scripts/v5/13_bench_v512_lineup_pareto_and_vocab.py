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

import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import soundfile as sf
from scipy.signal import resample_poly

CLI_BIN = "./transcribe.cpp/build/bin/transcribe-cli"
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


def prep_wav16(src_path: str, dst_path: Path) -> float:
    w, sr = sf.read(src_path, dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=1)
    if sr != 16000:
        g = math.gcd(sr, 16000)
        w = resample_poly(w, 16000 // g, sr // g).astype("float32")
    sf.write(str(dst_path), w, 16000, subtype="PCM_16")
    return round(len(w) / 16000.0, 3)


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


def bench_cpp_vocabulary_60(gguf: str, wav_items: List[Tuple[Path, str, List[str]]]) -> Dict[str, object]:
    def _run_one(item: Tuple[Path, str, List[str]]) -> Tuple[int, int, int]:
        wp, nm, negs = item
        nm_ns = re.sub(r"\s+", "", nm).lower()
        neg_ns = [re.sub(r"\s+", "", d).lower() for d in negs]

        def _call(vocab_list: List[str] | None) -> str:
            cmd = [CLI_BIN, "-m", gguf, "--threads", "2", "-l", "ko", "--style", "clean", "--timestamps", "none", "-q"]
            if vocab_list:
                cmd += ["--vocabulary", ", ".join(vocab_list)]
            cmd.append(str(wp))
            r = subprocess.run(cmd, capture_output=True, text=True)
            m = re.search(r"text:\s*(.*)", r.stdout)
            return m.group(1).strip() if m else ""

        h0 = re.sub(r"\s+", "", _call(None)).lower()
        hp = re.sub(r"\s+", "", _call([nm] + negs)).lower()
        hn = re.sub(r"\s+", "", _call(negs)).lower()
        hit0 = 1 if nm_ns in h0 else 0
        hitp = 1 if nm_ns in hp else 0
        ftr = 1 if any(d in hn for d in neg_ns) else 0
        return hit0, hitp, ftr

    with ThreadPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(_run_one, wav_items))
    n = len(res)
    h0 = sum(x[0] for x in res)
    hp = sum(x[1] for x in res)
    ft = sum(x[2] for x in res)
    return {
        "n_clips": n,
        "zero_hint_hits": h0,
        "zero_hint_recall_pct": round(100.0 * h0 / n, 2),
        "biased_hits": hp,
        "biased_recall_pct": round(100.0 * hp / n, 2),
        "gain_pp": round(100.0 * (hp - h0) / n, 2),
        "ftr_hits": ft,
        "ftr_pct": round(100.0 * ft / n, 2),
    }


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="v512_lineup_bench_"))
    speed_wavs = [(tag, tmp / f"{tag}.wav", prep_wav16(resolve_clip(p, "x1c_hex_0087"), tmp / f"{tag}.wav")) for tag, p in SPEED_CLIPS]

    # Stratified 60-clip Gate 5B slice (every 4th clip across all 240 unseen personas!)
    g5_rows = [
        json.loads(ln)
        for ln in Path("/data/koasr_vnext/v4/audio_extra/names_tts_5500/eval_unseen_persona_names_240.jsonl").read_text().splitlines()
        if ln.strip()
    ]
    all_names = [str((r.get("target_names") or [r.get("target_name")])[0]) for r in g5_rows]
    vocab_items: List[Tuple[Path, str, List[str]]] = []
    for i in range(0, len(g5_rows), 4):
        r = g5_rows[i]
        ap = r["audio_path"]
        if not os.path.isabs(ap):
            ap = os.path.join("/data/koasr_vnext", ap)
        wp = tmp / f"g5_{i:03d}.wav"
        prep_wav16(ap, wp)
        nm = all_names[i]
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
        vocab_res = bench_cpp_vocabulary_60(gguf_str, vocab_items)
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
