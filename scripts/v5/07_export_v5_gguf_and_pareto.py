#!/usr/bin/env python3
"""
07_export_v5_gguf_and_pareto.py — Export V5 Checkpoints (`V5-DropIn PUB`, `V5-DropIn PRO`,
`V5-SubNano 14L`) to Verified `Q8_0` GGUF (`33/33 ts.*` pinned F32) via `export_v4_gguf.py`
and benchmark exact 4-thread CPU Speed (RTF & Peak RSS) in `transcribe-cli`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
from math import gcd
from pathlib import Path

import soundfile as sf
from scipy.signal import resample_poly

EXPORT_WRAPPER = "/data/koasr_vnext/v5/scripts/export_v5_gguf.py"
CLI_BIN = "./transcribe.cpp/build/bin/transcribe-cli"
QUANT_BIN = "./transcribe.cpp/build/bin/transcribe-quantize"
PY_BIN = "/data/koasr_vnext/runs/.venv_cohere_cpu/bin/python"

CLIPS = [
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


def bench_gguf_cpu_4t(gguf_path: Path) -> dict:
    tmp_dir = Path(tempfile.mkdtemp(prefix="v5_pareto_"))
    runs = {}
    for tag, raw_p in CLIPS:
        rp = resolve_clip(raw_p, "x1c_hex_0087")
        w, sr = sf.read(rp, dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        if sr != 16000:
            g = gcd(sr, 16000)
            w = resample_poly(w, 16000 // g, sr // g).astype("float32")
        dur_s = round(len(w) / 16000.0, 3)
        wp = tmp_dir / f"{tag}.wav"
        sf.write(str(wp), w, 16000, subtype="PCM_16")

        cmd = [
            "/usr/bin/time", "-f", "MAXRSS_KB=%M",
            "taskset", "-c", "0,1,3,5",
            CLI_BIN, "-m", str(gguf_path), "--threads", "4", "-l", "ko", "--style", "clean", "-q", str(wp),
        ]
        t0 = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, text=True)
        wall_s = time.perf_counter() - t0
        rss_m = re.search(r"MAXRSS_KB=(\d+)", r.stderr)
        rss_mib = round(int(rss_m.group(1)) / 1024.0, 2) if rss_m else 0.0
        txt = " ".join(ln.strip() for ln in r.stdout.splitlines() if ln.strip() and not ln.startswith("[")).strip()
        runs[tag] = {
            "rc": r.returncode,
            "dur_s": dur_s,
            "wall_s": round(wall_s, 3),
            "rtf": round(wall_s / max(0.01, dur_s), 3),
            "speed_x": round(dur_s / max(0.01, wall_s), 2),
            "rss_mib": rss_mib,
            "text": txt,
        }
    return runs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--out-gguf", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--qtype", type=str, default="q8_0")
    args = ap.parse_args()

    args.out_gguf.parent.mkdir(parents=True, exist_ok=True)
    qtype = args.qtype.upper()
    print(f"=== Exporting {args.ckpt_dir} -> {args.out_gguf} ({qtype}) ===", flush=True)
    tmp_f16 = args.out_gguf.with_suffix(".tmp_f16.gguf")
    try:
        subprocess.run([PY_BIN, EXPORT_WRAPPER, str(args.ckpt_dir), str(tmp_f16), "--variant", args.out_gguf.stem], check=True)
        if qtype == "F16":
            tmp_f16.rename(args.out_gguf)
        else:
            subprocess.run([QUANT_BIN, str(tmp_f16), str(args.out_gguf), "--quant", qtype], check=True)
    finally:
        tmp_f16.unlink(missing_ok=True)
    disk_mib = round(args.out_gguf.stat().st_size / (1024 * 1024), 2)
    digest = sha256_file(args.out_gguf)
    print(f"Exported {args.out_gguf} ({disk_mib} MiB, sha256={digest[:16]}...)", flush=True)

    runs = bench_gguf_cpu_4t(args.out_gguf)
    res = {
        "ckpt_dir": str(args.ckpt_dir),
        "gguf_path": str(args.out_gguf),
        "qtype": args.qtype,
        "disk_mib": disk_mib,
        "sha256": digest,
        "runs": runs,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
