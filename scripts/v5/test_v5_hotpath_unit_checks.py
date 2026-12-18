#!/usr/bin/env python3
"""
test_v5_hotpath_unit_checks.py — Unit & Parity Tests for KoASR V5 Tier-2 Hot-Path Optimizations:
  1. `02a_tpu_harvest_emilia_ccby.py` — in-process MP3->16kHz Opus transcoding (0 ffmpeg spawns)
  2. `13_bench_v512_lineup_pareto_and_vocab.py` — grouped `transcribe-cli --batch` hotword eval (7 vs 180 loads)
  3. `08_eval_v5_gguf_full_suite.py` — parallel temp-WAV prep (bit-exact scipy parity + batch_header handling)

Run on CPU:
    /data/koasr_vnext/runs/.venv_cpu_eval/bin/python scripts/v5/test_v5_hotpath_unit_checks.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import stat
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, List, Tuple
from unittest import mock

import numpy as np
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def _load_mod(mod_name: str, filename: str) -> Any:
    return importlib.import_module(Path(filename).stem)


m02a = _load_mod("v5_02a", "02a_tpu_harvest_emilia_ccby.py")
m08 = _load_mod("v5_08", "08_eval_v5_gguf_full_suite.py")
m13 = _load_mod("v5_13", "13_bench_v512_lineup_pareto_and_vocab.py")


def _make_test_mp3_bytes(td: Path, sr: int = 24000, channels: int = 1, dur_s: float = 2.0, freq: float = 440.0) -> bytes:
    t = np.linspace(0.0, dur_s, int(sr * dur_s), endpoint=False, dtype=np.float32)
    sig = 0.4 * np.sin(2.0 * np.pi * freq * t) + 0.2 * np.sin(2.0 * np.pi * (freq * 1.5) * t)
    if channels == 2:
        sig = np.stack([sig, 0.8 * sig], axis=-1)
    wav_p = td / f"src_{sr}_{channels}ch_{int(freq)}.wav"
    mp3_p = td / f"src_{sr}_{channels}ch_{int(freq)}.mp3"
    sf.write(str(wav_p), sig, sr, subtype="PCM_16")
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(wav_p), "-b:a", "64k", str(mp3_p)],
        check=True,
    )
    return mp3_p.read_bytes()


def test_02a_inprocess_mp3_to_opus_and_fallback() -> None:
    with tempfile.TemporaryDirectory(prefix="koasr_test_02a_") as td_s:
        td = Path(td_s)
        mp3_mono = _make_test_mp3_bytes(td, sr=24000, channels=1, dur_s=2.0, freq=440.0)
        mp3_stereo = _make_test_mp3_bytes(td, sr=44100, channels=2, dur_s=1.8, freq=523.25)

        ref_mono = td / "ref_mono.opus"
        ref_stereo = td / "ref_stereo.opus"
        assert m02a.transcode_mp3_bytes_to_opus(mp3_mono, ref_mono, backend="ffmpeg")
        assert m02a.transcode_mp3_bytes_to_opus(mp3_stereo, ref_stereo, backend="ffmpeg")

        # 1. Verify auto backend uses ZERO subprocess spawns
        def _forbid_subprocess(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Unexpected subprocess.run call in in-process mode!")

        with mock.patch.object(m02a.subprocess, "run", side_effect=_forbid_subprocess):
            out_auto_mono = td / "auto_mono.opus"
            out_auto_stereo = td / "auto_stereo.opus"
            assert m02a.transcode_mp3_bytes_to_opus(mp3_mono, out_auto_mono, backend="auto")
            assert m02a.transcode_mp3_bytes_to_opus(mp3_stereo, out_auto_stereo, backend="auto")

            # Verify multi-threaded safety with zero subprocesses
            def _worker(idx: int) -> bool:
                return m02a.transcode_mp3_bytes_to_opus(
                    mp3_mono if idx % 2 == 0 else mp3_stereo,
                    td / f"par_{idx:02d}.opus",
                    backend="auto",
                )

            with ThreadPoolExecutor(max_workers=8) as ex:
                assert all(ex.map(_worker, range(8)))

            # Verify in-process PCM decode helper
            pcm_inproc = m02a.decode_audio_bytes_to_pcm16k(mp3_mono, backend="auto")
            assert pcm_inproc is not None and len(pcm_inproc) > 16000

        # 2. Verify acoustic parity against ffmpeg reference
        for ref_p, test_p in [(ref_mono, out_auto_mono), (ref_stereo, out_auto_stereo)]:
            w_ref, sr_ref = sf.read(str(ref_p), dtype="float32")
            w_tst, sr_tst = sf.read(str(test_p), dtype="float32")
            assert sr_ref == 16000 and sr_tst == 16000
            assert w_tst.ndim == 1
            assert abs(len(w_ref) - len(w_tst)) <= 480  # <= 30ms Opus frame padding tolerance
            n = min(len(w_ref), len(w_tst))
            corr = float(np.corrcoef(w_ref[:n], w_tst[:n])[0, 1])
            assert corr > 0.98, f"Low correlation vs ffmpeg reference: {corr:.5f}"

        # 3. Verify soundfile in-process backend explicitly if libsndfile supports MP3/Opus
        if m02a.sf is not None and (m02a.soxr is not None or m02a._scipy_resample_poly is not None):
            with mock.patch.object(m02a.subprocess, "run", side_effect=_forbid_subprocess):
                out_sf = td / "sf_mono.opus"
                assert m02a.transcode_mp3_bytes_to_opus(mp3_mono, out_sf, backend="soundfile")
                w_sf, sr_sf = sf.read(str(out_sf), dtype="float32")
                assert sr_sf == 16000 and len(w_sf) > 16000

        # 4. Verify transcode_batch_to_opus with ProcessPoolExecutor
        batch_items = [(mp3_mono if i % 2 == 0 else mp3_stereo, td / f"batch_{i:02d}.opus") for i in range(4)]
        assert all(m02a.transcode_batch_to_opus(batch_items, max_workers=2, backend="auto"))
        for _, bp in batch_items:
            w_b, sr_b = sf.read(str(bp), dtype="float32")
            assert sr_b == 16000 and len(w_b) > 16000

        # 5. Verify clean ffmpeg fallback when both av and sf are unavailable
        out_fb = td / "fallback.opus"
        with mock.patch.object(m02a, "av", None), mock.patch.object(m02a, "sf", None):
            assert m02a.transcode_mp3_bytes_to_opus(mp3_mono, out_fb, backend="auto")
            assert out_fb.exists() and out_fb.stat().st_size > 200

    print("PASS: test_02a_inprocess_mp3_to_opus_and_fallback")


def _write_fake_transcribe_cli(td: Path, spawn_log: Path) -> Path:
    """Create a deterministic fake transcribe-cli supporting single-file and --batch --batch-jsonl."""
    cli = td / "fake_transcribe_cli.py"
    cli.write_text(
        f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path

args = sys.argv[1:]
with open({str(spawn_log)!r}, "a", encoding="utf-8") as logf:
    logf.write(json.dumps(args) + "\\n")

batch_file = None
vocab_terms = []
batch_jsonl = False
i = 0
while i < len(args):
    a = args[i]
    if a == "--batch":
        batch_file = args[i + 1]
        i += 2
    elif a == "--batch-jsonl":
        batch_jsonl = True
        i += 1
    elif a == "--vocabulary":
        vocab_terms.extend([t.strip() for t in args[i + 1].split(",") if t.strip()])
        i += 2
    elif a in ("-m", "--threads", "-l", "--style", "--timestamps"):
        i += 2
    else:
        i += 1

def infer(wav_path: str) -> str:
    stem = Path(wav_path).stem  # e.g. clip_000__이름00
    idx_s, target = stem.split("__", 1)
    idx = int(idx_s.split("_")[1])
    # Deterministic behavior:
    # - even clips are already recognized without hints
    # - odd clips need target in vocab_terms to be recognized
    # - clip 0 triggers a false positive if distractor "이름025" is in vocab_terms without target
    if idx % 2 == 0:
        if target not in vocab_terms and "이름025" in vocab_terms and idx == 0:
            return "이름025님 안녕하세요"
        return f"{{target}}님 안녕하세요"
    if target in vocab_terms:
        return f"{{target}}님 안녕하세요"
    return "미인식 발화"

if batch_file:
    paths = [ln.strip() for ln in Path(batch_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if batch_jsonl:
        print(json.dumps({{"type": "batch_header", "load_ms": 120.5}}))
        for p in paths:
            print(json.dumps({{"file": p, "text": infer(p), "mel_ms": 1.0, "encode_ms": 2.0, "decode_ms": 3.0}}, ensure_ascii=False))
    else:
        for p in paths:
            print(f"  text: {{infer(p)}}")
else:
    wav_path = args[-1]
    print(f"text: {{infer(wav_path)}}")
""",
        encoding="utf-8",
    )
    cli.chmod(cli.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return cli


def test_13_hotword_batch_grouping_and_parity() -> None:
    with tempfile.TemporaryDirectory(prefix="koasr_test_13_") as td_s:
        td = Path(td_s)
        spawn_log = td / "spawns.jsonl"
        fake_cli = _write_fake_transcribe_cli(td, spawn_log)

        # Build 60 clips with 55 unique target names (mirroring real Gate 5B 60-clip slice!)
        all_names = [f"이름{i:03d}" for i in range(200)]
        clip_entries: List[Tuple[Path, str]] = []
        for idx in range(60):
            nm = all_names[idx if idx < 55 else idx - 55]
            wp = td / f"clip_{idx:03d}__{nm}.wav"
            wp.write_bytes(b"RIFF")
            clip_entries.append((wp, nm))

        pooled_items = m13.build_pooled_vocab_items(clip_entries, all_names, pool_size=20)
        assert len(pooled_items) == 60
        pos_groups = set()
        neg_groups = set()
        for wp, nm, pos_v, neg_v in pooled_items:
            assert len(pos_v) == 20 and len(set(pos_v)) == 20 and nm in pos_v
            assert len(neg_v) == 19 and len(set(neg_v)) == 19 and nm not in neg_v
            pos_groups.add(tuple(pos_v))
            neg_groups.add(tuple(neg_v))
        assert len(pos_groups) == 3, f"Expected 3 pos pools, got {len(pos_groups)}"
        assert len(neg_groups) == 3, f"Expected 3 neg pools, got {len(neg_groups)}"

        res = m13.bench_cpp_vocabulary_60(
            "dummy.gguf",
            pooled_items,
            n_workers=4,
            threads_per_worker=2,
            cli_bin=str(fake_cli),
        )
        spawns = [json.loads(ln) for ln in spawn_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert res["cli_spawns"] == 7, f"Expected 7 spawns (1+3+3), got {res['cli_spawns']}"
        assert len(spawns) == 7, f"Actual subprocess spawns={len(spawns)} != 7"
        assert res["n_clips"] == 60
        assert res["zero_hint_hits"] == 30  # even indices 0,2,...,58
        assert res["biased_hits"] == 60     # all 60 recognized with target in pool
        assert res["gain_pp"] == 50.0
        assert res["ftr_hits"] == 1         # clip 0 false-triggered on 이름25 in pool 1
        assert res["ftr_pct"] == round(100.0 / 60.0, 2)

        # Also verify legacy 3-tuple API compatibility (6 clips sharing 2 neg lists)
        spawn_log.unlink()
        shared_neg_a = [f"이름{k:03d}" for k in range(100, 119)]
        legacy_items = [(clip_entries[k][0], clip_entries[k][1], shared_neg_a) for k in range(4)]
        res_leg = m13.bench_cpp_vocabulary_60(
            "dummy.gguf",
            legacy_items,
            n_workers=2,
            threads_per_worker=2,
            cli_bin=str(fake_cli),
        )
        assert res_leg["n_clips"] == 4
        assert res_leg["zero_hint_hits"] == 2
        assert res_leg["biased_hits"] == 4
        assert res_leg["ftr_hits"] == 0
        # 1 zero-hint batch + 4 unique pos vocabs + 1 shared neg batch = 6 (vs 12 unbatched)
        assert res_leg["cli_spawns"] == 6

    print("PASS: test_13_hotword_batch_grouping_and_parity")


def test_08_parallel_wav_prep_bit_exact_and_batch_header() -> None:
    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory(prefix="koasr_test_08_") as td_s:
        td = Path(td_s)
        # Mixed realistic inputs: 48k stereo, 44.1k mono, 24k mono, 16k mono, empty clip, file path
        file_wav = td / "disk_24k.wav"
        sf.write(str(file_wav), (0.3 * rng.standard_normal(24000)).astype(np.float32), 24000, subtype="PCM_16")

        audios = [
            (0.3 * rng.standard_normal((48000 * 2, 2)).astype(np.float32), 48000),
            (0.3 * rng.standard_normal(44100 * 2).astype(np.float32), 44100),
            (0.3 * rng.standard_normal(24000 * 3).astype(np.float32), 24000),
            (0.3 * rng.standard_normal(16000 * 2).astype(np.float32), 16000),
            (np.zeros(0, dtype=np.float32), 16000),
            file_wav,
            str(file_wav),
        ]
        # Repeat to 21 items to exercise multi-thread scheduling
        audios = audios * 3

        d_ser = td / "serial"
        d_par = td / "parallel"
        d_ser.mkdir()
        d_par.mkdir()

        paths_ser = m08.prepare_wav_batch(audios, d_ser, max_workers=1, resampler="scipy")
        paths_par = m08.prepare_wav_batch(audios, d_par, max_workers=8, resampler="scipy")

        assert len(paths_ser) == len(paths_par) == len(audios)
        for p_s, p_p in zip(paths_ser, paths_par):
            h_s = hashlib.sha256(Path(p_s).read_bytes()).hexdigest()
            h_p = hashlib.sha256(Path(p_p).read_bytes()).hexdigest()
            assert h_s == h_p, f"WAV byte mismatch between serial and parallel: {p_s} vs {p_p}"

        # Also verify soxr determinism & waveform parity when installed
        if m08.soxr is not None:
            d_soxr_a = td / "soxr_a"
            d_soxr_b = td / "soxr_b"
            d_soxr_a.mkdir()
            d_soxr_b.mkdir()
            ps_a = m08.prepare_wav_batch(audios[:7], d_soxr_a, max_workers=4, resampler="soxr")
            ps_b = m08.prepare_wav_batch(audios[:7], d_soxr_b, max_workers=4, resampler="soxr")
            for pa, pb, ps in zip(ps_a, ps_b, paths_ser[:7]):
                assert Path(pa).read_bytes() == Path(pb).read_bytes(), "soxr non-deterministic!"
                wa, sra = sf.read(pa, dtype="float32")
                ws, srs = sf.read(ps, dtype="float32")
                assert sra == srs == 16000
                if np.std(ws) > 1e-6:
                    n = min(len(wa), len(ws))
                    corr = float(np.corrcoef(wa[:n], ws[:n])[0, 1])
                    assert corr > 0.98, f"soxr vs scipy correlation too low: {corr:.6f}"

        # Verify _run_chunk skips batch_header even when JSONL omits file field
        wrapper = m08.TranscribeCliGGUFWrapper("dummy.gguf", n_workers=1, threads_per_worker=2)
        fake_stdout = "\n".join([
            json.dumps({"type": "batch_header", "load_ms": 99.5}),
            json.dumps({"text": "첫 번째 발화"}, ensure_ascii=False),
            json.dumps({"text": "두 번째 발화"}, ensure_ascii=False),
        ])
        with mock.patch.object(m08.subprocess, "run", return_value=mock.Mock(stdout=fake_stdout, returncode=0)):
            out = wrapper._run_chunk([str(d_ser / "u_000000.wav"), str(d_ser / "u_000001.wav")], "ko", "clean")
        assert out == ["첫 번째 발화", "두 번째 발화"], f"Unexpected _run_chunk output: {out}"

    print("PASS: test_08_parallel_wav_prep_bit_exact_and_batch_header")


def main() -> int:
    test_02a_inprocess_mp3_to_opus_and_fallback()
    test_13_hotword_batch_grouping_and_parity()
    test_08_parallel_wav_prep_bit_exact_and_batch_header()
    print("=== ALL V5 HOT-PATH UNIT & PARITY TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
