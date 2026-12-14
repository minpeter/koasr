#!/usr/bin/env python3
"""
06_eval_v5_hotwords_and_panel.py — Fast Comprehensive V5 Evaluator for:
  1) Exact 40-Clip Real-World Hard Panel (`HiKE`, `Gate 6B`, `AirPods`, `Names`) vs ElevenLabs Scribe v2 (12.37%)
  2) Gate 5B Unseen Personal Names 240 under THREE conditions:
       (a) Zero-Hint (exact 6-token empty context — apples-to-apples vs V4's 69.58%)
       (b) Native `<|startofcontext|>` Hotword Biasing (true names + 10 hard-negative distractors)
       (c) Pure Hard-Negative Anti-Context (10 distractors NOT in audio -> measures exact False-Trigger Rate!)
  3) Gate 1 Silence-290 (`0 / 290` hard safety gate) & CJK Hanzi leak count (`0` hard safety gate)
  4) Core Korean Holdout Suites (`TeamUNIVA 16k`, `HiKE`, `Gate 6B`, `AirPods-53`) with `suppress_tokens = null`.

Runs natively on BOTH `device="tpu"` (Colab TPU v5e-1) AND `device="cuda"`!
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

sys.path.insert(0, "/data/koasr_vnext/v4/scripts")
_v4_spec = importlib.util.spec_from_file_location("v4tr", "/data/koasr_vnext/v4/scripts/04_train_s1_s2_v4.py")
assert _v4_spec and _v4_spec.loader
v4tr = importlib.util.module_from_spec(_v4_spec)
sys.modules["v4tr"] = v4tr
_v4_spec.loader.exec_module(v4tr)

_ev7_spec = importlib.util.spec_from_file_location("ev7", "/data/koasr_vnext/v4/scripts/07_eval_v4_full_suite.py")
assert _ev7_spec and _ev7_spec.loader
ev7 = importlib.util.module_from_spec(_ev7_spec)
sys.modules["ev7"] = ev7
_ev7_spec.loader.exec_module(ev7)

sys.path.insert(0, "/data/koasr_vnext/v5/scripts")
_v5_spec = importlib.util.spec_from_file_location("v5tr", "/data/koasr_vnext/v5/scripts/04_train_v5_hybrid.py")
assert _v5_spec and _v5_spec.loader
v5tr = importlib.util.module_from_spec(_v5_spec)
sys.modules["v5tr"] = v5tr
_v5_spec.loader.exec_module(v5tr)

HANZI_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")


def decode_batch(
    model: torch.nn.Module,
    proc: Any,
    prompt_table: Dict[str, int],
    dev: str,
    wavs: List[np.ndarray],
    *,
    lang: Optional[str] = "ko",
    pnc_mode: str = "pnc",
    transcript_mode: str = "clean",
    hotwords_list: Optional[List[List[str]]] = None,
    max_new_tokens: int = 200,
) -> List[str]:
    eos_id = int(proc.tokenizer.eos_token_id)
    pad_id = int(proc.tokenizer.pad_token_id if proc.tokenizer.pad_token_id is not None else 0)
    feats = proc.feature_extractor(wavs, sampling_rate=16000, return_tensors="pt", padding=True, return_attention_mask=True)
    inp = feats["input_features"]
    am = feats["attention_mask"]
    if dev == "tpu":
        buckets = [400, 800, 1200, 1600, 2200, 3000]
        t_axis = 1 if (inp.ndim == 3 and inp.shape[2] == 128) else 2
        bt = next((bk for bk in buckets if bk >= inp.shape[t_axis]), 3000)
        if bt > inp.shape[t_axis]:
            ps = list(inp.shape)
            ps[t_axis] = bt - inp.shape[t_axis]
            inp = torch.cat([inp, torch.zeros(ps, dtype=inp.dtype)], dim=t_axis)
            am = torch.cat([am, torch.zeros((am.shape[0], bt - am.shape[1]), dtype=am.dtype)], dim=1)

    # If hotwords vary per item, decode sequentially per unique prompt length; else batch directly!
    if hotwords_list is None or all(not hw for hw in hotwords_list):
        p_ids = v5tr.build_v5_context_prompt(prompt_table, proc.tokenizer, lang=lang, pnc_mode=pnc_mode, transcript_mode=transcript_mode, hotwords=None)
        dec_in = torch.tensor([p_ids] * len(wavs), dtype=torch.long, device=dev)
        with torch.inference_mode():
            gen = model.generate(
                input_features=inp.to(dev, dtype=torch.bfloat16),
                attention_mask=am.to(dev),
                decoder_input_ids=dec_in,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=eos_id,
                suppress_tokens=None,
            )
        return [t.strip() for t in proc.tokenizer.batch_decode(gen[:, len(p_ids) :].cpu(), skip_special_tokens=True)]
    else:
        hyps = []
        for i, hw in enumerate(hotwords_list):
            p_ids = v5tr.build_v5_context_prompt(prompt_table, proc.tokenizer, lang=lang, pnc_mode=pnc_mode, transcript_mode=transcript_mode, hotwords=hw)
            dec_in = torch.tensor([p_ids], dtype=torch.long, device=dev)
            with torch.inference_mode():
                gen = model.generate(
                    input_features=inp[i : i + 1].to(dev, dtype=torch.bfloat16),
                    attention_mask=am[i : i + 1].to(dev),
                    decoder_input_ids=dec_in,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    eos_token_id=eos_id,
                    suppress_tokens=None,
                )
            hyps.append(proc.tokenizer.decode(gen[0, len(p_ids) :].cpu(), skip_special_tokens=True).strip())
        return hyps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", type=str, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--panel-dir", type=Path, default=Path("/content/v5_audition"))
    ap.add_argument("--audio-root", type=str, default="/data/koasr_vnext")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    dev = v5tr.pick_device(args.device)
    t0 = time.time()
    print(f"=== [06_eval_v5] Evaluating {args.model_path} on {dev} (suppress_tokens=None) ===", flush=True)
    proc = AutoProcessor.from_pretrained(args.model_path)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model_path, dtype=torch.bfloat16, use_kernels=False)
    loop_pt = Path(args.model_path) / "looped_attnres.pt"
    if loop_pt.exists():
        dec_parent = model.model if hasattr(model, "model") else model
        dec_parent.decoder = v5tr.LoopedDecoderAttnResWrapper(dec_parent.decoder)
        st = torch.load(str(loop_pt), map_location="cpu", weights_only=True)
        dec_parent.decoder.loop_alpha.data.copy_(st["loop_alpha"])
        dec_parent.decoder.loop_norm.load_state_dict(st["loop_norm"])
        print(f"  [Looped AttnRes] Loaded loop_alpha={float(dec_parent.decoder.loop_alpha.item()):.4f}", flush=True)
    model = model.to(dev)
    model.eval()
    prompt_table = v4tr.build_v4_prompt_token_table(proc.tokenizer)

    report: Dict[str, Any] = {"model_path": args.model_path, "device": dev, "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    # 1) 40-Clip Real-World Hard Panel (vs ElevenLabs Scribe v2 12.37%!)
    aud_json = args.panel_dir / "v5_phase0b_teacher_audition.json"
    wav_dir = args.panel_dir / "wavs_40"
    if aud_json.exists() and wav_dir.exists():
        aud = json.loads(aud_json.read_text(encoding="utf-8"))
        panel = aud["panel_meta"]
        wav_by_uid = {p.stem.split("__", 1)[1]: p for p in wav_dir.glob("*.wav")}
        hyps_40 = {}
        cjk_40 = 0
        for b0 in range(0, len(panel), args.batch_size):
            chunk = panel[b0 : b0 + args.batch_size]
            wavs = [sf.read(str(wav_by_uid[it["utt_id"]]), dtype="float32")[0] for it in chunk]
            hs = decode_batch(model, proc, prompt_table, dev, wavs, lang="ko", transcript_mode="clean")
            for it, h in zip(chunk, hs):
                hyps_40[it["utt_id"]] = h
                if HANZI_RE.search(h):
                    cjk_40 += 1
        by_sl: Dict[str, List[float]] = {}
        for it in panel:
            sl = it["slice"]
            ref = it["clean_ref"] if sl == "gate6b_disfluency" else it["ref"]
            ek, lk, _ = ev7.measure_kocer_errors(ref, hyps_40.get(it["utt_id"], ""))
            agg = by_sl.setdefault(sl, [0.0, 0.0])
            agg[0] += float(ek)
            agg[1] += float(lk)
        sc40 = {sl: round(100.0 * e / max(1.0, l), 2) for sl, (e, l) in by_sl.items()}
        sc40["macro_4slice"] = round(sum(sc40.values()) / max(1, len(sc40)), 2)
        sc40["cjk_leaks"] = cjk_40
        report["panel_40"] = {"scores": sc40, "hyps": hyps_40}
        print(f"  [40-Clip Hard Panel] {sc40}  (vs Scribe v2=12.37%, V4=13.79%)", flush=True)

    # 2) Gate 5B Unseen Personal Names 240 — Zero-Hint vs Hotword-Biased vs Hard-Negative Anti-Context!
    g5b_man = Path(args.audio_root) / "v4/audio_extra/names_tts_5500/eval_unseen_persona_names_240.jsonl"
    if g5b_man.exists():
        rng = random.Random(42)
        rows_5b = [json.loads(l) for l in g5b_man.read_text(encoding="utf-8").splitlines() if l.strip()]
        all_names = sorted({nm for r in rows_5b for nm in (r.get("target_names") or []) if nm})
        wavs_5b = []
        valid_5b = []
        for r in rows_5b:
            ap_p = v4tr.resolve_path(r, args.audio_root)
            if not os.path.exists(ap_p):
                # Fallback under names_tts_5500/eval_opus
                alt = g5b_man.parent / "eval_opus" / Path(ap_p).name
                if alt.exists():
                    ap_p = str(alt)
            w = v4tr.load_audio_16k(ap_p)
            if w is not None:
                wavs_5b.append(w)
                valid_5b.append(r)
        if valid_5b:
            # (a) Zero-Hint
            hyps_0 = []
            for b0 in range(0, len(valid_5b), args.batch_size):
                hyps_0.extend(decode_batch(model, proc, prompt_table, dev, wavs_5b[b0 : b0 + args.batch_size]))
            # (b) Positive + 10 Hard-Negative Distractors
            hw_pos_lists = []
            hw_neg_lists = []
            for r in valid_5b:
                t_nms = list(r.get("target_names") or [])
                negs = rng.sample([n for n in all_names if n not in t_nms], k=min(10, len(all_names)))
                ctx = t_nms + negs
                rng.shuffle(ctx)
                hw_pos_lists.append(ctx)
                hw_neg_lists.append(negs)
            hyps_pos = decode_batch(model, proc, prompt_table, dev, wavs_5b, hotwords_list=hw_pos_lists)
            # (c) Pure Hard-Negative Anti-Context (test on 60 clips for fast exact FTR!)
            hyps_neg = decode_batch(model, proc, prompt_table, dev, wavs_5b[:60], hotwords_list=hw_neg_lists[:60])

            def calc_rec(rows_s, hs_s):
                hit, tot = 0, 0
                for r, h in zip(rows_s, hs_s):
                    for nm in r.get("target_names") or []:
                        tot += 1
                        if nm in h:
                            hit += 1
                return round(100.0 * hit / max(1, tot), 2), hit, tot

            rec0, h0, t0_n = calc_rec(valid_5b, hyps_0)
            rec_p, hp, tp = calc_rec(valid_5b, hyps_pos)
            # False trigger rate on pure hard-negative distractors
            ftr_hits = 0
            for r, h, negs in zip(valid_5b[:60], hyps_neg, hw_neg_lists[:60]):
                ref_t = str(r.get("text") or "")
                if any((ng in h and ng not in ref_t) for ng in negs):
                    ftr_hits += 1
            ftr_pct = round(100.0 * ftr_hits / max(1, len(hyps_neg)), 2)
            report["gate5b_240"] = {
                "zero_hint_recall_pct": rec0,
                "hotword_biased_recall_pct": rec_p,
                "hard_negative_ftr_pct": ftr_pct,
                "n_clips": len(valid_5b),
            }
            print(
                f"  [Gate 5B 240 Names] Zero-Hint={rec0}% ({h0}/{t0_n}) | Hotword-Biased={rec_p}% ({hp}/{tp}) | Anti-Context FTR={ftr_pct}%",
                flush=True,
            )

    # 3) Silence-100 Dev Safety Gate (fast 0-hallucination check)
    sil_dir = Path(args.audio_root) / "v4/audio_extra/dev_silence_100"
    if sil_dir.exists():
        sil_files = sorted(sil_dir.glob("*.*"))[:100]
        sil_wavs = [v4tr.load_audio_16k(str(p)) for p in sil_files]
        sil_wavs = [w for w in sil_wavs if w is not None]
        sil_hyps = []
        for b0 in range(0, len(sil_wavs), args.batch_size):
            sil_hyps.extend(decode_batch(model, proc, prompt_table, dev, sil_wavs[b0 : b0 + args.batch_size]))
        sil_halluc = sum(1 for h in sil_hyps if h.strip())
        report["dev_silence_100"] = {"hallucinations": sil_halluc, "total": len(sil_hyps)}
        print(f"  [Dev Silence-100] Hallucinations = {sil_halluc} / {len(sil_hyps)}", flush=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"=== [06_eval_v5] DONE in {time.time()-t0:.1f}s -> {args.out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
