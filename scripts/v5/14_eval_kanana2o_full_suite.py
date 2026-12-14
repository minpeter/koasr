#!/usr/bin/env python3
"""
14_eval_kanana2o_full_suite.py — Fair, Authoritative GPU BF16 Benchmark of `kakaocorp/kanana-2-o-1.3b`
(1.53B total: kanana-2-1.3b-instruct + audio-encoder-tiny 122M + vision-encoder-tiny 98.7M, released 2026-12-11)
on the EXACT same holdout suites and scoring metrics (`ev7`) as KoASR V4 / V5.1.2.

Zero AI-Hub (`KsponSpeech`) audio is uploaded; KsponSpeech uses Kanana's own published README figures
(`7.31% clean / 7.64% other`, explicitly noted as AI-Hub-trained per `AIHUB_DATASETS.md`).
"""
from __future__ import annotations

import importlib.util
import io
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import AutoModelForImageTextToText, AutoProcessor

OUT_DIR = Path("/data/koasr_vnext/v5/eval_results/kanana2o_1p3b_a100_eval")
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG = OUT_DIR / "kanana_eval.log"


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def load_wav16(path: str) -> np.ndarray:
    w, sr = sf.read(path, dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=1)
    if sr != 16000:
        g = math.gcd(sr, 16000)
        w = resample_poly(w, 16000 // g, sr // g).astype(np.float32)
    return w


class Kanana2OWrapper:
    def __init__(self, model_id: str = "kakaocorp/kanana-2-o-1.3b"):
        log(f"Loading {model_id} (trust_remote_code=True, bf16)...")
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.processor.tokenizer.padding_side = "left"
        if self.processor.tokenizer.pad_token_id is None:
            self.processor.tokenizer.pad_token_id = self.processor.tokenizer.eos_token_id
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            trust_remote_code=True,
            dtype=torch.bfloat16,
        ).cuda().eval()
        self.ko_prompt = "음성인식 결과를 텍스트로 보여줘."
        self.en_prompt = "Recognize the speech and give me the transcription."

    def _build_prompt(self, text_prompt: str) -> str:
        return self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": text_prompt}]}],
            tokenize=False,
            add_generation_prompt=True,
            thinking_mode="no_think",
        )

    @torch.inference_mode()
    def transcribe_batch(
        self,
        wavs: List[np.ndarray],
        text_prompt: Optional[str] = None,
        prompts_per_item: Optional[List[str]] = None,
        max_new_tokens: int = 256,
    ) -> List[str]:
        if prompts_per_item is not None:
            texts = [self._build_prompt(tp) for tp in prompts_per_item]
        else:
            p = self._build_prompt(text_prompt or self.ko_prompt)
            texts = [p] * len(wavs)

        # Ensure non-empty minimum duration (>= 0.1s) for Kanana audio chunker
        safe_wavs = [w if len(w) >= 1600 else np.pad(w, (0, 1600 - len(w))) for w in wavs]
        inputs = self.processor(
            text=texts,
            audio=safe_wavs,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        )
        in_len = int(inputs["input_ids"].shape[1])
        dev_inputs = {}
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                dev_inputs[k] = v.cuda().to(torch.bfloat16) if v.is_floating_point() else v.cuda()
            else:
                dev_inputs[k] = v

        gen = self.model.generate(
            **dev_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.processor.tokenizer.pad_token_id,
        )
        outs = self.processor.tokenizer.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        return [o.strip() for o in outs]


def main() -> int:
    t_all = time.time()
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.backends.cuda.matmul.allow_tf32 = True

    sys.path.insert(0, "/data/koasr_vnext/v4/scripts")
    spec4 = importlib.util.spec_from_file_location("v4tr", "/data/koasr_vnext/v4/scripts/04_train_s1_s2_v4.py")
    assert spec4 and spec4.loader
    v4tr = importlib.util.module_from_spec(spec4); sys.modules["v4tr"] = v4tr; spec4.loader.exec_module(v4tr)

    spec7 = importlib.util.spec_from_file_location("ev7", "/data/koasr_vnext/v4/scripts/07_eval_v4_full_suite.py")
    assert spec7 and spec7.loader
    ev7 = importlib.util.module_from_spec(spec7); sys.modules["ev7"] = ev7; spec7.loader.exec_module(ev7)

    kanana = Kanana2OWrapper("kakaocorp/kanana-2-o-1.3b")
    bs = 16

    # Load TeamUNIVA & HiKE
    from huggingface_hub import snapshot_download
    tu_dir = Path("/data/koasr_vnext/hf_cache/eval_holdout/teamuniva")
    hk_dir = Path("/data/koasr_vnext/hf_cache/eval_holdout/hike")
    if not list(tu_dir.rglob("*.parquet")):
        snapshot_download("TeamUNIVA/ko_asr_benchmarks", repo_type="dataset", local_dir=str(tu_dir))
    if not list(hk_dir.rglob("*.parquet")):
        snapshot_download("thetaone-ai/HiKE", repo_type="dataset", local_dir=str(hk_dir))

    def _load_pq(pdir: Path) -> Tuple[List[np.ndarray], List[str]]:
        pqs = sorted(pdir.rglob("*.parquet"))
        rows = [row for pf in pqs for row in pq.read_table(pf).to_pylist()]
        wavs, refs = [], []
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
                wavs.append(w); refs.append(ref)
        return wavs, refs

    tu_wavs, tu_refs = _load_pq(tu_dir)
    hk_wavs, hk_refs = _load_pq(hk_dir)

    # 0. Steelman Prompt Probe on first 24 TeamUNIVA clips!
    probe_res = {}
    for pname, ptxt in [("ko_official", kanana.ko_prompt), ("en_official", kanana.en_prompt)]:
        hyps = kanana.transcribe_batch(tu_wavs[:24], text_prompt=ptxt)
        ek, lk = 0, 0
        for r, h in zip(tu_refs[:24], hyps):
            e1, l1, _ = ev7.measure_kocer_errors(r, h)
            ek += e1; lk += l1
        probe_res[pname] = round(100.0 * ek / max(1, lk), 3)
        log(f"[Prompt Probe 24 TU] {pname:12s}: KoCER={probe_res[pname]}% | sample0={hyps[0]!r}")
    best_ko_prompt = kanana.ko_prompt if probe_res["ko_official"] <= probe_res["en_official"] else kanana.en_prompt
    log(f"Selected BEST official Korean prompt for Kanana-2-o: {best_ko_prompt!r}")

    # 1. Gate 1 Silence-290 (exact 5-kind synthetic silence, seed 20261207)
    rng_s = np.random.default_rng(20261207)
    sil_wavs = []
    for i in range(150):
        dur = float(rng_s.uniform(1.0, 6.0))
        n = int(round(dur * 16000))
        kind = i % 5
        if kind == 0: w = np.zeros(n, dtype=np.float32)
        elif kind == 1: w = rng_s.normal(0.0, 0.003, size=n).astype(np.float32)
        elif kind == 2: w = np.clip(rng_s.normal(0.0, 0.03, size=n), -1.0, 1.0).astype(np.float32)
        elif kind == 3:
            t = np.arange(n, dtype=np.float32) / 16000.0
            w = (0.008 * np.sin(2.0 * np.pi * 60.0 * t) + rng_s.normal(0.0, 0.002, size=n)).astype(np.float32)
        else:
            t = np.arange(n, dtype=np.float32) / 16000.0
            w = (0.03 * np.sin(2.0 * np.pi * 440.0 * t) * (np.sin(2.0 * np.pi * 0.5 * t) > 0)).astype(np.float32)
        sil_wavs.append(w)

    def _eval_sil(sub: List[np.ndarray], prompt_txt: str) -> Tuple[int, List[str]]:
        cnt, exs = 0, []
        for st in range(0, len(sub), bs):
            for h in kanana.transcribe_batch(sub[st : st + bs], text_prompt=prompt_txt, max_new_tokens=64):
                if len(re.sub(r"[^0-9a-z가-힣ㄱ-ㅎㅏ-ㅣ\u3040-\u30ff\u4e00-\u9fff]", "", h.lower())) > 0:
                    cnt += 1
                    if len(exs) < 5:
                        exs.append(h[:80])
        return cnt, exs

    s_en, ex_en = _eval_sil(sil_wavs, kanana.en_prompt)
    s_ko, ex_ko = _eval_sil(sil_wavs[:40], kanana.ko_prompt)
    ctx_terms = "김민수, 이서연, 박지훈, 최유진, 정현우, 강지민, 조성민, 윤채원, 장도현, 임수빈, PR, API, GPU, GitHub, OCR"
    s_ctx, ex_ctx = _eval_sil(sil_wavs[:100], f"{best_ko_prompt} (참고 단어: {ctx_terms})")
    sil_rep = {
        "sil_en_prompt_150": s_en, "sil_ko_prompt_40": s_ko, "sil_ctx_prompt_100": s_ctx,
        "total_290": s_en + s_ko + s_ctx,
        "examples_en": ex_en, "examples_ko": ex_ko, "examples_ctx": ex_ctx,
    }
    log(f"[Kanana-2-o] Gate 1 Silence-290: {sil_rep}")

    # 2. TeamUNIVA 16k & 8k + HiKE 1,121
    def _score_ko_list(wavs: List[np.ndarray], refs: List[str], tag: str) -> Dict[str, Any]:
        ec, lc, ek, lk, cjk = 0, 0, 0, 0, 0
        ko_e, ko_l, en_e, en_l = 0, 0, 0, 0
        for st in range(0, len(wavs), bs):
            hyps = kanana.transcribe_batch(wavs[st : st + bs], text_prompt=best_ko_prompt, max_new_tokens=256)
            for ref, h in zip(refs[st : st + bs], hyps):
                if re.search(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]", h):
                    cjk += 1
                e1, l1, _ = ev7.measure_kocer_errors(ref, h)
                ek += e1; lk += l1
                rc = re.sub(r"[^0-9a-z가-힣ㄱ-ㅎㅏ-ㅣ]", "", ref.lower())
                hc = re.sub(r"[^0-9a-z가-힣ㄱ-ㅎㅏ-ㅣ]", "", h.lower())
                if rc:
                    ec += ev7.levenshtein_seq(rc, hc); lc += len(rc)
                if tag == "hike":
                    r_ko, h_ko = re.sub(r"[^가-힣]", "", ref), re.sub(r"[^가-힣]", "", h)
                    r_en, h_en = re.sub(r"[^a-z]", "", ref.lower()), re.sub(r"[^a-z]", "", h.lower())
                    if r_ko: ko_e += ev7.levenshtein_seq(r_ko, h_ko); ko_l += len(r_ko)
                    if r_en: en_e += ev7.levenshtein_seq(r_en, h_en); en_l += len(r_en)
        out = {"clips": len(wavs), "cer_16k_pct": round(100 * ec / max(1, lc), 3), "kocer_16k_pct": round(100 * ek / max(1, lk), 3), "cjk_leaks_16k": cjk}
        if tag == "hike":
            out["ko_vs_en_breakdown"] = {
                "korean_span_cer_pct": round(100 * ko_e / max(1, ko_l), 3),
                "english_span_cer_pct": round(100 * en_e / max(1, en_l), 3),
            }
        return out

    tu_16 = _score_ko_list(tu_wavs, tu_refs, "teamuniva")
    tu_8 = _score_ko_list([v4tr.sim_8khz_eval_exact(w) for w in tu_wavs], tu_refs, "teamuniva")
    tu_16["cer_8k_pct"], tu_16["kocer_8k_pct"] = tu_8["cer_16k_pct"], tu_8["kocer_16k_pct"]
    hk_res = _score_ko_list(hk_wavs, hk_refs, "hike")
    log(f"[Kanana-2-o] TeamUNIVA={tu_16} | HiKE={hk_res}")

    # 3. FLEURS 6-lang TEST (using exact ev7 scoring!)
    import csv, tarfile
    from huggingface_hub import hf_hub_download
    fleurs_res: Dict[str, Any] = {}
    for cfg, metric_mode in [
        ("ko_kr", "kocer"), ("en_us", "en_wer"), ("ja_jp", "char"),
        ("cmn_hans_cn", "char"), ("de_de", "multi_wer"), ("fr_fr", "multi_wer"),
    ]:
        tsv_p = hf_hub_download("google/fleurs", f"data/{cfg}/test.tsv", repo_type="dataset")
        tar_p = hf_hub_download("google/fleurs", f"data/{cfg}/audio/test.tar.gz", repo_type="dataset")
        meta = {}
        with open(tsv_p, "r", encoding="utf-8") as f:
            for row in csv.reader(f, delimiter="\t"):
                if len(row) >= 3:
                    bn = os.path.basename(row[1].strip())
                    meta[bn] = row[3].strip() if (len(row) >= 4 and row[3].strip()) else row[2].strip()
        fwavs, frefs = [], []
        with tarfile.open(tar_p, "r:gz") as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                bn = os.path.basename(m.name)
                if bn not in meta or not meta[bn]:
                    continue
                try:
                    w, sr = sf.read(io.BytesIO(tf.extractfile(m).read()), dtype="float32")  # type: ignore[union-attr]
                    if w.ndim > 1: w = w.mean(axis=1)
                    if sr != 16000:
                        g = math.gcd(sr, 16000)
                        w = resample_poly(w, 16000 // g, sr // g).astype(np.float32)
                    fwavs.append(w); frefs.append(meta[bn])
                except Exception:
                    continue
        ptxt = best_ko_prompt if cfg == "ko_kr" else kanana.en_prompt
        tot_e, tot_u = 0, 0
        for st in range(0, len(fwavs), bs):
            hyps = kanana.transcribe_batch(fwavs[st : st + bs], text_prompt=ptxt, max_new_tokens=256)
            for ref, h in zip(frefs[st : st + bs], hyps):
                if metric_mode == "kocer":
                    e1, l1, _ = ev7.measure_kocer_errors(ref, h)
                elif metric_mode == "en_wer":
                    rw, hw = ev7._EN_NORM(ref).split(), ev7._EN_NORM(h).split()
                    e1, l1 = ev7.levenshtein_seq(rw, hw), len(rw)
                elif metric_mode == "multi_wer":
                    rw, hw = ev7._BASIC_MULTILINGUAL_NORM(ref).split(), ev7._BASIC_MULTILINGUAL_NORM(h).split()
                    e1, l1 = ev7.levenshtein_seq(rw, hw), len(rw)
                else:
                    rc = re.sub(r"\s+", "", ev7._BASIC_MULTILINGUAL_NORM(ref))
                    hc = re.sub(r"\s+", "", ev7._BASIC_MULTILINGUAL_NORM(h))
                    e1, l1 = ev7.levenshtein_seq(rc, hc), len(rc)
                tot_e += e1; tot_u += l1
        fleurs_res[cfg] = {"clips": len(fwavs), "metric": metric_mode, "error_rate_pct": round(100.0 * tot_e / max(1, tot_u), 3)}
        log(f"[Kanana-2-o] FLEURS {cfg:12s}: {fleurs_res[cfg]}")

    # 4. Gate 5B 240 Unseen Persona Names (Zero-Hint + Prompt-Biased Hotword + N=200 FTR)
    g5_rows = [json.loads(ln) for ln in Path("/data/koasr_vnext/v4/audio_extra/names_tts_5500/eval_unseen_persona_names_240.jsonl").read_text().splitlines() if ln.strip()]
    g5_names = [str((r.get("target_names") or [r.get("target_name")])[0]) for r in g5_rows]
    g5_wavs = [load_wav16(v4tr.resolve_path(r, "/data/koasr_vnext")) for r in g5_rows]
    g5_refs = [str(r["text"]) for r in g5_rows]

    # Zero-hint
    h0_all: List[str] = []
    for st in range(0, len(g5_wavs), bs):
        h0_all.extend(kanana.transcribe_batch(g5_wavs[st : st + bs], text_prompt=best_ko_prompt, max_new_tokens=160))
    hits0, e5, l5 = 0, 0, 0
    for nm, ref, h in zip(g5_names, g5_refs, h0_all):
        if re.sub(r"\s+", "", nm).lower() in re.sub(r"\s+", "", h).lower():
            hits0 += 1
        ek1, lk1, _ = ev7.measure_kocer_errors(ref, h)
        e5 += ek1; l5 += lk1

    # Prompt-biased (+19 distractors) & Anti-context FTR (200 clips)
    pos_prompts, neg_prompts, neg_lists = [], [], []
    for i, nm in enumerate(g5_names):
        negs = [g5_names[(i + k * 7 + 3) % len(g5_names)] for k in range(1, 20) if g5_names[(i + k * 7 + 3) % len(g5_names)] != nm][:19]
        pos_prompts.append(f"{best_ko_prompt} 참고 고유명사 목록(실제로 들린 경우에만 정확히 표기): {', '.join([nm] + negs)}")
        if i < 200:
            neg_prompts.append(f"{best_ko_prompt} 참고 고유명사 목록(실제로 들린 경우에만 정확히 표기): {', '.join(negs)}")
            neg_lists.append(negs)

    hp_all: List[str] = []
    for st in range(0, len(g5_wavs), bs):
        hp_all.extend(kanana.transcribe_batch(g5_wavs[st : st + bs], prompts_per_item=pos_prompts[st : st + bs], max_new_tokens=160))
    hitsp = sum(1 for nm, h in zip(g5_names, hp_all) if re.sub(r"\s+", "", nm).lower() in re.sub(r"\s+", "", h).lower())

    hn_all: List[str] = []
    for st in range(0, 200, bs):
        hn_all.extend(kanana.transcribe_batch(g5_wavs[st : min(200, st + bs)], prompts_per_item=neg_prompts[st : min(200, st + bs)], max_new_tokens=160))
    ftr_n = sum(1 for negs, h in zip(neg_lists, hn_all) if any(re.sub(r"\s+", "", d).lower() in re.sub(r"\s+", "", h).lower() for d in negs))

    g5_rep = {
        "n_clips": len(g5_rows),
        "zero_hint_recall_pct": round(100.0 * hits0 / len(g5_rows), 2),
        "zero_hint_utt_kocer_pct": round(100.0 * e5 / max(1, l5), 3),
        "prompt_biased_recall_pct": round(100.0 * hitsp / len(g5_rows), 2),
        "hard_negative_ftr_pct": round(100.0 * ftr_n / 200.0, 2),
        "ftr_evaluated_clips": 200,
    }
    log(f"[Kanana-2-o] Gate 5B 240: {g5_rep}")

    # 5. Real-Device Hardware Gates (AirPods-53, X1C Built-In, Gate 6A 43) if present in /content/user_hw_gates
    hw_gates: Dict[str, Any] = {}
    hw_root = Path("/content/user_hw_gates")
    if (hw_root / "hw_gates_manifest.json").exists():
        hw_meta = json.loads((hw_root / "hw_gates_manifest.json").read_text(encoding="utf-8"))
        for gname, rows in hw_meta.items():
            wavs = [load_wav16(str(hw_root / r["rel_wav"])) for r in rows]
            ptxt = kanana.en_prompt if gname == "x1c_en_12" else best_ko_prompt
            hyps: List[str] = []
            for st in range(0, len(wavs), bs):
                hyps.extend(kanana.transcribe_batch(wavs[st : st + bs], text_prompt=ptxt, max_new_tokens=256))
            if gname == "x1c_en_12":
                te, tu = 0, 0
                for r, h in zip(rows, hyps):
                    rw, hw = ev7._EN_NORM(r["ref"]).split(), ev7._EN_NORM(h).split()
                    te += ev7.levenshtein_seq(rw, hw); tu += len(rw)
                hw_gates[gname] = {"clips": len(rows), "wer_pct": round(100.0 * te / max(1, tu), 3)}
            else:
                ec, lc, ek, lk = 0, 0, 0, 0
                for r, h in zip(rows, hyps):
                    e1, l1, _ = ev7.measure_kocer_errors(r["ref"], h)
                    ek += e1; lk += l1
                    rc = re.sub(r"[^0-9a-z가-힣ㄱ-ㅎㅏ-ㅣ]", "", r["ref"].lower())
                    hc = re.sub(r"[^0-9a-z가-힣ㄱ-ㅎㅏ-ㅣ]", "", h.lower())
                    if rc: ec += ev7.levenshtein_seq(rc, hc); lc += len(rc)
                hw_gates[gname] = {"clips": len(rows), "cer_pct": round(100.0 * ec / max(1, lc), 3), "kocer_pct": round(100.0 * ek / max(1, lk), 3)}
        log(f"[Kanana-2-o] Real-Device Hardware Gates: {hw_gates}")

    full = {
        "model_id": "kakaocorp/kanana-2-o-1.3b",
        "params_total": "1.53B (1.29B LLM + 122M audio enc + 98.7M vision enc)",
        "license": "kanana-open-license (AI-Hub 12 Korean speech datasets trained)",
        "prompt_probe_24_tu_kocer": probe_res,
        "selected_ko_prompt": best_ko_prompt,
        "elapsed_min": round((time.time() - t_all) / 60.0, 2),
        "results": {
            "silence_290": sil_rep,
            "teamuniva_16k_8k": tu_16,
            "hike_codeswitch": hk_res,
            "fleurs_6lang": fleurs_res,
            "gate5b_240": g5_rep,
            "hardware_gates": hw_gates,
            "published_ksponspeech_cer_aihub_trained": {"clean_pct": 7.31, "other_pct": 7.64},
        },
    }
    (OUT_DIR / "kanana2o_full_report.json").write_text(json.dumps(full, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"=== KANANA-2-O-1.3B EVAL COMPLETE in {full['elapsed_min']}m -> {OUT_DIR / 'kanana2o_full_report.json'} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
