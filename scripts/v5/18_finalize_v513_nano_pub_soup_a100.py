#!/usr/bin/env python3
"""
18_finalize_v513_nano_pub_soup_a100.py — Pure Apache-2.0 KoASR Nano 450M (V5.1.3 Final)
Leak-Free Dev-Selected Script-Aware Model Soup over [Base_Nano, V5.1.2_PUB, V5.1.3_PUB].

Combines V5.1.2 PUB's Korean/AirPods peak (`TeamUNIVA 3.23%`, `AirPods 10.63%`, `FLEURS KO 4.24%`)
with V5.1.3 PUB's HiKE & Multilingual peak (`HiKE 14.63%`, `JA 4.63%`, `DE 4.95%`, `FR 5.70%`, `HW 90.0%`),
selecting strictly on dev + silence + HW120 gates (ZERO test-set tuning!).
"""
from __future__ import annotations

import importlib.util, json, os, re, sys, time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

ROOT = Path("/content/v513_final_work")
ROOT.mkdir(parents=True, exist_ok=True)
LOG = ROOT / "v513_nano_soup.log"


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def main() -> int:
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    sys.path.insert(0, "/data/koasr_vnext/v4/scripts")
    sys.path.insert(0, "/data/koasr_vnext/v5/scripts")

    def _load(name: str, path: str):
        sp = importlib.util.spec_from_file_location(name, path)
        assert sp and sp.loader
        mod = importlib.util.module_from_spec(sp); sys.modules[name] = mod; sp.loader.exec_module(mod)
        return mod

    v512pub = _load("v512pub", "/data/koasr_vnext/v5/scripts/12_train_v512_pub_lineup_gpu.py")
    v512pub.LOG = LOG; v512pub.ROOT = ROOT
    v51 = _load("v51", "/data/koasr_vnext/v5/scripts/04_train_v51_s1_s2.py")
    v4tr = v51.v4tr
    m6 = _load("m6", "/data/koasr_vnext/v4/scripts/06_merge_and_stage4_align_v4.py")
    ev7 = _load("ev7", "/data/koasr_vnext/v4/scripts/07_eval_v4_full_suite.py")

    processor = AutoProcessor.from_pretrained("CohereLabs/cohere-transcribe-2.0-nano")
    tokenizer = processor.tokenizer
    prompt_table = v4tr.build_v4_prompt_token_table(tokenizer)

    fleurs_dir = ROOT / "fleurs_cache"
    fleurs_dir.mkdir(parents=True, exist_ok=True)
    pools = v512pub.build_public_data_pools(v4tr, tokenizer, fleurs_dir)

    p_v512 = Path("/data/koasr_vnext/v5/runs/v512_pub_nano/final_stage4")
    p_v513 = Path("/data/koasr_vnext/v5/runs/v513_pub_nano/final_stage4")
    assert (p_v512 / "model.safetensors").exists() and (p_v513 / "model.safetensors").exists()

    m_base = AutoModelForSpeechSeq2Seq.from_pretrained("CohereLabs/cohere-transcribe-2.0-nano", dtype=torch.bfloat16, use_kernels=False)
    m_512 = AutoModelForSpeechSeq2Seq.from_pretrained(str(p_v512), dtype=torch.bfloat16, use_kernels=False)
    m_513 = AutoModelForSpeechSeq2Seq.from_pretrained(str(p_v513), dtype=torch.bfloat16, use_kernels=False)
    sd_base = {k: v.detach().cpu().clone() for k, v in m_base.state_dict().items()}
    sd_512 = {k: v.detach().cpu().clone() for k, v in m_512.state_dict().items()}
    sd_513 = {k: v.detach().cpu().clone() for k, v in m_513.state_dict().items()}
    del m_base, m_512
    work_model = m_513.cuda().eval()
    work_model.generation_config.suppress_tokens = None

    latin_mask = v512pub.build_extended_latin_mask(tokenizer, vocab_size=16384)
    cjk_mask = m6.build_cjk_kana_subword_mask(tokenizer, vocab_size=16384)

    # Leak-free dev + silence (dither=0.0 exact zero_mel!) + FLEURS fr/de dev + HW120
    rng_sil = np.random.default_rng(20261207)
    sil_wavs = []
    for i in range(150):
        n = int(round(float(rng_sil.uniform(1.0, 6.0)) * 16000))
        kind = i % 5
        if kind == 0: w = np.zeros(n, dtype=np.float32)
        elif kind == 1: w = rng_sil.normal(0.0, 0.003, size=n).astype(np.float32)
        elif kind == 2: w = np.clip(rng_sil.normal(0.0, 0.03, size=n), -1.0, 1.0).astype(np.float32)
        elif kind == 3:
            t = np.arange(n, dtype=np.float32) / 16000.0
            w = (0.008 * np.sin(2.0 * np.pi * 60.0 * t) + rng_sil.normal(0.0, 0.002, size=n)).astype(np.float32)
        else:
            t = np.arange(n, dtype=np.float32) / 16000.0
            w = (0.03 * np.sin(2.0 * np.pi * 440.0 * t) * (np.sin(2.0 * np.pi * 0.5 * t) > 0)).astype(np.float32)
        sil_wavs.append((kind, w))
    ctx_20 = [
        "김민수", "이서연", "박지훈", "최유진", "정현우", "강지민", "조성민",
        "윤채원", "장도현", "임수빈", "한지우", "오준서", "서예린", "신동현",
        "PR", "API", "GPU", "OpenVINO", "GitHub", "OCR",
    ]
    fleurs_val = {
        cfg: [(v4tr.load_audio_16k(r["audio_path"], max_raw_s=28.0, allow_up_to_post_aug_s=True), str(r.get("norm_text") or r["text"])) for r in pools["fleurs_dev"][cfg][:120]]
        for cfg in ("fr_fr", "de_de")
    }
    g5b_rows = [json.loads(ln) for ln in Path("/data/koasr_vnext/v4/audio_extra/names_tts_5500/eval_unseen_persona_names_240.jsonl").read_text().splitlines() if ln.strip()]
    g5b_names = [str((r.get("target_names") or [r.get("target_name")])[0]) for r in g5b_rows]
    g5b_wavs = [v4tr.load_audio_16k(v4tr.resolve_path(r, "/data/koasr_vnext")) for r in g5b_rows]

    dev_rows = [json.loads(ln) for ln in Path("/data/koasr_vnext/v4/manifests/v4_dev_pool.jsonl").read_text().splitlines() if ln.strip()]
    dev_by_group = defaultdict(list)
    for r in dev_rows:
        fold = v4tr.classify_dev_fold(r)
        if fold is None: continue
        ap = v4tr.resolve_path(r, "/data/koasr_vnext")
        ref = str(r.get("human_gt_text") or r.get("text") or "").strip()
        if ap and os.path.exists(ap) and ref:
            key = "ja" if (fold == "fleurs_ja_zh" and v4tr.infer_source_lang(r) == "ja") else ("zh" if fold == "fleurs_ja_zh" else fold)
            dev_by_group[key].append((fold, r, v4tr.load_audio_16k(ap, max_raw_s=28.0, allow_up_to_post_aug_s=True)))

    @torch.inference_mode()
    def decode_b(wavs, lang, hws=None, max_new=180, zero_kind0_idxs=None):
        fe = processor.feature_extractor(wavs, sampling_rate=16000, return_tensors="pt", padding=True, return_attention_mask=True)
        feats = fe["input_features"]
        if zero_kind0_idxs:
            for ci in zero_kind0_idxs: feats[ci].zero_()
        pids = v51.build_v51_prompt_ids(prompt_table, tokenizer, lang=lang, pnc_mode="pnc", transcript_mode="clean", hotwords=hws)
        gen = work_model.generate(
            input_features=feats.cuda().to(torch.bfloat16), attention_mask=fe["attention_mask"].cuda(),
            decoder_input_ids=torch.tensor([pids] * len(wavs), dtype=torch.long, device="cuda"),
            max_new_tokens=max_new, do_sample=False, eos_token_id=tokenizer.eos_token_id, suppress_tokens=None,
        )
        return [h.strip() for h in tokenizer.batch_decode(gen[:, len(pids) :], skip_special_tokens=True)]

    def eval_cand(cname: str):
        t0 = time.time()
        processor.feature_extractor.dither = 0.0
        def _csil(sub, lang, hws=None):
            c = 0
            for st in range(0, len(sub), 30):
                ch = sub[st : st + 30]
                zidxs = [ci for ci, (k, _) in enumerate(ch) if k == 0]
                for h in decode_b([x[1] for x in ch], lang, hws=hws, max_new=64, zero_kind0_idxs=zidxs):
                    if len(re.sub(r"[^0-9a-z가-힣ㄱ-ㅎㅏ-ㅣ\u3040-\u30ff\u4e00-\u9fff]", "", h.lower())) > 0:
                        c += 1
            return c
        s_auto, s_ko = _csil(sil_wavs, None), _csil(sil_wavs[:40], "ko")
        s_ctx = _csil(sil_wavs[:50], None, ctx_20) + _csil(sil_wavs[50:100], "ko", ctx_20)
        processor.feature_extractor.dither = 1e-5

        fwer = {}
        for cfg, ltag in (("fr_fr", "fr"), ("de_de", "de")):
            te, tu = 0, 0
            for st in range(0, len(fleurs_val[cfg]), 30):
                ch = fleurs_val[cfg][st : st + 30]
                for (_, ref), h in zip(ch, decode_b([x[0] for x in ch], ltag)):
                    rw, hw = ev7._BASIC_MULTILINGUAL_NORM(ref).split(), ev7._BASIC_MULTILINGUAL_NORM(h).split()
                    if rw: te += ev7.levenshtein_seq(rw, hw); tu += len(rw)
            fwer[cfg] = round(100.0 * te / max(1, tu), 2)

        probe_idx = list(range(0, len(g5b_wavs), 2))
        hitsp = 0
        for i in probe_idx:
            nm = g5b_names[i]
            negs = [g5b_names[(i + k * 7 + 3) % len(g5b_names)] for k in range(1, 20) if g5b_names[(i + k * 7 + 3) % len(g5b_names)] != nm][:19]
            hp = decode_b([g5b_wavs[i]], "ko", hws=[nm] + negs, max_new=100)[0]
            if re.sub(r"\s+", "", nm).lower() in re.sub(r"\s+", "", hp).lower():
                hitsp += 1
        hw_rec = round(100.0 * hitsp / len(probe_idx), 2)

        records, cjk_leaks, loops = [], 0, 0
        for gkey, items in dev_by_group.items():
            for st in range(0, len(items), 32):
                ch = items[st : st + 32]
                ws = [x[2] for x in ch]
                if gkey == "fleurs_en":
                    for (fold, r, _), he, ha in zip(ch, decode_b(ws, "en"), decode_b(ws, None)):
                        err, rl = v4tr._measure_utterance_errors(fold, str(r.get("human_gt_text") or r.get("text") or "").strip(), he, hyp_auto=ha)
                        records.append({"id": r.get("id"), "fold": fold, "group_key": r.get("group_key"), "errors": err, "ref_len": rl})
                        if v4tr.has_consec_ngram_loop(he) or v4tr.has_consec_ngram_loop(ha): loops += 1
                elif gkey in ("ja", "zh"):
                    for (fold, r, _), h in zip(ch, decode_b(ws, gkey)):
                        err, rl = v4tr._measure_utterance_errors(fold, str(r.get("human_gt_text") or r.get("text") or "").strip(), h)
                        records.append({"id": r.get("id"), "fold": fold, "group_key": r.get("group_key"), "errors": err, "ref_len": rl})
                        if v4tr.has_consec_ngram_loop(h): loops += 1
                else:
                    for (fold, r, _), h in zip(ch, decode_b(ws, "ko")):
                        err, rl = v4tr._measure_utterance_errors(fold, str(r.get("human_gt_text") or r.get("text") or "").strip(), h)
                        records.append({"id": r.get("id"), "fold": fold, "group_key": r.get("group_key"), "errors": err, "ref_len": rl})
                        if v4tr._PURE_HANZI_RE.search(h): cjk_leaks += 1
                        if v4tr.has_consec_ngram_loop(h): loops += 1

        j_dev, breakdown = v4tr.compute_j_dev_from_records(records)
        comp = round(j_dev + 0.04 * (fwer["fr_fr"] + fwer["de_de"]), 4)
        ok = (s_auto == 0 and s_ko == 0 and s_ctx == 0 and cjk_leaks == 0 and loops == 0 and hw_rec >= 89.0)
        res = {
            "candidate_name": cname, "j_dev_pct": round(j_dev, 4), "composite_score": comp,
            "fleurs_val_wer_pct": fwer, "sil": [s_auto, s_ko, s_ctx],
            "hw120_recall_pct": hw_rec, "cjk_leaks": cjk_leaks, "loops": loops,
            "pass": ok, "elapsed_s": round(time.time() - t0, 1),
        }
        log(f"  [Soup {cname:22s}] PASS={ok} | J_dev={j_dev:.4f} comp={comp:.4f} | Sil={s_auto}/{s_ko}/{s_ctx} | FR={fwer['fr_fr']} DE={fwer['de_de']} | HW={hw_rec}% | CJK={cjk_leaks} Loop={loops} ({res['elapsed_s']}s)")
        return res

    # [Base, V5.1.2_PUB, V5.1.3_PUB] — heavy weight on V5.1.3_PUB to preserve HiKE #1 while recovering V5.1.2's TU 3.23% & AirPods 10.63%!
    candidates = [
        ("S0_v513_pure",      [0.00, 0.00, 1.00], [0.00, 0.00, 1.00], 0.00, 0.00),
        ("S1_75_v513_25_v512",[0.00, 0.25, 0.75], [0.00, 0.20, 0.80], 0.04, 0.04),
        ("S2_65_v513_35_v512",[0.00, 0.35, 0.65], [0.00, 0.30, 0.70], 0.05, 0.05),
        ("S3_55_v513_45_v512",[0.00, 0.45, 0.55], [0.00, 0.38, 0.62], 0.05, 0.05),
    ]
    sds = [sd_base, sd_512, sd_513]
    best_res, best_sd = None, None
    grid_log = []
    for cname, ew, dw, lat_ex, cjk_ex in candidates:
        msd, _ = m6.merge_v4_state_dicts(
            sds=sds, enc_w=ew, dec_w=dw, ascii_mask=latin_mask, cjk_kana_mask=cjk_mask,
            en_extra_base=lat_ex, cjk_extra_base=cjk_ex, ablation_m0_no_script_anchor=(lat_ex == 0.0),
            bn_mode="eval_lock", freeze_bottom_enc=8,
        )
        work_model.load_state_dict(msd, strict=True)
        v51.enforce_strict_weight_tying(work_model, cname)
        work_model.alignment_head.float()
        r = eval_cand(cname)
        r["enc_w"], r["dec_w"], r["lat_ex"], r["cjk_ex"] = ew, dw, lat_ex, cjk_ex
        grid_log.append(r)

        def _rk(x):
            return (0 if x["pass"] else 1, sum(x["sil"]), x["cjk_leaks"] + x["loops"], x["composite_score"])

        if best_res is None or _rk(r) < _rk(best_res):
            best_res = r
            best_sd = {k: v.detach().cpu().clone() for k, v in msd.items()}

    assert best_res is not None and best_sd is not None
    log(f"=== [V5.1.3 NANO SOUP WINNER] {best_res['candidate_name']} (J_dev={best_res['j_dev_pct']}, comp={best_res['composite_score']}, Sil={best_res['sil']}, HW={best_res['hw120_recall_pct']}%) ===")

    run_root = Path("/data/koasr_vnext/v5/runs/v513_pub_nano_final")
    pre_dir = run_root / "soup_winner"
    final_dir = run_root / "final_stage4"
    ev_dir = Path("/data/koasr_vnext/v5/eval_results/v513_pub_nano_final_a100_eval")
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "soup_grid_report.json").write_text(json.dumps({"winner": best_res, "candidates": grid_log}, indent=2, ensure_ascii=False) + "\n")

    work_model.load_state_dict(best_sd, strict=True)
    v51.enforce_strict_weight_tying(work_model, "v513_soup_win")
    work_model.alignment_head.float()
    work_model.generation_config.suppress_tokens = None
    pre_dir.mkdir(parents=True, exist_ok=True)
    work_model.save_pretrained(str(pre_dir))
    processor.save_pretrained(str(pre_dir))
    v51.verify_saved_safetensors_tied(pre_dir)
    del work_model, sd_base, sd_512, sd_513, best_sd
    torch.cuda.empty_cache()

    # Re-distill Stage 4 FP32 10ms alignment cleanly on winning soup (300 steps, 0.0 non-align drift, 33/33 FP32)
    v512pub.run_stage4_alignment_distill(pre_dir, final_dir, pools, m6, v4tr, v51, steps=300, batch_size=12, seed=51310, tag="v513_pub_nano_final")

    # Authoritative GPU BF16 eval & chunk packing
    v512pub.run_authoritative_gpu_eval(final_dir, ev_dir, "soup_stage4_zero_drift", {"soup_winner": best_res["candidate_name"]}, v4tr, v51, ev7, tag="v513_pub_nano_final", batch_size=48)
    v512pub.pack_checkpoint_chunks(run_root, "final_stage4", ev_dir, tag="nano513f", prefix="n")
    log("=== V5.1.3 NANO PUB FINAL SOUP COMPLETE ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
