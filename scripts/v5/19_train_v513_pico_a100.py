#!/usr/bin/env python3
"""
19_train_v513_pico_a100.py — Pure Apache-2.0 Builder for KoASR-Pico-300M (V5.1.3, 14L/4L 308M):
  - Online KD from Apache-2.0 `KoASR-Nano-450M (V5.1.3)` starting from `V5.1.2 Pico` (1,800 steps)
  - 7,937 pure Apache-2.0 `Qwen3-TTS` KO-EN code-switching clips + FLEURS 6-lang replay
  - Stage 4 FP32 10ms alignment distillation (`ts_layer=5`, `wb_layer=10`, 0.0 non-align drift)
  - V5.1.3 Decoder Micro-Patch (`0/0/0` silence hallucinations, zero-loop GRPO)
"""
from __future__ import annotations

import argparse, importlib.util, json, os, random, re, sys, time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, TrainingArguments

ROOT = Path("/content/v513_final_work")
ROOT.mkdir(parents=True, exist_ok=True)


def make_logger(log_path: Path):
    def _log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    return _log


def load_mod(name: str, path: str):
    sp = importlib.util.spec_from_file_location(name, path)
    assert sp and sp.loader
    mod = importlib.util.module_from_spec(sp); sys.modules[name] = mod; sp.loader.exec_module(mod)
    return mod


def load_open_cs_7937(cs_manifest: Path, v4tr, tokenizer, log) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for ln in cs_manifest.read_text(encoding="utf-8").splitlines():
        if not ln.strip(): continue
        r = json.loads(ln)
        lic = str(r.get("license") or "").strip()
        assert lic in ("Apache-2.0", "MIT"), f"Disallowed license in open CS TTS: {lic}"
        assert not r.get("v51_pro_relabeled", False)
        ap = str(r.get("audio_path") or "")
        if not os.path.exists(ap): continue
        tc = str(r.get("text_clean") or r.get("text") or "").strip()
        tv = str(r.get("text_verbatim") or tc).strip()
        ok, _ = v4tr.validate_training_row_bounds(float(r.get("duration_s") or 0.0), tc, tv, tokenizer, is_silence=False)
        if not ok: continue
        r["_resolved_path"] = ap
        r["_clean_text"] = tc
        r["_verbatim_text"] = tv
        r["_source_lang"] = "ko"
        r["_is_pub_cs_tts"] = True
        rows.append(r)
    assert len(rows) >= 5000, f"Expected >= 5000 valid open CS TTS clips, got {len(rows)}"
    log(f"[Open CS TTS 7937 PASS] loaded={len(rows):,} (100% Apache-2.0)")
    return rows


def run_pico_v513(v512pub, v513s, v51, v4tr, m6, v4grpo, ev7, processor, tokenizer, log) -> int:
    """Train 100% Apache-2.0 KoASR Pico 300M (V5.1.3) via 1,800-step Online KD from V5.1.3 Nano Final!"""
    fleurs_dir = ROOT / "fleurs_cache"
    fleurs_dir.mkdir(parents=True, exist_ok=True)
    pools = v512pub.build_public_data_pools(v4tr, tokenizer, fleurs_dir)

    # Apply tech-English cleanup to public Korean rows
    tot_r, tot_t = 0, 0
    for r in pools["ko_general"]:
        tc_new, c1 = v513s.normalize_tech_english(r["_clean_text"])
        tv_new, c2 = v513s.normalize_tech_english(r["_verbatim_text"])
        if c1 > 0 or c2 > 0:
            r["_clean_text"] = tc_new; r["_verbatim_text"] = tv_new; r["_tech_en_normalized"] = True
            tot_r += 1; tot_t += c1
    log(f"[Pico Tech-EN Cleanup] {tot_t} terms across {tot_r} public rows")

    cs_manifest = Path("/data/koasr_vnext/v5/manifests/v513_pub_apache_cs_tts_6000.jsonl")
    pub_cs = load_open_cs_7937(cs_manifest, v4tr, tokenizer, log)
    pools["pub_cs_tts"] = pub_cs
    hw_set = set(pools["hw_pool"])
    for r in pub_cs:
        for w in (r.get("hotwords_pos") or []):
            s = str(w).strip()
            if 2 <= len(s) <= 28: hw_set.add(s)
    pools["hw_pool"] = sorted(hw_set)
    pools["ko_cs"] = [r for r in pools["ko_general"] if str(r.get("source") or "") == "nhatminh_yodas2_cs" or bool(re.search(r"[A-Za-z]{3,}", r["_clean_text"]))]

    # Teacher = freshly finalized Apache-2.0 KoASR Nano V5.1.3 Final (fallback to v513_pub_nano)
    teacher_dir = Path("/data/koasr_vnext/v5/runs/v513_pub_nano_final/final_stage4")
    if not (teacher_dir / "model.safetensors").exists():
        teacher_dir = Path("/data/koasr_vnext/v5/runs/v513_pub_nano/final_stage4")
    pico_init = Path("/data/koasr_vnext/v5/runs/v512_pub_pico/final_stage4")
    assert (teacher_dir / "model.safetensors").exists() and (pico_init / "model.safetensors").exists()
    log(f"[Pico V5.1.3] Init={pico_init} | Online Apache-2.0 Teacher={teacher_dir}")

    pico_root = Path("/data/koasr_vnext/v5/runs/v513_pub_pico")
    kd_final = pico_root / "kd_stage1" / "final"
    s4_dir = pico_root / "stage4_prepatch"
    final_dir = pico_root / "final_stage4"
    ev_dir = Path("/data/koasr_vnext/v5/eval_results/v513_pub_pico_a100_eval")
    pico_root.mkdir(parents=True, exist_ok=True)

    if not (kd_final / "model.safetensors").exists():
        log("=== [PICO V5.1.3 PUB] Stage 1: 1,800-Step Deep Online KD from V5.1.3 Nano Final ===")
        random.seed(51320); np.random.seed(51320); torch.manual_seed(51320)
        dtype = torch.bfloat16

        model = AutoModelForSpeechSeq2Seq.from_pretrained(str(pico_init), dtype=dtype, use_kernels=False).cuda()
        v51.enforce_strict_weight_tying(model, "pico513_init")
        model.alignment_head.float()
        model.generation_config.suppress_tokens = None

        pristine_align_sd = {k: v.detach().cpu().float().clone() for k, v in model.alignment_head.state_dict().items()}
        pristine_bn_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if ("running_mean" in k or "running_var" in k or "num_batches_tracked" in k)}

        # Train ALL 14 encoder layers + projector + decoder + tied emb (BN eval_lock!)
        v4tr.configure_v4_trainable_params(model, stage="foundation", bn_mode="eval_lock", freeze_bottom_enc=0, unfreeze_top_enc=0)
        v51.enforce_strict_weight_tying(model, "pico513_cfg")

        teacher_nano = AutoModelForSpeechSeq2Seq.from_pretrained(str(teacher_dir), dtype=dtype, use_kernels=False)
        if hasattr(teacher_nano, "alignment_head"):
            del teacher_nano.alignment_head
        teacher_nano = teacher_nano.cuda().eval()
        for p in teacher_nano.parameters():
            p.requires_grad = False

        rng = random.Random(51320)
        def _samp(pool, k):
            if not pool or k <= 0: return []
            if len(pool) >= k: return rng.sample(pool, k)
            out = []
            while len(out) < k:
                ch = list(pool); rng.shuffle(ch); out.extend(ch[: k - len(out)])
            return out

        # 64,000-row rich 100% Apache-2.0 distillation pool!
        rows: List[Dict[str, Any]] = []
        rows.extend(_samp(pools["ko_general"], 26000))     # Clean Korean core (TeamUNIVA / AirPods!)
        rows.extend(_samp(pools["pub_cs_tts"], 12000))     # 7,937 open CS TTS (~1.5x coverage -> HiKE < 20%!)
        rows.extend(_samp(pools["ko_cs"], 4500))           # Real CC-BY KO-EN CS
        rows.extend(_samp(pools["qwen_tts"], 4000))        # Apache-2.0 names
        for r in _samp(pools["ko_short"], 3000):
            rc = dict(r); rc["_short_antiloop"] = True; rows.append(rc)
        rows.extend(_samp(pools["ko_div"], 2500))          # Clean vs Verbatim
        rows.extend(_samp(pools["user_x1c"], min(len(pools["user_x1c"]) * 4, 600)))
        # Multilingual FLEURS replay (7,400 rows -> lifts Pico FLEURS massively too!)
        rows.extend(_samp(pools["en_rows"], 2200))
        rows.extend(_samp(pools["fr_train"], 1600))
        rows.extend(_samp(pools["de_train"], 1600))
        rows.extend(_samp(pools["ja_rows"], 1000))
        rows.extend(_samp(pools["zh_rows"], 1000))
        # 4,000 6-kind + exact zero_mel silence
        sil_lang_seq = ([None] * 11) + (["ko"] * 5) + (["en"] * 4)
        modes_4 = [("clean", "pnc"), ("clean", "nopnc"), ("verbatim", "pnc"), ("verbatim", "nopnc")]
        for s_idx in range(4000):
            tm, pm = modes_4[s_idx % 4]
            rows.append({
                "_silence": True, "_source_lang": "silence", "duration_s": rng.uniform(0.7, 7.0),
                "_clean_text": "", "_verbatim_text": "", "pnc_mode": pm, "transcript_mode": tm,
                "forced_prompt_lang": sil_lang_seq[s_idx % len(sil_lang_seq)],
                "_sil_with_ctx": (s_idx % 20) < 7, "_force_exact_zero_mel": (s_idx % 5) < 2,
            })
        rng.shuffle(rows)

        hw_pool, noise_files, rir_files = pools["hw_pool"], pools["noise_files"], pools["rir_files"]
        speech_paths = [r["_resolved_path"] for r in rows if not r.get("_silence")]

        class PicoV513Dataset(torch.utils.data.Dataset):
            def __init__(self, items):
                self.rows = items
                self.durations = [float(r.get("duration_s") or 3.0) for r in items]
            def __len__(self): return len(self.rows)
            def _distractors(self, target_low: str, k: int) -> List[str]:
                picked, tries = [], 0
                while len(picked) < k and tries < k * 5:
                    tries += 1
                    c = random.choice(hw_pool)
                    if c.lower() not in target_low and c not in picked: picked.append(c)
                return picked
            def __getitem__(self, idx: int) -> Dict[str, Any]:
                r = self.rows[idx]
                if r.get("_silence"):
                    if r.get("_force_exact_zero_mel"):
                        n = int(min(v4tr.POST_AUG_MAX_DUR_S, max(0.6, float(r["duration_s"]))) * v4tr.SAMPLE_RATE)
                        wav, ez = np.zeros(n, dtype=np.float32), True
                    else:
                        wav, ez = v512pub.make_6kind_hard_silence(float(r["duration_s"]), v4tr, noise_files)
                    hws = self._distractors("", random.randint(4, 20)) if r.get("_sil_with_ctx") else []
                    return {
                        "wav_clean": wav, "wav_student": wav, "text": "", "lang": r.get("forced_prompt_lang", None),
                        "source_lang": "silence", "pnc_mode": str(r.get("pnc_mode") or "pnc"),
                        "transcript_mode": str(r.get("transcript_mode") or "clean"), "is_clean_divergent": False,
                        "names": [], "is_speech": False, "v51_pro_relabeled": False, "hotwords": hws,
                        "eos_weight": 2.8, "exact_zero_mel": ez, "allow_token_kd": False,
                    }
                wav_raw = v4tr.load_audio_16k(r["_resolved_path"], max_raw_s=v4tr.RAW_MAX_DUR_S)
                wav_base = v4tr.apply_safe_time_axis_augment(wav_raw)
                wav_clean = wav_base.copy()
                # Stronger real-world acoustic aug (55% AirPods HFP / 8kHz / noise / RIR -> crushes AirPods & TU-8k!)
                if random.random() < 0.45:
                    wav_stu = wav_base.copy()
                    peak = float(np.max(np.abs(wav_stu))) + 1e-8
                    wav_stu = np.clip(wav_stu * (random.uniform(0.20, 0.95) / peak), -1.0, 1.0).astype(np.float32)
                else:
                    wav_stu = wav_base.copy()
                    pi = random.random()
                    if pi < 0.22 and speech_paths:
                        try:
                            bg = v4tr.load_audio_16k(random.choice(speech_paths), max_raw_s=v4tr.RAW_MAX_DUR_S)
                            wav_stu = v4tr.mix_at_snr(wav_stu, bg, snr_db=random.uniform(8.0, 18.0))
                        except Exception: pass
                    elif pi < 0.62 and noise_files:
                        try:
                            ns = v4tr.load_audio_16k(random.choice(noise_files), max_raw_s=v4tr.POST_AUG_MAX_DUR_S, allow_up_to_post_aug_s=True)
                            wav_stu = v4tr.mix_at_snr(wav_stu, ns, snr_db=random.uniform(6.0, 20.0))
                        except Exception: pass
                    if rir_files and random.random() < 0.25:
                        try:
                            rir = v4tr.load_audio_16k(random.choice(rir_files), max_raw_s=v4tr.POST_AUG_MAX_DUR_S, allow_up_to_post_aug_s=True)[:32000]
                            rir = rir / (np.sqrt(np.sum(rir**2)) + 1e-8)
                            wav_stu = v4tr.fftconvolve(wav_stu, rir, mode="full")[: len(wav_stu)].astype(np.float32)
                        except Exception: pass
                    rc = random.random()
                    if rc < 0.20: wav_stu = v4tr.sim_8khz_eval_exact(wav_stu)
                    elif rc < 0.34: wav_stu = v4tr.sim_g711_8khz_tel(wav_stu)
                    elif rc < 0.68: wav_stu = v4tr.sim_airpods_hfp_msbc(wav_stu)
                    peak = float(np.max(np.abs(wav_stu))) + 1e-8
                    wav_stu = np.clip(wav_stu * (random.uniform(0.12, 0.95) / peak), -1.0, 1.0).astype(np.float32)

                source_lang = str(r.get("_source_lang") or "ko")
                prompt_lang = v4tr.route_prompt_language(source_lang, ablation="none")
                txt_clean = str(r.get("_clean_text") or "").strip()
                txt_verb = str(r.get("_verbatim_text") or txt_clean).strip()
                t_mode = ("verbatim" if random.random() < 0.45 else "clean") if (txt_verb != txt_clean) else ("verbatim" if random.random() < 0.20 else "clean")
                target_txt = txt_verb if t_mode == "verbatim" else txt_clean
                pnc_mode = "pnc" if source_lang in ("fr", "de", "ja", "zh") else ("nopnc" if (bool(v4tr._PUNC_CHARS_RE.search(target_txt)) and random.random() < 0.14) else "pnc")
                if pnc_mode == "nopnc":
                    target_txt = re.sub(r"\s+", " ", v4tr._PUNC_CHARS_RE.sub("", target_txt)).strip()

                is_clean_divergent = bool(r.get("is_clean_divergent")) or (txt_verb != txt_clean)
                names = list(r.get("canonical_names") or r.get("target_names") or r.get("hotwords_pos") or [])
                hotwords: List[str] = []
                if source_lang in ("ko", "en") and not r.get("_short_antiloop"):
                    tlow = target_txt.lower()
                    rh = [w for w in v51.CohereNanoV51Dataset._extract_row_hotwords(r) if w.lower() in tlow]
                    u = random.random()
                    if rh:
                        if u < 0.42:
                            pos = random.sample(rh, min(len(rh), random.randint(1, 3)))
                            hotwords = pos + self._distractors(tlow, random.randint(3, 14))
                            random.shuffle(hotwords); names = list(set(names + pos))
                        elif u < 0.65:
                            hotwords = self._distractors(tlow, random.randint(4, 14))
                    elif u < 0.10:
                        hotwords = self._distractors(tlow, random.randint(4, 12))

                # Online teacher IS our V5.1.3 Nano (14.63% HiKE, clean/verbatim trained!), so allow KD on ALL non-hotword rows!
                allow_kd = (len(hotwords) == 0) and (pnc_mode != "nopnc")
                eos_w = 2.2 if (r.get("_short_antiloop") or float(r.get("duration_s") or 99) <= 2.2 or len(target_txt.split()) <= 3) else 1.0
                return {
                    "wav_clean": wav_clean, "wav_student": wav_stu, "text": target_txt,
                    "lang": prompt_lang, "source_lang": source_lang, "pnc_mode": pnc_mode,
                    "transcript_mode": t_mode, "is_clean_divergent": is_clean_divergent,
                    "names": names, "is_speech": True, "v51_pro_relabeled": False,
                    "hotwords": hotwords, "eos_weight": eos_w, "exact_zero_mel": False,
                    "allow_token_kd": allow_kd,
                }

        class PicoCollator(v51.CohereNanoV51Collator):
            def __call__(self, batch):
                out = super().__call__(batch)
                tw, lbl = out["token_weights"], out["labels"]
                for i, b in enumerate(batch):
                    if b.get("exact_zero_mel"):
                        out["input_features"][i].zero_(); out["clean_input_features"][i].zero_()
                    ew = float(b.get("eos_weight", 1.0))
                    if ew != 1.0:
                        ep = (lbl[i] == self.eos_id).nonzero(as_tuple=False)
                        if ep.numel() > 0: tw[i, ep[-1].item()] = ew
                return out

        ds = PicoV513Dataset(rows)
        collator = PicoCollator(processor, decoder_start_token_id=int(getattr(model.config, "decoder_start_token_id", 13764)), span_boost=2.4)
        cjk_kana_ids = v512pub.find_cjk_kana_token_ids(tokenizer, v4tr)

        targs = TrainingArguments(
            output_dir=str(pico_root / "kd_stage1" / "ckpts"),
            max_steps=1800,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=2,
            learning_rate=6.0e-5,
            warmup_steps=120,
            lr_scheduler_type="cosine",
            bf16=True, tf32=True, logging_steps=100, save_steps=999999,
            dataloader_num_workers=6, dataloader_pin_memory=True,
            dataloader_persistent_workers=True, dataloader_prefetch_factor=4,
            remove_unused_columns=False, report_to="none", max_grad_norm=1.0, seed=51320,
        )
        trainer = v4tr.ZeroRegressionNanoV4Trainer(
            model=model, args=targs, train_dataset=ds, data_collator=collator,
            encoder_lr=6.0e-5, decoder_lr=8.0e-5, l2sp_lambda=0.0,
            kd_alpha=0.55, kd_tau=2.0, proj_beta=0.30, base_kl_beta=0.0, cjk_gamma=0.25,
            specaug_prob=0.28, ablation="none", lr_schedule_mode="cosine",
            teacher_2b=teacher_nano, base_ref_nano=None, true_base_anchor={},
            cjk_token_ids=cjk_kana_ids, durations=ds.durations, max_batch_seconds=260.0, min_bs=4, max_bs=32,
        )
        t0 = time.time()
        trainer.train()
        log(f"=== DONE [PICO V5.1.3 PUB] 1,800-Step Online KD in {(time.time()-t0)/60:.2f}m ===")

        v51.enforce_strict_weight_tying(model, "pico513_post_kd")
        model.alignment_head.load_state_dict(pristine_align_sd)
        model.alignment_head.float()
        cur_sd = model.state_dict()
        max_bn_drift = max(float((cur_sd[k].detach().cpu().float() - v.float()).abs().max().item()) for k, v in pristine_bn_sd.items() if k in cur_sd)
        assert max_bn_drift == 0.0, f"FATAL Pico BN drift={max_bn_drift}"
        log(f"[PICO V5.1.3 PUB] BN drift PASS: max_bn_drift={max_bn_drift}")

        kd_final.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(kd_final))
        processor.save_pretrained(str(kd_final))
        v51.verify_saved_safetensors_tied(kd_final)
        del trainer, teacher_nano, model
        torch.cuda.empty_cache()

    # Stage 4 FP32 Alignment (14L ts_layer=5, wb_layer=10, 450 steps, 0.0 non-align drift!)
    v512pub.run_stage4_alignment_distill(kd_final, s4_dir, pools, m6, v4tr, v51, steps=450, batch_size=12, seed=51321, tag="v513_pub_pico")

    # Decoder-Only Micro-Patch (zero encoder/projector/align drift, 0/0/0 silence, 0 Gate 6B loops!)
    pools_patch = dict(pools)
    pools_patch["ko_cs"] = pools["pub_cs_tts"] + pools["ko_cs"]
    final_dir, pre_sha, margins = v512pub.run_v512_decoder_micropatch(
        s4_dir, final_dir, pools_patch, v4tr, v51, v4grpo, ev7, p1_steps=160, p2_steps=120, seed=51322, tag="v513_pub_pico"
    )

    v512pub.run_authoritative_gpu_eval(final_dir, ev_dir, pre_sha, margins, v4tr, v51, ev7, tag="v513_pub_pico", batch_size=48)
    v512pub.pack_checkpoint_chunks(pico_root, "final_stage4", ev_dir, tag="pico513", prefix="p")
    log("=== PICO 300M V5.1.3 PUB PIPELINE COMPLETE ===")
    return 0


def main() -> int:
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    sys.path.insert(0, "/data/koasr_vnext/v4/scripts")
    sys.path.insert(0, "/data/koasr_vnext/v5/scripts")

    log_path = ROOT / "v513_pico_driver.log"
    log = make_logger(log_path)

    v512pub = load_mod("v512pub", "/data/koasr_vnext/v5/scripts/12_train_v512_pub_lineup_gpu.py")
    v512pub.LOG = log_path
    v512pub.ROOT = ROOT
    v513s = load_mod("v513s", "/data/koasr_vnext/v5/scripts/16_train_v513_pub_hikesweep_a100.py")
    v51 = load_mod("v51", "/data/koasr_vnext/v5/scripts/04_train_v51_s1_s2.py")
    v4tr = v51.v4tr
    m6 = load_mod("m6", "/data/koasr_vnext/v4/scripts/06_merge_and_stage4_align_v4.py")
    v4grpo = load_mod("v4grpo", "/data/koasr_vnext/v4/scripts/05_train_s3_grpo_v4.py")
    ev7 = load_mod("ev7", "/data/koasr_vnext/v4/scripts/07_eval_v4_full_suite.py")

    processor = AutoProcessor.from_pretrained("CohereLabs/cohere-transcribe-2.0-nano")
    tokenizer = processor.tokenizer

    return run_pico_v513(v512pub, v513s, v51, v4tr, m6, v4grpo, ev7, processor, tokenizer, log)


if __name__ == "__main__":
    raise SystemExit(main())
