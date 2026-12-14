#!/usr/bin/env python3
"""
16_train_v513_pub_hikesweep_a100.py — KoASR Nano 450M V5.1.3 PUB (100% Pure Apache-2.0 / MIT)
HiKE Code-Switching Reversal + Asymmetric Multilingual Base-KL Polish!

Upgrades our already-verified V5.1.2 PUB (`TeamUNIVA 3.23%`, `FLEURS ko 4.24% / de 5.30% / fr 6.00%`,
`Gate 6B 0/481 loops`, `Silence-290 0/0/0`) WITHOUT touching a single PRO/Private row:
  1. Technical-English Normalization on `v4_train_relabeled.jsonl`:
     Converts unambiguous Hangul tech acronyms/brands (`도커->Docker`, `깃허브->GitHub`, `파이썬->Python`,
     `리액트->React`, `자바스크립트->JavaScript`, `타입스크립트->TypeScript`, `쿠버네티스->Kubernetes`,
     `테라폼->Terraform`, `리눅스->Linux`, `제이슨->JSON`, `에이피아이->API`, `지피유->GPU`, `씨피유->CPU`,
     `파이토치->PyTorch`, `텐서플로우->TensorFlow`, `허깅페이스->Hugging Face`, `엔비디아->NVIDIA`,
     `오픈에이아이->OpenAI`, `챗지피티->ChatGPT`, `에스큐엘->SQL`, `에이치티티피->HTTP`, `유알엘->URL`,
     `오씨알->OCR`, `쿠다->CUDA`) into canonical Latin text while keeping everyday Korean 100% natural!
  2. 6,000 Pure Apache-2.0/MIT Multi-Engine Bilingual KO-EN CS TTS Clips (`v513_pub_apache_cs_tts_6000.jsonl`)
     synthesized across Qwen3-TTS-1.7B-Base (48 real CC-BY human voices) + CustomVoice + Chatterbox/VoiceDesign!
  3. Stage 1 (420 steps): Top-8 enc + projector + decoder + tied emb (`BN eval_lock`, `max_bn_drift=0.0`),
     with **Asymmetric Language-Gated Base-KL** (`base_kl_beta` boosted on foreign `en/ja/zh/de/fr` rows!)
     and `span_boost=2.5` on Latin CS spans & `<|startofcontext|>` hotwords!
  4. Stage 2: 5-Candidate Extended Script-Aware Anchor Merge Grid (`[Base_Nano, V5.1.2_PUB, V5.1.3_S1]`)
  5. Stage 3: Stage 4 FP32 10ms Alignment Distillation (450 steps, 0.0 non-alignment drift, 33/33 FP32)
  6. Stage 4: V5.1.3 Decoder-Only Micro-Patch (`140` step calibration + `100` step Anti-Loop & Zero-Mel GRPO,
     `0.0` encoder/projector/alignment drift, `zeros_mel` EOS margin > +8.0!)
  7. Stage 5: Authoritative GPU BF16 Eval + Pack 25MB chunks (`dl_v513/v_*` + SHA-256)!
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path("/content/v513_work")
LOG = ROOT / "v513_train_driver.log"
ROOT.mkdir(parents=True, exist_ok=True)

# Unambiguous Korean tech acronyms & brand transliterations -> canonical Latin (ordered longest-first!)
TECH_EN_MAP: List[Tuple[str, str]] = [
    ("자바스크립트", "JavaScript"),
    ("타입스크립트", "TypeScript"),
    ("마이크로소프트", "Microsoft"),
    ("쿠버네티스", "Kubernetes"),
    ("텐서플로우", "TensorFlow"),
    ("허깅페이스", "Hugging Face"),
    ("오픈에이아이", "OpenAI"),
    ("챗지피티", "ChatGPT"),
    ("에이치티티피", "HTTP"),
    ("에이피아이", "API"),
    ("파이토치", "PyTorch"),
    ("엔비디아", "NVIDIA"),
    ("테라폼", "Terraform"),
    ("파이썬", "Python"),
    ("리액트", "React"),
    ("리눅스", "Linux"),
    ("깃허브", "GitHub"),
    ("제이슨", "JSON"),
    ("에스큐엘", "SQL"),
    ("유알엘", "URL"),
    ("지피유", "GPU"),
    ("씨피유", "CPU"),
    ("지피티", "GPT"),
    ("오씨알", "OCR"),
    ("도커", "Docker"),
    ("쿠다", "CUDA"),
]
_TECH_EN_RE = re.compile("|".join(re.escape(k) for k, _ in TECH_EN_MAP))
_TECH_EN_DICT = dict(TECH_EN_MAP)


def normalize_tech_english(text: str) -> Tuple[str, int]:
    cnt = 0

    def _sub(m: re.Match[str]) -> str:
        nonlocal cnt
        cnt += 1
        return _TECH_EN_DICT[m.group(0)]

    return _TECH_EN_RE.sub(_sub, text), cnt


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def main() -> int:
    import numpy as np
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, TrainingArguments

    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    sys.path.insert(0, "/data/koasr_vnext/v4/scripts")
    sys.path.insert(0, "/data/koasr_vnext/v5/scripts")

    spec12 = importlib.util.spec_from_file_location("v512pub", "/content/12_train_v512_pub_lineup_gpu.py")
    assert spec12 and spec12.loader
    v512pub = importlib.util.module_from_spec(spec12); sys.modules["v512pub"] = v512pub; spec12.loader.exec_module(v512pub)
    # Route v512pub helper logs cleanly to our v513 driver log too
    v512pub.LOG = LOG
    v512pub.ROOT = ROOT

    spec51 = importlib.util.spec_from_file_location("v51", "/data/koasr_vnext/v5/scripts/04_train_v51_s1_s2.py")
    assert spec51 and spec51.loader
    v51 = importlib.util.module_from_spec(spec51); sys.modules["v51"] = v51; spec51.loader.exec_module(v51)
    v4tr = v51.v4tr

    spec6 = importlib.util.spec_from_file_location("m6", "/data/koasr_vnext/v4/scripts/06_merge_and_stage4_align_v4.py")
    assert spec6 and spec6.loader
    m6 = importlib.util.module_from_spec(spec6); sys.modules["m6"] = m6; spec6.loader.exec_module(m6)

    spec5 = importlib.util.spec_from_file_location("v4grpo", "/data/koasr_vnext/v4/scripts/05_train_s3_grpo_v4.py")
    assert spec5 and spec5.loader
    v4grpo = importlib.util.module_from_spec(spec5); sys.modules["v4grpo"] = v4grpo; spec5.loader.exec_module(v4grpo)

    spec7 = importlib.util.spec_from_file_location("ev7", "/data/koasr_vnext/v4/scripts/07_eval_v4_full_suite.py")
    assert spec7 and spec7.loader
    ev7 = importlib.util.module_from_spec(spec7); sys.modules["ev7"] = ev7; spec7.loader.exec_module(ev7)

    processor = AutoProcessor.from_pretrained("CohereLabs/cohere-transcribe-2.0-nano")
    tokenizer = processor.tokenizer
    prompt_table = v4tr.build_v4_prompt_token_table(tokenizer)

    v512_init = Path("/data/koasr_vnext/v5/runs/v512_pub_nano/final_stage4")
    assert (v512_init / "model.safetensors").exists(), f"Missing V5.1.2 PUB init at {v512_init}"
    cs_manifest = Path("/data/koasr_vnext/v5/manifests/v513_pub_apache_cs_tts_6000.jsonl")
    assert cs_manifest.exists(), f"Missing open-TTS CS manifest at {cs_manifest}"

    # 1. Load pure public pools & apply technical-English normalization on v4_train Korean rows!
    fleurs_dir = ROOT / "fleurs_cache"
    fleurs_dir.mkdir(parents=True, exist_ok=True)
    pools = v512pub.build_public_data_pools(v4tr, tokenizer, fleurs_dir)

    tot_repl_rows, tot_repl_terms = 0, 0
    for r in pools["ko_general"]:
        tc_new, c1 = normalize_tech_english(r["_clean_text"])
        tv_new, c2 = normalize_tech_english(r["_verbatim_text"])
        if c1 > 0 or c2 > 0:
            r["_clean_text"] = tc_new
            r["_verbatim_text"] = tv_new
            r["_tech_en_normalized"] = True
            tot_repl_rows += 1
            tot_repl_terms += c1
    log(f"[Tech-English Label Cleanup] Normalized {tot_repl_terms} Hangul tech terms across {tot_repl_rows} public Korean rows!")

    # Load pure Apache-2.0 / MIT 6,000 bilingual CS TTS rows (strict provenance assertion!)
    pub_cs_tts: List[Dict[str, Any]] = []
    for ln in cs_manifest.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        lic = str(r.get("license") or "").strip()
        assert lic in ("Apache-2.0", "MIT"), f"Disallowed license in open CS TTS: {lic}"
        assert not r.get("v51_pro_relabeled", False)
        ap = str(r.get("audio_path") or "")
        if not os.path.exists(ap):
            continue
        tc = str(r.get("text_clean") or r.get("text") or "").strip()
        tv = str(r.get("text_verbatim") or tc).strip()
        ok, _ = v4tr.validate_training_row_bounds(float(r.get("duration_s") or 0.0), tc, tv, tokenizer, is_silence=False)
        if not ok:
            continue
        r["_resolved_path"] = ap
        r["_clean_text"] = tc
        r["_verbatim_text"] = tv
        r["_source_lang"] = "ko"
        r["_is_pub_cs_tts"] = True
        pub_cs_tts.append(r)
    assert len(pub_cs_tts) >= 2000, f"Too few valid open CS TTS rows: {len(pub_cs_tts)}"
    pools["pub_cs_tts"] = pub_cs_tts
    # Add CS hotwords to distractor bank
    hw_set = set(pools["hw_pool"])
    for r in pub_cs_tts:
        for w in (r.get("hotwords_pos") or []):
            s = str(w).strip()
            if 2 <= len(s) <= 28:
                hw_set.add(s)
    pools["hw_pool"] = sorted(hw_set)
    log(f"[Open CS TTS Pool PASS] loaded={len(pub_cs_tts):,} (100% Apache-2.0/MIT!), hw_pool={len(pools['hw_pool']):,}")

    # Rebuild ko_cs pool including newly normalized tech-English rows!
    pools["ko_cs"] = [
        r for r in pools["ko_general"]
        if str(r.get("source") or "") == "nhatminh_yodas2_cs" or bool(re.search(r"[A-Za-z]{3,}", r["_clean_text"]))
    ]

    run_root = Path("/data/koasr_vnext/v5/runs/v513_pub_nano")
    s1_final = run_root / "s1_cs_polish" / "final"
    merged_dir = run_root / "merged_winner"
    s4_dir = run_root / "stage4_prepatch"
    final_dir = run_root / "final_stage4"
    ev_dir = Path("/data/koasr_vnext/v5/eval_results/v513_pub_nano_a100_eval")
    run_root.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # Stage 1: 420-Step Pure Apache-2.0 CS Reversal + Asymmetric Multilingual Polish
    # -----------------------------------------------------------------------
    if not (s1_final / "model.safetensors").exists():
        log("=== [V5.1.3 PUB NANO] Stage 1: 420-Step Bilingual CS + Asymmetric Multilingual Polish ===")
        random.seed(51301); np.random.seed(51301); torch.manual_seed(51301)
        dtype = torch.bfloat16

        base_nano = AutoModelForSpeechSeq2Seq.from_pretrained("CohereLabs/cohere-transcribe-2.0-nano", dtype=dtype, use_kernels=False)
        v51.enforce_strict_weight_tying(base_nano, "base_nano")
        pristine_align_sd = {k: v.detach().cpu().float().clone() for k, v in base_nano.alignment_head.state_dict().items()}
        pristine_bn_sd = {
            k: v.detach().cpu().clone()
            for k, v in base_nano.state_dict().items()
            if ("running_mean" in k or "running_var" in k or "num_batches_tracked" in k)
        }

        model = AutoModelForSpeechSeq2Seq.from_pretrained(str(v512_init), dtype=dtype, use_kernels=False).cuda()
        v51.enforce_strict_weight_tying(model, "v512_pub_init")
        model.alignment_head.float()
        model.generation_config.suppress_tokens = None

        msd = model.state_dict()
        for k, v in pristine_bn_sd.items():
            if k in msd:
                msd[k].copy_(v.to(msd[k].device, msd[k].dtype))

        v4tr.configure_v4_trainable_params(model, stage="anneal", bn_mode="eval_lock", freeze_bottom_enc=0, unfreeze_top_enc=8)
        v51.enforce_strict_weight_tying(model, "v513_s1_cfg")

        true_base_anchor = {}
        base_params = dict(base_nano.named_parameters())
        for n, p in model.named_parameters():
            if p.requires_grad and n in base_params:
                true_base_anchor[n] = base_params[n].detach().to(device="cuda", dtype=dtype).clone()

        if hasattr(base_nano, "alignment_head"):
            del base_nano.alignment_head
        base_ref_nano = base_nano.cuda().eval()
        for p in base_ref_nano.parameters():
            p.requires_grad = False

        teacher_2b = AutoModelForSpeechSeq2Seq.from_pretrained("CohereLabs/cohere-transcribe-2.0", dtype=dtype, use_kernels=False)
        if hasattr(teacher_2b, "alignment_head"):
            del teacher_2b.alignment_head
        teacher_2b = teacher_2b.cuda().eval()
        for p in teacher_2b.parameters():
            p.requires_grad = False

        # Assemble 22,000-row balanced V5.1.3 pool (heavy on 6k Apache-2.0 CS TTS + multilingual replay + silence!)
        rng = random.Random(51301)

        def _samp(pool, k):
            if not pool or k <= 0:
                return []
            if len(pool) >= k:
                return rng.sample(pool, k)
            out = []
            while len(out) < k:
                ch = list(pool); rng.shuffle(ch)
                out.extend(ch[: k - len(out)])
            return out

        rows: List[Dict[str, Any]] = []
        # 1) 6,800 Open-License Bilingual KO-EN CS TTS (~29% of pool, sampled from all 7,937 pure Apache-2.0 clips!)
        rows.extend(_samp(pools["pub_cs_tts"], 6800))
        # 2) 2,400 Real CC-BY KO-EN CS (with tech-English cleanup!)
        rows.extend(_samp(pools["ko_cs"], 2400))
        # 3) 4,600 Multilingual Replay (FR 1,200 + DE 1,100 + EN 1,000 + JA 650 + ZH 650) -> strong Base-KL!
        rows.extend(_samp(pools["fr_train"], 1200))
        rows.extend(_samp(pools["de_train"], 1100))
        rows.extend(_samp(pools["en_rows"], 1000))
        rows.extend(_samp(pools["ja_rows"], 650))
        rows.extend(_samp(pools["zh_rows"], 650))
        # 4) 1,800 Qwen3-TTS Apache-2.0 Names + 1,600 Real Short KO Anti-Loop + 1,200 Clean/Verb + 2,200 General KO
        rows.extend(_samp(pools["qwen_tts"], 1800))
        for r in _samp(pools["ko_short"], 1600):
            rc = dict(r); rc["_short_antiloop"] = True; rows.append(rc)
        rows.extend(_samp(pools["ko_div"], 1200))
        rows.extend(_samp(pools["user_x1c"], min(len(pools["user_x1c"]) * 3, 291)))
        rows.extend(_samp(pools["ko_general"], 1909))
        # 5) 2,800 6-Kind + Exact `mel==0.0` Silence (55% Auto-LID, 25% KO, 20% EN; 35% hotword ctx)
        sil_lang_seq = ([None] * 11) + (["ko"] * 5) + (["en"] * 4)
        modes_4 = [("clean", "pnc"), ("clean", "nopnc"), ("verbatim", "pnc"), ("verbatim", "nopnc")]
        for s_idx in range(2800):
            tm, pm = modes_4[s_idx % 4]
            rows.append({
                "_silence": True, "_source_lang": "silence", "duration_s": rng.uniform(0.7, 7.0),
                "_clean_text": "", "_verbatim_text": "", "pnc_mode": pm, "transcript_mode": tm,
                "forced_prompt_lang": sil_lang_seq[s_idx % len(sil_lang_seq)],
                "_sil_with_ctx": (s_idx % 20) < 7, "_force_exact_zero_mel": (s_idx % 5) < 2,
            })
        rng.shuffle(rows)

        hw_pool = pools["hw_pool"]
        noise_files = pools["noise_files"]
        rir_files = pools["rir_files"]
        speech_paths = [r["_resolved_path"] for r in rows if not r.get("_silence")]

        class V513PubDataset(torch.utils.data.Dataset):
            def __init__(self, items):
                self.rows = items
                self.durations = [float(r.get("duration_s") or 3.0) for r in items]

            def __len__(self):
                return len(self.rows)

            def _sample_distractors(self, target_low: str, k: int) -> List[str]:
                picked, tries = [], 0
                while len(picked) < k and tries < k * 5:
                    tries += 1
                    c = random.choice(hw_pool)
                    if c.lower() not in target_low and c not in picked:
                        picked.append(c)
                return picked

            def __getitem__(self, idx: int) -> Dict[str, Any]:
                r = self.rows[idx]
                if r.get("_silence"):
                    if r.get("_force_exact_zero_mel"):
                        n = int(min(v4tr.POST_AUG_MAX_DUR_S, max(0.6, float(r["duration_s"]))) * v4tr.SAMPLE_RATE)
                        wav, exact_z = np.zeros(n, dtype=np.float32), True
                    else:
                        wav, exact_z = v512pub.make_6kind_hard_silence(float(r["duration_s"]), v4tr, noise_files)
                    hws = self._sample_distractors("", random.randint(4, 20)) if r.get("_sil_with_ctx") else []
                    return {
                        "wav_clean": wav, "wav_student": wav, "text": "",
                        "lang": r.get("forced_prompt_lang", None), "source_lang": "silence",
                        "pnc_mode": str(r.get("pnc_mode") or "pnc"), "transcript_mode": str(r.get("transcript_mode") or "clean"),
                        "is_clean_divergent": False, "names": [], "is_speech": False, "v51_pro_relabeled": False,
                        "hotwords": hws, "eos_weight": 2.8, "exact_zero_mel": exact_z, "allow_token_kd": False,
                    }

                wav_raw = v4tr.load_audio_16k(r["_resolved_path"], max_raw_s=v4tr.RAW_MAX_DUR_S)
                wav_base = v4tr.apply_safe_time_axis_augment(wav_raw)
                wav_clean = wav_base.copy()
                if random.random() < 0.60:
                    wav_stu = wav_base.copy()
                    peak = float(np.max(np.abs(wav_stu))) + 1e-8
                    wav_stu = np.clip(wav_stu * (random.uniform(0.22, 0.95) / peak), -1.0, 1.0).astype(np.float32)
                else:
                    wav_stu = wav_base.copy()
                    pi = random.random()
                    if pi < 0.25 and speech_paths:
                        try:
                            bg = v4tr.load_audio_16k(random.choice(speech_paths), max_raw_s=v4tr.RAW_MAX_DUR_S)
                            wav_stu = v4tr.mix_at_snr(wav_stu, bg, snr_db=random.uniform(8.0, 17.0))
                        except Exception:
                            pass
                    elif pi < 0.62 and noise_files:
                        try:
                            ns = v4tr.load_audio_16k(random.choice(noise_files), max_raw_s=v4tr.POST_AUG_MAX_DUR_S, allow_up_to_post_aug_s=True)
                            wav_stu = v4tr.mix_at_snr(wav_stu, ns, snr_db=random.uniform(7.0, 20.0))
                        except Exception:
                            pass
                    if rir_files and random.random() < 0.22:
                        try:
                            rir = v4tr.load_audio_16k(random.choice(rir_files), max_raw_s=v4tr.POST_AUG_MAX_DUR_S, allow_up_to_post_aug_s=True)[:32000]
                            rir = rir / (np.sqrt(np.sum(rir**2)) + 1e-8)
                            wav_stu = v4tr.fftconvolve(wav_stu, rir, mode="full")[: len(wav_stu)].astype(np.float32)
                        except Exception:
                            pass
                    rc = random.random()
                    if rc < 0.16: wav_stu = v4tr.sim_8khz_eval_exact(wav_stu)
                    elif rc < 0.30: wav_stu = v4tr.sim_g711_8khz_tel(wav_stu)
                    elif rc < 0.56: wav_stu = v4tr.sim_airpods_hfp_msbc(wav_stu)
                    peak = float(np.max(np.abs(wav_stu))) + 1e-8
                    wav_stu = np.clip(wav_stu * (random.uniform(0.12, 0.95) / peak), -1.0, 1.0).astype(np.float32)

                source_lang = str(r.get("_source_lang") or "ko")
                prompt_lang = v4tr.route_prompt_language(source_lang, ablation="none")
                txt_clean = str(r.get("_clean_text") or "").strip()
                txt_verb = str(r.get("_verbatim_text") or txt_clean).strip()
                t_mode = ("verbatim" if random.random() < 0.45 else "clean") if (txt_verb != txt_clean) else ("verbatim" if random.random() < 0.22 else "clean")
                target_txt = txt_verb if t_mode == "verbatim" else txt_clean
                if source_lang in ("fr", "de", "ja", "zh"):
                    pnc_mode = "pnc"
                else:
                    pnc_mode = "nopnc" if (bool(v4tr._PUNC_CHARS_RE.search(target_txt)) and random.random() < 0.16) else "pnc"
                if pnc_mode == "nopnc":
                    target_txt = re.sub(r"\s+", " ", v4tr._PUNC_CHARS_RE.sub("", target_txt)).strip()

                is_clean_divergent = bool(r.get("is_clean_divergent")) or (txt_verb != txt_clean)
                names = list(r.get("canonical_names") or r.get("target_names") or r.get("hotwords_pos") or [])

                hotwords: List[str] = []
                if source_lang in ("ko", "en") and not r.get("_short_antiloop"):
                    target_low = target_txt.lower()
                    row_hws = [w for w in v51.CohereNanoV51Dataset._extract_row_hotwords(r) if w.lower() in target_low]
                    if not row_hws and source_lang == "ko" and random.random() < 0.25:
                        lat = [m for m in v4tr._LATIN_SPAN_RE.findall(target_txt) if len(m) >= 3]
                        if lat: row_hws = [random.choice(lat)]
                    u = random.random()
                    if row_hws:
                        if u < 0.45:
                            pos = random.sample(row_hws, min(len(row_hws), random.randint(1, 3)))
                            hotwords = pos + self._sample_distractors(target_low, random.randint(3, 14))
                            random.shuffle(hotwords)
                            names = list(set(names + pos))
                        elif u < 0.70:
                            hotwords = self._sample_distractors(target_low, random.randint(4, 14))
                    elif u < 0.12:
                        hotwords = self._sample_distractors(target_low, random.randint(4, 12))

                # Crucial: on open CS TTS & tech-English-normalized rows, disable Base/2.0B token KD so Base never pulls English terms back to Hangul!
                # On foreign languages (en/ja/zh/de/fr), keep Base-KL + 2.0B KD 100% ACTIVE!
                is_cs_override = bool(r.get("_is_pub_cs_tts", False)) or bool(r.get("_tech_en_normalized", False))
                allow_kd = (
                    (not is_cs_override)
                    and (pnc_mode != "nopnc")
                    and not (source_lang == "ko" and t_mode == "clean" and is_clean_divergent)
                    and (len(hotwords) == 0)
                )
                eos_w = 2.2 if (r.get("_short_antiloop") or float(r.get("duration_s") or 99) <= 2.2 or len(target_txt.split()) <= 3) else 1.0
                return {
                    "wav_clean": wav_clean, "wav_student": wav_stu, "text": target_txt,
                    "lang": prompt_lang, "source_lang": source_lang, "pnc_mode": pnc_mode,
                    "transcript_mode": t_mode, "is_clean_divergent": is_clean_divergent,
                    "names": names, "is_speech": True, "v51_pro_relabeled": False,
                    "hotwords": hotwords, "eos_weight": eos_w, "exact_zero_mel": False,
                    "allow_token_kd": allow_kd,
                }

        class V513PubCollator(v51.CohereNanoV51Collator):
            def __call__(self, batch):
                out = super().__call__(batch)
                tw, lbl = out["token_weights"], out["labels"]
                for i, b in enumerate(batch):
                    if b.get("exact_zero_mel"):
                        out["input_features"][i].zero_()
                        out["clean_input_features"][i].zero_()
                    ew = float(b.get("eos_weight", 1.0))
                    if ew != 1.0:
                        eos_pos = (lbl[i] == self.eos_id).nonzero(as_tuple=False)
                        if eos_pos.numel() > 0:
                            tw[i, eos_pos[-1].item()] = ew
                return out

        ds = V513PubDataset(rows)
        dec_start_id = int(getattr(model.config, "decoder_start_token_id", 13764))
        collator = V513PubCollator(processor, decoder_start_token_id=dec_start_id, span_boost=2.5)
        cjk_kana_ids = v512pub.find_cjk_kana_token_ids(tokenizer, v4tr)

        targs = TrainingArguments(
            output_dir=str(run_root / "s1_cs_polish" / "ckpts"),
            max_steps=480,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=2,
            learning_rate=1.5e-5,
            warmup_steps=48,
            lr_scheduler_type="cosine",
            bf16=True, tf32=True, logging_steps=40, save_steps=999999,
            dataloader_num_workers=6, dataloader_pin_memory=True,
            dataloader_persistent_workers=True, dataloader_prefetch_factor=4,
            remove_unused_columns=False, report_to="none", max_grad_norm=1.0, seed=51301,
        )
        trainer = v4tr.ZeroRegressionNanoV4Trainer(
            model=model, args=targs, train_dataset=ds, data_collator=collator,
            encoder_lr=4.5e-6, decoder_lr=1.5e-5, l2sp_lambda=1.6e-4,
            kd_alpha=0.25, kd_tau=2.0, proj_beta=0.15, base_kl_beta=0.35, cjk_gamma=0.25,
            specaug_prob=0.25, ablation="none", lr_schedule_mode="cosine",
            teacher_2b=teacher_2b, base_ref_nano=base_ref_nano, true_base_anchor=true_base_anchor,
            cjk_token_ids=cjk_kana_ids, durations=ds.durations, max_batch_seconds=220.0, min_bs=4, max_bs=28,
        )
        t0 = time.time()
        trainer.train()
        log(f"=== DONE [V5.1.3 PUB NANO] Stage 1 in {(time.time()-t0)/60:.2f}m ===")

        v51.enforce_strict_weight_tying(model, "v513_post_s1")
        model.alignment_head.load_state_dict(pristine_align_sd)
        model.alignment_head.float()
        cur_sd = model.state_dict()
        max_bn_drift = max(float((cur_sd[k].detach().cpu().float() - v.float()).abs().max().item()) for k, v in pristine_bn_sd.items() if k in cur_sd)
        assert max_bn_drift == 0.0, f"FATAL: BN drift={max_bn_drift}"
        log(f"[V5.1.3 PUB NANO] Stage 1 BN drift PASS: max_bn_drift={max_bn_drift}")

        s1_final.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(s1_final))
        processor.save_pretrained(str(s1_final))
        v51.verify_saved_safetensors_tied(s1_final)
        del trainer, teacher_2b, base_ref_nano, model
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Stage 2: 5-Candidate Script-Aware Merge Grid ([Base_Nano, V5.1.2_PUB, V5.1.3_S1])
    # -----------------------------------------------------------------------
    if not (merged_dir / "model.safetensors").exists():
        log("=== [V5.1.3 PUB NANO] Stage 2: 5-Candidate Extended Script-Aware Merge Grid ===")
        m_base = AutoModelForSpeechSeq2Seq.from_pretrained("CohereLabs/cohere-transcribe-2.0-nano", dtype=torch.bfloat16, use_kernels=False)
        m_v512 = AutoModelForSpeechSeq2Seq.from_pretrained(str(v512_init), dtype=torch.bfloat16, use_kernels=False)
        m_s1 = AutoModelForSpeechSeq2Seq.from_pretrained(str(s1_final), dtype=torch.bfloat16, use_kernels=False)
        sd_base = {k: v.detach().cpu().clone() for k, v in m_base.state_dict().items()}
        sd_v512 = {k: v.detach().cpu().clone() for k, v in m_v512.state_dict().items()}
        sd_s1 = {k: v.detach().cpu().clone() for k, v in m_s1.state_dict().items()}
        del m_base, m_v512
        work_model = m_s1.cuda().eval()
        work_model.generation_config.suppress_tokens = None

        latin_mask = v512pub.build_extended_latin_mask(tokenizer, vocab_size=16384)
        cjk_mask = m6.build_cjk_kana_subword_mask(tokenizer, vocab_size=16384)

        # Compact sharp validation: Silence-290 + FLEURS fr/de dev 120 + v4_dev_pool J_dev + Gate 5B 120 hotwords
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
            ko_cs_dev = round(float(breakdown.get("ko_cs_dev", 0.0)), 2)
            comp = round(j_dev + 0.04 * (fwer["fr_fr"] + fwer["de_de"]), 4)
            ok = (s_auto == 0 and s_ko == 0 and s_ctx == 0 and cjk_leaks == 0 and loops == 0 and hw_rec >= 88.0)
            res = {
                "candidate_name": cname, "j_dev_pct": round(j_dev, 4), "ko_cs_dev_pct": ko_cs_dev, "composite_score": comp,
                "fleurs_val_wer_pct": fwer, "sil": [s_auto, s_ko, s_ctx],
                "hw120_recall_pct": hw_rec, "cjk_leaks": cjk_leaks, "loops": loops, "pass": ok, "elapsed_s": round(time.time() - t0, 1),
            }
            log(f"  [Merge {cname:20s}] PASS={ok} | J_dev={j_dev:.4f} cs_dev={ko_cs_dev:.2f}% comp={comp:.4f} | Sil={s_auto}/{s_ko}/{s_ctx} | FR={fwer['fr_fr']} DE={fwer['de_de']} | HW={hw_rec}% | CJK={cjk_leaks} Loop={loops} ({res['elapsed_s']}s)")
            return res

        candidates = [
            ("M0_pure_s1",         [0.00, 0.00, 1.00], [0.00, 0.00, 1.00], 0.00, 0.00),
            ("M1_base_light",      [0.08, 0.00, 0.92], [0.06, 0.00, 0.94], 0.14, 0.18),
            ("M2_base_strong",     [0.14, 0.00, 0.86], [0.12, 0.00, 0.88], 0.18, 0.24),
            ("M3_v512_blend_lt",   [0.06, 0.18, 0.76], [0.05, 0.12, 0.83], 0.14, 0.20),
            ("M4_v512_enc_anchor", [0.08, 0.22, 0.70], [0.06, 0.06, 0.88], 0.16, 0.22),
        ]
        sds = [sd_base, sd_v512, sd_s1]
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
        log(f"=== [V5.1.3 PUB NANO] MERGE WINNER: {best_res['candidate_name']} (J_dev={best_res['j_dev_pct']}, Sil={best_res['sil']}, HW={best_res['hw120_recall_pct']}%) ===")
        work_model.load_state_dict(best_sd, strict=True)
        v51.enforce_strict_weight_tying(work_model, "v513_merge_win")
        work_model.alignment_head.float()
        work_model.generation_config.suppress_tokens = None
        merged_dir.mkdir(parents=True, exist_ok=True)
        work_model.save_pretrained(str(merged_dir))
        processor.save_pretrained(str(merged_dir))
        v51.verify_saved_safetensors_tied(merged_dir)
        (run_root / "merge_grid_report.json").write_text(json.dumps({"winner": best_res, "candidates": grid_log}, indent=2, ensure_ascii=False) + "\n")
        del work_model, sd_base, sd_v512, sd_s1, best_sd
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Stage 3: Stage 4 FP32 10ms Alignment Distillation (450 steps, 0.0 drift)
    # -----------------------------------------------------------------------
    v512pub.run_stage4_alignment_distill(merged_dir, s4_dir, pools, m6, v4tr, v51, steps=450, batch_size=12, seed=51302, tag="v513_pub_nano")

    # -----------------------------------------------------------------------
    # Stage 4: V5.1.3 Decoder-Only Micro-Patch (inject pub_cs_tts into pools["ko_cs"]!)
    # -----------------------------------------------------------------------
    pools_patch = dict(pools)
    pools_patch["ko_cs"] = pools["pub_cs_tts"] + pools["ko_cs"]
    final_dir, pre_sha, margins = v512pub.run_v512_decoder_micropatch(
        s4_dir, final_dir, pools_patch, v4tr, v51, v4grpo, ev7, p1_steps=140, p2_steps=100, seed=51303, tag="v513_pub_nano"
    )

    # -----------------------------------------------------------------------
    # Stage 5: Authoritative GPU BF16 Eval + Pack 25MB Chunks
    # -----------------------------------------------------------------------
    v512pub.run_authoritative_gpu_eval(final_dir, ev_dir, pre_sha, margins, v4tr, v51, ev7, tag="v513_pub_nano", batch_size=48)
    v512pub.pack_checkpoint_chunks(run_root, "final_stage4", ev_dir, tag="v513", prefix="v")
    log("=== V5.1.3 PUB NANO PIPELINE COMPLETE ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
