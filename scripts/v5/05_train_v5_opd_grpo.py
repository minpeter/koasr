#!/usr/bin/env python3
"""
05_train_v5_opd_grpo.py — V5 Stage 3 Multi-Objective Anti-Loop + Hotword + CS-Orthography
GRPO Trainer (Native TPU v5e-1 / CUDA BF16).

Directly optimizes exact sequence-level task objectives via group-relative policy gradients:
  1. Exact Normalized KoCER (clean & verbatim)
  2. English Code-Switching Orthography Recall (penalizing Hangul transliteration of English words)
  3. Native `<|startofcontext|>` Hotword Recall + Strict Zero-False-Trigger Penalty (`+0.60` cost!)
  4. Anti-Loop N-gram Repetition Penalty + V4 Truncated-EOS Omission
  5. Zero-CJK Hanzi Penalty & Zero-Silence-Hallucination Guard
  6. Reference-Model KL Anchor (`beta_kl = 0.04`) + Conformer `BatchNorm1d` `.eval()` Lock (`0.0` drift)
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
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

sys.path.insert(0, "/data/koasr_vnext/v4/scripts")
_v4_spec = importlib.util.spec_from_file_location("v4tr", "/data/koasr_vnext/v4/scripts/04_train_s1_s2_v4.py")
assert _v4_spec and _v4_spec.loader
v4tr = importlib.util.module_from_spec(_v4_spec)
sys.modules["v4tr"] = v4tr
_v4_spec.loader.exec_module(v4tr)

sys.path.insert(0, "/data/koasr_vnext/v5/scripts")
_v5_spec = importlib.util.spec_from_file_location("v5tr", "/data/koasr_vnext/v5/scripts/04_train_v5_hybrid.py")
assert _v5_spec and _v5_spec.loader
v5tr = importlib.util.module_from_spec(_v5_spec)
sys.modules["v5tr"] = v5tr
_v5_spec.loader.exec_module(v5tr)

ENG_WORD_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_+.#/-]{1,}\b")
HANZI_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")


def norm_ko_chars(s: str) -> str:
    return re.sub(r"[^0-9a-z가-힣]", "", unicodedata.normalize("NFKC", str(s or "")).lower())


def edit_dist(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cur[j] = min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = cur
    return prev[lb]


def ngram_rep_ratio(text: str, n: int = 3) -> float:
    toks = text.split()
    if len(toks) < n * 2:
        return 0.0
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    return max(0.0, 1.0 - len(set(grams)) / max(1, len(grams)))


def compute_v5_grpo_cost(
    hyp: str,
    ref: str,
    *,
    is_silence: bool,
    pos_hw: List[str],
    neg_hw: List[str],
    truncated: bool,
) -> float:
    hyp = (hyp or "").strip()
    ref = (ref or "").strip()
    if is_silence:
        return 0.0 if not hyp else min(1.5, 0.8 + 0.05 * len(hyp))

    rn, hn = norm_ko_chars(ref), norm_ko_chars(hyp)
    cer = edit_dist(rn, hn) / max(1, len(rn))
    cost = min(1.5, cer)

    # 1) Code-switching English orthography penalty
    ref_eng = {w.lower() for w in ENG_WORD_RE.findall(ref)}
    if ref_eng:
        hyp_low = hyp.lower()
        missed = sum(1 for w in ref_eng if w not in hyp_low)
        cost += 0.35 * (missed / len(ref_eng))

    # 2) Hotword recall + strict zero-false-trigger penalty
    hyp_low = hyp.lower()
    if pos_hw:
        missed_hw = sum(1 for w in pos_hw if w.lower() not in hyp_low)
        cost += 0.40 * (missed_hw / len(pos_hw))
    if neg_hw:
        ref_low = ref.lower()
        fp_hw = sum(1 for w in neg_hw if w.lower() in hyp_low and w.lower() not in ref_low)
        if fp_hw > 0:
            cost += 0.60 * min(2, fp_hw)

    # 3) Anti-loop & truncation & CJK Hanzi guard
    rep = ngram_rep_ratio(hyp, n=3)
    if rep > 0.20:
        cost += 0.50 * rep
    if truncated:
        cost += 0.35
    if HANZI_RE.search(hyp):
        cost += 0.50
    return float(cost)


def build_grpo_curated_pool(manifests: List[Path], pro_overlay: Optional[Path], max_items: int = 8000) -> List[Dict[str, Any]]:
    rows = v5tr.load_v5_training_rows(manifests, pro_overlay=pro_overlay, emilia_max_hours=120.0, synth_upsample=1)
    # Prioritize KO-EN CS, real mic, divergent clean/verbatim, and personal names
    hi, mid = [], []
    for r in rows:
        src = str(r.get("source") or "")
        tc = str(r.get("text_clean") or r.get("text") or "")
        if src.startswith("v5_synth_cs_") or src.startswith("x1c_") or src == "nhatminh_yodas2_cs" or r.get("is_clean_divergent") or ENG_WORD_RE.search(tc):
            hi.append(r)
        else:
            mid.append(r)
    random.shuffle(hi)
    random.shuffle(mid)
    n_hi = min(len(hi), int(max_items * 0.78))
    n_mid = min(len(mid), max_items - n_hi)
    pool = hi[:n_hi] + mid[:n_mid]
    random.shuffle(pool)
    print(f"[V5 Stage 3 GRPO Pool] total={len(pool):,} (high_leverage_CS_clean_mic={n_hi:,}, general={n_mid:,})", flush=True)
    return pool


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-model", type=str, required=True)
    ap.add_argument("--manifests", type=Path, nargs="+", required=True)
    ap.add_argument("--pro-overlay", type=Path, default=None)
    ap.add_argument("--audio-root", type=str, default="/data/koasr_vnext")
    ap.add_argument("--musan-dir", type=str, default="/data/koasr_vnext/v4/openslr_commercial_safe/musan")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch-utts", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=5)
    ap.add_argument("--lr", type=float, default=6e-6)
    ap.add_argument("--beta-kl", type=float, default=0.04)
    ap.add_argument("--hf-backup-repo", type=str, default="")
    ap.add_argument("--hf-backup-subdir", type=str, default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dev = v5tr.pick_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== KoASR V5 Stage 3 Multi-Objective GRPO | init={args.init_model} | dev={dev} | steps={args.steps} | G={args.group_size} ===", flush=True)

    proc = AutoProcessor.from_pretrained(args.init_model)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.init_model, dtype=torch.bfloat16, use_kernels=False)
    ref_model = AutoModelForSpeechSeq2Seq.from_pretrained(args.init_model, dtype=torch.bfloat16, use_kernels=False)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    if hasattr(model, "alignment_head"):
        model.alignment_head.float()
        for p in model.alignment_head.parameters():
            p.requires_grad = False
    v4tr.configure_encoder_bn_mode(model, "eval_lock")
    bn_snap = {
        name: (mod.running_mean.detach().cpu().clone(), mod.running_var.detach().cpu().clone())
        for name, mod in model.named_modules()
        if isinstance(mod, nn.BatchNorm1d)
    }

    # Freeze encoder in Stage 3 GRPO (focus decoder policy & cross-attention cleanly, 2x faster & zero BN risk!)
    enc = model.model.encoder if hasattr(model, "model") else model.encoder
    for p in enc.parameters():
        p.requires_grad = False

    # Explicitly tie LM head (`proj_out.weight`) to `token_embedding.weight` (initialized from `proj_out.weight`)
    # so PyTorch and GGUF have 0.000000 bit-exact weight parity!
    try:
        emb_w = model.model.transf_decoder._decoder.embedding.token_embedding
        if hasattr(model, "proj_out") and emb_w.weight.shape == model.proj_out.weight.shape:
            emb_w.weight.data.copy_(model.proj_out.weight.data)
            model.proj_out.weight = emb_w.weight
            print("[GRPO Tie] Re-tied proj_out.weight <-> token_embedding.weight (0.0 diff)!", flush=True)
    except Exception as e:
        print(f"[GRPO Tie WARN] {e}", flush=True)

    model = model.to(dev)
    ref_model = ref_model.to(dev)
    prompt_table = v4tr.build_v4_prompt_token_table(proc.tokenizer)
    eos_id = int(proc.tokenizer.eos_token_id)
    pad_id = int(proc.tokenizer.pad_token_id if proc.tokenizer.pad_token_id is not None else 0)

    musan_files, _ = v4tr.load_commercial_safe_musan_files(args.musan_dir) if os.path.isdir(args.musan_dir) else ([], {})
    pool = build_grpo_curated_pool(args.manifests, args.pro_overlay)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))

    t0 = time.time()
    costs_hist: List[float] = []
    log_fh = open(args.out_dir / "grpo_log.jsonl", "a", encoding="utf-8", buffering=1)

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_costs: List[float] = []
        step_loss_val = 0.0
        n_valid_utts = 0

        for u_i in range(args.batch_utts):
            is_sil = (random.random() < 0.06)
            if is_sil:
                wav = v4tr.make_5kind_hard_silence(dur_s=random.uniform(1.5, 6.0), noise_files=musan_files, rng=random)
                ref_txt = ""
                pos_hw = []
                neg_hw = random.sample(v5tr.GLOBAL_HARD_NEG_POOL, k=6) if random.random() < 0.5 else []
                ctx_hw = neg_hw
                t_mode = random.choice(["clean", "verbatim"])
            else:
                row = pool[(step * args.batch_utts + u_i) % len(pool)]
                ap_p = v4tr.resolve_path(row, args.audio_root)
                wav = v4tr.load_audio_16k(ap_p)
                if wav is None or len(wav) < 1600:
                    continue
                if len(wav) > int(24.0 * 16000):
                    wav = wav[: int(24.0 * 16000)]
                if random.random() < 0.25:
                    wav = v4tr.sim_airpods_hfp_msbc(wav)
                is_div = bool(row.get("is_clean_divergent"))
                t_mode = "clean" if (random.random() < 0.65 or not is_div) else "verbatim"
                ref_txt = str(row.get("text_clean") if t_mode == "clean" else row.get("text_verbatim") or row.get("text") or "").strip()
                pos_cands = list(row.get("hotwords_pos") or []) + list(row.get("target_names") or [])
                pos_cands = [w for w in dict.fromkeys(str(x).strip() for x in pos_cands if x) if w.lower() in ref_txt.lower()]
                if not pos_cands:
                    pos_cands = list(dict.fromkeys(ENG_WORD_RE.findall(ref_txt)))[:4]
                neg_cands = [w for w in random.sample(v5tr.GLOBAL_HARD_NEG_POOL, k=8) if w.lower() not in ref_txt.lower()]
                u_ctx = random.random()
                if u_ctx < 0.40:
                    ctx_hw, pos_hw, neg_hw = [], [], []
                elif u_ctx < 0.78 and pos_cands:
                    pos_hw = random.sample(pos_cands, k=min(3, len(pos_cands)))
                    neg_hw = neg_cands[:5]
                    ctx_hw = pos_hw + neg_hw
                    random.shuffle(ctx_hw)
                else:
                    pos_hw = []
                    neg_hw = neg_cands[:6]
                    ctx_hw = neg_hw

            prompt = v5tr.build_v5_context_prompt(
                prompt_table, proc.tokenizer, lang="ko", pnc_mode="pnc", transcript_mode=t_mode, hotwords=ctx_hw
            )
            feats = proc.feature_extractor([wav], sampling_rate=16000, return_tensors="pt", padding=True, return_attention_mask=True)
            inp_cpu = feats["input_features"]
            am_cpu = feats["attention_mask"]
            if dev == "tpu":
                t_axis = 1 if (inp_cpu.ndim == 3 and inp_cpu.shape[2] == 128) else 2
                cur_t = inp_cpu.shape[t_axis]
                tgt_t = next((bk for bk in v5tr.MEL_BUCKETS if bk >= cur_t), 3000)
                if tgt_t > cur_t:
                    pad_s = list(inp_cpu.shape)
                    pad_s[t_axis] = tgt_t - cur_t
                    inp_cpu = torch.cat([inp_cpu, torch.zeros(pad_s, dtype=inp_cpu.dtype)], dim=t_axis)
                    am_cpu = torch.cat([am_cpu, torch.zeros((am_cpu.shape[0], tgt_t - am_cpu.shape[1]), dtype=am_cpu.dtype)], dim=1)
            inp = inp_cpu.to(dev, dtype=torch.bfloat16)
            am = am_cpu.to(dev)
            dec_p = torch.tensor([prompt], dtype=torch.long, device=dev)

            # Generate G rollouts: 1 greedy + (G-1) sampled
            model.eval()
            cands_ids: List[List[int]] = []
            cands_trunc: List[bool] = []
            max_new = 32 if is_sil else min(180, max(48, len(proc.tokenizer.encode(ref_txt, add_special_tokens=False)) + 40))
            with torch.inference_mode():
                g0 = model.generate(
                    input_features=inp, attention_mask=am, decoder_input_ids=dec_p,
                    max_new_tokens=max_new, do_sample=False, eos_token_id=eos_id, suppress_tokens=None,
                )
                seq0 = g0[0].tolist()
                body0 = seq0[len(prompt) :]
                has_eos0 = eos_id in body0
                if has_eos0:
                    body0 = body0[: body0.index(eos_id) + 1]
                cands_ids.append(body0)
                cands_trunc.append(not has_eos0)

                if args.group_size > 1:
                    inp_g = inp.repeat(args.group_size - 1, 1, 1)
                    am_g = am.repeat(args.group_size - 1, 1)
                    dec_g = dec_p.repeat(args.group_size - 1, 1)
                    gs = model.generate(
                        input_features=inp_g, attention_mask=am_g, decoder_input_ids=dec_g,
                        max_new_tokens=max_new, do_sample=True, temperature=0.75, top_p=0.92,
                        eos_token_id=eos_id, suppress_tokens=None,
                    )
                    for row_g in gs.tolist():
                        b_g = row_g[len(prompt) :]
                        has_e = eos_id in b_g
                        if has_e:
                            b_g = b_g[: b_g.index(eos_id) + 1]
                        cands_ids.append(b_g)
                        cands_trunc.append(not has_e)

            # Score all G candidates
            hyps = [proc.tokenizer.decode(b, skip_special_tokens=True).strip() for b in cands_ids]
            costs = [
                compute_v5_grpo_cost(h, ref_txt, is_silence=is_sil, pos_hw=pos_hw, neg_hw=neg_hw, truncated=tr)
                for h, tr in zip(hyps, cands_trunc)
            ]
            step_costs.append(float(np.mean(costs)))
            c_arr = np.array(costs, dtype=np.float32)
            if float(c_arr.std()) < 1e-5:
                continue
            advs = -(c_arr - c_arr.mean()) / (c_arr.std() + 1e-6)

            # Compute GRPO policy loss + ref KL over the G candidates
            model.train()
            v4tr.configure_encoder_bn_mode(model, "eval_lock")
            seqs = [prompt + b for b in cands_ids]
            max_l = max(len(s) for s in seqs)
            if max_l <= len(prompt):
                continue
            if dev == "tpu":
                max_l = next((bk for bk in v5tr.LBL_BUCKETS if bk >= max_l), 448)
            G = len(seqs)
            dec_in_cpu = torch.full((G, max_l - 1), pad_id, dtype=torch.long)
            lbl_cpu = torch.full((G, max_l - 1), -100, dtype=torch.long)
            for gi, (s, trunc) in enumerate(zip(seqs, cands_trunc)):
                s = s[:max_l]
                n_s = len(s) - 1
                dec_in_cpu[gi, :n_s] = torch.tensor(s[:-1], dtype=torch.long)
                lbl_cpu[gi, :n_s] = torch.tensor(s[1:], dtype=torch.long)
                lbl_cpu[gi, : max(0, len(prompt) - 1)] = -100
                # V4 Truncated-EOS Omission: if candidate hit max_new without EOS, mask final step cleanly
                if trunc and n_s > len(prompt):
                    lbl_cpu[gi, n_s - 1] = -100
            dec_in_b = dec_in_cpu.to(dev)
            lbl_b = lbl_cpu.to(dev)

            inp_b = inp.repeat(G, 1, 1)
            am_b = am.repeat(G, 1)
            dec_am_b = (dec_in_b != pad_id).long()

            out_cur = model(input_features=inp_b, attention_mask=am_b, decoder_input_ids=dec_in_b, decoder_attention_mask=dec_am_b, return_dict=True)
            with torch.no_grad():
                out_ref = ref_model(input_features=inp_b, attention_mask=am_b, decoder_input_ids=dec_in_b, decoder_attention_mask=dec_am_b, return_dict=True)

            logp_cur = F.log_softmax(out_cur.logits.float(), dim=-1)
            logp_ref = F.log_softmax(out_ref.logits.float(), dim=-1)
            valid = lbl_b != -100
            safe_l = lbl_b.clamp(min=0).unsqueeze(-1)
            tok_lp = logp_cur.gather(-1, safe_l).squeeze(-1)
            tok_ref_lp = logp_ref.gather(-1, safe_l).squeeze(-1)

            # Per-sequence mean logp & reverse KL
            tok_cnt = valid.float().sum(dim=-1).clamp(min=1.0)
            seq_lp = (tok_lp * valid.float()).sum(dim=-1) / tok_cnt
            kl_seq = ((torch.exp(tok_ref_lp - tok_lp) - (tok_ref_lp - tok_lp) - 1.0).clamp(min=0.0, max=20.0) * valid.float()).sum(dim=-1) / tok_cnt
            adv_t = torch.tensor(advs, dtype=torch.float32, device=dev)

            utt_loss = (-(adv_t * seq_lp).mean() + args.beta_kl * kl_seq.mean()) / args.batch_utts
            utt_loss.backward()
            step_loss_val += float(utt_loss.detach().item())
            n_valid_utts += 1

        if n_valid_utts > 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            costs_hist.extend(step_costs)

        if step % 10 == 0 or step == 1:
            bn_d = v5tr.check_bn_drift(model, bn_snap)
            assert bn_d < 1e-6, f"FATAL BN DRIFT IN GRPO: {bn_d}"
            avg_c = float(np.mean(costs_hist[-100:])) if costs_hist else 0.0
            rec = {"step": step, "avg_cost_100": round(avg_c, 4), "loss": round(step_loss_val, 4), "bn_drift": bn_d, "elapsed_m": round((time.time()-t0)/60.0, 2)}
            log_fh.write(json.dumps(rec) + "\n")
            print(f"[GRPO {step:4d}/{args.steps}] avg_cost_100={avg_c:.4f} loss={step_loss_val:.4f} bn={bn_d:.1e} ({(time.time()-t0)/60:.1f}m)", flush=True)

        if step % 250 == 0 and step < args.steps:
            cdir = args.out_dir / f"ckpt_step_{step:04d}"
            cdir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(cdir))
            proc.save_pretrained(str(cdir))

    fdir = args.out_dir / "final"
    fdir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(fdir))
    proc.save_pretrained(str(fdir))
    if args.hf_backup_repo and args.hf_backup_subdir:
        try:
            from huggingface_hub import HfApi
            HfApi().upload_folder(
                folder_path=str(fdir),
                repo_id=args.hf_backup_repo,
                repo_type="model",
                path_in_repo=f"{args.hf_backup_subdir}/final",
            )
            print(f"  [HF Backup] Uploaded final -> {args.hf_backup_repo}/{args.hf_backup_subdir}/final", flush=True)
        except Exception as e:
            print(f"  [HF Backup WARN] {e}", flush=True)
    log_fh.close()
    print(f"=== V5 STAGE 3 GRPO COMPLETE in {(time.time()-t0)/60:.1f}m -> {fdir} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
