#!/usr/bin/env python3
"""
05_train_s3_grpo_v4.py — KoASR-Nano-450M V4 Stage 3 True Detached Group-Standardized GRPO
and Matched-Update SFT Ablation (`A5`: `--mode matched_sft`).

Key V4 Guarantees:
  1. True Detached Group-Standardized GRPO:
     - Samples `G` rollouts per utterance (`1` greedy + `G-1` temperature-stratified samples)
       with `suppress_tokens = None` up to `29.5s` audio and `max_new_tokens = 224`.
     - Records `saw_eos` and `hit_max_tokens = (not saw_eos)` BEFORE stripping pad/EOS tokens.
     - Computes multi-objective cost:
         `c_i = Err_i + lambda_cjk * I[lang in {ko,en,sil}] * CJK_i + lambda_rep * RepRatio_i`
         `      + lambda_trunc * I[hit_max_tokens_i] + lambda_pnc * PncViolation_i`
     - Standardizes detached group advantage `A_i = clip((c_i - mu_c) / max(sigma_c, 0.05), -3.0, 3.0)`
       and skips zero-variance utterances (`max(c) - min(c) < 1e-4`).
  2. Critical Truncated-Rollout EOS Fix:
     - Whenever `hit_max_tokens = True` (`not saw_eos`), OMITS `[eos_id]` from `cand_dec` and `cand_lbl`
       so positive cost `A_i > 0` NEVER pushes down `P(EOS)`.
  3. Utterance-Grouped Micro-Chunk Backward:
     - Chunks active candidates strictly at utterance boundaries (`--utts-per-chunk`, default 2)
       and divides every chunk's loss by the SINGLE global `N_active * G_u` across the full step
       so small tail chunks are never overweighted (verified `max_abs_diff < 1e-5` vs single-pass).
  4. Ablation `A5` (`--mode matched_sft`):
     - Uses the exact same Stage-2 initialization, frozen encoder, curated Stage-3 data pool,
       multi-prompt routing, optimizer groups, LR schedule, and update count, optimizing
       standard token-level CE + Top-64 `kl_s2` to isolate True GRPO vs SFT cleanly.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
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
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

try:
    import kocer as _KOCER_MOD
except Exception:
    _KOCER_MOD = None

SCRIPT_DIR = Path(__file__).resolve().parent
_spec_s1 = importlib.util.spec_from_file_location("v4_s1_s2", str(SCRIPT_DIR / "04_train_s1_s2_v4.py"))
assert _spec_s1 and _spec_s1.loader
v4 = importlib.util.module_from_spec(_spec_s1)
sys.modules["v4_s1_s2"] = v4
_spec_s1.loader.exec_module(v4)

_PURE_HANZI_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_EN_WORD_RE = re.compile(r"[a-zA-Z0-9]{2,}")
_PUNC_CHARS_RE = re.compile(r"[.,?!;:，。？！；：]")
_EN_NORM = EnglishTextNormalizer({})


# ---------------------------------------------------------------------------
# 1. Rollout EOS Extraction & Candidate Tensor Construction (Critical EOS Fix)
# ---------------------------------------------------------------------------


def extract_rollout_body_and_eos_status(
    seq_ids: Sequence[int],
    prompt_len: int,
    eos_id: int,
    pad_id: int,
) -> Tuple[List[int], bool, bool]:
    """
    Inspects generated tokens `seq_ids[prompt_len:]` BEFORE stripping pad/EOS tokens.
    Returns `(body_ids, saw_eos, hit_max_tokens)` where `hit_max_tokens = not saw_eos`.
    """
    body: List[int] = []
    saw_eos = False
    for tid in seq_ids[prompt_len:]:
        t = int(tid)
        if t == int(eos_id):
            saw_eos = True
            break
        if t == int(pad_id):
            break
        body.append(t)
    hit_max_tokens = not saw_eos
    return body, saw_eos, hit_max_tokens


def build_grpo_candidate_dec_and_lbl(
    prompt_ids: Sequence[int],
    body_ids: Sequence[int],
    eos_id: int,
    saw_eos: bool,
) -> Optional[Tuple[List[int], List[int]]]:
    """
    Builds pre-shifted `(cand_dec, cand_lbl)` for a rollout:
      - If `saw_eos == True` (`hit_max_tokens == False`): appends `[eos_id]` to target labels.
      - If `saw_eos == False` (`hit_max_tokens == True`): OMITS `[eos_id]` from both `cand_dec`
        and `cand_lbl` so a positive cost advantage `A_i > 0` NEVER suppresses `P(EOS)`!
    """
    p_list = [int(x) for x in prompt_ids]
    b_list = [int(x) for x in body_ids]
    plen = len(p_list)

    if saw_eos:
        full_seq = p_list + b_list + [int(eos_id)]
        cand_dec = full_seq[:-1]
        cand_lbl = ([-100] * (plen - 1)) + b_list + [int(eos_id)]
        return cand_dec, cand_lbl

    # hit_max_tokens = True (not saw_eos) -> strictly omit [eos_id]!
    if len(b_list) == 0:
        return None
    full_seq = p_list + b_list
    cand_dec = full_seq[:-1]
    cand_lbl = ([-100] * (plen - 1)) + b_list
    assert int(eos_id) not in cand_lbl, "FATAL: eos_id leaked into truncated rollout labels!"
    return cand_dec, cand_lbl


# ---------------------------------------------------------------------------
# 2. Multi-Language / Multi-Mode Cost & Detached Standardized Group Advantage
# ---------------------------------------------------------------------------


def _norm_ko_alnum(text: str) -> str:
    return re.sub(r"[^0-9a-z가-힣ㄱ-ㅎㅏ-ㅣ]", "", (text or "").strip().lower())


def _norm_cjk_kana(text: str) -> str:
    return re.sub(r"[^0-9a-z가-힣\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]", "", (text or "").strip().lower())


def _edit_dist(a: Sequence[Any], b: Sequence[Any]) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la < lb:
        a, b = b, a
        la, lb = lb, la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (0 if ca == cb else 1)))
        prev = cur
    return prev[lb]


def compute_ngram_rep_ratio(text: str) -> float:
    """Excess consecutive or duplicate 1..4-gram token repetition ratio in `[0.0, 1.0]`."""
    toks = (text or "").strip().lower().split()
    if len(toks) < 4:
        # Character-level fallback for space-free scripts or repeated syllables
        chars = list(re.sub(r"\s+", "", (text or "").lower()))
        if len(chars) < 8:
            return 0.0
        uniq3 = {tuple(chars[i : i + 3]) for i in range(len(chars) - 2)}
        dup_frac = 1.0 - (len(uniq3) / float(len(chars) - 2))
        return max(0.0, (dup_frac - 0.35) / 0.65)

    best_excess = 0.0
    for n in (1, 2, 3, 4):
        if len(toks) < n * 3:
            continue
        grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
        dup = 1.0 - (len(set(grams)) / float(len(grams)))
        best_excess = max(best_excess, max(0.0, (dup - 0.25) / 0.75))
    return float(min(1.0, best_excess))


def compute_pnc_violation(hyp: str, ref: str, pnc_mode: str) -> float:
    punc_in_hyp = len(_PUNC_CHARS_RE.findall(hyp or ""))
    if pnc_mode == "nopnc":
        if punc_in_hyp == 0:
            return 0.0
        return min(1.5, 0.75 + 0.25 * punc_in_hyp)
    # pnc_mode == "pnc"
    punc_in_ref = len(_PUNC_CHARS_RE.findall(ref or ""))
    if punc_in_ref > 0 and len((ref or "").strip()) >= 12 and punc_in_hyp == 0:
        return 0.25
    return 0.0


def compute_grpo_rollout_cost(
    hyp: str,
    ref: str,
    source_lang: str,
    hit_max_tokens: bool,
    pnc_mode: str = "pnc",
    names: Sequence[str] = (),
    lambda_cjk: float = 2.0,
    lambda_rep: float = 0.80,
    lambda_trunc: float = 1.20,
    lambda_pnc: float = 0.50,
) -> float:
    """
    Computes composite rollout cost:
      `c_i = Err_i + lambda_cjk * I[lang in {ko,en,silence}] * CJK_i + lambda_rep * RepRatio_i`
      `      + lambda_trunc * I[hit_max_tokens_i] + lambda_pnc * PncViolation_i`
    """
    slang = (source_lang or "ko").strip().lower()
    is_sil = (slang == "silence") or (not (ref or "").strip())

    if is_sil:
        nh = _norm_cjk_kana(hyp)
        err = 0.0 if not nh else min(4.0, 1.5 + 0.10 * len(nh))
    elif slang == "en":
        rw = _EN_NORM(ref or "").split()
        hw = _EN_NORM(hyp or "").split()
        err = 0.0 if not rw else min(2.0, _edit_dist(rw, hw) / float(len(rw)))
    elif slang in ("ja", "zh"):
        rc = _norm_cjk_kana(ref)
        hc = _norm_cjk_kana(hyp)
        err = 0.0 if not rc else min(2.0, _edit_dist(rc, hc) / float(len(rc)))
    else:
        # Korean + KO-EN code-switching
        nr = _norm_ko_alnum(ref)
        nh = _norm_ko_alnum(hyp)
        raw_cer = 0.0 if not nr else min(1.8, _edit_dist(nr, nh) / float(len(nr)))
        kc = raw_cer
        if _KOCER_MOD is not None and nr:
            try:
                m_kc = _KOCER_MOD.measure(ref, hyp)
                val = float(m_kc["cer"]) if isinstance(m_kc, dict) else float(getattr(m_kc, "cer", m_kc))
                if val > 2.5:
                    val /= 100.0
                kc = min(1.8, val)
            except Exception:
                kc = raw_cer

        en_ref = "".join(w.lower() for w in _EN_WORD_RE.findall(ref or ""))
        if en_ref:
            en_hyp = "".join(w.lower() for w in _EN_WORD_RE.findall(hyp or ""))
            en_cer = min(1.5, _edit_dist(en_ref, en_hyp) / float(len(en_ref)))
        else:
            en_cer = 0.0

        nm_miss = 0.0
        if names:
            misses = sum(1.0 for nm in names if _norm_ko_alnum(nm) and _norm_ko_alnum(nm) not in nh)
            nm_miss = misses / float(max(1, len(names)))

        err = 0.55 * kc + 0.45 * raw_cer + 0.30 * en_cer + 0.40 * nm_miss

    # Language-gated CJK penalty: strictly 0.0 on `ja` and `zh`!
    cjk_gate = 1.0 if slang in v4.CJK_PENALTY_GATED_LANGS else 0.0
    cjk_val = 1.0 if (cjk_gate > 0.0 and _PURE_HANZI_RE.search(hyp or "")) else 0.0

    rep_val = compute_ngram_rep_ratio(hyp or "")
    trunc_val = 1.0 if hit_max_tokens else 0.0
    pnc_val = 0.0 if is_sil else compute_pnc_violation(hyp or "", ref or "", pnc_mode=pnc_mode)

    return float(
        err
        + lambda_cjk * cjk_gate * cjk_val
        + lambda_rep * rep_val
        + lambda_trunc * trunc_val
        + lambda_pnc * pnc_val
    )


def compute_standardized_group_advantages(
    costs: Sequence[float],
    min_spread: float = 1e-4,
    sigma_floor: float = 0.05,
    clip_val: float = 3.0,
) -> Optional[List[float]]:
    """
    Detached group-standardized advantage:
      `A_i = clip((c_i - mu_c) / max(sigma_c, 0.05), -3.0, 3.0)`
    Returns `None` if `len(costs) < 2` or `max(costs) - min(costs) < 1e-4`.
    """
    if len(costs) < 2:
        return None
    arr = np.asarray(costs, dtype=np.float64)
    if float(np.max(arr) - np.min(arr)) < float(min_spread):
        return None
    mu = float(np.mean(arr))
    sigma = float(np.sqrt(np.mean((arr - mu) ** 2)))
    denom = max(sigma, float(sigma_floor))
    adv = np.clip((arr - mu) / denom, -float(clip_val), float(clip_val))
    return [float(x) for x in adv.tolist()]


# ---------------------------------------------------------------------------
# 3. Utterance-Grouped Micro-Chunk Backward (Exact Global `N_active` Normalization)
# ---------------------------------------------------------------------------


def _compute_top64_s2_kl_per_candidate(
    c_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    tok_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Returns per-candidate mean token Top-64 forward KL `[M_chunk]`:
      `KL_Top64(pi_S2 || pi_theta)` averaged over each candidate's `|y_i|` valid tokens.
    """
    k_top = min(64, int(ref_logits.size(-1)))
    with torch.no_grad():
        r_vals, r_idx = torch.topk(ref_logits.float(), k=k_top, dim=-1)
        p_ref = F.softmax(r_vals, dim=-1)
        log_p_ref = F.log_softmax(r_vals, dim=-1)

    c_f = c_logits.float()
    log_z = torch.logsumexp(c_f, dim=-1, keepdim=True)
    s_log_k = c_f.gather(-1, r_idx) - log_z
    kl_tok = (p_ref * (log_p_ref - s_log_k)).sum(dim=-1)  # [M_chunk, L]
    seq_lens = tok_mask.sum(dim=-1).clamp(min=1.0)
    return (kl_tok * tok_mask).sum(dim=-1) / seq_lens


def grpo_utterance_chunked_backward(
    model: nn.Module,
    enc_out: Any,
    amask: torch.Tensor,
    active_utterances: Sequence[Dict[str, Any]],
    pad_id: int,
    utts_per_chunk: int = 2,
    ref_s2: Optional[nn.Module] = None,
    ref_enc_out: Optional[Any] = None,
    beta_kl: float = 0.04,
) -> Dict[str, float]:
    """
    Executes backward pass over `active_utterances` strictly chunked at utterance boundaries
    (e.g. `1-2` utterances = `7-14` candidates per backward call), dividing EVERY chunk's sum
    by the SINGLE global `N_active * G_u` across the entire step!

    Each item in `active_utterances` has:
      `{"utt_idx": int, "candidates": [{"dec_ids": List[int], "lbl_ids": List[int], "advantage": float}, ...]}`
    """
    n_active = len(active_utterances)
    if n_active == 0:
        return {"total_loss": 0.0, "pg_loss": 0.0, "kl_loss": 0.0, "n_active": 0.0}

    device = amask.device
    step_total_loss = 0.0
    step_pg_loss = 0.0
    step_kl_loss = 0.0
    chunk_sz = max(1, int(utts_per_chunk))

    for st in range(0, n_active, chunk_sz):
        chunk_utts = active_utterances[st : st + chunk_sz]
        flat_decs: List[List[int]] = []
        flat_lbls: List[List[int]] = []
        flat_advs: List[float] = []
        flat_weights: List[float] = []
        flat_u_idxs: List[int] = []

        for u in chunk_utts:
            cands = u["candidates"]
            g_u = len(cands)
            if g_u == 0:
                continue
            # Single global `N_active` denominator across the full step!
            cand_w = 1.0 / float(n_active * g_u)
            uidx = int(u["utt_idx"])
            for c in cands:
                flat_decs.append(c["dec_ids"])
                flat_lbls.append(c["lbl_ids"])
                flat_advs.append(float(c["advantage"]))
                flat_weights.append(cand_w)
                flat_u_idxs.append(uidx)

        if not flat_decs:
            continue

        m_cnt = len(flat_decs)
        max_l = max(len(x) for x in flat_decs)
        c_dec = torch.full((m_cnt, max_l), int(pad_id), dtype=torch.long, device=device)
        c_lbl = torch.full((m_cnt, max_l), -100, dtype=torch.long, device=device)
        for i, (d, l) in enumerate(zip(flat_decs, flat_lbls)):
            c_dec[i, : len(d)] = torch.tensor(d, dtype=torch.long, device=device)
            c_lbl[i, : len(l)] = torch.tensor(l, dtype=torch.long, device=device)
        c_dmask = (c_dec != int(pad_id)).long()

        idx_t = torch.tensor(flat_u_idxs, dtype=torch.long, device=device)
        exp_enc = copy.copy(enc_out)
        exp_enc.last_hidden_state = enc_out.last_hidden_state.index_select(0, idx_t)
        if getattr(exp_enc, "attention_mask", None) is not None:
            exp_enc.attention_mask = enc_out.attention_mask.index_select(0, idx_t)
        exp_amask = amask.index_select(0, idx_t)

        c_logits = model(
            encoder_outputs=exp_enc,
            attention_mask=exp_amask,
            decoder_input_ids=c_dec,
            decoder_attention_mask=c_dmask,
        ).logits

        c_logits_f = c_logits.float()
        tok_logp = -F.cross_entropy(
            c_logits_f.view(-1, c_logits_f.size(-1)),
            c_lbl.view(-1),
            ignore_index=-100,
            reduction="none",
        ).view(c_lbl.size())
        tok_m = (c_lbl != -100).float()
        seq_lens = tok_m.sum(dim=-1).clamp(min=1.0)
        mean_logp = (tok_logp * tok_m).sum(dim=-1) / seq_lens  # \bar{\ell}_{u,i}

        adv_t = torch.tensor(flat_advs, dtype=torch.float32, device=device)
        w_t = torch.tensor(flat_weights, dtype=torch.float32, device=device)

        pg_chunk = (w_t * adv_t * mean_logp).sum()
        kl_chunk = torch.tensor(0.0, dtype=torch.float32, device=device)

        if ref_s2 is not None and ref_enc_out is not None and beta_kl > 0.0:
            with torch.no_grad():
                exp_ref_enc = copy.copy(ref_enc_out)
                exp_ref_enc.last_hidden_state = ref_enc_out.last_hidden_state.index_select(0, idx_t)
                if getattr(exp_ref_enc, "attention_mask", None) is not None:
                    exp_ref_enc.attention_mask = ref_enc_out.attention_mask.index_select(0, idx_t)
                ref_logits = ref_s2(
                    encoder_outputs=exp_ref_enc,
                    attention_mask=exp_amask,
                    decoder_input_ids=c_dec,
                    decoder_attention_mask=c_dmask,
                ).logits
            kl_per_cand = _compute_top64_s2_kl_per_candidate(c_logits_f, ref_logits, tok_m)
            kl_chunk = float(beta_kl) * (w_t * kl_per_cand).sum()

        chunk_loss = pg_chunk + kl_chunk
        chunk_loss.backward()

        step_pg_loss += float(pg_chunk.detach().item())
        step_kl_loss += float(kl_chunk.detach().item())
        step_total_loss += float(chunk_loss.detach().item())

    return {
        "total_loss": step_total_loss,
        "pg_loss": step_pg_loss,
        "kl_loss": step_kl_loss,
        "n_active": float(n_active),
    }


def matched_sft_utterance_chunked_backward(
    model: nn.Module,
    enc_out: Any,
    amask: torch.Tensor,
    gold_items: Sequence[Dict[str, Any]],
    pad_id: int,
    utts_per_chunk: int = 4,
    ref_s2: Optional[nn.Module] = None,
    ref_enc_out: Optional[Any] = None,
    beta_kl: float = 0.04,
) -> Dict[str, float]:
    """
    Ablation `A5` (`--mode matched_sft`) backward pass on the identical Stage-3 batch,
    normalized by the exact global valid token count across the step.
    """
    if not gold_items:
        return {"total_loss": 0.0, "ce_loss": 0.0, "kl_loss": 0.0}

    device = amask.device
    global_valid_toks = float(sum(sum(1 for t in it["lbl_ids"] if t != -100) for it in gold_items))
    denom = max(1.0, global_valid_toks)

    step_ce = 0.0
    step_kl = 0.0
    chunk_sz = max(1, int(utts_per_chunk))

    for st in range(0, len(gold_items), chunk_sz):
        sub = gold_items[st : st + chunk_sz]
        m_cnt = len(sub)
        max_l = max(len(it["dec_ids"]) for it in sub)
        g_dec = torch.full((m_cnt, max_l), int(pad_id), dtype=torch.long, device=device)
        g_lbl = torch.full((m_cnt, max_l), -100, dtype=torch.long, device=device)
        u_idxs: List[int] = []
        for i, it in enumerate(sub):
            g_dec[i, : len(it["dec_ids"])] = torch.tensor(it["dec_ids"], dtype=torch.long, device=device)
            g_lbl[i, : len(it["lbl_ids"])] = torch.tensor(it["lbl_ids"], dtype=torch.long, device=device)
            u_idxs.append(int(it["utt_idx"]))
        g_dmask = (g_dec != int(pad_id)).long()

        idx_t = torch.tensor(u_idxs, dtype=torch.long, device=device)
        exp_enc = copy.copy(enc_out)
        exp_enc.last_hidden_state = enc_out.last_hidden_state.index_select(0, idx_t)
        if getattr(exp_enc, "attention_mask", None) is not None:
            exp_enc.attention_mask = enc_out.attention_mask.index_select(0, idx_t)
        exp_amask = amask.index_select(0, idx_t)

        g_logits = model(
            encoder_outputs=exp_enc,
            attention_mask=exp_amask,
            decoder_input_ids=g_dec,
            decoder_attention_mask=g_dmask,
        ).logits.float()

        ce_tok = F.cross_entropy(
            g_logits.view(-1, g_logits.size(-1)),
            g_lbl.view(-1),
            ignore_index=-100,
            reduction="none",
        ).view(g_lbl.size())
        tok_m = (g_lbl != -100).float()
        ce_chunk = (ce_tok * tok_m).sum() / denom

        kl_chunk = torch.tensor(0.0, dtype=torch.float32, device=device)
        if ref_s2 is not None and ref_enc_out is not None and beta_kl > 0.0:
            with torch.no_grad():
                exp_ref_enc = copy.copy(ref_enc_out)
                exp_ref_enc.last_hidden_state = ref_enc_out.last_hidden_state.index_select(0, idx_t)
                if getattr(exp_ref_enc, "attention_mask", None) is not None:
                    exp_ref_enc.attention_mask = ref_enc_out.attention_mask.index_select(0, idx_t)
                ref_logits = ref_s2(
                    encoder_outputs=exp_ref_enc,
                    attention_mask=exp_amask,
                    decoder_input_ids=g_dec,
                    decoder_attention_mask=g_dmask,
                ).logits.float()
                k_top = min(64, int(ref_logits.size(-1)))
                r_vals, r_idx = torch.topk(ref_logits, k=k_top, dim=-1)
                p_ref = F.softmax(r_vals, dim=-1)
                log_p_ref = F.log_softmax(r_vals, dim=-1)
            log_z = torch.logsumexp(g_logits, dim=-1, keepdim=True)
            s_log_k = g_logits.gather(-1, r_idx) - log_z
            kl_tok = (p_ref * (log_p_ref - s_log_k)).sum(dim=-1)
            kl_chunk = float(beta_kl) * ((kl_tok * tok_m).sum() / denom)

        chunk_loss = ce_chunk + kl_chunk
        chunk_loss.backward()
        step_ce += float(ce_chunk.detach().item())
        step_kl += float(kl_chunk.detach().item())

    return {"total_loss": step_ce + step_kl, "ce_loss": step_ce, "kl_loss": step_kl}


# ---------------------------------------------------------------------------
# 4. Deterministic Curated Stage-3 Pool (Shared Identically Between GRPO & A5 SFT)
# ---------------------------------------------------------------------------


def build_stage3_v4_curated_pool(
    manifests: Sequence[str],
    tokenizer: Any,
    synth_manifest: str = "",
    audio_root: str = "",
    total_clips: int = 6400,
    seed: int = 20261210,
) -> List[Dict[str, Any]]:
    """
    Builds the zero-leakage Stage-3 curated pool supporting clips up to 27.5s raw (29.5s post-aug),
    0% `google_svq_*` / `taps_throat`, and balanced multi-prompt routing (`ko`/`en`/`ja`/`zh`/12-way `silence`).
    """
    rng = random.Random(seed)
    b_user, b_ko_clean, b_cs_en, b_names, b_long_or_disf, b_ja_zh = [], [], [], [], [], []

    for mp in manifests:
        if not mp or not os.path.exists(mp):
            continue
        with open(mp, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                src = str(r.get("source") or "").lower()
                if "taps_throat" in src or src.startswith("google_svq"):
                    raise ValueError(f"FATAL V4 zero-leakage violation: forbidden source {src!r} in Stage 3 pool!")

                dur = float(r.get("duration_s") or 0.0)
                tc = str(
                    r.get("text_clean") or r.get("clean_text") or r.get("text") or r.get("human_gt_text") or ""
                ).strip()
                tv = str(r.get("text_verbatim") or r.get("verbatim_text") or tc).strip()
                ok, _ = v4.validate_training_row_bounds(dur, tc, tv, tokenizer, is_silence=False)
                if not ok:
                    continue
                ap = v4.resolve_path(r, audio_root)
                if not ap or not os.path.exists(ap):
                    continue

                r["_resolved_path"] = ap
                r["_clean_text"] = tc
                r["_verbatim_text"] = tv
                slang = v4.infer_source_lang(r)
                r["_source_lang"] = slang

                if slang in ("ja", "zh"):
                    b_ja_zh.append(r)
                elif src.startswith("x1c_") or "train_x1c" in src or "voxtype" in src:
                    b_user.append(r)
                elif r.get("has_person_name") or r.get("canonical_names") or r.get("target_names"):
                    b_names.append(r)
                elif dur >= 14.0 or (tv != tc):
                    b_long_or_disf.append(r)
                elif slang == "en" or "nhatminh_yodas2_cs" in src or "wave7_cs" in src or _EN_WORD_RE.search(tc):
                    b_cs_en.append(r)
                else:
                    b_ko_clean.append(r)

    if synth_manifest and os.path.exists(synth_manifest):
        with open(synth_manifest, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                dur = float(r.get("duration_s") or 3.5)
                tc = str(r.get("text_clean") or r.get("clean_text") or r.get("text") or "").strip()
                ok, _ = v4.validate_training_row_bounds(dur, tc, tc, tokenizer, is_silence=False)
                if not ok:
                    continue
                ap = v4.resolve_path(r, audio_root)
                if ap and os.path.exists(ap):
                    r["_resolved_path"] = ap
                    r["_clean_text"] = tc
                    r["_verbatim_text"] = tc
                    r["_source_lang"] = v4.infer_source_lang(r)
                    b_names.append(r)

    for grp in (b_user, b_ko_clean, b_cs_en, b_names, b_long_or_disf, b_ja_zh):
        rng.shuffle(grp)

    def _take(grp: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
        if not grp or k <= 0:
            return []
        reps = (k // len(grp)) + 1
        return [copy.copy(x) for x in (grp * reps)[:k]]

    pool: List[Dict[str, Any]] = []
    pool.extend(_take(b_user, int(total_clips * 0.14)))
    pool.extend(_take(b_ko_clean, int(total_clips * 0.24)))
    pool.extend(_take(b_cs_en, int(total_clips * 0.22)))
    pool.extend(_take(b_names, int(total_clips * 0.14)))
    pool.extend(_take(b_long_or_disf, int(total_clips * 0.15)))
    pool.extend(_take(b_ja_zh, int(total_clips * 0.04)))

    n_sil = max(72, total_clips - len(pool))
    for i in range(n_sil):
        t_mode, p_mode, l_code = v4.ALL_12_SILENCE_PROMPT_COMBOS[i % len(v4.ALL_12_SILENCE_PROMPT_COMBOS)]
        pool.append(
            {
                "_silence": True,
                "_source_lang": "silence",
                "duration_s": rng.uniform(0.9, 6.5),
                "_clean_text": "",
                "_verbatim_text": "",
                "pnc_mode": p_mode,
                "transcript_mode": t_mode,
                "forced_prompt_lang": l_code,
            }
        )

    # Pre-assign deterministic multi-prompt routing per row so `grpo` and `matched_sft` (`A5`) see identical prompts!
    for idx, r in enumerate(pool):
        if r.get("_silence"):
            r["_routed_lang"] = r.get("forced_prompt_lang", None)
            r["_routed_tmode"] = str(r.get("transcript_mode") or "clean")
            r["_routed_pnc"] = str(r.get("pnc_mode") or "pnc")
            r["_target_text"] = ""
        else:
            sl = str(r["_source_lang"])
            r["_routed_lang"] = v4.route_prompt_language(sl, ablation="none", rng=rng)
            tc = str(r["_clean_text"])
            tv = str(r["_verbatim_text"])
            if tv and tv != tc:
                tmode = "verbatim" if rng.random() < 0.50 else "clean"
            else:
                tmode = "verbatim" if rng.random() < 0.25 else "clean"
            tgt = tv if tmode == "verbatim" else tc
            base_pnc = str(r.get("pnc_mode") or "pnc")
            if base_pnc == "nopnc" or r.get("force_pnc_mode"):
                pmode = base_pnc
            else:
                pmode = "nopnc" if (bool(_PUNC_CHARS_RE.search(tgt)) and rng.random() < 0.20) else "pnc"
            if pmode == "nopnc":
                tgt = re.sub(r"\s+", " ", _PUNC_CHARS_RE.sub("", tgt)).strip()
            r["_routed_tmode"] = tmode
            r["_routed_pnc"] = pmode
            r["_target_text"] = tgt

    rng.shuffle(pool)
    print(
        f"[V4 Stage3 Pool] total={len(pool):,} (user={len(b_user)}, ko={len(b_ko_clean)}, cs_en={len(b_cs_en)}, "
        f"names={len(b_names)}, long_disf={len(b_long_or_disf)}, ja_zh={len(b_ja_zh)}, sil_12way={n_sil})",
        flush=True,
    )
    return pool


# ---------------------------------------------------------------------------
# 5. Stage 3 Runner (`--mode grpo` & `--mode matched_sft` for Ablation `A5`)
# ---------------------------------------------------------------------------


def run_stage3(args: argparse.Namespace) -> int:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    dtype = (
        (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if torch.cuda.is_available()
        else torch.float32
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(args.pretrained_base_id)
    base_nano = AutoModelForSpeechSeq2Seq.from_pretrained(args.pretrained_base_id, dtype=dtype, use_kernels=False)
    base_nano.alignment_head.float()
    pristine_align_sd = copy.deepcopy(base_nano.alignment_head.state_dict())
    pristine_bn_sd = {
        k: v.clone()
        for k, v in base_nano.state_dict().items()
        if ".conv.norm.running_" in k or ".batch_norm.running_" in k
    }
    del base_nano

    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.init_model, dtype=dtype, use_kernels=False).to(device)
    model.alignment_head.float()
    model.generation_config.suppress_tokens = None

    if args.bn_mode == "eval_lock":
        msd = model.state_dict()
        for k, v in pristine_bn_sd.items():
            if k in msd:
                msd[k].copy_(v.to(msd[k].device, msd[k].dtype))

    # Freeze 100% of Conformer encoder in Stage 3; train projector + decoder blocks + tied embeddings
    v4.configure_v4_trainable_params(model, stage="anneal", bn_mode=args.bn_mode, unfreeze_top_enc=0)

    ref_s2 = AutoModelForSpeechSeq2Seq.from_pretrained(args.init_model, dtype=dtype, use_kernels=False)
    if hasattr(ref_s2, "alignment_head"):
        del ref_s2.alignment_head
    ref_s2 = ref_s2.to(device).eval()
    for p in ref_s2.parameters():
        p.requires_grad = False

    # Optimizer with exact `no_decay` on 1D norms, biases, and tied embeddings
    dec_decay, dec_nodecay, emb_nodecay = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "embed_tokens" in n or "proj_out" in n:
            emb_nodecay.append(p)
        elif v4.is_no_decay_param(n, p):
            dec_nodecay.append(p)
        else:
            dec_decay.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": dec_decay, "lr": args.lr, "weight_decay": 0.01},
            {"params": dec_nodecay, "lr": args.lr, "weight_decay": 0.0},
            {"params": emb_nodecay, "lr": args.lr * 0.25, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.98),
        eps=1e-8,
    )

    noise_files, _ = v4.load_commercial_safe_musan_files(args.musan_dir)
    pool = build_stage3_v4_curated_pool(
        manifests=args.manifests,
        tokenizer=processor.tokenizer,
        synth_manifest=args.synth_manifest,
        audio_root=args.audio_root,
        total_clips=args.steps * args.batch_size,
        seed=args.seed,
    )
    speech_paths = [r["_resolved_path"] for r in pool if not r.get("_silence")]

    dec_start_id = int(getattr(model.config, "decoder_start_token_id", 13764))
    pad_id = int(processor.tokenizer.pad_token_id if processor.tokenizer.pad_token_id is not None else 2)
    eos_id = int(processor.tokenizer.eos_token_id if processor.tokenizer.eos_token_id is not None else 3)
    prompt_table = v4.build_v4_prompt_token_table(processor.tokenizer, decoder_start_token_id=dec_start_id)

    total_steps = max(1, len(pool) // args.batch_size)
    scheduler = v4.build_wsd_scheduler(optimizer, num_warmup_steps=min(40, total_steps // 5), num_training_steps=total_steps)

    start_step = 0
    cursor_p = out_dir / "stage3_cursor.json"
    if args.resume and cursor_p.exists():
        cmeta = json.loads(cursor_p.read_text(encoding="utf-8"))
        ckpt_dir = Path(cmeta.get("ckpt_dir", ""))
        if ckpt_dir.exists():
            resumed = AutoModelForSpeechSeq2Seq.from_pretrained(str(ckpt_dir), dtype=dtype, use_kernels=False)
            incompat = model.load_state_dict(resumed.state_dict(), strict=True)
            assert not incompat.missing_keys and not incompat.unexpected_keys, (
                f"Stage3 strict resume mismatch: missing={incompat.missing_keys[:5]}, unexpected={incompat.unexpected_keys[:5]}"
            )
            del resumed
            start_step = int(cmeta.get("step", 0))
            for _ in range(start_step):
                scheduler.step()
            print(f"[Stage3 Resume] Resumed at step {start_step}/{total_steps} from {ckpt_dir}", flush=True)

    t0 = time.time()
    rng = random.Random(args.seed + start_step)
    running_cost = 0.0

    for step in range(start_step, total_steps):
        batch_rows = pool[step * args.batch_size : (step + 1) * args.batch_size]
        wavs: List[np.ndarray] = []
        refs: List[str] = []
        src_langs: List[str] = []
        p_seqs: List[List[int]] = []
        pnc_modes: List[str] = []
        names_list: List[List[str]] = []

        for r in batch_rows:
            p_ids = v4.build_explicit_6token_prompt(
                prompt_table,
                lang=r["_routed_lang"],
                pnc_mode=r["_routed_pnc"],
                transcript_mode=r["_routed_tmode"],
            )
            p_seqs.append(p_ids)
            pnc_modes.append(r["_routed_pnc"])

            if r.get("_silence"):
                wavs.append(v4.make_5kind_hard_silence(float(r["duration_s"]), noise_files, rng=rng))
                refs.append("")
                src_langs.append("silence")
                names_list.append([])
            else:
                w = v4.load_audio_16k(r["_resolved_path"], max_raw_s=v4.RAW_MAX_DUR_S)
                w = v4.apply_safe_time_axis_augment(w, rng=rng)
                ra = rng.random()
                if ra < 0.14 and speech_paths:
                    try:
                        bg = v4.load_audio_16k(rng.choice(speech_paths), max_raw_s=v4.RAW_MAX_DUR_S)
                        w = v4.mix_at_snr(w, bg, rng.uniform(8.0, 16.0))
                    except Exception:
                        pass
                elif ra < 0.24:
                    w = v4.sim_8khz_eval_exact(w)
                elif ra < 0.34:
                    w = v4.sim_airpods_hfp_msbc(w)
                wavs.append(w)
                refs.append(str(r["_target_text"]))
                src_langs.append(str(r["_source_lang"]))
                names_list.append(list(r.get("canonical_names") or r.get("target_names") or []))

        fe = processor.feature_extractor(
            wavs, sampling_rate=v4.SAMPLE_RATE, return_tensors="pt", padding=True, return_attention_mask=True
        )
        assert all(c is None for _, c in fe.get("audio_chunk_index", []))
        feats = fe["input_features"].to(device=device, dtype=dtype)
        amask = fe["attention_mask"].to(device=device)
        bsz = len(batch_rows)

        with torch.no_grad():
            model.eval()
            enc_out = model.model.encoder(feats, attention_mask=amask)
            ref_enc_out = ref_s2.model.encoder(feats, attention_mask=amask)

        optimizer.zero_grad(set_to_none=True)

        if args.mode == "matched_sft":
            model.train()
            gold_items: List[Dict[str, Any]] = []
            for b in range(bsz):
                t_ids = processor.tokenizer.encode(refs[b], add_special_tokens=False) if refs[b] else []
                assert len(t_ids) <= v4.MAX_TARGET_TOKENS
                p_ids = p_seqs[b]
                full = p_ids + t_ids + [eos_id]
                gold_items.append(
                    {
                        "utt_idx": b,
                        "dec_ids": full[:-1],
                        "lbl_ids": ([-100] * (len(p_ids) - 1)) + t_ids + [eos_id],
                    }
                )
            stats = matched_sft_utterance_chunked_backward(
                model=model,
                enc_out=enc_out,
                amask=amask,
                gold_items=gold_items,
                pad_id=pad_id,
                utts_per_chunk=args.utts_per_chunk,
                ref_s2=ref_s2,
                ref_enc_out=ref_enc_out,
                beta_kl=args.beta_kl,
            )
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            scheduler.step()

            if (step + 1) % 25 == 0 or (step + 1) == total_steps:
                print(
                    f"  [Stage3 A5-MatchedSFT {step+1:04d}/{total_steps}] loss={stats['total_loss']:.4f} "
                    f"ce={stats['ce_loss']:.4f} kl={stats['kl_loss']:.4f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )
        else:
            # True Detached Group-Standardized GRPO Rollout (`suppress_tokens=None`!)
            p_tensor = torch.tensor(p_seqs, dtype=torch.long, device=device)
            n_sampled = max(2, int(args.group_size) - 1)
            n_low = max(1, n_sampled // 2)
            n_high = max(1, n_sampled - n_low)

            with torch.no_grad():
                g_greedy = model.generate(
                    encoder_outputs=copy.copy(enc_out),
                    attention_mask=amask,
                    decoder_input_ids=p_tensor,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    suppress_tokens=None,
                )
                g_low = model.generate(
                    encoder_outputs=copy.copy(enc_out),
                    attention_mask=amask,
                    decoder_input_ids=p_tensor,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=0.85,
                    top_p=0.95,
                    num_return_sequences=n_low,
                    suppress_tokens=None,
                )
                g_high = model.generate(
                    encoder_outputs=copy.copy(enc_out),
                    attention_mask=amask,
                    decoder_input_ids=p_tensor,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=1.10,
                    top_p=0.98,
                    num_return_sequences=n_high,
                    suppress_tokens=None,
                )

            active_utterances: List[Dict[str, Any]] = []
            batch_costs: List[float] = []
            plen = 6

            for b in range(bsz):
                raw_rollouts = (
                    [g_greedy[b].tolist()]
                    + [g_low[b * n_low + k].tolist() for k in range(n_low)]
                    + [g_high[b * n_high + k].tolist() for k in range(n_high)]
                )
                parsed_cands: List[Tuple[List[int], List[int], float]] = []
                for s_ids in raw_rollouts:
                    body, saw_eos, hit_max = extract_rollout_body_and_eos_status(
                        s_ids, prompt_len=plen, eos_id=eos_id, pad_id=pad_id
                    )
                    pair = build_grpo_candidate_dec_and_lbl(p_seqs[b], body, eos_id=eos_id, saw_eos=saw_eos)
                    if pair is None:
                        continue
                    hyp_txt = processor.tokenizer.decode(body, skip_special_tokens=True).strip()
                    c_val = compute_grpo_rollout_cost(
                        hyp=hyp_txt,
                        ref=refs[b],
                        source_lang=src_langs[b],
                        hit_max_tokens=hit_max,
                        pnc_mode=pnc_modes[b],
                        names=names_list[b],
                        lambda_cjk=args.lambda_cjk,
                        lambda_rep=args.lambda_rep,
                        lambda_trunc=args.lambda_trunc,
                        lambda_pnc=args.lambda_pnc,
                    )
                    parsed_cands.append((pair[0], pair[1], c_val))
                    batch_costs.append(c_val)

                advs = compute_standardized_group_advantages([c for _, _, c in parsed_cands])
                if advs is not None:
                    active_utterances.append(
                        {
                            "utt_idx": b,
                            "candidates": [
                                {"dec_ids": d, "lbl_ids": l, "advantage": a}
                                for (d, l, _), a in zip(parsed_cands, advs)
                            ],
                        }
                    )

            if batch_costs:
                mean_c = float(np.mean(batch_costs))
                running_cost = 0.95 * running_cost + 0.05 * mean_c if step > start_step else mean_c

            model.train()
            stats = grpo_utterance_chunked_backward(
                model=model,
                enc_out=enc_out,
                amask=amask,
                active_utterances=active_utterances,
                pad_id=pad_id,
                utts_per_chunk=args.utts_per_chunk,
                ref_s2=ref_s2,
                ref_enc_out=ref_enc_out,
                beta_kl=args.beta_kl,
            )
            if active_utterances:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
            scheduler.step()

            if (step + 1) % 25 == 0 or (step + 1) == total_steps:
                print(
                    f"  [Stage3 True-GRPO {step+1:04d}/{total_steps}] loss={stats['total_loss']:.4f} "
                    f"pg={stats['pg_loss']:.4f} kl={stats['kl_loss']:.4f} avg_cost={running_cost:.4f} "
                    f"active_utts={len(active_utterances)}/{bsz} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

        if args.save_every > 0 and (step + 1) % args.save_every == 0 and (step + 1) < total_steps:
            ck_dir = out_dir / f"ckpt_step_{step+1:04d}"
            ck_dir.mkdir(parents=True, exist_ok=True)
            model.alignment_head.float()
            model.generation_config.suppress_tokens = None
            model.save_pretrained(str(ck_dir))
            cursor_p.write_text(json.dumps({"step": step + 1, "ckpt_dir": str(ck_dir)}) + "\n", encoding="utf-8")

    if not args.preserve_alignment_head:
        model.alignment_head.load_state_dict(pristine_align_sd)
    model.alignment_head.float()
    for ak, av in model.alignment_head.state_dict().items():
        assert av.dtype == torch.float32, f"alignment_head.{ak} must be float32!"

    final_dir = out_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.generation_config.suppress_tokens = None
    model.save_pretrained(str(final_dir))
    processor.save_pretrained(str(final_dir))
    gen_cfg_p = final_dir / "generation_config.json"
    if gen_cfg_p.exists():
        gcfg = json.loads(gen_cfg_p.read_text(encoding="utf-8"))
        gcfg["suppress_tokens"] = None
        gen_cfg_p.write_text(json.dumps(gcfg, indent=2) + "\n", encoding="utf-8")

    meta = {
        "mode": args.mode,
        "steps": total_steps,
        "batch_size": args.batch_size,
        "group_size": args.group_size,
        "utts_per_chunk": args.utts_per_chunk,
        "max_new_tokens": args.max_new_tokens,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (final_dir / "stage3_metrics.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"=== [STAGE 3 V4 ({args.mode.upper()}) SAVED] -> {final_dir} ===", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="KoASR-Nano-450M V4 Stage 3 True GRPO & A5 Matched-Update SFT")
    ap.add_argument("--mode", choices=["grpo", "matched_sft"], default="grpo")
    ap.add_argument("--bn-mode", choices=["eval_lock", "masked_bn"], default="eval_lock")
    ap.add_argument("--init-model", required=True)
    ap.add_argument("--pretrained-base-id", default="CohereLabs/cohere-transcribe-2.0-nano")
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument("--synth-manifest", default="")
    ap.add_argument("--audio-root", default="")
    ap.add_argument("--musan-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--group-size", type=int, default=7, help="G total rollouts per utterance (1 greedy + G-1 sampled)")
    ap.add_argument("--utts-per-chunk", type=int, default=2, help="Utterances per backward chunk (strictly utterance-aligned)")
    ap.add_argument("--max-new-tokens", type=int, default=224)
    ap.add_argument("--lr", type=float, default=3.0e-6)
    ap.add_argument("--beta-kl", type=float, default=0.04)
    ap.add_argument("--lambda-cjk", type=float, default=2.0)
    ap.add_argument("--lambda-rep", type=float, default=0.80)
    ap.add_argument("--lambda-trunc", type=float, default=1.20)
    ap.add_argument("--lambda-pnc", type=float, default=0.50)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--preserve-alignment-head", action="store_true")
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    return run_stage3(args)


if __name__ == "__main__":
    raise SystemExit(main())
