#!/usr/bin/env python3
"""
06_merge_and_stage4_align_v4.py — Phase 4 Asymmetric Script-Aware Merge (`merge`),
Merge Ablation `M0` (`--ablation-m0-no-script-anchor`), and Post-Merge Stage 4
10ms Alignment Head 2.0B Distillation & CTC Row `8834` Repair (`stage4_align`).

Guarantees:
  1. Phase 4 Asymmetric Script-Aware Merge (`merge`):
     - Asserts `all(w >= 0)` and `abs(sum(enc_w) - 1.0) < 1e-6` and `abs(sum(dec_w) - 1.0) < 1e-6`
       and 100% identical `state_dict` keys across all merged checkpoints.
     - Constructs exact `pure_ascii_subword_mask` (`9,946` rows on Cohere 16,384 vocab — explicitly
       excluding `<unk>`, `<pad>`, special tokens, and all 256 `<0xNN>` byte-fallback tokens!)
       AND `cjk_kana_subword_mask` (Hanzi/Hiragana/Katakana rows anchored with `w_0^cjk` to protect
       `ja_jp` & `cmn_hans_cn` embeddings).
     - `--ablation-m0-no-script-anchor`: keeps `enc_w` and `dec_w` 100% identical and ONLY sets
       `en_extra = 0.0` (zero encoder/decoder confound).
     - Supports `--bn-mode {eval_lock, masked_bn}` (blends learned BN buffers under `masked_bn`
       instead of clobbering with Base), sets `generation_config.suppress_tokens = None`, and
       keeps `alignment_head` strictly in `torch.float32`.
  2. Post-Merge Stage 4 10ms Alignment Head Distillation & Row `8834` Repair (`stage4_align`):
     - Freezes 100% of `model.encoder`, `model.decoder`, `multi_modal_projector`, and `proj_out`,
       recording pre-Stage-4 SHA-256 & tensor snapshots and asserting `0.0` max abs diff after
       Stage 4 (provably `0.0` transcription drift!).
     - Uses `register_forward_hook` on `encoder.layers[ts_layer]` and `encoder.layers[wb_layer]`
       into sparse dict `{ts_layer + 1: ..., wb_layer + 1: ...}` (caching 2 layers instead of 48)
       and runs a mandatory Step-0 `torch.allclose` assertion against `output_hidden_states=True`.
     - Runs `student.alignment_head.float()` inside `with torch.amp.autocast("cuda", enabled=False):`.
     - Inspects BOTH Teacher 2.0B and Student Nano CTC row norms; resets Student Row `8834`
       (`'διαίτε'`) to median non-outlier scale + zero bias (excluded from L2-SP), and masks any
       outlier teacher row (`norm > 3.0 * median_norm`) in teacher soft targets.
     - Optimizes frame-masked CTC KL (`encoder_output_mask`) + frame-masked boundary soft-BCE
       (`attention_mask`, `5x` positive weight where `p_teacher > 0.10`), asserts all 33
       `alignment_head` tensors are `torch.float32`, and provides GGUF `F32`-pin helpers/verifiers.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

SCRIPT_DIR = Path(__file__).resolve().parent
_spec_s1 = importlib.util.spec_from_file_location("v4_s1_s2", str(SCRIPT_DIR / "04_train_s1_s2_v4.py"))
assert _spec_s1 and _spec_s1.loader
v4 = importlib.util.module_from_spec(_spec_s1)
sys.modules["v4_s1_s2"] = v4
_spec_s1.loader.exec_module(v4)

_BYTE_FALLBACK_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")


# ---------------------------------------------------------------------------
# 1. Script-Aware Vocabulary Masks (`9,946` Pure ASCII + CJK/Kana Protection)
# ---------------------------------------------------------------------------


def _is_cjk_or_kana_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x20000 <= cp <= 0x2A6DF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x3040 <= cp <= 0x30FF)
        or (0x31F0 <= cp <= 0x31FF)
        or (0xFF66 <= cp <= 0xFF9F)
    )


def _is_hangul_char(ch: str) -> bool:
    cp = ord(ch)
    return (0xAC00 <= cp <= 0xD7A3) or (0x1100 <= cp <= 0x11FF) or (0x3130 <= cp <= 0x318F)


def build_pure_ascii_subword_mask(tokenizer: Any, vocab_size: Optional[int] = None) -> torch.Tensor:
    """
    Builds boolean mask over `[vocab_size]` identifying pure ASCII alphabetic subwords
    (`9,946` rows on Cohere Transcribe 2.0's 16,384 vocab), explicitly excluding:
      - `<unk>`, `<pad>`, `<s>`, `</s>`, and all `tokenizer.all_special_ids`
      - `<|...|>` control tokens
      - All 256 `<0x00>..<0xFF>` byte-fallback tokens
    """
    vocab = tokenizer.get_vocab()
    vsize = int(vocab_size if vocab_size is not None else max(len(vocab), getattr(tokenizer, "vocab_size", 0)))
    special_ids: Set[int] = set(int(x) for x in (getattr(tokenizer, "all_special_ids", []) or []))
    mask = torch.zeros(vsize, dtype=torch.bool)

    for tok, tid_raw in vocab.items():
        tid = int(tid_raw)
        if tid < 0 or tid >= vsize:
            continue
        if tid in special_ids:
            continue
        if tok in ("<unk>", "<pad>", "<s>", "</s>"):
            continue
        if tok.startswith("<|") and tok.endswith("|>"):
            continue
        if _BYTE_FALLBACK_RE.match(tok):
            continue
        clean_t = tok.replace("▁", "").strip()
        if clean_t and clean_t.isascii() and any(c.isalpha() for c in clean_t):
            mask[tid] = True

    # Enforce exact 9,946 row count when running against the canonical 16,384-token Cohere vocabulary
    if vsize == 16384 and len(vocab) == 16384 and tokenizer.convert_tokens_to_ids("<|ko|>") == 110:
        cnt = int(mask.sum().item())
        assert cnt == 9946, f"Expected exact 9,946 pure ASCII subword rows on Cohere vocab, got {cnt}!"
    return mask


def build_cjk_kana_subword_mask(tokenizer: Any, vocab_size: Optional[int] = None) -> torch.Tensor:
    """
    Builds boolean mask over `[vocab_size]` identifying Hanzi / Hiragana / Katakana subword rows
    (excluding specials, `<0xNN>`, Hangul, and ASCII) to protect `ja_jp` & `cmn_hans_cn` embeddings.
    """
    vocab = tokenizer.get_vocab()
    vsize = int(vocab_size if vocab_size is not None else max(len(vocab), getattr(tokenizer, "vocab_size", 0)))
    special_ids: Set[int] = set(int(x) for x in (getattr(tokenizer, "all_special_ids", []) or []))
    mask = torch.zeros(vsize, dtype=torch.bool)

    for tok, tid_raw in vocab.items():
        tid = int(tid_raw)
        if tid < 0 or tid >= vsize or tid in special_ids:
            continue
        if tok in ("<unk>", "<pad>", "<s>", "</s>") or (tok.startswith("<|") and tok.endswith("|>")):
            continue
        if _BYTE_FALLBACK_RE.match(tok):
            continue
        clean_t = tok.replace("▁", "").strip()
        if not clean_t:
            continue
        has_cjk_kana = any(_is_cjk_or_kana_char(c) for c in clean_t)
        has_ko_or_ascii = any(_is_hangul_char(c) or c.isascii() for c in clean_t)
        if has_cjk_kana and not has_ko_or_ascii:
            mask[tid] = True

    return mask


# ---------------------------------------------------------------------------
# 2. Phase 4 Asymmetric Script-Aware Merge + `M0` Ablation
# ---------------------------------------------------------------------------


def _build_anchored_row_weights(dec_w: Sequence[float], extra_base: float, max_base: float = 0.60) -> List[float]:
    if abs(extra_base) < 1e-12:
        return [float(x) for x in dec_w]
    w0 = min(float(max_base), max(0.0, float(dec_w[0]) + float(extra_base)))
    tail_sum = sum(float(x) for x in dec_w[1:])
    if tail_sum <= 1e-12:
        out = [1.0] + [0.0] * (len(dec_w) - 1)
    else:
        scale = (1.0 - w0) / tail_sum
        out = [w0] + [float(x) * scale for x in dec_w[1:]]
    assert all(w >= -1e-9 for w in out) and abs(sum(out) - 1.0) < 1e-6
    return out


def merge_v4_state_dicts(
    sds: Sequence[Dict[str, torch.Tensor]],
    enc_w: Sequence[float],
    dec_w: Sequence[float],
    ascii_mask: torch.Tensor,
    cjk_kana_mask: torch.Tensor,
    en_extra_base: float = 0.18,
    cjk_extra_base: float = 0.22,
    ablation_m0_no_script_anchor: bool = False,
    bn_mode: str = "eval_lock",
    freeze_bottom_enc: int = 8,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """
    Pure functional state_dict merger implementing Phase 4 Asymmetric Script-Aware Merge:
      - Validates non-negativity, unit-simplex sum (`atol=1e-6`), and identical `state_dict` keys.
      - When `ablation_m0_no_script_anchor=True` (`M0`), keeps `enc_w` and `dec_w` 100% identical
        and ONLY zeroes `en_extra_base = 0.0` (0 encoder/decoder confound!).
      - Preserves `alignment_head` strictly in `torch.float32`.
    """
    if len(sds) < 2:
        raise ValueError(f"Need at least 2 state_dicts to merge, got {len(sds)}")
    if len(enc_w) != len(sds) or len(dec_w) != len(sds):
        raise ValueError(f"Weight lengths enc_w={len(enc_w)}, dec_w={len(dec_w)} must match len(sds)={len(sds)}")

    ew = [float(x) for x in enc_w]
    dw = [float(x) for x in dec_w]
    assert all(w >= 0.0 for w in ew), f"Negative encoder merge weight in {ew}"
    assert all(w >= 0.0 for w in dw), f"Negative decoder merge weight in {dw}"
    assert abs(sum(ew) - 1.0) < 1e-6, f"Encoder weights must sum to 1.0, got {sum(ew)} ({ew})"
    assert abs(sum(dw) - 1.0) < 1e-6, f"Decoder weights must sum to 1.0, got {sum(dw)} ({dw})"

    ref_keys = set(sds[0].keys())
    for idx, sd in enumerate(sds[1:], start=1):
        assert set(sd.keys()) == ref_keys, f"Checkpoint {idx} state_dict keys mismatch Base!"

    eff_en_extra = 0.0 if ablation_m0_no_script_anchor else float(en_extra_base)
    eff_cjk_extra = float(cjk_extra_base)
    en_row_w = _build_anchored_row_weights(dw, eff_en_extra, max_base=0.58)
    cjk_row_w = _build_anchored_row_weights(dw, eff_cjk_extra, max_base=0.65)

    merged: Dict[str, torch.Tensor] = {}
    locked_cnt = 0
    blended_cnt = 0

    for k, v_base in sds[0].items():
        v_ref = sds[-1][k]
        if k.startswith("alignment_head."):
            # Always keep alignment_head strictly in float32 from Base (Stage 4 distills it post-merge!)
            merged[k] = v_base.detach().float().clone()
            locked_cnt += 1
            continue

        is_bn_key = (".conv.norm." in k) or (".batch_norm." in k)
        if is_bn_key:
            if bn_mode == "eval_lock" or not v_ref.is_floating_point():
                merged[k] = v_base.detach().clone() if bn_mode == "eval_lock" else v_ref.detach().clone()
                locked_cnt += 1
            else:
                # masked_bn: blend learned floating-point BN params & running_mean/running_var with enc_w!
                lidx_bn = (
                    int(k.split("model.encoder.layers.")[1].split(".")[0])
                    if k.startswith("model.encoder.layers.")
                    else freeze_bottom_enc
                )
                if lidx_bn < freeze_bottom_enc:
                    merged[k] = v_base.detach().clone()
                    locked_cnt += 1
                else:
                    acc = torch.zeros_like(v_ref, dtype=torch.float32)
                    for w, sd in zip(ew, sds):
                        acc.add_(sd[k].detach().float(), alpha=w)
                    merged[k] = acc.to(dtype=v_ref.dtype)
                    blended_cnt += 1
            continue

        if k.startswith("model.encoder.subsampler."):
            merged[k] = v_base.detach().clone()
            locked_cnt += 1
            continue

        if k.startswith("model.encoder.layers."):
            lidx = int(k.split("model.encoder.layers.")[1].split(".")[0])
            if lidx < freeze_bottom_enc:
                merged[k] = v_base.detach().clone()
                locked_cnt += 1
                continue

        if not v_ref.is_floating_point():
            merged[k] = v_base.detach().clone()
            locked_cnt += 1
            continue

        if k.startswith("model.encoder.") or k.startswith("model.multi_modal_projector."):
            acc = torch.zeros_like(v_ref, dtype=torch.float32)
            for w, sd in zip(ew, sds):
                acc.add_(sd[k].detach().float(), alpha=w)
            merged[k] = acc.to(dtype=v_ref.dtype)
            blended_cnt += 1
        elif "embed_tokens.weight" in k or "proj_out.weight" in k:
            n_rows = v_ref.size(0)
            m_std = torch.zeros_like(v_ref, dtype=torch.float32)
            m_en = torch.zeros_like(v_ref, dtype=torch.float32)
            m_cjk = torch.zeros_like(v_ref, dtype=torch.float32)
            for idx_m, sd in enumerate(sds):
                t_f = sd[k].detach().float()
                m_std.add_(t_f, alpha=dw[idx_m])
                m_en.add_(t_f, alpha=en_row_w[idx_m])
                m_cjk.add_(t_f, alpha=cjk_row_w[idx_m])

            am = ascii_mask[:n_rows].to(device=m_std.device)[:, None]
            cm = (cjk_kana_mask[:n_rows].to(device=m_std.device) & (~ascii_mask[:n_rows].to(device=m_std.device)))[:, None]
            m_out = torch.where(am, m_en, m_std)
            m_out = torch.where(cm, m_cjk, m_out)
            merged[k] = m_out.to(dtype=v_ref.dtype)
            blended_cnt += 1
        else:
            acc = torch.zeros_like(v_ref, dtype=torch.float32)
            for w, sd in zip(dw, sds):
                acc.add_(sd[k].detach().float(), alpha=w)
            merged[k] = acc.to(dtype=v_ref.dtype)
            blended_cnt += 1

    meta = {
        "num_checkpoints": len(sds),
        "enc_weights": ew,
        "dec_weights": dw,
        "en_row_weights": en_row_w,
        "cjk_kana_row_weights": cjk_row_w,
        "ablation_m0_no_script_anchor": bool(ablation_m0_no_script_anchor),
        "bn_mode": bn_mode,
        "ascii_subword_rows": int(ascii_mask.sum().item()),
        "cjk_kana_subword_rows": int(cjk_kana_mask.sum().item()),
        "locked_tensors": locked_cnt,
        "blended_tensors": blended_cnt,
    }
    return merged, meta


# ---------------------------------------------------------------------------
# 3. Stage 4 (Post-Merge) 10ms Alignment Head 2.0B Distillation & Row `8834` Repair
# ---------------------------------------------------------------------------


def compute_non_alignment_checksum_and_snapshot(
    model: nn.Module,
) -> Tuple[str, Dict[str, torch.Tensor]]:
    """
    Computes a deterministic SHA-256 digest AND clones a CPU tensor snapshot of EVERY
    non-`alignment_head.` parameter and buffer in `model.state_dict()` so we can prove
    `0.0` transcription drift after Stage 4!
    """
    h = hashlib.sha256()
    snap: Dict[str, torch.Tensor] = {}
    sd = model.state_dict()
    for k in sorted(sd.keys()):
        if k.startswith("alignment_head."):
            continue
        t = sd[k].detach().cpu().contiguous()
        snap[k] = t.clone()
        h.update(k.encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        # Reshape to 1D first so 0-D scalar buffers (`num_batches_tracked`) view cleanly as uint8 bytes!
        raw_bytes = t.reshape(-1).view(torch.uint8).numpy().tobytes()
        h.update(raw_bytes)
    return h.hexdigest(), snap


def verify_zero_non_alignment_drift(
    model: nn.Module,
    pre_sha256: str,
    pre_snapshot: Dict[str, torch.Tensor],
) -> float:
    """Asserts exact `0.0` max abs diff and identical SHA-256 across all non-`alignment_head` tensors."""
    post_sha256, _ = compute_non_alignment_checksum_and_snapshot(model)
    cur_sd = model.state_dict()
    max_diff = 0.0
    for k, v_pre in pre_snapshot.items():
        v_cur = cur_sd[k].detach().cpu()
        if v_pre.is_floating_point():
            d = float((v_cur.float() - v_pre.float()).abs().max().item())
        else:
            d = float((v_cur != v_pre).any().item())
        if d > max_diff:
            max_diff = d
    assert max_diff == 0.0, f"FATAL Stage 4 non-alignment drift: max_abs_diff={max_diff} (MUST be 0.0)!"
    assert post_sha256 == pre_sha256, f"FATAL Stage 4 SHA-256 mismatch: {post_sha256} != {pre_sha256}!"
    return max_diff


def freeze_for_stage4_alignment_only(model: nn.Module) -> int:
    """
    Freezes 100% of `model.encoder`, `model.decoder`, `multi_modal_projector`, and `proj_out`,
    locks all encoder `BatchNorm1d` in `.eval()`, casts `alignment_head` to `torch.float32`,
    and enables gradients ONLY on `alignment_head.*`.
    """
    v4.configure_encoder_bn_mode(model, bn_mode="eval_lock")
    model.model.eval()
    model.proj_out.eval()
    model.alignment_head.float()
    model.alignment_head.train()

    n_trainable = 0
    for n, p in model.named_parameters():
        if n.startswith("alignment_head."):
            assert p.dtype == torch.float32, f"Expected fp32 on {n}, got {p.dtype}"
            p.requires_grad = True
            n_trainable += 1
        else:
            p.requires_grad = False

    # Override `.train()` so `model.model` & BN buffers remain permanently frozen in `.eval()`
    def _stage4_train(mode: bool = True):
        model.training = mode
        model.model.eval()
        model.proj_out.eval()
        for m in model.model.modules():
            if isinstance(m, nn.BatchNorm1d):
                m.eval()
        model.alignment_head.train(mode)
        return model

    model.train = _stage4_train  # type: ignore[method-assign]
    return n_trainable


def forward_alignment_head_via_2layer_hooks(
    model: nn.Module,
    input_features: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    encoder_no_grad: bool = True,
) -> Any:
    """
    Captures ONLY `encoder.layers[ts_layer]` and `encoder.layers[wb_layer]` into a 2-entry
    sparse dict `{ts_layer + 1: ..., wb_layer + 1: ...}` via `register_forward_hook`
    (caching 2 tensors instead of 48 layers!) and runs `alignment_head` strictly in `fp32`
    with `autocast` disabled.
    """
    ah_cfg = model.config.alignment_head_config
    ts_layer = int(ah_cfg.word_timestamp_layer)
    wb_layer = int(ah_cfg.word_boundary_layer)

    sparse_hs: Dict[int, torch.Tensor] = {}
    handles = []

    def _make_hook(slot_idx: int):
        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            sparse_hs[slot_idx] = t.detach() if encoder_no_grad else t

        return _hook

    handles.append(model.model.encoder.layers[ts_layer].register_forward_hook(_make_hook(ts_layer + 1)))
    if wb_layer != ts_layer:
        handles.append(model.model.encoder.layers[wb_layer].register_forward_hook(_make_hook(wb_layer + 1)))

    enc_dtype = next(model.model.encoder.parameters()).dtype
    try:
        if encoder_no_grad:
            with torch.no_grad():
                _ = model.model.encoder(
                    input_features=input_features.to(dtype=enc_dtype),
                    attention_mask=attention_mask,
                    output_hidden_states=False,
                )
        else:
            _ = model.model.encoder(
                input_features=input_features.to(dtype=enc_dtype),
                attention_mask=attention_mask,
                output_hidden_states=False,
            )
    finally:
        for h in handles:
            h.remove()

    # Cast captured hidden states and input_features to fp32 and disable AMP autocast!
    sparse_hs_fp32: Dict[int, torch.Tensor] = {k: v.float() for k, v in sparse_hs.items()}
    model.alignment_head.float()
    with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
        align_out = model.alignment_head(
            sparse_hs_fp32,  # type: ignore[arg-type]
            input_features.float(),
            attention_mask=attention_mask,
        )
    assert align_out.word_timestamp_logits.dtype == torch.float32
    assert align_out.word_boundary_logits.dtype == torch.float32
    return align_out


@torch.no_grad()
def verify_step0_alignment_hook_equivalence(
    model: nn.Module,
    dummy_features: Optional[torch.Tensor] = None,
    dummy_mask: Optional[torch.Tensor] = None,
    atol: float = 1e-6,
) -> Dict[str, float]:
    """
    Step-0 unit-test assertion verifying `forward_alignment_head_via_2layer_hooks` matches
    `encoder(..., output_hidden_states=True)` + `model.get_alignment_logits(...)` within `atol`.
    """
    was_align_train = model.alignment_head.training
    model.eval()
    model.alignment_head.eval()
    model.alignment_head.float()

    device = next(model.parameters()).device
    enc_dtype = next(model.model.encoder.parameters()).dtype
    n_mels = int(model.config.encoder_config.num_mel_bins)

    if dummy_features is None:
        torch.manual_seed(20261210)
        dummy_features = torch.randn(2, 160, n_mels, device=device, dtype=enc_dtype)
        dummy_mask = torch.ones(2, 160, device=device, dtype=torch.long)
        dummy_mask[1, 104:] = 0
        dummy_features = dummy_features * dummy_mask[:, :, None].to(enc_dtype)
    assert dummy_mask is not None

    enc_full = model.model.encoder(
        input_features=dummy_features.to(dtype=enc_dtype),
        attention_mask=dummy_mask,
        output_hidden_states=True,
    )
    with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
        hs_fp32 = tuple(h.float() for h in enc_full.hidden_states)
        ref_out = model.alignment_head(hs_fp32, dummy_features.float(), attention_mask=dummy_mask)

    hook_out = forward_alignment_head_via_2layer_hooks(model, dummy_features, dummy_mask, encoder_no_grad=True)

    ts_diff = float((ref_out.word_timestamp_logits - hook_out.word_timestamp_logits).abs().max().item())
    wb_diff = float((ref_out.word_boundary_logits - hook_out.word_boundary_logits).abs().max().item())
    assert torch.allclose(ref_out.word_timestamp_logits, hook_out.word_timestamp_logits, atol=atol, rtol=0.0), (
        f"Step-0 hook CTC logits mismatch: max_diff={ts_diff}"
    )
    assert torch.allclose(ref_out.word_boundary_logits, hook_out.word_boundary_logits, atol=atol, rtol=0.0), (
        f"Step-0 hook boundary logits mismatch: max_diff={wb_diff}"
    )

    if was_align_train:
        model.alignment_head.train()
    return {"ts_max_abs_diff": ts_diff, "wb_max_abs_diff": wb_diff}


def inspect_and_repair_ctc_head_outliers(
    student: nn.Module,
    teacher: Optional[nn.Module] = None,
    repair_rows: Sequence[int] = (8834,),
    outlier_mult: float = 3.0,
    blank_id: Optional[int] = None,
) -> Tuple[Set[int], Optional[torch.Tensor], Dict[str, Any]]:
    """
    Inspects BOTH Student Nano and Teacher 2.0B CTC head row L2 norms:
      - Resets Student Row `8834` (`'διαίτε'`) and any outlier student rows in `repair_rows`
        to median non-outlier L2 norm and `0.0` bias, returning `repaired_student_rows`
        so they are excluded from Stage-4 L2-SP!
      - Builds boolean `teacher_outlier_mask` (`norm > outlier_mult * median_norm`, excluding `blank_id`)
        so any outlier teacher rows are masked out (`0.0` probability) in teacher soft targets!
    """
    s_ts_key = str(student.config.alignment_head_config.word_timestamp_layer)
    s_ctc = student.alignment_head.word_timestamp_head[s_ts_key]
    s_ctc.float()

    with torch.no_grad():
        w_s = s_ctc.weight.detach().float().squeeze(-1)  # [V_ctc, D_enc]
        v_ctc = int(w_s.size(0))
        norms_s = w_s.norm(p=2, dim=-1)
        raw_med_s = float(torch.median(norms_s).item())
        non_outlier_s = norms_s <= (outlier_mult * max(raw_med_s, 1e-8))
        for r_idx in repair_rows:
            if 0 <= int(r_idx) < v_ctc:
                non_outlier_s[int(r_idx)] = False
        clean_med_s = float(torch.median(norms_s[non_outlier_s]).item()) if non_outlier_s.any() else raw_med_s

        repaired: Set[int] = set()
        before_norms: Dict[int, float] = {}
        after_norms: Dict[int, float] = {}
        for r_idx in repair_rows:
            ri = int(r_idx)
            if 0 <= ri < v_ctc:
                cur_n = float(norms_s[ri].item())
                before_norms[ri] = cur_n
                if cur_n > 1e-12:
                    s_ctc.weight.data[ri].mul_(clean_med_s / cur_n)
                else:
                    gen = torch.Generator(device="cpu").manual_seed(8834 + ri)
                    vec = torch.randn(s_ctc.weight.size(1), generator=gen, dtype=torch.float32).to(s_ctc.weight.device)
                    vec = vec * (clean_med_s / vec.norm(p=2).clamp(min=1e-8))
                    s_ctc.weight.data[ri, :, 0].copy_(vec)
                if s_ctc.bias is not None:
                    s_ctc.bias.data[ri] = 0.0
                after_norms[ri] = float(s_ctc.weight.data[ri].float().norm(p=2).item())
                repaired.add(ri)

    teacher_outlier_mask: Optional[torch.Tensor] = None
    teacher_report: Dict[str, Any] = {}
    if teacher is not None and hasattr(teacher, "alignment_head"):
        t_ts_key = str(teacher.config.alignment_head_config.word_timestamp_layer)
        t_ctc = teacher.alignment_head.word_timestamp_head[t_ts_key]
        with torch.no_grad():
            norms_t = t_ctc.weight.detach().float().squeeze(-1).norm(p=2, dim=-1)
            med_t = float(torch.median(norms_t).item())
            t_out = norms_t > (outlier_mult * max(med_t, 1e-8))
            if blank_id is not None and 0 <= int(blank_id) < int(t_out.numel()):
                t_out[int(blank_id)] = False
            teacher_outlier_mask = t_out
            teacher_report = {
                "median_norm": round(med_t, 4),
                "max_norm": round(float(norms_t.max().item()), 4),
                "outlier_rows": [int(i) for i in torch.nonzero(t_out, as_tuple=False).flatten().tolist()],
            }

    report = {
        "student_median_non_outlier_norm": round(clean_med_s, 4),
        "student_repaired_rows_before_norm": {str(k): round(v, 4) for k, v in before_norms.items()},
        "student_repaired_rows_after_norm": {str(k): round(v, 4) for k, v in after_norms.items()},
        "teacher": teacher_report,
    }
    return repaired, teacher_outlier_mask, report


def compute_stage4_alignment_distill_loss(
    student: nn.Module,
    student_align_out: Any,
    teacher_align_out: Any,
    attention_mask: torch.Tensor,
    ctc_tau: float = 1.5,
    wb_tau: float = 1.0,
    wb_weight: float = 1.0,
    pos_boundary_thresh: float = 0.10,
    pos_boundary_mult: float = 5.0,
    teacher_outlier_mask: Optional[torch.Tensor] = None,
    l2sp_anchor: Optional[Dict[str, torch.Tensor]] = None,
    excluded_ctc_rows: Sequence[int] = (8834,),
    l2sp_lambda: float = 1e-4,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Computes strictly fp32 frame-masked Stage-4 alignment distillation loss:
      1) Frame-masked CTC output-probability KL (`encoder._get_output_attention_mask`),
         masking any outlier teacher CTC rows (`teacher_outlier_mask`) from teacher soft targets.
      2) Frame-masked word-boundary soft-BCE (`attention_mask`) with `5x` positive weight
         where `p_teacher > 0.10`.
      3) Optional L2-SP regularization on `alignment_head`, explicitly excluding Row `8834`!
    """
    with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
        s_ts = student_align_out.word_timestamp_logits.float()
        t_ts = teacher_align_out.word_timestamp_logits.detach().float()
        t_ctc_min = min(s_ts.size(1), t_ts.size(1))
        s_ts = s_ts[:, :t_ctc_min, :]
        t_ts = t_ts[:, :t_ctc_min, :]

        if teacher_outlier_mask is not None and teacher_outlier_mask.any():
            om = teacher_outlier_mask.to(device=t_ts.device, dtype=torch.bool)
            t_ts = t_ts.masked_fill(om[None, None, :], -1e9)

        enc_mask = student.model.encoder._get_output_attention_mask(
            attention_mask, target_length=t_ctc_min
        ).float().to(s_ts.device)

        log_p_t = F.log_softmax(t_ts / float(ctc_tau), dim=-1)
        p_t = log_p_t.exp()
        log_p_s = F.log_softmax(s_ts / float(ctc_tau), dim=-1)
        kl_frame = (p_t * (log_p_t - log_p_s)).sum(dim=-1)  # [B, T_enc]
        ctc_kl_loss = (float(ctc_tau) ** 2) * (kl_frame * enc_mask).sum() / enc_mask.sum().clamp(min=1.0)

        s_wb = student_align_out.word_boundary_logits.float()
        t_wb = teacher_align_out.word_boundary_logits.detach().float()
        t_mel_min = min(s_wb.size(1), t_wb.size(1), attention_mask.size(1))
        s_wb = s_wb[:, :t_mel_min, :]
        t_wb = t_wb[:, :t_mel_min, :]

        p_wb_t = torch.sigmoid(t_wb / float(wb_tau))
        bce_elem = F.binary_cross_entropy_with_logits(s_wb / float(wb_tau), p_wb_t, reduction="none")
        pos_w = torch.where(p_wb_t > float(pos_boundary_thresh), float(pos_boundary_mult), 1.0)
        mel_mask = attention_mask[:, :t_mel_min].float().to(s_wb.device)[:, :, None].expand_as(bce_elem)
        wb_bce_loss = (bce_elem * pos_w * mel_mask).sum() / (pos_w * mel_mask).sum().clamp(min=1.0)

        l2sp_reg = torch.tensor(0.0, device=s_ts.device, dtype=torch.float32)
        if l2sp_anchor and l2sp_lambda > 0.0:
            excl_set = set(int(x) for x in excluded_ctc_rows)
            for n, p in student.alignment_head.named_parameters():
                if not p.requires_grad or n not in l2sp_anchor:
                    continue
                anc = l2sp_anchor[n].to(device=p.device, dtype=torch.float32)
                diff = p.float() - anc
                if n.startswith("word_timestamp_head.") and excl_set:
                    row_keep = torch.ones(diff.size(0), device=diff.device, dtype=torch.float32)
                    for r_idx in excl_set:
                        if 0 <= r_idx < diff.size(0):
                            row_keep[r_idx] = 0.0
                    view_shape = (diff.size(0),) + (1,) * (diff.ndim - 1)
                    diff = diff * row_keep.view(view_shape)
                l2sp_reg = l2sp_reg + torch.sum(diff * diff)

        total = ctc_kl_loss + float(wb_weight) * wb_bce_loss + float(l2sp_lambda) * l2sp_reg
        assert total.dtype == torch.float32

    return total, {
        "total_loss": float(total.detach().item()),
        "ctc_kl_loss": float(ctc_kl_loss.detach().item()),
        "wb_bce_loss": float(wb_bce_loss.detach().item()),
        "l2sp_loss": float((float(l2sp_lambda) * l2sp_reg).detach().item()),
    }


def assert_alignment_head_strict_fp32(model: nn.Module, expected_tensor_count: int = 33) -> int:
    sd = model.alignment_head.state_dict()
    assert len(sd) == expected_tensor_count, f"Expected {expected_tensor_count} alignment_head tensors, got {len(sd)}"
    for k, v in sd.items():
        assert v.dtype == torch.float32, f"alignment_head.{k} MUST be torch.float32, got {v.dtype}!"
        assert torch.isfinite(v).all(), f"Non-finite value in alignment_head.{k}!"
    return len(sd)


# ---------------------------------------------------------------------------
# 4. GGUF `aux_ctc.*` `F32`-Pin CLI Helper & Binary Header Verifier
# ---------------------------------------------------------------------------


def build_gguf_aux_ctc_f32_pin_args() -> List[str]:
    """
    Returns exact `llama.cpp` / `convert_hf_to_gguf.py` tensor-type override flags
    pinning all alignment / `aux_ctc.*` tensors to IEEE-754 `F32` (`ggml_type == 0`).
    """
    return [
        "--tensor-type",
        r"aux_ctc\..*=f32",
        "--tensor-type",
        r"alignment_head\..*=f32",
    ]


def verify_gguf_aux_ctc_f32_types(gguf_path: str | Path) -> Dict[str, Any]:
    """
    Pure-Python GGUF v2/v3 header inspector verifying that every `aux_ctc.*` or
    `alignment_head.*` tensor in `gguf_path` is stored as `GGML_TYPE_F32` (`type_id == 0`).
    """
    GGML_TYPE_F32 = 0
    _VAL_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    p = Path(gguf_path)
    with p.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{p} is not a valid GGUF file (magic={magic!r})")
        (version,) = struct.unpack("<I", f.read(4))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version}")
        n_tensors, n_kv = struct.unpack("<QQ", f.read(16))

        def _read_str() -> str:
            (slen,) = struct.unpack("<Q", f.read(8))
            return f.read(slen).decode("utf-8", errors="replace")

        def _skip_val(vtype: int) -> None:
            if vtype == 8:  # string
                _read_str()
            elif vtype == 9:  # array
                elem_type, alen = struct.unpack("<IQ", f.read(12))
                if elem_type in _VAL_SIZES:
                    f.seek(_VAL_SIZES[elem_type] * alen, os.SEEK_CUR)
                else:
                    for _ in range(alen):
                        _skip_val(elem_type)
            elif vtype in _VAL_SIZES:
                f.seek(_VAL_SIZES[vtype], os.SEEK_CUR)
            else:
                raise ValueError(f"Unknown GGUF metadata value type {vtype}")

        for _ in range(n_kv):
            _ = _read_str()
            (vtype,) = struct.unpack("<I", f.read(4))
            _skip_val(vtype)

        aux_tensors: Dict[str, int] = {}
        non_f32_aux: Dict[str, int] = {}
        for _ in range(n_tensors):
            tname = _read_str()
            (n_dims,) = struct.unpack("<I", f.read(4))
            f.seek(8 * n_dims, os.SEEK_CUR)
            ggml_type, _offset = struct.unpack("<IQ", f.read(12))
            if (
                tname.startswith("aux_ctc.")
                or tname.startswith("alignment_head.")
                or tname.startswith("ts.")
            ):
                aux_tensors[tname] = int(ggml_type)
                if int(ggml_type) != GGML_TYPE_F32:
                    non_f32_aux[tname] = int(ggml_type)

    assert len(non_f32_aux) == 0, f"GGUF aux_ctc tensors NOT pinned to F32 (0): {non_f32_aux}"
    return {"checked_aux_tensors": len(aux_tensors), "all_f32": True, "tensors": aux_tensors}


# ---------------------------------------------------------------------------
# 5. CLI Runners (`merge` and `stage4_align`)
# ---------------------------------------------------------------------------


def run_merge_cli(args: argparse.Namespace) -> int:
    dtype = torch.bfloat16
    processor = AutoProcessor.from_pretrained(args.base_id)

    ckpt_paths = [args.base_id] + list(args.ckpts)
    print(f"[Phase 4 Merge] Loading {len(ckpt_paths)} checkpoints (use_kernels=False): {ckpt_paths}", flush=True)

    models = [AutoModelForSpeechSeq2Seq.from_pretrained(p, dtype=dtype, use_kernels=False) for p in ckpt_paths]
    for m in models:
        m.alignment_head.float()
    sds = [m.state_dict() for m in models]

    vsize = int(models[-1].config.vocab_size)
    ascii_mask = build_pure_ascii_subword_mask(processor.tokenizer, vocab_size=vsize)
    cjk_kana_mask = build_cjk_kana_subword_mask(processor.tokenizer, vocab_size=vsize)

    merged_sd, meta = merge_v4_state_dicts(
        sds=sds,
        enc_w=args.enc_weights,
        dec_w=args.dec_weights,
        ascii_mask=ascii_mask,
        cjk_kana_mask=cjk_kana_mask,
        en_extra_base=args.en_embed_extra_base,
        cjk_extra_base=args.cjk_embed_extra_base,
        ablation_m0_no_script_anchor=args.ablation_m0_no_script_anchor,
        bn_mode=args.bn_mode,
        freeze_bottom_enc=args.freeze_bottom_enc,
    )

    out_model = models[-1]
    out_model.load_state_dict(merged_sd)
    out_model.alignment_head.float()
    if hasattr(out_model, "tie_weights"):
        out_model.tie_weights()
    assert_alignment_head_strict_fp32(out_model)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_model.generation_config.suppress_tokens = None
    out_model.save_pretrained(str(out_dir))
    processor.save_pretrained(str(out_dir))
    gen_cfg_p = out_dir / "generation_config.json"
    if gen_cfg_p.exists():
        gcfg = json.loads(gen_cfg_p.read_text(encoding="utf-8"))
        gcfg["suppress_tokens"] = None
        gen_cfg_p.write_text(json.dumps(gcfg, indent=2) + "\n", encoding="utf-8")

    (out_dir / "phase4_merge_report.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"=== [PHASE 4 MERGE SAVED] -> {out_dir} | {json.dumps(meta)} ===", flush=True)
    return 0


def run_merge_grid_cli(args: argparse.Namespace) -> int:
    """
    Evaluates a coarse <=10-candidate Asymmetric Script-Aware Merge grid over `[Base, S1, S2, S3]`
    (or `[Base, S2, S3]`) on 100%-human-verified `v4_dev_pool.jsonl` (`J_dev` + 4 Hard Safety Gates),
    selects the global-best `safety_gates_pass=True` candidate minimizing `J_dev`, saves the winning
    checkpoint to `--out-dir`, and optionally emits `--m0-out-dir` (`M0` ablation with identical
    winning `enc_w`/`dec_w` and `en_extra=0.0`).
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = (
        (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if torch.cuda.is_available()
        else torch.float32
    )
    processor = AutoProcessor.from_pretrained(args.base_id)
    ckpt_paths = [args.base_id] + list(args.ckpts)
    print(f"[Phase 4 MergeGrid] Loading {len(ckpt_paths)} checkpoints onto CPU: {ckpt_paths}", flush=True)

    cpu_models = [AutoModelForSpeechSeq2Seq.from_pretrained(p, dtype=dtype, use_kernels=False) for p in ckpt_paths]
    for m in cpu_models:
        m.alignment_head.float()
    sds = [{k: v.detach().cpu().clone() for k, v in m.state_dict().items()} for m in cpu_models]
    vsize = int(cpu_models[-1].config.vocab_size)
    eval_model = cpu_models[-1].to(device).eval()
    for m in cpu_models[:-1]:
        del m
    del cpu_models
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ascii_mask = build_pure_ascii_subword_mask(processor.tokenizer, vocab_size=vsize)
    cjk_kana_mask = build_cjk_kana_subword_mask(processor.tokenizer, vocab_size=vsize)

    dev_rows: List[Dict[str, Any]] = []
    for mp in args.dev_manifests:
        if mp and os.path.exists(mp):
            for ln in Path(mp).read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if r.get("human_verified", True):
                        dev_rows.append(r)
    assert dev_rows, f"No human-verified dev rows found in {args.dev_manifests}!"

    dec_start_id = int(getattr(eval_model.config, "decoder_start_token_id", 13764))
    prompt_table = v4.build_v4_prompt_token_table(processor.tokenizer, decoder_start_token_id=dec_start_id)

    if len(sds) == 4:
        candidates = [
            ("C0_pure_s3", [0.00, 0.00, 0.00, 1.00], [0.00, 0.00, 0.00, 1.00], 0.00, 0.00),
            ("C1_pure_s2", [0.00, 0.00, 1.00, 0.00], [0.00, 0.00, 1.00, 0.00], 0.00, 0.00),
            ("C2_ko_heavy_anchor", [0.12, 0.13, 0.35, 0.40], [0.06, 0.14, 0.30, 0.50], 0.16, 0.22),
            ("C3_balanced_asymmetric", [0.18, 0.12, 0.35, 0.35], [0.10, 0.15, 0.30, 0.45], 0.18, 0.25),
            ("C4_s3_dec_dominant", [0.16, 0.14, 0.40, 0.30], [0.08, 0.12, 0.25, 0.55], 0.20, 0.26),
            ("C5_strong_multilingual_anchor", [0.24, 0.11, 0.35, 0.30], [0.14, 0.11, 0.30, 0.45], 0.22, 0.30),
            ("C6_s1_s2_s3_soup", [0.15, 0.20, 0.35, 0.30], [0.08, 0.22, 0.30, 0.40], 0.18, 0.24),
            ("C7_light_base_anchor", [0.10, 0.10, 0.35, 0.45], [0.05, 0.10, 0.25, 0.60], 0.15, 0.20),
        ]
    elif len(sds) == 3:
        candidates = [
            ("C0_pure_s3", [0.00, 0.00, 1.00], [0.00, 0.00, 1.00], 0.00, 0.00),
            ("C1_pure_s2", [0.00, 1.00, 0.00], [0.00, 1.00, 0.00], 0.00, 0.00),
            ("C2_balanced_3way", [0.18, 0.42, 0.40], [0.10, 0.35, 0.55], 0.18, 0.25),
            ("C3_strong_anchor_3way", [0.24, 0.41, 0.35], [0.14, 0.36, 0.50], 0.22, 0.30),
            ("C4_ko_heavy_3way", [0.12, 0.43, 0.45], [0.06, 0.34, 0.60], 0.16, 0.22),
        ]
    else:
        raise ValueError(f"merge_grid expects 2 or 3 trained --ckpts (got {len(args.ckpts)})")

    grid_results: List[Dict[str, Any]] = []
    best_idx = -1
    best_gates = False
    best_j = float("inf")

    for idx_c, (cname, ew, dw, en_ex, cjk_ex) in enumerate(candidates):
        t_c = time.time()
        merged_sd, meta = merge_v4_state_dicts(
            sds=sds,
            enc_w=ew,
            dec_w=dw,
            ascii_mask=ascii_mask,
            cjk_kana_mask=cjk_kana_mask,
            en_extra_base=en_ex,
            cjk_extra_base=cjk_ex,
            ablation_m0_no_script_anchor=False,
            bn_mode=args.bn_mode,
            freeze_bottom_enc=args.freeze_bottom_enc,
        )
        eval_model.load_state_dict(merged_sd, strict=True)
        eval_model.alignment_head.float()
        if hasattr(eval_model, "tie_weights"):
            eval_model.tie_weights()
        eval_model.eval()

        metrics, _ = v4.evaluate_v4_dev_suite(
            model=eval_model,
            processor=processor,
            dev_rows=dev_rows,
            prompt_table=prompt_table,
            audio_root=args.audio_root,
            batch_size=args.eval_batch_size,
        )
        j_val = float(metrics["j_dev_pct"])
        g_ok = bool(metrics["safety_gates_pass"])
        rec = {
            "candidate_index": idx_c,
            "candidate_name": cname,
            "enc_weights": ew,
            "dec_weights": dw,
            "en_embed_extra_base": en_ex,
            "cjk_embed_extra_base": cjk_ex,
            **metrics,
            "elapsed_s": round(time.time() - t_c, 2),
        }
        grid_results.append(rec)
        print(f"[MergeGrid {idx_c+1}/{len(candidates)} {cname}] {json.dumps(rec, ensure_ascii=False)}", flush=True)

        if best_idx < 0 or (g_ok and not best_gates) or (g_ok == best_gates and j_val < best_j):
            best_idx = idx_c
            best_gates = g_ok
            best_j = j_val

    win_name, win_ew, win_dw, win_en_ex, win_cjk_ex = candidates[best_idx]
    win_sd, win_meta = merge_v4_state_dicts(
        sds=sds,
        enc_w=win_ew,
        dec_w=win_dw,
        ascii_mask=ascii_mask,
        cjk_kana_mask=cjk_kana_mask,
        en_extra_base=win_en_ex,
        cjk_extra_base=win_cjk_ex,
        ablation_m0_no_script_anchor=False,
        bn_mode=args.bn_mode,
        freeze_bottom_enc=args.freeze_bottom_enc,
    )
    eval_model.load_state_dict(win_sd, strict=True)
    eval_model.alignment_head.float()
    if hasattr(eval_model, "tie_weights"):
        eval_model.tie_weights()
    assert_alignment_head_strict_fp32(eval_model)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_model.generation_config.suppress_tokens = None
    eval_model.save_pretrained(str(out_dir))
    processor.save_pretrained(str(out_dir))
    gen_cfg_p = out_dir / "generation_config.json"
    if gen_cfg_p.exists():
        gcfg = json.loads(gen_cfg_p.read_text(encoding="utf-8"))
        gcfg["suppress_tokens"] = None
        gen_cfg_p.write_text(json.dumps(gcfg, indent=2) + "\n", encoding="utf-8")

    full_grid_report = {
        "winner_index": best_idx,
        "winner_name": win_name,
        "winner_j_dev_pct": best_j,
        "winner_safety_gates_pass": best_gates,
        "winner_merge_meta": win_meta,
        "candidates": grid_results,
    }
    (out_dir / "phase4_merge_report.json").write_text(json.dumps(win_meta, indent=2) + "\n", encoding="utf-8")
    (out_dir / "phase4_merge_grid_search.json").write_text(json.dumps(full_grid_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"=== [PHASE 4 MERGE GRID WINNER: {win_name} (J_dev={best_j:.4f}%, gates_ok={best_gates})] -> {out_dir} ===", flush=True)

    if args.m0_out_dir:
        m0_sd, m0_meta = merge_v4_state_dicts(
            sds=sds,
            enc_w=win_ew,
            dec_w=win_dw,
            ascii_mask=ascii_mask,
            cjk_kana_mask=cjk_kana_mask,
            en_extra_base=0.0,
            cjk_extra_base=win_cjk_ex,
            ablation_m0_no_script_anchor=True,
            bn_mode=args.bn_mode,
            freeze_bottom_enc=args.freeze_bottom_enc,
        )
        eval_model.load_state_dict(m0_sd, strict=True)
        eval_model.alignment_head.float()
        if hasattr(eval_model, "tie_weights"):
            eval_model.tie_weights()
        assert_alignment_head_strict_fp32(eval_model)
        m0_dir = Path(args.m0_out_dir)
        m0_dir.mkdir(parents=True, exist_ok=True)
        eval_model.generation_config.suppress_tokens = None
        eval_model.save_pretrained(str(m0_dir))
        processor.save_pretrained(str(m0_dir))
        gen_m0 = m0_dir / "generation_config.json"
        if gen_m0.exists():
            gcfg = json.loads(gen_m0.read_text(encoding="utf-8"))
            gcfg["suppress_tokens"] = None
            gen_m0.write_text(json.dumps(gcfg, indent=2) + "\n", encoding="utf-8")
        (m0_dir / "phase4_merge_report.json").write_text(json.dumps(m0_meta, indent=2) + "\n", encoding="utf-8")
        print(f"=== [M0 NO-SCRIPT-ANCHOR ABLATION SAVED] -> {m0_dir} ===", flush=True)

    return 0


def run_stage4_align_cli(args: argparse.Namespace) -> int:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    enc_dtype = (
        (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if torch.cuda.is_available()
        else torch.float32
    )

    processor = AutoProcessor.from_pretrained(args.merged_model)
    student = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.merged_model, dtype=enc_dtype, use_kernels=False
    ).to(device)
    student.alignment_head.float()
    student.generation_config.suppress_tokens = None

    teacher = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.teacher_2b_id, dtype=enc_dtype, use_kernels=False
    )
    if hasattr(teacher, "model") and hasattr(teacher.model, "decoder"):
        # Stage 4 uses ONLY Teacher encoder + alignment_head; free 2.0B decoder to save VRAM!
        del teacher.model.decoder
        del teacher.proj_out
    teacher.alignment_head.float()
    teacher = teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad = False

    # 1) Freeze 100% of Student encoder, decoder, projector, and proj_out + record SHA-256 snapshot
    n_align_params = freeze_for_stage4_alignment_only(student)
    pre_sha256, pre_snapshot = compute_non_alignment_checksum_and_snapshot(student)
    print(f"[Stage4 Lock] Frozen encoder/decoder SHA-256={pre_sha256[:16]}... | trainable_align_tensors={n_align_params}", flush=True)

    # 2) Mandatory Step-0 sparse 2-layer hook equivalence check (`0.0` diff vs `output_hidden_states=True`)
    hook_check = verify_step0_alignment_hook_equivalence(student)
    print(f"[Stage4 Step-0 Hook Check PASS] {json.dumps(hook_check)}", flush=True)

    # 3) Inspect BOTH Teacher 2.0B and Student Nano CTC row norms & repair Row `8834` (`'διαίτε'`)
    blank_id = processor.alignment_tokenizer.convert_tokens_to_ids(getattr(processor, "word_start_token", "▁"))
    repaired_rows, teacher_outlier_mask, outlier_report = inspect_and_repair_ctc_head_outliers(
        student=student,
        teacher=teacher,
        repair_rows=args.repair_rows,
        outlier_mult=3.0,
        blank_id=blank_id,
    )
    print(f"[Stage4 Row-8834 & Outlier Audit] {json.dumps(outlier_report)}", flush=True)

    # Anchor L2-SP to post-repair fp32 alignment_head (and still exclude `repaired_rows` in L2-SP!)
    l2sp_anchor = {n: p.detach().float().clone() for n, p in student.alignment_head.named_parameters()}

    # Optimizer with `no_decay` on 1D GroupNorm weights & conv/linear biases
    decay_p, nodecay_p = [], []
    for n, p in student.alignment_head.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or n.endswith(".bias") or "norm" in n.lower() or "subframe_embeddings" in n:
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_p, "lr": args.lr, "weight_decay": 0.01},
            {"params": nodecay_p, "lr": args.lr, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.98),
        eps=1e-8,
    )

    pool = []
    rng = random.Random(args.seed)
    for mp in args.manifests:
        if not mp or not os.path.exists(mp):
            continue
        with open(mp, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                src = str(r.get("source") or "").lower()
                if "taps_throat" in src or src.startswith("google_svq"):
                    continue
                dur = float(r.get("duration_s") or 0.0)
                if dur < 0.4 or dur > v4.RAW_MAX_DUR_S:
                    continue
                ap = v4.resolve_path(r, args.audio_root)
                if ap and os.path.exists(ap):
                    r["_resolved_path"] = ap
                    pool.append(r)

    rng.shuffle(pool)
    needed = args.steps * args.batch_size
    if pool:
        pool = (pool * ((needed // len(pool)) + 1))[:needed]
    total_steps = max(1, len(pool) // args.batch_size)
    scheduler = v4.build_wsd_scheduler(optimizer, num_warmup_steps=min(40, total_steps // 5), num_training_steps=total_steps)

    t0 = time.time()
    for step in range(total_steps):
        rows = pool[step * args.batch_size : (step + 1) * args.batch_size]
        wavs = [
            v4.apply_safe_time_axis_augment(v4.load_audio_16k(r["_resolved_path"], max_raw_s=v4.RAW_MAX_DUR_S), rng=rng)
            for r in rows
        ]
        fe = processor.feature_extractor(
            wavs, sampling_rate=v4.SAMPLE_RATE, return_tensors="pt", padding=True, return_attention_mask=True
        )
        assert all(c is None for _, c in fe.get("audio_chunk_index", []))
        feats = fe["input_features"].to(device=device)
        amask = fe["attention_mask"].to(device=device)

        with torch.no_grad():
            t_align = forward_alignment_head_via_2layer_hooks(teacher, feats, amask, encoder_no_grad=True)

        optimizer.zero_grad(set_to_none=True)
        student.train()
        s_align = forward_alignment_head_via_2layer_hooks(student, feats, amask, encoder_no_grad=True)
        loss, ldict = compute_stage4_alignment_distill_loss(
            student=student,
            student_align_out=s_align,
            teacher_align_out=t_align,
            attention_mask=amask,
            ctc_tau=args.ctc_tau,
            wb_tau=args.wb_tau,
            wb_weight=args.wb_weight,
            teacher_outlier_mask=teacher_outlier_mask,
            l2sp_anchor=l2sp_anchor,
            excluded_ctc_rows=list(repaired_rows),
            l2sp_lambda=args.l2sp_lambda,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.alignment_head.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if (step + 1) % 25 == 0 or (step + 1) == total_steps:
            print(
                f"  [Stage4 Align {step+1:04d}/{total_steps}] loss={ldict['total_loss']:.4f} "
                f"ctc_kl={ldict['ctc_kl_loss']:.4f} wb_bce={ldict['wb_bce_loss']:.4f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    # 4) Verify 0.000000 non-alignment drift & strict fp32 across all 33 alignment_head tensors!
    max_drift = verify_zero_non_alignment_drift(student, pre_sha256, pre_snapshot)
    n_fp32 = assert_alignment_head_strict_fp32(student)
    print(
        f"[Stage4 Verify PASS] non_alignment_max_abs_diff={max_drift:.8f} (SHA-256 unchanged!) | fp32_align_tensors={n_fp32}",
        flush=True,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    student.generation_config.suppress_tokens = None
    student.save_pretrained(str(out_dir))
    processor.save_pretrained(str(out_dir))
    gen_cfg_p = out_dir / "generation_config.json"
    if gen_cfg_p.exists():
        gcfg = json.loads(gen_cfg_p.read_text(encoding="utf-8"))
        gcfg["suppress_tokens"] = None
        gen_cfg_p.write_text(json.dumps(gcfg, indent=2) + "\n", encoding="utf-8")

    stage4_report = {
        "non_alignment_sha256": pre_sha256,
        "non_alignment_max_abs_diff": max_drift,
        "alignment_head_fp32_tensors": n_fp32,
        "step0_hook_equivalence": hook_check,
        "ctc_outlier_repair": outlier_report,
        "gguf_f32_pin_cli_flags": build_gguf_aux_ctc_f32_pin_args(),
        "steps": total_steps,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (out_dir / "stage4_alignment_report.json").write_text(
        json.dumps(stage4_report, indent=2) + "\n", encoding="utf-8"
    )
    print(f"=== [STAGE 4 POST-MERGE ALIGNMENT SAVED] -> {out_dir} ===", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="V4 Phase 4 Script-Aware Merge + Stage 4 Post-Merge 10ms Alignment Distillation")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_m = sub.add_parser("merge", help="Phase 4 Asymmetric Script-Aware Merge + M0 Ablation")
    p_m.add_argument("--base-id", default="CohereLabs/cohere-transcribe-2.0-nano")
    p_m.add_argument("--ckpts", nargs="+", required=True, help="Trained checkpoints [s1, s2, s3] or [s2, s3]")
    p_m.add_argument("--enc-weights", type=float, nargs="+", required=True, help="Weights [w_base, ...] summing to 1.0")
    p_m.add_argument("--dec-weights", type=float, nargs="+", required=True, help="Weights [w_base, ...] summing to 1.0")
    p_m.add_argument("--en-embed-extra-base", type=float, default=0.18)
    p_m.add_argument("--cjk-embed-extra-base", type=float, default=0.22)
    p_m.add_argument("--ablation-m0-no-script-anchor", action="store_true", help="M0: identical enc_w/dec_w with en_extra=0.0")
    p_m.add_argument("--bn-mode", choices=["eval_lock", "masked_bn"], default="eval_lock")
    p_m.add_argument("--freeze-bottom-enc", type=int, default=8)
    p_m.add_argument("--out-dir", required=True)

    p_mg = sub.add_parser("merge_grid", help="Evaluate <=8-candidate coarse Dev grid on J_dev and save winner (+ optional M0)")
    p_mg.add_argument("--base-id", default="CohereLabs/cohere-transcribe-2.0-nano")
    p_mg.add_argument("--ckpts", nargs="+", required=True, help="Trained checkpoints [s1, s2, s3] or [s2, s3]")
    p_mg.add_argument("--dev-manifests", nargs="+", required=True)
    p_mg.add_argument("--audio-root", default="")
    p_mg.add_argument("--eval-batch-size", type=int, default=24)
    p_mg.add_argument("--bn-mode", choices=["eval_lock", "masked_bn"], default="eval_lock")
    p_mg.add_argument("--freeze-bottom-enc", type=int, default=8)
    p_mg.add_argument("--out-dir", required=True)
    p_mg.add_argument("--m0-out-dir", default="", help="Optional output dir to auto-save M0 ablation (en_extra=0.0)")

    p_a = sub.add_parser("stage4_align", help="Post-Merge Stage 4 10ms Alignment Head 2.0B Distillation & Row 8834 Repair")
    p_a.add_argument("--merged-model", required=True)
    p_a.add_argument("--teacher-2b-id", default="CohereLabs/cohere-transcribe-2.0")
    p_a.add_argument("--manifests", nargs="+", required=True)
    p_a.add_argument("--audio-root", default="")
    p_a.add_argument("--out-dir", required=True)
    p_a.add_argument("--steps", type=int, default=600)
    p_a.add_argument("--batch-size", type=int, default=12)
    p_a.add_argument("--lr", type=float, default=1.5e-4)
    p_a.add_argument("--ctc-tau", type=float, default=1.5)
    p_a.add_argument("--wb-tau", type=float, default=1.0)
    p_a.add_argument("--wb-weight", type=float, default=1.0)
    p_a.add_argument("--l2sp-lambda", type=float, default=1.0e-4)
    p_a.add_argument("--repair-rows", type=int, nargs="*", default=[8834])
    p_a.add_argument("--seed", type=int, default=20261210)

    p_g = sub.add_parser("verify_gguf", help="Verify aux_ctc.* tensors are pinned to F32 in a GGUF file")
    p_g.add_argument("--gguf-path", required=True)

    args = ap.parse_args()
    if args.cmd == "merge":
        return run_merge_cli(args)
    if args.cmd == "merge_grid":
        return run_merge_grid_cli(args)
    if args.cmd == "stage4_align":
        return run_stage4_align_cli(args)
    res = verify_gguf_aux_ctc_f32_types(args.gguf_path)
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
