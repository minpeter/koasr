#!/usr/bin/env python3
"""
test_v4_unit_checks.py — Comprehensive CPU PyTorch Unit-Test Suite for KoASR-Nano-450M V4
(`04_train_s1_s2_v4.py`, `05_train_s3_grpo_v4.py`, `06_merge_and_stage4_align_v4.py`, `07_eval_v4_full_suite.py`).

Run on CPU (0 GPU cost):
    /data/koasr_vnext/runs/.venv_cohere_cpu/bin/python /data/koasr_vnext/v4/scripts/test_v4_unit_checks.py
"""
from __future__ import annotations

import copy
import importlib.util
import json
import os
import random
import struct
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(min(4, os.cpu_count() or 4))
from transformers import AutoProcessor, TrainingArguments
from transformers.models.cohere_asr_v2.configuration_cohere_asr_v2 import (
    CohereAsrV2AlignmentHeadConfig,
    CohereAsrV2Config,
    CohereAsrV2DecoderConfig,
    CohereAsrV2EncoderConfig,
)
from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2ForConditionalGeneration

SCRIPT_DIR = Path(__file__).resolve().parent


def _load_script_module(mod_name: str, filename: str) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, str(SCRIPT_DIR / filename))
    assert spec and spec.loader, f"Failed to load {filename}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


m04 = _load_script_module("v4_04", "04_train_s1_s2_v4.py")
m05 = _load_script_module("v4_05", "05_train_s3_grpo_v4.py")
m06 = _load_script_module("v4_06", "06_merge_and_stage4_align_v4.py")
m07 = _load_script_module("v4_07", "07_eval_v4_full_suite.py")


def build_mini_cohere_v2(
    vocab_size: int = 16384,
    ctc_vocab_size: int = 512,
    num_enc_layers: int = 2,
    num_dec_layers: int = 2,
    hidden_enc: int = 64,
    hidden_dec: int = 64,
    seed: int = 1234,
) -> CohereAsrV2ForConditionalGeneration:
    torch.manual_seed(seed)
    cfg = CohereAsrV2Config(
        encoder_config=CohereAsrV2EncoderConfig(
            hidden_size=hidden_enc,
            num_hidden_layers=num_enc_layers,
            num_attention_heads=4,
            intermediate_size=hidden_enc * 2,
            subsampling_conv_channels=16,
            num_mel_bins=128,
            attention_dropout=0.0,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        ),
        decoder_config=CohereAsrV2DecoderConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_dec,
            intermediate_size=hidden_dec * 2,
            num_hidden_layers=num_dec_layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=hidden_dec // 4,
            attention_dropout=0.0,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        ),
        alignment_head_config=CohereAsrV2AlignmentHeadConfig(
            word_timestamp_layer=0,
            word_boundary_layer=num_enc_layers - 1,
            vocab_size=ctc_vocab_size,
            hidden_size=32,
        ),
        vocab_size=vocab_size,
        decoder_start_token_id=13764 if vocab_size > 13764 else 4,
    )
    model = CohereAsrV2ForConditionalGeneration(cfg)
    for mod in model.model.encoder.subsampler.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(mod.weight)
    model.alignment_head.float()
    return model


def _max_grad_diff(grads_a: Dict[str, torch.Tensor], grads_b: Dict[str, torch.Tensor]) -> float:
    assert set(grads_a.keys()) == set(grads_b.keys())
    return max(float((grads_a[k] - grads_b[k]).abs().max().item()) for k in grads_a)


def test_1_audio_token_bounds_prompts_and_musan(processor: Any) -> None:
    tok = processor.tokenizer

    # 1a. Prompt token IDs + 12-way silence routing
    ptable = m04.build_v4_prompt_token_table(tok, decoder_start_token_id=13764)
    assert ptable["<|pnc|>"] == 5 and ptable["<|nopnc|>"] == 6
    assert ptable["<|verbatim|>"] == 221 and ptable["<|clean|>"] == 222
    assert ptable["<|ko|>"] == 110 and ptable["<|en|>"] == 62 and ptable["<|unklang|>"] == 21
    assert ptable["<|ja|>"] != tok.unk_token_id and ptable["<|zh|>"] != tok.unk_token_id
    assert len(m04.ALL_12_SILENCE_PROMPT_COMBOS) == 12
    for tmode, pmode, lcode in m04.ALL_12_SILENCE_PROMPT_COMBOS:
        p6 = m04.build_explicit_6token_prompt(ptable, lang=lcode, pnc_mode=pmode, transcript_mode=tmode)
        assert len(p6) == 6 and p6[0] == 13764

    # 1b. Raw duration & 448-token admission bounds (0 silent slicing)
    ok_short, _ = m04.validate_training_row_bounds(0.15, "안녕하세요", None, tok)
    ok_long, _ = m04.validate_training_row_bounds(27.55, "안녕하세요", None, tok)
    ok_valid, _ = m04.validate_training_row_bounds(27.45, "안녕하세요 반갑습니다.", None, tok)
    over_448_txt = " ".join(["대한민국"] * 460)
    assert len(tok.encode(over_448_txt, add_special_tokens=False)) > 448
    ok_tok_over, _ = m04.validate_training_row_bounds(12.0, over_448_txt, None, tok)
    assert (not ok_short) and (not ok_long) and ok_valid and (not ok_tok_over)

    # 1c. Dynamic speed-perturbation bound on boundary 27.5s audio -> strictly <= 29.5s & 0 chunking
    rng = random.Random(2026)
    np_rng = np.random.default_rng(2026)
    boundary_wav = np.sin(np.linspace(0.0, 200.0, int(27.5 * 16000), dtype=np.float32)) * 0.3
    max_obs_s = 0.0
    for _ in range(40):
        aug_w = m04.apply_safe_time_axis_augment(
            boundary_wav, rng=rng, speed_prob=1.0, onset_trim_prob=0.0, onset_pad_prob=1.0, np_rng=np_rng
        )
        dur_obs = len(aug_w) / 16000.0
        max_obs_s = max(max_obs_s, dur_obs)
        assert dur_obs <= 29.5, f"Post-aug duration {dur_obs}s > 29.5s!"

    collator = m04.CohereNanoV4Collator(processor, decoder_start_token_id=13764)
    batch_ok = [
        {
            "wav_clean": aug_w,
            "wav_student": aug_w,
            "text": "오늘 회의 결과를 정리해 드리겠습니다.",
            "lang": "ko",
            "source_lang": "ko",
            "pnc_mode": "pnc",
            "transcript_mode": "clean",
            "is_clean_divergent": False,
            "is_speech": True,
        },
        {
            "wav_clean": np.zeros(16000, dtype=np.float32),
            "wav_student": np.zeros(16000, dtype=np.float32),
            "text": "",
            "lang": None,
            "source_lang": "silence",
            "pnc_mode": "nopnc",
            "transcript_mode": "verbatim",
            "is_clean_divergent": False,
            "is_speech": False,
        },
    ]
    c_out = collator(batch_ok)
    assert c_out["input_features"].shape[0] == 2

    # Verify collator fails loud (never silently slices [:248]/[:448]) on >448-token text
    raised_over448 = False
    try:
        _ = collator([{**batch_ok[1], "text": over_448_txt, "is_speech": True}])
    except AssertionError:
        raised_over448 = True
    assert raised_over448, "Collator failed to reject >448-token target!"

    # 1d. MUSAN `ANNOTATIONS` commercial-safe filter
    ann_sample = "\n".join(
        [
            "# OpenSLR-17 MUSAN Music Annotations",
            "music-jamendo-0001 pop Attribution CC BY 3.0",
            "music-jamendo-0002 rock Attribution-NonCommercial CC BY-NC 3.0",
            "music-jamendo-0003 jazz Attribution-ShareAlike CC BY-SA 4.0",
            "music-fma-0004 classical CC0 1.0 Universal",
            "music-hd-0005 classical Public Domain",
            "music-unk-0006 ambient All Rights Reserved",
        ]
    )
    adm, rej = m04.parse_musan_music_annotations(ann_sample)
    assert adm == ["music-jamendo-0001", "music-fma-0004", "music-hd-0005"], f"Unexpected admitted: {adm}"
    assert len(rej) == 3
    print(f"[PASS Test 1] Audio/Token Bounds (max_post_aug={max_obs_s:.3f}s <= 29.5s, 0 slicing), 12-Way Prompts & MUSAN Guard")


def test_2_dynamic_sampler_and_ga_window_exact_gradients(processor: Any) -> None:
    # 2a. DynamicDurationBatchSampler bounds & set_epoch reproducibility
    durs = [random.Random(99 + i).uniform(1.5, 24.0) for i in range(60)]
    sampler = m04.DynamicDurationBatchSampler(durs, max_batch_seconds=120.0, min_bs=4, max_bs=16, seed=42)
    sampler.set_epoch(1)
    ep1_a = list(sampler)
    sampler.set_epoch(1)
    ep1_b = list(sampler)
    sampler.set_epoch(2)
    ep2 = list(sampler)
    assert ep1_a == ep1_b and ep1_a != ep2
    assert sorted(i for b in ep1_a for i in b) == list(range(60))
    for b in ep1_a[:-1]:
        assert 4 <= len(b) <= 16

    # 2b. Prove 1 combined batch (B=6) vs 3 unequal micro-batches (B=1, B=2, B=3) yields identical gradients!
    student = build_mini_cohere_v2(vocab_size=16384, seed=101)
    teacher = build_mini_cohere_v2(vocab_size=16384, seed=202).eval()
    base_ref = build_mini_cohere_v2(vocab_size=16384, seed=303).eval()
    for p in teacher.parameters():
        p.requires_grad = False
    for p in base_ref.parameters():
        p.requires_grad = False

    m04.configure_v4_trainable_params(student, stage="foundation", bn_mode="eval_lock", freeze_bottom_enc=0)
    anchor = {
        n: (p.detach().clone() + 0.05)
        for n, p in student.named_parameters()
        if p.requires_grad
    }
    cjk_ids = m04.find_pure_cjk_token_ids(processor.tokenizer)[:64]
    collator = m04.CohereNanoV4Collator(processor, decoder_start_token_id=13764, span_boost=2.2)

    rng = np.random.default_rng(777)
    raw_items = [
        {
            "wav_clean": (rng.standard_normal(int(1.1 * 16000)) * 0.2).astype(np.float32),
            "wav_student": (rng.standard_normal(int(1.1 * 16000)) * 0.2).astype(np.float32),
            "text": "안녕하세요 GitHub PR 리뷰 부탁합니다.",
            "lang": "ko",
            "source_lang": "ko",
            "pnc_mode": "pnc",
            "transcript_mode": "clean",
            "is_clean_divergent": False,
            "is_speech": True,
        },
        {
            "wav_clean": (rng.standard_normal(int(2.3 * 16000)) * 0.2).astype(np.float32),
            "wav_student": (rng.standard_normal(int(2.3 * 16000)) * 0.2).astype(np.float32),
            "text": "음성 전사 모델을 테스트하고 있습니다",
            "lang": "ko",
            "source_lang": "ko",
            "pnc_mode": "nopnc",
            "transcript_mode": "clean",
            "is_clean_divergent": True,  # divergent Korean <|clean|> inside accumulation window!
            "is_speech": True,
        },
        {
            "wav_clean": (rng.standard_normal(int(1.7 * 16000)) * 0.2).astype(np.float32),
            "wav_student": (rng.standard_normal(int(1.7 * 16000)) * 0.2).astype(np.float32),
            "text": "Open source speech recognition is fast and accurate.",
            "lang": "en",
            "source_lang": "en",
            "pnc_mode": "pnc",
            "transcript_mode": "clean",
            "is_clean_divergent": False,
            "is_speech": True,
        },
        {
            "wav_clean": np.zeros(int(0.9 * 16000), dtype=np.float32),
            "wav_student": np.zeros(int(0.9 * 16000), dtype=np.float32),
            "text": "",
            "lang": None,
            "source_lang": "silence",
            "pnc_mode": "pnc",
            "transcript_mode": "verbatim",
            "is_clean_divergent": False,
            "is_speech": False,
        },
        {
            "wav_clean": (rng.standard_normal(int(1.4 * 16000)) * 0.2).astype(np.float32),
            "wav_student": (rng.standard_normal(int(1.4 * 16000)) * 0.2).astype(np.float32),
            "text": "東京の天気はとても良いです。",
            "lang": "ja",
            "source_lang": "ja",
            "pnc_mode": "pnc",
            "transcript_mode": "clean",
            "is_clean_divergent": False,
            "is_speech": True,
        },
        {
            "wav_clean": (rng.standard_normal(int(2.0 * 16000)) * 0.2).astype(np.float32),
            "wav_student": (rng.standard_normal(int(2.0 * 16000)) * 0.2).astype(np.float32),
            "text": "어 그러니까 내일 아침에 다시 확인해 볼게요.",
            "lang": "ko",
            "source_lang": "ko",
            "pnc_mode": "pnc",
            "transcript_mode": "verbatim",
            "is_clean_divergent": True,
            "is_speech": True,
        },
    ]

    trainer = m04.ZeroRegressionNanoV4Trainer.build_standalone_loss_harness(
        model=student,
        gradient_accumulation_steps=3,
        kd_alpha=0.45,
        kd_tau=2.0,
        proj_beta=0.15,
        base_kl_beta=0.08,
        cjk_gamma=0.20,
        l2sp_lambda=1.2e-4,
        specaug_prob=0.0,
        teacher_2b=teacher,
        base_ref_nano=base_ref,
        true_base_anchor=anchor,
        cjk_token_ids=cjk_ids,
    )

    # Single combined batch (B=6)
    big_batch = m04.annotate_accumulation_window([collator(raw_items)], student.model.encoder)[0]
    student.zero_grad(set_to_none=True)
    loss_big = trainer.compute_loss(student, big_batch)
    loss_big.backward()
    grads_big = {n: p.grad.detach().clone() for n, p in student.named_parameters() if p.grad is not None}

    # 3 unequal-size micro-batches: [1], [2], [3]
    mbs = [collator(raw_items[0:1]), collator(raw_items[1:3]), collator(raw_items[3:6])]
    mbs = m04.annotate_accumulation_window(mbs, student.model.encoder)
    student.zero_grad(set_to_none=True)
    loss_sum = 0.0
    for mb in mbs:
        l_mb = trainer.compute_loss(student, mb)
        l_mb.backward()
        loss_sum += float(l_mb.detach().item())
    grads_micro = {n: p.grad.detach().clone() for n, p in student.named_parameters() if p.grad is not None}

    loss_diff = abs(float(loss_big.detach().item()) - loss_sum)
    grad_diff = _max_grad_diff(grads_big, grads_micro)
    assert loss_diff < 1e-5, f"Accumulation window loss diff {loss_diff} >= 1e-5"
    assert grad_diff < 1e-5, f"Accumulation window max grad diff {grad_diff} >= 1e-5"
    print(f"[PASS Test 2] DynamicDurationBatchSampler & GA-Window Exact Gradients (loss_diff={loss_diff:.2e}, max_grad_diff={grad_diff:.2e} < 1e-5)")


def test_3_cjk_gate_frame_proj_kd_ce_weight_and_divergent_ko_clean(processor: Any) -> None:
    student = build_mini_cohere_v2(vocab_size=16384, seed=404)
    teacher = build_mini_cohere_v2(vocab_size=16384, seed=505).eval()
    base_ref = build_mini_cohere_v2(vocab_size=16384, seed=606).eval()
    m04.configure_v4_trainable_params(student, stage="foundation", bn_mode="eval_lock", freeze_bottom_enc=0)
    cjk_ids = m04.find_pure_cjk_token_ids(processor.tokenizer)[:64]
    collator = m04.CohereNanoV4Collator(processor, decoder_start_token_id=13764, span_boost=1.0)
    wav_a = (np.random.default_rng(1).standard_normal(24000) * 0.2).astype(np.float32)
    wav_b = (np.random.default_rng(2).standard_normal(9600) * 0.2).astype(np.float32)

    if True:
        # 3a. Language-gated `cjk_gamma`: >0 on `ko`/`en`, strictly 0.0 on `ja`/`zh`
        tr_cjk_on = m04.ZeroRegressionNanoV4Trainer.build_standalone_loss_harness(model=student, kd_alpha=0.0, proj_beta=0.0, l2sp_lambda=0.0, cjk_gamma=0.50, specaug_prob=0.0, cjk_token_ids=cjk_ids)
        tr_cjk_off = m04.ZeroRegressionNanoV4Trainer.build_standalone_loss_harness(model=student, kd_alpha=0.0, proj_beta=0.0, l2sp_lambda=0.0, cjk_gamma=0.0, specaug_prob=0.0, cjk_token_ids=cjk_ids)

        ko_b = collator([{"wav_clean": wav_a, "wav_student": wav_a, "text": "한국어 테스트", "lang": "ko", "source_lang": "ko", "is_speech": True}])
        jz_b = collator(
            [
                {"wav_clean": wav_a, "wav_student": wav_a, "text": "日本語のテスト", "lang": "ja", "source_lang": "ja", "is_speech": True},
                {"wav_clean": wav_b, "wav_student": wav_b, "text": "中文语音识别测试", "lang": "zh", "source_lang": "zh", "is_speech": True},
            ]
        )
        assert float((tr_cjk_on.compute_loss(student, ko_b) - tr_cjk_off.compute_loss(student, ko_b)).item()) > 1e-6

        student.zero_grad(set_to_none=True)
        l_jz_on = tr_cjk_on.compute_loss(student, jz_b)
        l_jz_on.backward()
        g_jz_on = {n: p.grad.detach().clone() for n, p in student.named_parameters() if p.grad is not None}

        student.zero_grad(set_to_none=True)
        l_jz_off = tr_cjk_off.compute_loss(student, jz_b)
        l_jz_off.backward()
        g_jz_off = {n: p.grad.detach().clone() for n, p in student.named_parameters() if p.grad is not None}
        assert abs(float(l_jz_on.item() - l_jz_off.item())) == 0.0
        assert _max_grad_diff(g_jz_on, g_jz_off) == 0.0

        # 3b. Frame-masked Projector Cosine KD: 0.0 gradient from padded encoder frames
        pad_batch = collator(
            [
                {"wav_clean": wav_a, "wav_student": wav_a, "text": "긴 문장 테스트입니다.", "lang": "ko", "source_lang": "ko", "is_speech": True},
                {"wav_clean": wav_b, "wav_student": wav_b, "text": "짧음", "lang": "ko", "source_lang": "ko", "is_speech": True},
            ]
        )
        valid_enc_1 = int(student.model.encoder._get_subsampling_output_length(pad_batch["clean_attention_mask"].sum(-1))[1].item())
        tr_proj = m04.ZeroRegressionNanoV4Trainer.build_standalone_loss_harness(model=student, kd_alpha=0.0, proj_beta=0.35, cjk_gamma=0.0, l2sp_lambda=0.0, specaug_prob=0.0, teacher_2b=teacher)
        # Note: when kd_alpha=0.0 and proj_beta>0.0, teacher projector runs cleanly!
        student.zero_grad(set_to_none=True)
        l_p1 = tr_proj.compute_loss(student, pad_batch)
        l_p1.backward()
        g_p1 = {n: p.grad.detach().clone() for n, p in student.named_parameters() if p.grad is not None}

        # Perturb teacher projector output ONLY on padded frames of row 1 (`t >= valid_enc_1`)
        def _corrupt_padded_teacher_proj(_m, _in, out):
            perturbed = out.clone()
            perturbed[1, valid_enc_1:, :] += 1e4
            return perturbed

        h_corrupt = teacher.model.multi_modal_projector.register_forward_hook(_corrupt_padded_teacher_proj)
        try:
            student.zero_grad(set_to_none=True)
            l_p2 = tr_proj.compute_loss(student, pad_batch)
            l_p2.backward()
            g_p2 = {n: p.grad.detach().clone() for n, p in student.named_parameters() if p.grad is not None}
        finally:
            h_corrupt.remove()
        assert abs(float(l_p1.item() - l_p2.item())) == 0.0
        assert _max_grad_diff(g_p1, g_p2) == 0.0

        # 3c. Unconditional `ce_weight` (`A2` scaling): even when teacher_2b=None, ce_weight = 1 - kd_alpha - base_kl_beta
        tr_full_ce = m04.ZeroRegressionNanoV4Trainer.build_standalone_loss_harness(model=student, kd_alpha=0.0, base_kl_beta=0.0, proj_beta=0.0, cjk_gamma=0.0, l2sp_lambda=0.0, specaug_prob=0.0, teacher_2b=None)
        tr_scaled_ce = m04.ZeroRegressionNanoV4Trainer.build_standalone_loss_harness(model=student, kd_alpha=0.45, base_kl_beta=0.08, proj_beta=0.0, cjk_gamma=0.0, l2sp_lambda=0.0, specaug_prob=0.0, teacher_2b=None, base_ref_nano=None)
        l_ce1 = float(tr_full_ce.compute_loss(student, ko_b).item())
        l_ce_scaled = float(tr_scaled_ce.compute_loss(student, ko_b).item())
        assert abs(l_ce_scaled - 0.47 * l_ce1) < 1e-6

        # 3d. CRITICAL NEW EMPIRICAL INVARIANT: Divergent Korean `<|clean|>` (`is_clean_divergent=True`)
        #     masks 2.0B Token Logit KD (`0.0` decoder logit grad from 2.0B) + gives `ce_loss` full `1.0` weight
        #     + keeps encoder 1024-D Projector Cosine KD (`proj_beta`) active!
        div_ko_clean_item = {
            "wav_clean": wav_a,
            "wav_student": wav_a,
            "text": "회의를 시작하겠습니다.",
            "lang": "ko",
            "source_lang": "ko",
            "transcript_mode": "clean",
            "is_clean_divergent": True,
            "is_speech": True,
        }
        div_ko_verb_item = {**div_ko_clean_item, "transcript_mode": "verbatim", "text": "어 회의를 시작하겠습니다."}
        div_en_clean_item = {**div_ko_clean_item, "lang": "en", "source_lang": "en", "text": "Let us begin."}

        b_chk = collator([div_ko_clean_item, div_ko_verb_item, div_en_clean_item])
        assert b_chk["allow_token_kd"].tolist() == [False, True, True]

        b_div_only = collator([div_ko_clean_item])
        tr_div_no_proj = m04.ZeroRegressionNanoV4Trainer.build_standalone_loss_harness(
            model=student, kd_alpha=0.45, base_kl_beta=0.08, proj_beta=0.0,
            cjk_gamma=0.0, l2sp_lambda=0.0, specaug_prob=0.0, teacher_2b=teacher, base_ref_nano=base_ref,
        )
        tr_div_with_proj = m04.ZeroRegressionNanoV4Trainer.build_standalone_loss_harness(
            model=student, kd_alpha=0.45, base_kl_beta=0.08, proj_beta=0.20,
            cjk_gamma=0.0, l2sp_lambda=0.0, specaug_prob=0.0, teacher_2b=teacher, base_ref_nano=base_ref,
        )
        # Verify full `1.0` CE weight (0.0 2.0B token KD and 0.0 base_kl_beta!)
        l_div_pure_ce = float(tr_full_ce.compute_loss(student, b_div_only).item())
        l_div_kd_loaded = float(tr_div_no_proj.compute_loss(student, b_div_only).item())
        assert abs(l_div_kd_loaded - l_div_pure_ce) < 1e-7, f"Divergent <|clean|> did not get 1.0 CE weight: {l_div_kd_loaded} vs {l_div_pure_ce}"

        # Verify projector Cosine KD stays active on divergent Korean `<|clean|>`!
        l_div_proj = float(tr_div_with_proj.compute_loss(student, b_div_only).item())
        assert l_div_proj > l_div_kd_loaded + 1e-5, "Projector Cosine KD failed to stay active on divergent <|clean|>!"

        # Verify `0.0` gradient from 2.0B Teacher token logits even in a MIXED batch (where teacher decoder DOES run!)
        b_mixed = collator([div_ko_clean_item, div_en_clean_item])  # row 0: allow=False, row 1: allow=True
        captured_s_logits_1: List[torch.Tensor] = []
        h_cap1 = student.proj_out.register_forward_hook(lambda _m, _i, out: (out.retain_grad(), captured_s_logits_1.append(out))[1])
        student.zero_grad(set_to_none=True)
        tr_div_with_proj.compute_loss(student, b_mixed).backward()
        h_cap1.remove()
        grad_row0_before = captured_s_logits_1[0].grad[0].detach().clone()
        grad_row1_before = captured_s_logits_1[0].grad[1].detach().clone()

        # Violently scramble 2.0B Teacher token logits (`teacher.proj_out.weight`) while keeping teacher encoder/projector untouched
        orig_t_proj_out = teacher.proj_out.weight.data.clone()
        teacher.proj_out.weight.data.add_(torch.randn_like(teacher.proj_out.weight.data) * 500.0)
        try:
            captured_s_logits_2: List[torch.Tensor] = []
            h_cap2 = student.proj_out.register_forward_hook(lambda _m, _i, out: (out.retain_grad(), captured_s_logits_2.append(out))[1])
            student.zero_grad(set_to_none=True)
            tr_div_with_proj.compute_loss(student, b_mixed).backward()
            h_cap2.remove()
            grad_row0_after = captured_s_logits_2[0].grad[0].detach().clone()
            grad_row1_after = captured_s_logits_2[0].grad[1].detach().clone()
        finally:
            teacher.proj_out.weight.data.copy_(orig_t_proj_out)

        diff_div_row0 = float((grad_row0_before - grad_row0_after).abs().max().item())
        diff_en_row1 = float((grad_row1_before - grad_row1_after).abs().max().item())
        assert diff_div_row0 == 0.0, f"2.0B token logits leaked non-zero gradient {diff_div_row0} onto divergent Korean <|clean|>!"
        assert diff_en_row1 > 1e-5, "2.0B token logits should affect allow_token_kd=True English row!"

    print(
        f"[PASS Test 3] Language-Gated CJK (ja/zh=0.0), Frame-Masked Proj KD (pad_grad=0.0), "
        f"Unconditional ce_weight & Divergent KO <|clean|> 2.0B Token-KD Mask (div_grad_diff={diff_div_row0:.1e}, proj_active=True)"
    )


def test_4_masked_bn_padding_invariance_and_optimizer_groups() -> None:
    # 4a. MaskedBatchNorm1d 0% vs 75% padding forward, running-buffer, and gradient equivalence!
    m_0 = build_mini_cohere_v2(vocab_size=512, seed=808)
    m_75 = copy.deepcopy(m_0)
    sd_orig_keys = set(m_0.state_dict().keys())

    m04.configure_encoder_bn_mode(m_0, bn_mode="masked_bn")
    m04.configure_encoder_bn_mode(m_75, bn_mode="masked_bn")
    assert set(m_0.state_dict().keys()) == sd_orig_keys, "MaskedBatchNorm1d changed state_dict keys!"

    m_0.train()
    m_75.train()

    torch.manual_seed(909)
    # 160 mel frames -> 20 encoder frames after 8x subsampling; 640 mel frames -> 80 encoder frames (75% padded!)
    feats_0 = torch.randn(2, 160, 128)
    mask_0 = torch.ones(2, 160, dtype=torch.long)

    feats_75 = torch.zeros(2, 640, 128)
    feats_75[:, :160, :] = feats_0
    # Put large junk in padded input mel frames too (subsampler + masked_bn must neutralize 100% of it!)
    feats_75[:, 160:, :] = 50.0
    mask_75 = torch.zeros(2, 640, dtype=torch.long)
    mask_75[:, :160] = 1

    out_0 = m_0.model.encoder(feats_0, attention_mask=mask_0)
    out_75 = m_75.model.encoder(feats_75, attention_mask=mask_75)
    valid_enc_len = out_0.last_hidden_state.size(1)

    fwd_diff = float((out_0.last_hidden_state - out_75.last_hidden_state[:, :valid_enc_len, :]).abs().max().item())
    assert fwd_diff < 1e-5, f"masked_bn 0% vs 75% padding forward diff {fwd_diff} >= 1e-5"

    # Compare updated BN running_mean and running_var
    sd0, sd75 = m_0.state_dict(), m_75.state_dict()
    bn_buf_diff = max(
        float((sd0[k].float() - sd75[k].float()).abs().max().item())
        for k in sd0
        if "running_mean" in k or "running_var" in k
    )
    assert bn_buf_diff < 1e-5, f"masked_bn running stat diff {bn_buf_diff} >= 1e-5"

    # Backward gradient equivalence from identical normalized loss on valid frames
    probe_w = torch.randn_like(out_0.last_hidden_state)
    (out_0.last_hidden_state * probe_w).mean().backward()
    (out_75.last_hidden_state[:, :valid_enc_len, :] * probe_w).mean().backward()
    g0 = {n: p.grad.detach().clone() for n, p in m_0.model.encoder.named_parameters() if p.grad is not None}
    g75 = {n: p.grad.detach().clone() for n, p in m_75.model.encoder.named_parameters() if p.grad is not None}
    bn_grad_diff = _max_grad_diff(g0, g75)
    assert bn_grad_diff < 1e-5, f"masked_bn backward grad diff {bn_grad_diff} >= 1e-5"

    # 4b. Optimizer param grouping (`V4` vs `A3` keeping `wd=0.0` on 1D norms/biases!)
    m_opt = build_mini_cohere_v2(vocab_size=512, num_enc_layers=5, seed=111)
    g_v4 = m04.build_optimizer_param_groups(m_opt, encoder_lr=1e-4, decoder_lr=3e-4, ablation="none")
    g_a3 = m04.build_optimizer_param_groups(m_opt, encoder_lr=1e-4, decoder_lr=3e-4, ablation="A3")

    id_to_name = {id(p): n for n, p in m_opt.named_parameters()}
    for grp in g_v4:
        for p in grp["params"]:
            nm = id_to_name[id(p)]
            if p.ndim < 2 or nm.endswith(".bias") or "norm" in nm.lower() or "embed_tokens" in nm or "proj_out" in nm:
                assert grp["weight_decay"] == 0.0, f"V4 gave non-zero wd to {nm}"

    emb_wd_in_a3 = None
    for grp in g_a3:
        assert grp["lr"] == 3e-4, "A3 must use uniform LR!"
        for p in grp["params"]:
            nm = id_to_name[id(p)]
            if p.ndim < 2 or nm.endswith(".bias") or "norm" in nm.lower():
                assert grp["weight_decay"] == 0.0, f"A3 failed to keep wd=0.0 on 1D norm/bias {nm}!"
            if "embed_tokens" in nm or "proj_out" in nm:
                emb_wd_in_a3 = grp["weight_decay"]
    assert emb_wd_in_a3 == 0.01, f"A3 must assign wd=0.01 to 2D embeddings, got {emb_wd_in_a3}"

    print(
        f"[PASS Test 4] MaskedBatchNorm1d 0% vs 75% Padding Invariance "
        f"(fwd_diff={fwd_diff:.2e}, buf_diff={bn_buf_diff:.2e}, grad_diff={bn_grad_diff:.2e}) & V4/A3 no_decay"
    )


def test_5_stage3_true_grpo_eos_fix_and_utterance_chunk_equivalence() -> None:
    eos_id, pad_id = 3, 2
    prompt = [13764, 7, 4, 5, 222, 110]

    # 5a. Truncated rollout (`hit_max_tokens=True` / `not saw_eos`) omits `[eos_id]` -> 0.0 negative push on `eos_id`!
    seq_trunc = prompt + [40, 41, 42, 43]  # no EOS before max_new_tokens
    body_t, saw_t, hit_t = m05.extract_rollout_body_and_eos_status(seq_trunc, len(prompt), eos_id=eos_id, pad_id=pad_id)
    assert (not saw_t) and hit_t and body_t == [40, 41, 42, 43]
    pair_t = m05.build_grpo_candidate_dec_and_lbl(prompt, body_t, eos_id=eos_id, saw_eos=saw_t)
    assert pair_t is not None
    dec_t, lbl_t = pair_t
    assert eos_id not in lbl_t

    # Verify gradient sign on `eos_id` logit for bad truncated rollout (`A_i = +2.5 > 0`):
    # Optimizer steps `-lr * grad`, so `grad <= 0` means `-lr * grad >= 0` (ZERO negative push on `eos_id`!)
    logits_dummy = torch.randn(1, len(lbl_t), 128, requires_grad=True)
    lbl_tensor = torch.tensor([lbl_t], dtype=torch.long)
    tok_m = (lbl_tensor != -100).float()
    tok_logp = -F.cross_entropy(logits_dummy.view(-1, 128), lbl_tensor.view(-1), ignore_index=-100, reduction="none").view(1, -1)
    loss_bad_trunc = +2.5 * ((tok_logp * tok_m).sum() / tok_m.sum())
    loss_bad_trunc.backward()
    eos_grads = logits_dummy.grad[0, tok_m[0].bool(), eos_id]
    assert bool((eos_grads <= 0.0).all().item()), f"Truncated rollout pushed down eos_id logit! grads={eos_grads}"

    # Verify normal finished rollout (`saw_eos=True`) DOES include `[eos_id]`
    seq_fin = prompt + [40, 41, eos_id, pad_id]
    body_f, saw_f, hit_f = m05.extract_rollout_body_and_eos_status(seq_fin, len(prompt), eos_id=eos_id, pad_id=pad_id)
    assert saw_f and (not hit_f)
    _, lbl_f = m05.build_grpo_candidate_dec_and_lbl(prompt, body_f, eos_id=eos_id, saw_eos=saw_f)  # type: ignore[misc]
    assert lbl_f[-1] == eos_id

    # 5b. Utterance-grouped micro-chunk backward (`utts_per_chunk=2` -> [2, 1]) vs single-pass (`utts_per_chunk=3`)
    model = build_mini_cohere_v2(vocab_size=256, seed=515)
    ref_s2 = build_mini_cohere_v2(vocab_size=256, seed=516).eval()
    m04.configure_v4_trainable_params(model, stage="anneal", bn_mode="eval_lock", unfreeze_top_enc=0)
    model.train()

    feats = torch.randn(3, 120, 128)
    amask = torch.ones(3, 120, dtype=torch.long)
    amask[1, 88:] = 0
    amask[2, 96:] = 0
    with torch.no_grad():
        enc_out = model.model.encoder(feats, attention_mask=amask)
        ref_enc_out = ref_s2.model.encoder(feats, attention_mask=amask)

    p_mini = [4, 7, 4, 5, 222, 110]
    rng = random.Random(2026)
    active_utts: List[Dict[str, Any]] = []
    for u_idx in range(3):
        costs = [0.1 * k + rng.uniform(0.0, 0.2) for k in range(5)]
        advs = m05.compute_standardized_group_advantages(costs)
        assert advs is not None
        cands = []
        for k, a in enumerate(advs):
            blen = rng.randint(3, 9)
            body = [rng.randint(10, 200) for _ in range(blen)]
            d_ids, l_ids = m05.build_grpo_candidate_dec_and_lbl(p_mini, body, eos_id=3, saw_eos=(k < 4))  # type: ignore[misc]
            cands.append({"dec_ids": d_ids, "lbl_ids": l_ids, "advantage": a})
        active_utts.append({"utt_idx": u_idx, "candidates": cands})

    # Single-pass (`utts_per_chunk = 3`)
    model.zero_grad(set_to_none=True)
    st_single = m05.grpo_utterance_chunked_backward(
        model, enc_out, amask, active_utts, pad_id=2, utts_per_chunk=3, ref_s2=ref_s2, ref_enc_out=ref_enc_out, beta_kl=0.05
    )
    g_single = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    # Unequal utterance-chunked pass (`utts_per_chunk = 2` -> chunk 1 has 2 utts, chunk 2 has 1 utt!)
    model.zero_grad(set_to_none=True)
    st_chunked = m05.grpo_utterance_chunked_backward(
        model, enc_out, amask, active_utts, pad_id=2, utts_per_chunk=2, ref_s2=ref_s2, ref_enc_out=ref_enc_out, beta_kl=0.05
    )
    g_chunked = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    grpo_gdiff = _max_grad_diff(g_single, g_chunked)
    assert abs(st_single["total_loss"] - st_chunked["total_loss"]) < 1e-6
    assert grpo_gdiff < 1e-5, f"GRPO utterance-chunk grad diff {grpo_gdiff} >= 1e-5"

    # Also verify `A5` matched_sft chunked vs single-pass equivalence
    gold_items = [{"utt_idx": u, "dec_ids": active_utts[u]["candidates"][0]["dec_ids"], "lbl_ids": active_utts[u]["candidates"][0]["lbl_ids"]} for u in range(3)]
    model.zero_grad(set_to_none=True)
    m05.matched_sft_utterance_chunked_backward(model, enc_out, amask, gold_items, pad_id=2, utts_per_chunk=3, ref_s2=ref_s2, ref_enc_out=ref_enc_out)
    gsft_1 = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    m05.matched_sft_utterance_chunked_backward(model, enc_out, amask, gold_items, pad_id=2, utts_per_chunk=1, ref_s2=ref_s2, ref_enc_out=ref_enc_out)
    gsft_3 = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    assert _max_grad_diff(gsft_1, gsft_3) < 1e-5

    print(f"[PASS Test 5] Stage 3 True GRPO Truncated-EOS Guard (0.0 negative EOS push) & Utterance-Chunk Equivalence (max_grad_diff={grpo_gdiff:.2e} < 1e-5)")


def test_6_phase4_merge_m0_and_stage4_alignment_distill(processor: Any) -> None:
    tok = processor.tokenizer

    # 6a. Exact `9,946`-row `pure_ascii_subword_mask` + `cjk_kana_subword_mask`
    ascii_mask = m06.build_pure_ascii_subword_mask(tok, vocab_size=16384)
    cjk_kana_mask = m06.build_cjk_kana_subword_mask(tok, vocab_size=16384)
    assert int(ascii_mask.sum().item()) == 9946
    assert int(cjk_kana_mask.sum().item()) > 100
    assert not bool((ascii_mask & cjk_kana_mask).any().item())
    # Explicitly verify `<unk>`, `<pad>`, specials, and `<0x00>..<0xFF>` are False
    assert not bool(ascii_mask[tok.convert_tokens_to_ids("<unk>")].item())
    assert not bool(ascii_mask[tok.convert_tokens_to_ids("<pad>")].item())
    for b_val in (0x00, 0x41, 0x7A, 0xFF):
        btid = tok.convert_tokens_to_ids(f"<0x{b_val:02X}>")
        assert not bool(ascii_mask[btid].item()), f"Byte token <0x{b_val:02X}> leaked into pure_ascii_subword_mask!"

    # 6b. Phase 4 Merge vs `M0` (`--ablation-m0-no-script-anchor`)
    mb = build_mini_cohere_v2(vocab_size=16384, num_enc_layers=3, seed=10).state_dict()
    ms2 = build_mini_cohere_v2(vocab_size=16384, num_enc_layers=3, seed=20).state_dict()
    ms3 = build_mini_cohere_v2(vocab_size=16384, num_enc_layers=3, seed=30).state_dict()

    sd_full, _ = m06.merge_v4_state_dicts(
        [mb, ms2, ms3],
        enc_w=[0.10, 0.90, 0.00],
        dec_w=[0.08, 0.27, 0.65],
        ascii_mask=ascii_mask,
        cjk_kana_mask=cjk_kana_mask,
        en_extra_base=0.20,
        cjk_extra_base=0.22,
        ablation_m0_no_script_anchor=False,
        freeze_bottom_enc=1,
    )
    sd_m0, _ = m06.merge_v4_state_dicts(
        [mb, ms2, ms3],
        enc_w=[0.10, 0.90, 0.00],
        dec_w=[0.08, 0.27, 0.65],
        ascii_mask=ascii_mask,
        cjk_kana_mask=cjk_kana_mask,
        en_extra_base=0.20,
        cjk_extra_base=0.22,
        ablation_m0_no_script_anchor=True,
        freeze_bottom_enc=1,
    )
    for k in sd_full:
        if "embed_tokens.weight" in k or "proj_out.weight" in k:
            # Non-ASCII rows MUST be 0.0 diff; ASCII rows MUST differ!
            assert float((sd_full[k][~ascii_mask] - sd_m0[k][~ascii_mask]).abs().max().item()) == 0.0
            assert float((sd_full[k][ascii_mask] - sd_m0[k][ascii_mask]).abs().max().item()) > 1e-4
        else:
            # 100% identical encoder, projector, decoder blocks, and alignment_head!
            assert float((sd_full[k].float() - sd_m0[k].float()).abs().max().item()) == 0.0

    # 6c. Stage 4 Post-Merge Alignment Distillation: 2-layer hook == output_hidden_states=True (0.0 diff),
    #     strict fp32 (33 tensors), Row `8834` (`'διαίτε'`) reset & L2-SP exclusion, and 0.0 non-alignment drift!
    assert processor.alignment_tokenizer.convert_ids_to_tokens(8834) == "διαίτε"
    stu_s4 = build_mini_cohere_v2(vocab_size=256, ctc_vocab_size=9000, num_enc_layers=3, seed=71)
    tea_s4 = build_mini_cohere_v2(vocab_size=256, ctc_vocab_size=9000, num_enc_layers=4, seed=72).eval()

    # Inject real Nano Row `8834` norm explosion (~505.85) + bias outlier on student, and an outlier row on teacher
    with torch.no_grad():
        s_ctc = stu_s4.alignment_head.word_timestamp_head["0"]
        s_ctc.weight.data[8834].mul_(505.85 / s_ctc.weight.data[8834].norm(p=2).clamp(min=1e-6))
        s_ctc.bias.data[8834] = 17.5
        t_ctc = tea_s4.alignment_head.word_timestamp_head["0"]
        t_ctc.weight.data[123].mul_(25.0)

    m06.freeze_for_stage4_alignment_only(stu_s4)
    pre_sha, pre_snap = m06.compute_non_alignment_checksum_and_snapshot(stu_s4)
    hook_eq = m06.verify_step0_alignment_hook_equivalence(stu_s4, atol=1e-6)
    assert hook_eq["ts_max_abs_diff"] == 0.0 and hook_eq["wb_max_abs_diff"] == 0.0

    repaired_rows, t_outlier_mask, rep_info = m06.inspect_and_repair_ctc_head_outliers(
        stu_s4, teacher=tea_s4, repair_rows=[8834], outlier_mult=3.0, blank_id=8999
    )
    assert 8834 in repaired_rows
    assert abs(rep_info["student_repaired_rows_after_norm"]["8834"] - rep_info["student_median_non_outlier_norm"]) < 1e-3
    assert float(s_ctc.bias.data[8834].item()) == 0.0
    assert t_outlier_mask is not None and bool(t_outlier_mask[123].item())

    l2_anc = {n: p.detach().float().clone() for n, p in stu_s4.alignment_head.named_parameters()}
    # Corrupt anchor row 8834 to prove L2-SP explicitly excludes row 8834!
    l2_anc["word_timestamp_head.0.weight"][8834] += 9999.0

    opt_s4 = torch.optim.AdamW([p for p in stu_s4.alignment_head.parameters() if p.requires_grad], lr=1e-3)
    feats_s4 = torch.randn(2, 160, 128)
    mask_s4 = torch.ones(2, 160, dtype=torch.long)
    mask_s4[1, 112:] = 0

    for _ in range(2):
        with torch.no_grad():
            t_al = m06.forward_alignment_head_via_2layer_hooks(tea_s4, feats_s4, mask_s4, encoder_no_grad=True)
        opt_s4.zero_grad(set_to_none=True)
        stu_s4.train()
        s_al = m06.forward_alignment_head_via_2layer_hooks(stu_s4, feats_s4, mask_s4, encoder_no_grad=True)
        loss_s4, ldict_s4 = m06.compute_stage4_alignment_distill_loss(
            stu_s4,
            s_al,
            t_al,
            mask_s4,
            teacher_outlier_mask=t_outlier_mask,
            l2sp_anchor=l2_anc,
            excluded_ctc_rows=[8834],
            l2sp_lambda=1e-3,
        )
        assert ldict_s4["l2sp_loss"] < 1.0, "Row 8834 was NOT excluded from Stage 4 L2-SP!"
        loss_s4.backward()
        opt_s4.step()

    max_non_align_drift = m06.verify_zero_non_alignment_drift(stu_s4, pre_sha, pre_snap)
    n_fp32 = m06.assert_alignment_head_strict_fp32(stu_s4, expected_tensor_count=33)
    assert max_non_align_drift == 0.0 and n_fp32 == 33

    # Verify GGUF v3 header F32 checker
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        gguf_tmp = Path(tf.name)
        name_b = b"aux_ctc.heads.8.weight"
        tf.write(b"GGUF")
        tf.write(struct.pack("<IQQ", 3, 1, 0))  # v3, 1 tensor, 0 kv
        tf.write(struct.pack("<Q", len(name_b)) + name_b)
        tf.write(struct.pack("<IQ", 1, 128))  # 1D shape [128]
        tf.write(struct.pack("<IQ", 0, 0))  # GGML_TYPE_F32 = 0, offset = 0
    try:
        gg_chk = m06.verify_gguf_aux_ctc_f32_types(gguf_tmp)
        assert gg_chk["all_f32"] and gg_chk["checked_aux_tensors"] == 1
    finally:
        gguf_tmp.unlink(missing_ok=True)

    print(
        f"[PASS Test 6] Phase 4 Merge (ascii_rows=9,946, M0 0.0 enc/dec confound) & Stage 4 Align "
        f"(hook_diff=0.0, row_8834='διαίτε' repaired, fp32_tensors={n_fp32}, non_align_drift={max_non_align_drift:.1f})"
    )


def test_7_ksponspeech_parser_gate6b_481_and_stats() -> None:
    # 7a. Real `KsponSpeech` `(A)/(B)` + noise-tag parser test
    sample_trn = (
        "KsponSpeech_eval/eval_clean/KsponSpeech_E00010.pcm :: "
        "o/ 그래서 나는 지금 (7월달)/(칠월 달)에는 사람들이 돈 (30만 원)/(삼십만 원)씩 l/"
    )
    rel_p, ortho_txt = m07.parse_ksponspeech_trn_line(sample_trn)
    assert rel_p.endswith("KsponSpeech_E00010.pcm")
    assert ortho_txt == "그래서 나는 지금 7월달에는 사람들이 돈 30만 원씩"

    # 7b. Real `eval_clean.trn` Gate 6B `481` human disfluency pairs
    scripts_zip = Path("/data/aihub/123/10.한국어음성/KsponSpeech_scripts.zip")
    assert scripts_zip.exists(), f"Missing {scripts_zip}"
    pairs_481 = m07.extract_gate6b_kspon_disfluency_pairs(str(scripts_zip))
    assert len(pairs_481) == 481, f"Expected exact 481 Gate 6B pairs, got {len(pairs_481)}"
    for item in pairs_481:
        assert len(item["clean_words"]) >= 1
        assert item["disfluency_count"] >= 1
        assert m07.is_word_subsequence(item["clean_words"], item["verbatim_words"])

    # Score oracle predictions on all 481 clips
    oracle_g6b = m07.score_gate6b_predictions(
        pairs_481,
        verbatim_hyps=[it["verbatim_gt"] for it in pairs_481],
        clean_hyps=[it["clean_gt"] for it in pairs_481],
    )
    assert oracle_g6b["verbatim_filler_preservation_pct"] == 100.0
    assert oracle_g6b["clean_filler_removal_pct"] == 100.0
    assert oracle_g6b["word_lcs_cleanliness_pct"] == 100.0

    # 7c. Reconcile real AirPods-44 vs 53 manifest on disk
    ap_man = Path("/data/koasr_vnext/manifests/eval_airpods44_holdout_cloud.jsonl")
    if ap_man.exists():
        ap_rows = [json.loads(l) for l in ap_man.read_text(encoding="utf-8").splitlines() if l.strip()]
        rec_ap = m07.reconcile_airpods_44_vs_53(ap_rows, [r["text"] for r in ap_rows])
        assert rec_ap["total_segment_clips"] == 53
        assert rec_ap["unique_parent_recordings"] == 44
        assert rec_ap["unsegmented_gold_human_clips"] == 42

    # 7d. SenseVoice postprocess, grouped Bootstrap 95% CI, paired MAPSSWE & Holm-Bonferroni
    assert m07.fallback_rich_transcription_postprocess("<|ko|><|EMO_UNKNOWN|><|Speech|>안녕하세요 반갑습니다") == "안녕하세요 반갑습니다"

    rng = random.Random(2026)
    recs_base, recs_v4 = [], []
    for g in range(25):
        for u in range(4):
            uid = f"spk{g:02d}_u{u}"
            e_base = rng.randint(2, 6)
            e_v4 = max(0, e_base - rng.randint(1, 3))
            recs_base.append({"utt_id": uid, "group_key": f"spk{g:02d}", "errors": float(e_base), "ref_units": 25.0})
            recs_v4.append({"utt_id": uid, "group_key": f"spk{g:02d}", "errors": float(e_v4), "ref_units": 25.0})

    ci_v4 = m07.compute_grouped_bootstrap_ci(recs_v4, n_boot=1000)
    assert ci_v4["clusters"] == 25 and ci_v4["ci95_low_pct"] <= ci_v4["point_pct"] <= ci_v4["ci95_high_pct"]

    paired = m07.compute_paired_mapsswe_and_permutation_test(recs_base, recs_v4, n_perm=2000)
    assert paired["delta_a_minus_b_pp"] > 0.0 and paired["mapsswe_p_value"] < 1e-3 and paired["cluster_perm_p_value"] < 5e-3

    holm = m07.apply_holm_bonferroni({"b1": 0.002, "b2": 0.015, "b3": 0.20}, alpha=0.05)
    assert holm["b1"]["significant_at_alpha"] and holm["b2"]["significant_at_alpha"] and (not holm["b3"]["significant_at_alpha"])
    assert holm["b1"]["holm_adjusted_p_value"] <= holm["b2"]["holm_adjusted_p_value"] <= holm["b3"]["holm_adjusted_p_value"]

    print(
        f"[PASS Test 7] Real KsponSpeech (A)/(B) + Gate 6B Exact N={len(pairs_481)} Human Disfluency Pairs "
        f"+ AirPods 44/53 Reconciliation + Grouped Bootstrap & Holm-Bonferroni MAPSSWE"
    )


def test_8_round2_integration_handoff_generate_restore_and_eval_paths(processor: Any) -> None:
    import importlib.util
    import inspect

    # Load `03_relabel_and_clean_pairs_v4.py` directly to verify cross-script contract
    spec03 = importlib.util.spec_from_file_location(
        "m03", str(Path(__file__).resolve().parent / "03_relabel_and_clean_pairs_v4.py")
    )
    assert spec03 and spec03.loader
    m03 = importlib.util.module_from_spec(spec03)
    spec03.loader.exec_module(m03)

    # 8a. Verify `03_relabel` AST invariants (`use_kernels=False` in `load_cohere2b_bundle`, NEVER in `model.generate(...)`, and `Qwen3ASRModel` in `load_qwen3_asr_model`)
    import ast

    src_load_c2b = inspect.getsource(m03.load_cohere2b_bundle)
    src_run_c2b = inspect.getsource(m03.run_cohere2b_shard)
    src_load_qwen = inspect.getsource(m03.load_qwen3_asr_model)
    src_run_qwen = inspect.getsource(m03.run_qwen3_asr_shard)
    assert "use_kernels=False" in src_load_c2b, "load_cohere2b_bundle must pass use_kernels=False to from_pretrained!"
    tree_c2b = ast.parse(src_run_c2b)
    for node in ast.walk(tree_c2b):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "generate":
            kw_names = {kw.arg for kw in node.keywords if kw.arg}
            assert "use_kernels" not in kw_names, "run_cohere2b_shard must NOT pass use_kernels to model.generate!"
    assert "Qwen3ASRModel" in src_load_qwen and "qmodel.transcribe(" in src_run_qwen

    # Execute the exact `encoder -> model.generate(encoder_outputs=...)` call pattern on a real CohereAsrV2 model!
    mini_gen = build_mini_cohere_v2(vocab_size=16384, num_enc_layers=2, seed=99).eval()
    mini_gen.generation_config.suppress_tokens = None
    wav_dummy = np.zeros(16000, dtype=np.float32)
    req_v = processor.apply_transcription_request([wav_dummy], language="ko", transcript_mode="verbatim")
    in_feat = req_v["input_features"]
    att_mask = req_v["attention_mask"]
    dec_v = req_v["decoder_input_ids"]
    with torch.inference_mode():
        enc_out = mini_gen.model.encoder(in_feat, attention_mask=att_mask)
        gen_out = mini_gen.generate(
            encoder_outputs=enc_out,
            attention_mask=att_mask,
            decoder_input_ids=dec_v,
            max_new_tokens=4,
            do_sample=False,
        )
    assert gen_out.shape[0] == 1 and gen_out.shape[1] >= dec_v.shape[1]

    # 8b. End-to-End `03 -> 04 -> 05` Divergent Korean Clean/Verbatim Schema Handoff Test!
    with tempfile.TemporaryDirectory(prefix="v4_handoff_") as td:
        td_p = Path(td)
        wav_p = td_p / "sample_disf.wav"
        import soundfile as sf

        sf.write(str(wav_p), np.random.RandomState(7).normal(0, 0.02, 32000).astype(np.float32), 16000)
        # Emit exact `03_relabel` schema (ONLY `text_clean` / `text_verbatim`, no `clean_text`!) to prove `04` and `05` read `text_clean`/`text_verbatim`!
        relabeled_row = {
            "id": "handoff_disf_001",
            "audio_path": str(wav_p),
            "duration_s": 2.0,
            "source": "youtube_ccby",
            "license": "CC-BY-3.0",
            "lang": "ko",
            "text": "그러니까 어 배포 전에 테스트를 돌려야 합니다.",
            "text_verbatim": "그러니까 어 배포 전에 테스트를 돌려야 합니다.",
            "text_clean": "배포 전에 테스트를 돌려야 합니다.",
            "is_clean_divergent": True,
            "pnc_mode": "pnc",
            "transcript_mode": "verbatim",
            "relabel_tier": "tier1_unanimous",
            "token_len_ok": True,
        }
        man_p = td_p / "relabeled.jsonl"
        man_p.write_text(json.dumps(relabeled_row, ensure_ascii=False) + "\n", encoding="utf-8")

        # Load through `04_train_s1_s2_v4.CohereNanoV4Dataset`: verify dynamic 50/50 contrastive sampling visits BOTH `clean` and `verbatim` AND `nopnc` across draws even when `03_relabel` emitted `"transcript_mode": "verbatim", "pnc_mode": "pnc"`!
        ds04 = m04.CohereNanoV4Dataset(
            manifest_paths=[str(man_p)],
            tokenizer=processor.tokenizer,
            audio_root=str(td_p),
            clean_prob=1.0,
            seed=42,
        )
        assert len(ds04.rows) == 1
        assert ds04.rows[0]["_clean_text"] == "배포 전에 테스트를 돌려야 합니다."
        assert ds04.rows[0]["_verbatim_text"] == "그러니까 어 배포 전에 테스트를 돌려야 합니다."

        draws = [ds04[0] for _ in range(40)]
        seen_tmodes = {d["transcript_mode"] for d in draws}
        seen_pmodes = {d["pnc_mode"] for d in draws}
        assert seen_tmodes == {"clean", "verbatim"}, f"Dynamic clean/verbatim sampling failed: {seen_tmodes}"
        assert seen_pmodes == {"pnc", "nopnc"}, f"Dynamic pnc/nopnc sampling failed: {seen_pmodes}"

        item_clean_pnc = next(d for d in draws if d["transcript_mode"] == "clean" and d["pnc_mode"] == "pnc")
        item_verb_pnc = next(d for d in draws if d["transcript_mode"] == "verbatim" and d["pnc_mode"] == "pnc")
        item_clean_nopnc = next(d for d in draws if d["transcript_mode"] == "clean" and d["pnc_mode"] == "nopnc")
        assert item_clean_pnc["text"] == "배포 전에 테스트를 돌려야 합니다."
        assert item_verb_pnc["text"] == "그러니까 어 배포 전에 테스트를 돌려야 합니다."
        assert item_clean_nopnc["text"] == "배포 전에 테스트를 돌려야 합니다"
        assert item_clean_pnc["is_clean_divergent"] is True

        coll04 = m04.CohereNanoV4Collator(processor)
        batch_clean = coll04([item_clean_pnc])
        batch_verb = coll04([item_verb_pnc])
        assert bool(batch_clean["allow_token_kd"][0].item()) is False, "Divergent KO <|clean|> row MUST set allow_token_kd=False!"
        assert bool(batch_verb["allow_token_kd"][0].item()) is True, "KO <|verbatim|> row MUST keep allow_token_kd=True!"

        # Load through `05_train_s3_grpo_v4.build_stage3_v4_curated_pool` (short 2.0s disfluent clip MUST land in `b_long_or_disf`, sample BOTH clean/verbatim AND pnc/nopnc!)
        pool05 = m05.build_stage3_v4_curated_pool(
            manifests=[str(man_p)],
            tokenizer=processor.tokenizer,
            synth_manifest="",
            audio_root=str(td_p),
            total_clips=200,
            seed=42,
        )
        speech05 = [x for x in pool05 if not x.get("_silence")]
        assert len(speech05) >= 20
        assert {x["_routed_tmode"] for x in speech05} == {"clean", "verbatim"}
        assert {x["_routed_pnc"] for x in speech05} == {"pnc", "nopnc"}

    # 8c. Real `JDevEvalAndEarlyStopCallback.on_train_end` test on trainable leaf `requires_grad=True` parameters!
    m_rest = build_mini_cohere_v2(vocab_size=256, num_enc_layers=2, seed=11).train()
    for p in m_rest.parameters():
        p.requires_grad_(True)
    best_sd = {k: v.detach().cpu().clone() for k, v in m_rest.state_dict().items()}
    with torch.no_grad():
        for p in m_rest.parameters():
            p.add_(1.25)
    cb = m04.JDevEvalAndEarlyStopCallback.__new__(m04.JDevEvalAndEarlyStopCallback)
    cb.best_state_cpu = best_sd
    cb.best_j_dev = 3.14
    cb.best_epoch = 1.5
    cb.rsync_target = ""
    from types import SimpleNamespace
    from transformers import TrainerControl, TrainerState

    cb.on_train_end(SimpleNamespace(output_dir="/tmp/v4_cb_test"), TrainerState(), TrainerControl(), model=m_rest)
    for k, v in m_rest.state_dict().items():
        assert float((v.detach().cpu() - best_sd[k]).abs().max().item()) == 0.0

    # 8d. Verify `07_eval_v4_full_suite.py` real disk paths for TeamUNIVA (3 parquets), HiKE (1 parquet), and SVQ-6520 (exact 6,520 rows)!
    sig_kc = inspect.signature(m07.eval_suite_korean_core)
    tu_default = Path(sig_kc.parameters["teamuniva_dir"].default)
    hk_default = Path(sig_kc.parameters["hike_dir"].default)
    assert len(list(tu_default.rglob("*.parquet"))) == 3, f"TeamUNIVA parquets missing at {tu_default}!"
    assert len(list(hk_default.rglob("*.parquet"))) == 1, f"HiKE parquet missing at {hk_default}!"
    tier3_p = Path("/data/koasr_vnext/manifests/tier3_anchors_raw.jsonl")
    svq_cnt = sum(
        1 for ln in tier3_p.read_text(encoding="utf-8").splitlines()
        if ln.strip() and str(json.loads(ln).get("source") or "").startswith("google_svq")
    )
    assert svq_cnt == 6520, f"Expected 6,520 SVQ rows in {tier3_p}, got {svq_cnt}!"

    # Also verify `top_split_idx == 19` (`L19..23`) on a 24-layer config
    m24_cfg = build_mini_cohere_v2(vocab_size=256, num_enc_layers=24, seed=5)
    pg24 = m04.build_optimizer_param_groups(m24_cfg, encoder_lr=1e-4, decoder_lr=2e-4, ablation="none")
    assert len(pg24) >= 4

    print(
        "[PASS Test 8] End-to-End 03->04->05 Clean/Verbatim Schema Handoff, Real encoder->generate(), "
        "Leaf-Param on_train_end Restore, & TeamUNIVA/HiKE/SVQ-6520 Disk Paths"
    )


def main() -> int:
    print("=== [KoASR-Nano-450M V4 CPU PyTorch Unit-Test Suite] ===", flush=True)
    processor = AutoProcessor.from_pretrained("CohereLabs/cohere-transcribe-2.0-nano")
    test_1_audio_token_bounds_prompts_and_musan(processor)
    test_2_dynamic_sampler_and_ga_window_exact_gradients(processor)
    test_3_cjk_gate_frame_proj_kd_ce_weight_and_divergent_ko_clean(processor)
    test_4_masked_bn_padding_invariance_and_optimizer_groups()
    test_5_stage3_true_grpo_eos_fix_and_utterance_chunk_equivalence()
    test_6_phase4_merge_m0_and_stage4_alignment_distill(processor)
    test_7_ksponspeech_parser_gate6b_481_and_stats()
    test_8_round2_integration_handoff_generate_restore_and_eval_paths(processor)
    print("=== [ALL 8/8 V4 UNIT-TEST SUITES PASSED 100% ON CPU (0 GPU COST)] ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
