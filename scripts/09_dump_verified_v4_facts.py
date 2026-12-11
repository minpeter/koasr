#!/usr/bin/env python3
"""
09_dump_verified_v4_facts.py — Deterministic Audit & Table Aggregator for KoASR-Nano-450M V4.
Reads all evaluation JSONs, training/merge/Stage-4 audit JSONs, and on-device GGUF vs LiteRT
benchmarks on disk, emitting `/data/koasr_vnext/v4/eval_results/v4_master_verified_tables.json`
and printing human-readable Markdown summary tables with zero interpolated numbers.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

V4_DIR = Path("/data/koasr_vnext/v4")
EVAL_ROOT = V4_DIR / "eval_results"


def load_json(p: Path) -> Optional[Dict[str, Any]]:
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def merge_eval_reports(*paths: Path) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    for p in paths:
        j = load_json(p)
        if not j:
            continue
        res = j.get("results", j)
        for k, v in res.items():
            if isinstance(v, dict) and isinstance(merged.get(k), dict):
                merged[k].update(v)
            else:
                merged[k] = v
    return merged


def extract_row(label: str, res: Dict[str, Any]) -> Dict[str, Any]:
    kc = res.get("korean_core", {})
    tu = kc.get("teamuniva_16k_8k", {})
    hk = kc.get("hike_codeswitch", {})
    hk_br = hk.get("ko_vs_en_breakdown", {})
    s1 = kc.get("zero_shot_svq_1084", {})
    s6 = kc.get("zero_shot_svq_6520_full_4env", {})

    ks = res.get("ksponspeech", {}).get("splits", {})
    ks_cl = ks.get("eval_clean", {})
    ks_ot = ks.get("eval_other", {})

    g6b = res.get("gate6b_kspon_disfluency", {})

    fl = res.get("fleurs_6lang", {}).get("languages", {})
    esb = res.get("esb", {})
    esb_ds = esb.get("datasets", {})

    cg = res.get("custom_gates", {})
    sil = cg.get("gate1_silence_290", {})
    sil_tot = (
        sum(int(sil.get(k, 0)) for k in ("sil_auto_150_hallucinations", "sil_ko_40_hallucinations", "sil_ctx_100_hallucinations"))
        if sil
        else None
    )
    ap = cg.get("gate2a_airpods_44_vs_53_reconciled", {})
    x1c = cg.get("gate2c_x1c_builtin", {})
    g5 = cg.get("gate5_personal_names_3part", {})
    g5b = cg.get("gate5b_unseen_persona_names_240", {})
    g6a = cg.get("gate6a_x1c_delta_462_504", {})
    kp = cg.get("kopop_bench_200", {})

    return {
        "model": label,
        "tu_16k_kocer": tu.get("kocer_16k_pct"),
        "tu_16k_cer": tu.get("cer_16k_pct"),
        "tu_8k_kocer": tu.get("kocer_8k_pct"),
        "tu_cjk": tu.get("cjk_leaks_16k"),
        "hike_cer": hk.get("cer_16k_pct"),
        "hike_kocer": hk.get("kocer_16k_pct"),
        "hike_ko_span_cer": hk_br.get("korean_span_cer_pct"),
        "hike_en_span_cer": hk_br.get("english_span_cer_pct"),
        "svq6520_cer": s6.get("cer_pct"),
        "svq6520_cjk": s6.get("cjk_leaks"),
        "svq6520_by_env": s6.get("by_environment_cer_pct"),
        "svq1084_cer": s1.get("cer_pct"),
        "kspon_clean_kocer": ks_cl.get("kocer_pct"),
        "kspon_clean_sp_cer": ks_cl.get("cer_space_included_pct"),
        "kspon_clean_ns_cer": ks_cl.get("cer_space_free_pct"),
        "kspon_other_kocer": ks_ot.get("kocer_pct"),
        "kspon_other_sp_cer": ks_ot.get("cer_space_included_pct"),
        "kspon_other_ns_cer": ks_ot.get("cer_space_free_pct"),
        "kspon_cjk": (
            (int(ks_cl.get("cjk_leaks", 0)) + int(ks_ot.get("cjk_leaks", 0)))
            if (ks_cl and ks_ot)
            else None
        ),
        "g6b_clean_cer": g6b.get("clean_content_cer_pct"),
        "g6b_verb_cer": g6b.get("verbatim_cer_pct"),
        "g6b_drift_pp": g6b.get("content_cer_drift_pp"),
        "g6b_filler_rem": g6b.get("clean_filler_removal_pct"),
        "g6b_filler_pres": g6b.get("verbatim_filler_preservation_pct"),
        "g6b_lcs": g6b.get("word_lcs_cleanliness_pct"),
        "fleurs_ko": fl.get("ko_kr", {}).get("error_rate_pct"),
        "fleurs_en": fl.get("en_us", {}).get("error_rate_pct"),
        "fleurs_ja": fl.get("ja_jp", {}).get("error_rate_pct"),
        "fleurs_zh": fl.get("cmn_hans_cn", {}).get("error_rate_pct"),
        "fleurs_de": fl.get("de_de", {}).get("error_rate_pct"),
        "fleurs_fr": fl.get("fr_fr", {}).get("error_rate_pct"),
        "esb_ls_clean": esb_ds.get("librispeech_test_clean", {}).get("wer_pct"),
        "esb_ls_other": esb_ds.get("librispeech_test_other", {}).get("wer_pct"),
        "esb_macro_wer": esb.get("macro_avg_wer_pct"),
        "esb_datasets_count": len(esb_ds) if esb_ds else 0,
        "sil_290": sil_tot,
        "airpods_44_cer": ap.get("parent_44_macro_cer_pct") or ap.get("airpods_44_parent_cer_pct"),
        "airpods_53_cer": ap.get("segment_53_cer_pct") or ap.get("airpods_53_segment_cer_pct") or ap.get("cer_53_segments_pct"),
        "x1c_ko_cer": x1c.get("ko_cs_cer_pct"),
        "x1c_en_wer": x1c.get("en_accent_wer_pct"),
        "g5a_recall": g5.get("gate_5A_zero_hint", {}).get("exact_name_recall_pct"),
        "g5b_unseen240_recall": g5b.get("gate_5A_zero_hint", {}).get("exact_name_recall_pct"),
        "g5b_unseen240_kocer": g5b.get("utterance_kocer_pct"),
        "g6a_clean_kocer": g6a.get("clean_mode_kocer_pct"),
        "kopop_vocals_kocer": kp.get("vocals_ko_kocer_pct") or kp.get("vocals_kocer_pct"),
        "kopop_loop_clips": kp.get("vocals_loop_collapse_clips") or kp.get("loop_collapse_clips"),
        "kopop_lrc_mae_ms": kp.get("lrc_line_onset_mae_ms") or kp.get("onset_mae_ms"),
    }


def main() -> int:
    models_spec = [
        (
            "KoASR-Nano-450M V4 (clean)",
            [
                EVAL_ROOT / "v4_final_stage4_local" / "v4_full_suite_report.json",
                EVAL_ROOT / "koasr_nano_450m_v4_esb" / "v4_full_suite_report.json",
            ],
        ),
        (
            "KoASR-Nano-450M V4 (verbatim)",
            [EVAL_ROOT / "v4_final_stage4_verbatim_kspon" / "v4_full_suite_report.json"],
        ),
        (
            "KoASR-Nano-450M V4 (C2 nopnc)",
            [EVAL_ROOT / "v4_final_stage4_nopnc" / "v4_full_suite_report.json"],
        ),
        (
            "KoASR-Nano-450M V4 (C3 pre-S4)",
            [EVAL_ROOT / "v4_merged_best_c3" / "v4_full_suite_report.json"],
        ),
        (
            "KoASR-Nano-450M V3.5",
            [
                EVAL_ROOT / "ko_sota_baselines" / "ko_cohere_whisper" / "koasr_nano_v35" / "v4_full_suite_report.json",
                EVAL_ROOT / "v35_grandslam_c_local" / "v4_full_suite_report.json",
            ],
        ),
        (
            "Cohere-Transcribe-Nano (Base 455M)",
            [
                EVAL_ROOT / "base_nano_esb_fleurs" / "v4_full_suite_report.json",
                EVAL_ROOT / "ko_sota_baselines" / "ko_cohere_whisper" / "base_nano" / "v4_full_suite_report.json",
                EVAL_ROOT / "base_nano_local" / "v4_full_suite_report.json",
            ],
        ),
        (
            "Cohere-Transcribe-2.0 (2.0B Teacher)",
            [
                EVAL_ROOT / "cohere_2b_esb_fleurs" / "v4_full_suite_report.json",
                EVAL_ROOT / "ko_sota_baselines" / "ko_cohere_whisper" / "cohere_2b" / "v4_full_suite_report.json",
                EVAL_ROOT / "cohere_2b_local" / "v4_full_suite_report.json",
            ],
        ),
        (
            "TeamUNIVA/qwen3_asr_1.7b_ko (1.7B)",
            [
                EVAL_ROOT / "ko_sota_baselines" / "ko_qwen_sensevoice" / "teamuniva_qwen3_asr_1_7b_ko" / "v4_full_suite_report.json",
                EVAL_ROOT / "teamuniva_qwen3_asr_1.7b_ko_local" / "v4_full_suite_report.json",
            ],
        ),
        (
            "mlboydaisuke/qwen3_asr_1.7b_ko-LiteRT (INT8)",
            [
                EVAL_ROOT / "ko_sota_baselines" / "litert_qwen3_asr_1_7b_ko" / "fleurs_ko" / "v4_full_suite_report.json",
                EVAL_ROOT / "ko_sota_baselines" / "litert_qwen3_asr_1_7b_ko" / "gate6b" / "v4_full_suite_report.json",
                EVAL_ROOT / "ko_sota_baselines" / "litert_qwen3_asr_1_7b_ko" / "custom_gates" / "v4_full_suite_report.json",
                EVAL_ROOT / "ko_sota_baselines" / "litert_qwen3_asr_1_7b_ko" / "ksponspeech" / "v4_full_suite_report.json",
                EVAL_ROOT / "ko_sota_baselines" / "litert_qwen3_asr_1_7b_ko" / "korean_core" / "v4_full_suite_report.json",
            ],
        ),
        (
            "Qwen/Qwen3-ASR-1.7B (1.7B)",
            [
                EVAL_ROOT / "ko_sota_baselines" / "ko_qwen_sensevoice" / "qwen3_asr_1_7b" / "v4_full_suite_report.json",
                EVAL_ROOT / "qwen3_asr_1.7b_local" / "v4_full_suite_report.json",
            ],
        ),
        (
            "Qwen/Qwen3-ASR-0.6B (0.6B)",
            [EVAL_ROOT / "ko_sota_baselines" / "ko_qwen_sensevoice" / "qwen3_asr_0_6b" / "v4_full_suite_report.json"],
        ),
        (
            "openai/whisper-large-v3 (1.55B)",
            [EVAL_ROOT / "whisper_large_v3_local" / "v4_full_suite_report.json"],
        ),
        (
            "openai/whisper-large-v3-turbo (809M)",
            [
                EVAL_ROOT / "ko_sota_baselines" / "ko_cohere_whisper" / "whisper_large_v3_turbo" / "v4_full_suite_report.json",
                EVAL_ROOT / "whisper_large_v3_turbo_local" / "v4_full_suite_report.json",
            ],
        ),
        (
            "ghost613/whisper-large-v3-turbo-korean (809M)",
            [EVAL_ROOT / "ko_sota_baselines" / "ko_cohere_whisper" / "ghost613_whisper_v3_turbo_ko" / "v4_full_suite_report.json"],
        ),
        (
            "seastar105/whisper-medium-ko-zeroth (769M)",
            [EVAL_ROOT / "ko_sota_baselines" / "ko_cohere_whisper" / "seastar105_whisper_medium_ko" / "v4_full_suite_report.json"],
        ),
        (
            "FunAudioLLM/SenseVoiceSmall (234M)",
            [
                EVAL_ROOT / "ko_sota_baselines" / "ko_qwen_sensevoice" / "sensevoice_small" / "v4_full_suite_report.json",
                EVAL_ROOT / "sensevoice_small_local" / "v4_full_suite_report.json",
            ],
        ),
    ]

    ablation_specs = [
        ("Ablation: M0 (no script anchor)", [
            EVAL_ROOT / "phase3_ablations" / "m0_no_script_anchor_fleurs_ls" / "v4_full_suite_report.json",
            EVAL_ROOT / "phase3_ablations" / "m0_full_ko" / "v4_full_suite_report.json",
        ]),
        ("Ablation: A5 (Matched-SFT 800 steps)", [EVAL_ROOT / "phase3_ablations" / "A5" / "v4_full_suite_report.json"]),
        ("Ablation: V4_matched (1.0ep S1 + 0.5ep S2)", [EVAL_ROOT / "phase3_ablations" / "V4_matched" / "v4_full_suite_report.json"]),
        ("Ablation: A0 (SFT-Fixed, no KD/anchor)", [EVAL_ROOT / "phase3_ablations" / "A0" / "v4_full_suite_report.json"]),
        ("Ablation: A1 (unmasked BN train)", [EVAL_ROOT / "phase3_ablations" / "A1" / "v4_full_suite_report.json"]),
        ("Ablation: A2 (no online 2.0B KD)", [EVAL_ROOT / "phase3_ablations" / "A2" / "v4_full_suite_report.json"]),
        ("Ablation: A3 (no LLRD / tied-emb wd)", [EVAL_ROOT / "phase3_ablations" / "A3" / "v4_full_suite_report.json"]),
        ("Ablation: A4 (no 50/30/20 prompt routing)", [EVAL_ROOT / "phase3_ablations" / "A4" / "v4_full_suite_report.json"]),
    ]

    rows = []
    for label, paths in models_spec + ablation_specs:
        merged = merge_eval_reports(*paths)
        if merged:
            rows.append(extract_row(label, merged))

    out_p = EVAL_ROOT / "v4_master_verified_tables.json"
    out_p.write_text(json.dumps({"rows": rows}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Wrote {len(rows)} model/ablation rows -> {out_p}")
    hdr = f"{'Model':44s} | {'TU16k':>6s} | {'HiKE':>6s} | {'SVQ65':>6s} | {'KsCln':>6s} | {'KsOth':>6s} | {'G6BCER':>6s} | {'G6BRem':>6s} | {'G5B240':>6s} | {'Sil':>4s}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        def f(k: str) -> str:
            v = r.get(k)
            return "  —   " if v is None else f"{v:6.2f}" if isinstance(v, float) else f"{str(v):>6s}"
        sil_s = " — " if r["sil_290"] is None else f"{r['sil_290']:>3d}"
        print(
            f"{r['model']:44s} | {f('tu_16k_kocer')} | {f('hike_cer')} | {f('svq6520_cer')} | "
            f"{f('kspon_clean_kocer')} | {f('kspon_other_kocer')} | {f('g6b_clean_cer')} | "
            f"{f('g6b_filler_rem')} | {f('g5b_unseen240_recall')} | {sil_s:>4s}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
