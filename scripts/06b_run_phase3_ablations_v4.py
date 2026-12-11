#!/usr/bin/env python3
"""
06b_run_phase3_ablations_v4.py — Cleanly Controlled Matched-Data/Update Leave-One-Out
Ablation Orchestrator for KoASR-Nano-450M V4 (Phase 3).

Executes any Phase 3 ablation (`V4_matched`, `A0`, `A1`, `A2`, `A3`, `A4`, `A5`, `M0`,
or `masked_bn_matched`) on the IDENTICAL V4 relabeled + longform + personal-names corpus,
identical RNG seed (42), and identical matched optimizer-update schedule:
  - `V4_matched`, `A0`, `A1`, `A2`, `A3`, `A4`, `masked_bn_matched`:
      1) Stage 1 Foundation (`1.0` matched epoch, dedicated `1.0 ep` WSD schedule)
      2) Stage 2 Anchored Annealing (`0.5` matched epoch, `L19..23` + decoder, `base_kl_beta=0.15`)
      3) Phase 4 Evaluation (`esb` LibriSpeech clean/other + `korean_core` + `fleurs_6lang`
         + `custom_gates` + optional local `ksponspeech` & `gate6b_kspon_disfluency`)
  - `A5`:
      Runs `05_train_s3_grpo_v4.py --mode matched_sft` initialized from the exact V4 Stage 2
      checkpoint on the identical Stage 3 curated pool & step count as V4 Stage 3 True GRPO.
  - `M0`:
      Zero-retrain merge ablation (`06_merge_and_stage4_align_v4.py --mode merge --ablation-m0-no-script-anchor`)
      setting `en_extra=0` ONLY while keeping identical Dev-selected `enc_weights` and `dec_weights`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List

V4_DIR = Path("/data/koasr_vnext/v4")
SCRIPTS_DIR = V4_DIR / "scripts"
MAN_DIR = V4_DIR / "manifests"
RUNS_DIR = V4_DIR / "runs" / "phase3_ablations"
EVAL_DIR = V4_DIR / "eval_results" / "phase3_ablations"


def run_cmd(cmd: List[str], env: dict | None = None) -> None:
    print(f"[Phase3 Run] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, env=env, check=True)


def run_matched_s1_s2_ablation(
    job_name: str,
    ablation_flag: str,
    bn_mode: str,
    python_bin: str,
    audio_root: str,
    skip_eval: bool = False,
) -> dict:
    t0 = time.time()
    job_root = RUNS_DIR / job_name
    s1_out = job_root / "s1_1p0ep"
    s2_out = job_root / "s2_0p5ep"
    eval_out = EVAL_DIR / job_name

    train_manifests = [
        str(MAN_DIR / "v4_train_relabeled.jsonl"),
        str(MAN_DIR / "v4_longform_bgm_concat.jsonl"),
    ]
    dev_manifest = str(MAN_DIR / "v4_dev_pool.jsonl")
    synth_manifest = str(V4_DIR / "audio_extra" / "names_tts_5500" / "v4_synth_personal_names_5500.jsonl")
    musan_dir = str(V4_DIR / "openslr_commercial_safe" / "musan")
    rir_dir = str(V4_DIR / "openslr_commercial_safe" / "rirs")

    s1_final = s1_out / "final"
    if not (s1_final / "config.json").exists():
        cmd_s1 = [
            python_bin, "-u", str(SCRIPTS_DIR / "04_train_s1_s2_v4.py"),
            "--stage", "foundation",
            "--ablation", ablation_flag,
            "--bn-mode", bn_mode,
            "--lr-schedule", "wsd",
            "--manifests", *train_manifests,
            "--dev-manifests", dev_manifest,
            "--synth-manifest", synth_manifest,
            "--audio-root", audio_root,
            "--musan-dir", musan_dir,
            "--rir-dir", rir_dir,
            "--out-dir", str(s1_out),
            "--matched-budget-epochs", "1.0",
            "--eval-every-epochs", "1.0",
            "--min-epochs-early-stop", "10.0",  # disable early stop so update counts match 100%
            "--grad-ckpt",
            "--seed", "42",
            "--resume",
        ]
        run_cmd(cmd_s1)

    s2_final = s2_out / "final"
    if not (s2_final / "config.json").exists():
        base_kl = "0.0" if ablation_flag == "A0" else "0.15"
        kd_alpha = "0.0" if ablation_flag in ("A0", "A2") else "0.35"
        proj_beta = "0.0" if ablation_flag in ("A0", "A2") else "0.10"
        cmd_s2 = [
            python_bin, "-u", str(SCRIPTS_DIR / "04_train_s1_s2_v4.py"),
            "--stage", "anneal",
            "--ablation", ablation_flag,
            "--bn-mode", bn_mode,
            "--lr-schedule", "wsd",
            "--init-model", str(s1_final),
            "--manifests", *train_manifests,
            "--dev-manifests", dev_manifest,
            "--synth-manifest", synth_manifest,
            "--audio-root", audio_root,
            "--musan-dir", musan_dir,
            "--rir-dir", rir_dir,
            "--out-dir", str(s2_out),
            "--matched-budget-epochs", "0.5",
            "--eval-every-epochs", "0.5",
            "--min-epochs-early-stop", "10.0",
            "--unfreeze-top-enc", "5",
            "--encoder-lr", "5e-6",
            "--decoder-lr", "1.2e-5",
            "--kd-alpha", kd_alpha,
            "--proj-beta", proj_beta,
            "--base-kl-beta", base_kl,
            "--grad-ckpt",
            "--seed", "42",
            "--resume",
        ]
        run_cmd(cmd_s2)

    if not skip_eval:
        suites = ["esb", "korean_core", "fleurs_6lang", "custom_gates"]
        kspon_zip = Path("/data/aihub/123/10.한국어음성/KsponSpeech_eval.zip")
        if kspon_zip.exists():
            suites.extend(["ksponspeech", "gate6b_kspon_disfluency"])
        cmd_ev = [
            python_bin, "-u", str(SCRIPTS_DIR / "07_eval_v4_full_suite.py"),
            "--suite", ",".join(suites),
            "--engine", "cohere",
            "--model-id", str(s2_final),
            "--esb-datasets", "librispeech",
            "--audio-root", audio_root or "/data/koasr_vnext",
            "--batch-size", "24",
            "--out-dir", str(eval_out),
        ]
        run_cmd(cmd_ev)

    return {
        "job": job_name,
        "s1_final": str(s1_final),
        "s2_final": str(s2_final),
        "eval_out": str(eval_out),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--job",
        required=True,
        choices=("V4_matched", "A0", "A1", "A2", "A3", "A4", "masked_bn_matched", "A5", "M0"),
    )
    ap.add_argument("--python-bin", default=sys.executable)
    ap.add_argument("--audio-root", default="/data/koasr_vnext")
    ap.add_argument("--v4-s2-ckpt", default=str(V4_DIR / "runs" / "v4_s2_anneal" / "final"))
    ap.add_argument("--s3-steps", type=int, default=1000)
    ap.add_argument("--merge-ckpts", nargs="*", default=[])
    ap.add_argument("--enc-weights", nargs="*", type=float, default=[])
    ap.add_argument("--dec-weights", nargs="*", type=float, default=[])
    ap.add_argument("--cjk-extra-base", type=float, default=0.25)
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    job_map = {
        "V4_matched": ("none", "eval_lock"),
        "A0": ("A0", "eval_lock"),
        "A1": ("A1", "unmasked_train"),
        "A2": ("A2", "eval_lock"),
        "A3": ("A3", "eval_lock"),
        "A4": ("A4", "eval_lock"),
        "masked_bn_matched": ("none", "masked_bn"),
    }

    if args.job in job_map:
        abl, bnm = job_map[args.job]
        res = run_matched_s1_s2_ablation(
            job_name=args.job,
            ablation_flag=abl,
            bn_mode=bnm,
            python_bin=args.python_bin,
            audio_root=args.audio_root,
            skip_eval=args.skip_eval,
        )
        print(json.dumps(res, indent=2), flush=True)
        return 0

    if args.job == "A5":
        a5_out = RUNS_DIR / "A5_s3_matched_sft"
        eval_out = EVAL_DIR / "A5"
        cmd_a5 = [
            args.python_bin, "-u", str(SCRIPTS_DIR / "05_train_s3_grpo_v4.py"),
            "--mode", "matched_sft",
            "--init-model", args.v4_s2_ckpt,
            "--manifests",
            str(MAN_DIR / "v4_train_relabeled.jsonl"),
            str(MAN_DIR / "v4_longform_bgm_concat.jsonl"),
            "--synth-manifest",
            str(V4_DIR / "audio_extra" / "names_tts_5500" / "v4_synth_personal_names_5500.jsonl"),
            "--musan-dir", str(V4_DIR / "openslr_commercial_safe" / "musan"),
            "--audio-root", args.audio_root,
            "--steps", str(args.s3_steps),
            "--out-dir", str(a5_out),
            "--seed", "42",
            "--resume",
        ]
        run_cmd(cmd_a5)
        if not args.skip_eval:
            suites = ["esb", "korean_core", "fleurs_6lang", "custom_gates"]
            if Path("/data/aihub/123/10.한국어음성/KsponSpeech_eval.zip").exists():
                suites.extend(["ksponspeech", "gate6b_kspon_disfluency"])
            run_cmd([
                args.python_bin, "-u", str(SCRIPTS_DIR / "07_eval_v4_full_suite.py"),
                "--suite", ",".join(suites),
                "--engine", "cohere",
                "--model-id", str(a5_out / "final"),
                "--esb-datasets", "librispeech",
                "--audio-root", args.audio_root,
                "--batch-size", "24",
                "--out-dir", str(eval_out),
            ])
        return 0

    if args.job == "M0":
        assert args.merge_ckpts and args.enc_weights and args.dec_weights, "M0 requires --merge-ckpts, --enc-weights, --dec-weights!"
        m0_out = RUNS_DIR / "M0_no_script_anchor"
        eval_out = EVAL_DIR / "M0"
        run_cmd([
            args.python_bin, "-u", str(SCRIPTS_DIR / "06_merge_and_stage4_align_v4.py"),
            "merge",
            "--ckpts", *args.merge_ckpts,
            "--enc-weights", *[str(x) for x in args.enc_weights],
            "--dec-weights", *[str(x) for x in args.dec_weights],
            "--en-embed-extra-base", "0.0",
            "--cjk-embed-extra-base", str(args.cjk_extra_base),
            "--ablation-m0-no-script-anchor",
            "--out-dir", str(m0_out),
        ])
        if not args.skip_eval:
            suites = ["esb", "korean_core", "fleurs_6lang", "custom_gates"]
            if Path("/data/aihub/123/10.한국어음성/KsponSpeech_eval.zip").exists():
                suites.extend(["ksponspeech", "gate6b_kspon_disfluency"])
            run_cmd([
                args.python_bin, "-u", str(SCRIPTS_DIR / "07_eval_v4_full_suite.py"),
                "--suite", ",".join(suites),
                "--engine", "cohere",
                "--model-id", str(m0_out),
                "--esb-datasets", "librispeech",
                "--audio-root", args.audio_root,
                "--batch-size", "24",
                "--out-dir", str(eval_out),
            ])
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
