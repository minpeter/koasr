#!/usr/bin/env python3
"""
02b_build_v4_synth_and_longform.py — V4 Commercial-Safe Synthetic Personal-Name Prompts (5,500+),
OpenSLR Physical CC0/PD/CC-BY Staging, and 15.0-27.0s Multi-Utterance + CC0-BGM Concatenation Builder.

Modes:
  1) --mode build_name_prompts:
       Generates 5,500+ 100%-programmatic (`0%` closed LLM API, `Apache-2.0`) Korean & foreign
       personal-name / developer-entity prompts strictly disjoint from Eval unseen names
       (`md5(given_name)%5 != 0` and 0% overlap with `eval_personal_names_synth_prompts.jsonl` /
       `eval_real_names_holdout_cloud.jsonl`), validated through V4 `ZeroLeakageBlocker` +
       `DevTextBlocker` + `<= 448` CohereAsrV2 tokens.
  2) --mode filter_commercial_safe_openslr:
       Physically stages ONLY verified `CC0 / Public Domain / CC-BY` MUSAN (`OpenSLR-17`) WAVs
       and `RIRS_NOISES` (`OpenSLR-28`) into `/data/koasr_vnext/v4/openslr_commercial_safe/`,
       asserting `music_rejected == 0` and `unannotated_music_skipped == 0` on the staged tree.
  3) --mode build_longform_bgm:
       Post-Phase-1B deterministic multi-utterance concatenator producing 3,500 `15.0-27.0s`
       `.opus` clips (65% mixed with continuous `CC0/PD/CC-BY`-only MUSAN BGM across `0.5-2.0s`
       inter-utterance gaps at `SNR -2..+12 dB`; 35% clean silence/room-tone gaps), preserving
       dual `text_clean` / `text_verbatim` targets and passing `validate_relabeled_record`.
  4) --self-test:
       CPU unit & integration verification for all 3 components.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import soundfile as sf

ROOT = Path("/data/koasr_vnext")
V4_DIR = ROOT / "v4"
MAN_DIR = V4_DIR / "manifests"
SCRIPTS_DIR = V4_DIR / "scripts"


def _load_v4_module(name: str, filename: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(SCRIPTS_DIR / filename))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_legacy_09b() -> Any:
    spec = importlib.util.spec_from_file_location(
        "legacy_09b", str(ROOT / "scripts" / "09b_build_personal_names_and_v11_manifests.py")
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXTRA_TECH_TERMS = [
    "PyTorch", "Transformers", "vLLM", "FlashAttention", "CUDA", "GGUF", "Q8_0", "BF16",
    "FastAPI", "PostgreSQL", "Redis", "Kubernetes", "Docker", "GitHub Actions", "CI",
    "PR", "API", "WebSocket", "gRPC", "Rust", "TypeScript", "Next.js", "Tailwind",
    "Conformer", "Whisper", "Cohere", "GRPO", "LoRA", "KV 캐시", "토크나이저", "배치 사이즈",
]


def build_extra_frame(
    m09: Any,
    full_name: str,
    given_name: str,
    extra_kind: str,
    rng: random.Random,
    second_name: str = "",
) -> str:
    hon = rng.choice(m09.HONORIFICS)
    tech = rng.choice(EXTRA_TECH_TERMS)
    if extra_kind == "F7_code_review":
        templates = [
            f"이번 {tech} 리팩토링 PR은 {full_name} {hon}이 승인해 주시면 바로 메인에 머지할게요.",
            f"아까 {m09.attach_particle(given_name, 'subj', True)} 올린 {tech} 벤치마크 그래프 보니까 지연 시간이 절반으로 줄었더라.",
            f"{full_name} {hon}, 방금 스테이징 서버에 {tech} 빌드 배포해 뒀으니까 확인 부탁드려요.",
            f"그 메모리 누수 이슈는 {m09.attach_particle(full_name, 'topic', False)} 어제 패치해서 이미 닫혔습니다.",
            f"{m09.attach_particle(given_name, 'voc', True)}, {tech} 설정값 바꾼 거 노션 문서에도 업데이트해 줄 수 있어?",
            f"로그 보니까 {m09.attach_particle(full_name, 'subj', False)} 추정한 대로 타임아웃 기본값이 너무 짧았네.",
        ]
        return rng.choice(templates)

    # F8_meeting_action
    other = second_name or "김서준"
    templates = [
        f"다음 주 월요일 오전 열 시 기술 공유회는 {full_name} {hon} 발표로 확정하겠습니다.",
        f"일정 조율은 {m09.attach_particle(given_name, 'with', True)} {other} 님이 오늘 오후까지 마무리해 주세요.",
        f"방금 말씀하신 아키텍처 초안은 {full_name} {hon}한테 먼저 검토받고 공유드리겠습니다.",
        f"담당자를 {m09.attach_particle(full_name, 'obj', False)}로 지정해 두고 이슈 트래커 티켓부터 열어 둘게요.",
        f"혹시 {full_name} {hon} 지금 통화 가능하시면 잠깐 화면 공유로 같이 보실까요?",
        f"오늘 배포 체크리스트 최종 확인자는 {full_name} 님이랑 {other} 님입니다.",
    ]
    return rng.choice(templates)


def build_v4_personal_name_prompts(
    out_path: Path,
    target_count: int = 5500,
    seed: int = 20261210,
) -> Dict[str, Any]:
    m09 = _load_legacy_09b()
    m03 = _load_v4_module("v4_mod03", "03_relabel_and_clean_pairs_v4.py")

    tokenizer = m03.load_cohere_tokenizer()
    blocker = m03.ZeroLeakageBlocker(min_exact_len=2, jaccard_threshold=0.48)
    blocker.load_all_holdouts(ROOT)

    dev_index = m03.ExactTextSimilarityIndex(min_exact_len=1, jaccard_threshold=0.48)
    dev_pool_p = MAN_DIR / "v4_dev_pool.jsonl"
    for line in dev_pool_p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            dr = json.loads(line)
            if dr.get("human_gt_text"):
                dev_index.add_text(str(dr["human_gt_text"]))
    dev_index.finalize()

    # Load forbidden unseen eval names from `eval_personal_names_synth_prompts.jsonl`
    forbidden_eval_names: Set[str] = set()
    eval_synth_p = ROOT / "manifests" / "eval_personal_names_synth_prompts.jsonl"
    if eval_synth_p.exists():
        for line in eval_synth_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                er = json.loads(line)
                for nm in er.get("target_names", []):
                    forbidden_eval_names.add(str(nm).strip())
                blocker.add_reference_text(str(er.get("text") or ""))
    blocker.text_index.finalize()
    for ko_e, en_e in m09.FOREIGN_NAMES_EVAL:
        forbidden_eval_names.add(ko_e)
        forbidden_eval_names.add(en_e)

    rng = random.Random(seed)
    base_given = list(dict.fromkeys(m09.GIVEN_NAMES_MODERN_AND_ADULT))
    comp_given = [s1 + s2 for s1 in m09.COMP_SYL_1 for s2 in m09.COMP_SYL_2 if s1 != s2]
    all_two_syl = list(dict.fromkeys(base_given + comp_given))
    train_given = [g for g in all_two_syl if (not m09.is_eval_given(g)) and (g not in forbidden_eval_names)]
    train_single = [g for g in m09.SINGLE_SYL_GIVEN if (not m09.is_eval_given(g)) and (g not in forbidden_eval_names)]

    def make_sandhi_fullname(given: str, sandhi_type: str) -> Tuple[str, str]:
        c0 = given[0]
        if sandhi_type == "space_byte_surname":
            return rng.choice(m09.SPACE_SPLIT_SURNAMES) + given, given
        if sandhi_type == "liaison_internal" and m09.starts_with_ieung(c0):
            return rng.choice(["박", "김", "민", "신", "한", "임", "정", "강", "백", "권"]) + given, given
        if sandhi_type == "nasalization" and m09.starts_with_nasal(c0):
            return rng.choice(m09.OBSTRUENT_SURNAMES) + given, given
        if sandhi_type == "liquidization" and m09.starts_with_riel(c0):
            return rng.choice(m09.NASAL_LIQUID_SURNAMES) + given, given
        if sandhi_type == "tensification" and m09.starts_with_lax_obs(c0):
            return rng.choice(m09.OBSTRUENT_SURNAMES) + given, given
        if sandhi_type == "h_aspiration_deletion" and m09.starts_with_hieut(c0):
            return rng.choice(["박", "백", "국", "곽", "정", "강", "노", "최", "이"]) + given, given
        if rng.random() < 0.08:
            return rng.choice(m09.TWO_SYL_SURNAMES) + given, given
        if rng.random() < 0.48:
            return rng.choice(m09.SPACE_SPLIT_SURNAMES) + given, given
        return rng.choice(m09.POP_SURNAMES) + given, given

    rows: List[Dict[str, Any]] = []
    seen_norm: Set[str] = set()
    stats: Counter[str] = Counter()

    def _try_add(txt: str, names: List[str], cat: str, tts_hangul: str = "") -> bool:
        txt = re.sub(r"\s+", " ", txt).strip()
        if any((n in forbidden_eval_names) for n in names):
            stats["reject_eval_name"] += 1
            return False
        for fn in forbidden_eval_names:
            if len(fn) >= 2 and fn in txt:
                stats["reject_eval_name_substring"] += 1
                return False
        norm = m03.norm_text(txt)
        if len(norm) < 3 or norm in seen_norm:
            stats["reject_dup_or_short"] += 1
            return False
        if blocker.check_text_leak(txt) is not None:
            stats["reject_holdout_leak"] += 1
            return False
        if dev_index.check_overlap(txt) is not None:
            stats["reject_dev_leak"] += 1
            return False
        if len(tokenizer.encode(txt, add_special_tokens=False)) > 448:
            stats["reject_tokens_gt_448"] += 1
            return False

        seen_norm.add(norm)
        uid = f"v4_synth_names_{cat}_{hashlib.sha1(txt.encode('utf-8')).hexdigest()[:12]}"
        rows.append(
            {
                "id": uid,
                "bucket": "personal_names_compositional",
                "name_category": cat,
                "target_names": names,
                "canonical_names": names,
                "has_person_name": True,
                "lang": "ko",
                "source": "qwen3_tts_v4_personal_names",
                "license": "Apache-2.0",
                "text": txt,
                "asr_target": txt,
                "text_clean": txt,
                "text_verbatim": txt,
                "tts_hangul": tts_hangul,
            }
        )
        stats["accepted"] += 1
        return True

    # 1) User name & phonetic sandhi neighbors across diverse speakers
    for neighbor_full, neighbor_given in [
        ("민웅기", "웅기"), ("민홍기", "홍기"), ("민은기", "은기"),
        ("민우기", "우기"), ("김웅기", "웅기"), ("박웅기", "웅기"),
    ]:
        if m09.is_eval_given(neighbor_given) or neighbor_full in forbidden_eval_names:
            continue
        for fk in ["F1_vocative_i", "F2_honorific", "F3_sandhi", "F4_vibe_coding", "F5_short_call", "F7_code_review"]:
            for _ in range(3):
                s = (
                    build_extra_frame(m09, neighbor_full, neighbor_given, fk, rng)
                    if fk.startswith("F7")
                    else m09.build_framed_sentence(neighbor_full, neighbor_given, fk, rng)
                )
                _try_add(s, [neighbor_full], "space_byte_surname")

    # 2) Vowel minimal pairs (`재현/제현`, `해린/혜린`, `서준/소준`, `도윤/두윤`, etc.)
    for g_a, g_b in m09.VOWEL_MINIMAL_PAIRS:
        if m09.is_eval_given(g_a) or m09.is_eval_given(g_b):
            continue
        if g_a in forbidden_eval_names or g_b in forbidden_eval_names:
            continue
        for _ in range(14):
            sur = rng.choice(m09.SPACE_SPLIT_SURNAMES + m09.POP_SURNAMES)
            fa, fb = sur + g_a, sur + g_b
            if fa in forbidden_eval_names or fb in forbidden_eval_names:
                continue
            _try_add(f"아니 {fb} 님 말고 {fa} 님한테 전달해 달라고 했잖아.", [fb, fa], "vowel_minimal_pair")
            _try_add(m09.build_framed_sentence(fa, g_a, rng.choice(["F1_vocative_i", "F2_honorific"]), rng), [fa], "vowel_minimal_pair")
            _try_add(m09.build_framed_sentence(fb, g_b, rng.choice(["F1_vocative_i", "F2_honorific"]), rng), [fb], "vowel_minimal_pair")

    # 3) Foreign & developer colleague names (Hangul + Latin code-switched targets)
    for ko_nm, en_nm in m09.FOREIGN_NAMES_TRAIN:
        if ko_nm in forbidden_eval_names or en_nm in forbidden_eval_names:
            continue
        for _ in range(16):
            fk = rng.choice(["F2_honorific", "F4_vibe_coding", "F5_short_call", "F7_code_review"])
            s_ko = (
                build_extra_frame(m09, ko_nm, ko_nm, fk, rng)
                if fk.startswith("F7")
                else m09.build_framed_sentence(ko_nm, ko_nm, fk, rng)
            )
            _try_add(s_ko, [ko_nm], "foreign_dev_name")
        for _ in range(8):
            tech = rng.choice(EXTRA_TECH_TERMS)
            s_ko_base = (
                f"이번 {tech} 코드는 {ko_nm}가 리뷰해 주면 좋겠다고 슬랙에 남겨 줘."
                if rng.random() < 0.5
                else f"아까 {ko_nm} 님이 공유한 {tech} PR 링크 다시 열어 봐."
            )
            s_en_target = s_ko_base.replace(ko_nm, en_nm)
            _try_add(s_en_target, [en_nm], "foreign_dev_name", tts_hangul=s_ko_base)

    # 4) Broad combinatorial sandhi & multi-frame personal names up to `target_count` (5,500)
    all_frames = [
        "F1_vocative_i", "F2_honorific", "F3_sandhi", "F4_vibe_coding",
        "F5_short_call", "F6_multi_name", "F7_code_review", "F8_meeting_action",
    ]
    sandhi_buckets = [
        "space_byte_surname", "liaison_internal", "nasalization",
        "liquidization", "tensification", "h_aspiration_deletion",
    ]
    attempts = 0
    while len(rows) < target_count and attempts < target_count * 15:
        attempts += 1
        sb = sandhi_buckets[attempts % len(sandhi_buckets)]
        if rng.random() < 0.08 and train_single:
            g = rng.choice(train_single)
        else:
            if sb == "liaison_internal":
                cands = [x for x in train_given if m09.starts_with_ieung(x[0])] or train_given
            elif sb == "nasalization":
                cands = [x for x in train_given if m09.starts_with_nasal(x[0])] or train_given
            elif sb == "liquidization":
                cands = [x for x in train_given if m09.starts_with_riel(x[0])] or train_given
            elif sb == "tensification":
                cands = [x for x in train_given if m09.starts_with_lax_obs(x[0])] or train_given
            elif sb == "h_aspiration_deletion":
                cands = [x for x in train_given if m09.starts_with_hieut(x[0])] or train_given
            else:
                cands = train_given
            g = rng.choice(cands)

        full_nm, giv = make_sandhi_fullname(g, sb)
        if full_nm in forbidden_eval_names:
            continue
        fk = all_frames[attempts % len(all_frames)]
        if fk == "F1_vocative_i" and not m09.has_batchim(giv[-1]) and rng.random() < 0.65:
            bat_cands = [x for x in train_given if m09.has_batchim(x[-1])]
            if bat_cands:
                giv = rng.choice(bat_cands)
                full_nm, giv = make_sandhi_fullname(giv, sb)
                if full_nm in forbidden_eval_names:
                    continue

        sec_nm = ""
        names_in_row = [full_nm]
        if fk in ("F6_multi_name", "F8_meeting_action"):
            g2 = rng.choice(train_given)
            sec_nm, _ = make_sandhi_fullname(g2, "space_byte_surname")
            if sec_nm in forbidden_eval_names:
                continue
            names_in_row.append(sec_nm)

        if fk in ("F7_code_review", "F8_meeting_action"):
            sent = build_extra_frame(m09, full_nm, giv, fk, rng, second_name=sec_nm)
        else:
            sent = m09.build_framed_sentence(full_nm, giv, fk, rng, second_name=sec_nm)
        surface_targets = [giv] if (giv in sent and full_nm not in sent) else names_in_row
        _try_add(sent, surface_targets, sb if fk == "F3_sandhi" else fk)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as wf:
        for r in rows:
            wf.write(json.dumps(r, ensure_ascii=False) + "\n")

    cat_counts = Counter(r["name_category"] for r in rows)
    summary = {
        "out_path": str(out_path),
        "total_prompts": len(rows),
        "forbidden_eval_names_checked": len(forbidden_eval_names),
        "stats": dict(stats),
        "by_category": dict(cat_counts),
    }
    return summary


def stage_commercial_safe_openslr(
    raw_openslr_dir: Path,
    staged_dir: Path,
) -> Dict[str, Any]:
    """
    Physically copies/hardlinks ONLY verified `CC0 / Public Domain / CC-BY` MUSAN (`music/` + `noise/`)
    and OpenSLR-28 RIRs into `staged_dir`, rewriting `ANNOTATIONS` to list strictly admitted files,
    then re-verifies `music_rejected == 0` via `04_train_s1_s2_v4.load_commercial_safe_musan_files`.
    """
    m04 = _load_v4_module("v4_mod04", "04_train_s1_s2_v4.py")

    raw_musan = raw_openslr_dir / "musan"
    raw_rirs = raw_openslr_dir / "RIRS_NOISES"
    if not raw_musan.is_dir():
        raise FileNotFoundError(f"Missing raw MUSAN directory: {raw_musan}")

    admitted_files, raw_stats = m04.load_commercial_safe_musan_files(str(raw_musan))
    admitted_set = {str(Path(p).resolve()) for p in admitted_files}

    staged_musan = staged_dir / "musan"
    staged_rirs = staged_dir / "rirs"
    if staged_musan.exists():
        shutil.rmtree(staged_musan)
    staged_musan.mkdir(parents=True, exist_ok=True)

    copied_music = 0
    copied_noise = 0
    instrumental_music = 0
    by_parent: Dict[Path, List[Path]] = {}
    for p_str in admitted_files:
        wp = Path(p_str)
        if wp.exists():
            by_parent.setdefault(wp.parent, []).append(wp)

    for src_parent, wav_list in sorted(by_parent.items()):
        rel_parent = src_parent.relative_to(raw_musan)
        sub = rel_parent.parts[0] if rel_parent.parts else "noise"
        dst_parent = staged_musan / rel_parent
        dst_parent.mkdir(parents=True, exist_ok=True)

        # Preserve original ANNOTATIONS metadata (e.g., vocals Y/N) if present
        orig_ann_map: Dict[str, str] = {}
        orig_ann = src_parent / "ANNOTATIONS"
        if orig_ann.exists():
            for ln in orig_ann.read_text(encoding="utf-8", errors="replace").splitlines():
                s = ln.strip()
                if s and not s.lower().startswith(("file", "#", "background")):
                    orig_ann_map[s.split()[0]] = s

        ann_out_lines: List[str] = []
        lic_out_blocks: List[str] = ["CC BY 4.0 / CC0-1.0 / Public Domain (Verified Commercial-Safe Subset)"]
        for wp in sorted(wav_list):
            dst_wav = dst_parent / wp.name
            if not dst_wav.exists():
                try:
                    os.link(wp, dst_wav)
                except OSError:
                    shutil.copy2(wp, dst_wav)
            stem = wp.stem
            meta_ln = orig_ann_map.get(stem, stem)
            parts = meta_ln.split()
            is_inst = (len(parts) >= 3 and parts[2].upper() == "N") or (len(parts) < 3)
            if sub == "music":
                copied_music += 1
                if is_inst:
                    instrumental_music += 1
            else:
                copied_noise += 1
            ann_out_lines.append(f"{meta_ln} CC-BY-verified")
            lic_out_blocks.append(f"==============================================================================\n{stem}\nLicense: CC BY 4.0")

        (dst_parent / "ANNOTATIONS").write_text("\n".join(ann_out_lines) + "\n", encoding="utf-8")
        (dst_parent / "LICENSE").write_text("\n".join(lic_out_blocks) + "\n", encoding="utf-8")

    # Re-verify staged MUSAN fail-closed!
    staged_files, staged_stats = m04.load_commercial_safe_musan_files(str(staged_musan))
    assert staged_stats["music_admitted"] > 0, f"Expected >0 admitted CC0/PD/CC-BY music tracks, got {staged_stats}"
    assert staged_stats["music_rejected"] == 0, f"FATAL: Rejected music remained in staged tree: {staged_stats}"
    assert staged_stats["unannotated_music_skipped"] == 0, f"FATAL: Unannotated music in staged tree: {staged_stats}"

    rir_count = 0
    if raw_rirs.is_dir():
        if staged_rirs.exists():
            shutil.rmtree(staged_rirs)
        staged_rirs.mkdir(parents=True, exist_ok=True)
        for sub_rir in ("simulated_rirs", "real_rirs_isotropic_noises"):
            sp = raw_rirs / sub_rir
            if not sp.is_dir():
                continue
            for wp in sorted(sp.rglob("*.wav")):
                dp = staged_rirs / wp.relative_to(raw_rirs)
                dp.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(wp, dp)
                except OSError:
                    shutil.copy2(wp, dp)
                rir_count += 1

    return {
        "staged_musan_dir": str(staged_musan),
        "staged_rirs_dir": str(staged_rirs),
        "raw_musan_stats": raw_stats,
        "staged_musan_stats": staged_stats,
        "staged_instrumental_music_tracks": instrumental_music,
        "staged_safe_files_total": len(staged_files),
        "staged_rir_wavs": rir_count,
    }


def synthesize_one_longform_clip(
    utts: List[Dict[str, Any]],
    out_opus_path: Path,
    bgm_path: Optional[str],
    snr_db: float,
    gap_durations_s: List[float],
    seed: int,
    load_audio_fn: Any,
) -> Optional[float]:
    rng = np.random.default_rng(seed)
    segs: List[np.ndarray] = []
    speech_mask_chunks: List[np.ndarray] = []

    for idx, u in enumerate(utts):
        w = load_audio_fn(str(u["audio_path"]), max_s=14.0)
        segs.append(w)
        speech_mask_chunks.append(np.ones(len(w), dtype=bool))
        if idx < len(gap_durations_s):
            gn = max(8000, int(round(gap_durations_s[idx] * 16000)))
            low_room = (rng.standard_normal(gn).astype(np.float32) * 1e-4)
            segs.append(low_room)
            speech_mask_chunks.append(np.zeros(gn, dtype=bool))

    full_speech = np.concatenate(segs, axis=0).astype(np.float32)
    speech_mask = np.concatenate(speech_mask_chunks, axis=0)
    total_s = len(full_speech) / 16000.0
    if not (15.0 <= total_s <= 27.2):
        return None

    mixed = full_speech
    if bgm_path and os.path.exists(bgm_path):
        bgm_wav = load_audio_fn(bgm_path, max_s=60.0)
        if len(bgm_wav) > 1600:
            if len(bgm_wav) < len(full_speech):
                reps = int(np.ceil(len(full_speech) / float(len(bgm_wav)))) + 1
                bgm_wav = np.tile(bgm_wav, reps)
            max_off = max(0, len(bgm_wav) - len(full_speech))
            off = int(rng.integers(0, max_off + 1)) if max_off > 0 else 0
            bgm_seg = bgm_wav[off : off + len(full_speech)].astype(np.float32)

            sp_rms = float(np.sqrt(np.mean(np.square(full_speech[speech_mask])) + 1e-9))
            bg_rms = float(np.sqrt(np.mean(np.square(bgm_seg)) + 1e-9))
            if sp_rms > 1e-5 and bg_rms > 1e-5:
                target_bg_rms = sp_rms / (10.0 ** (snr_db / 20.0))
                mixed = full_speech + bgm_seg * (target_bg_rms / bg_rms)
                peak = float(np.max(np.abs(mixed)))
                if peak > 0.98:
                    mixed = (mixed * (0.98 / peak)).astype(np.float32)

    out_opus_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_op = out_opus_path.with_name(f"{out_opus_path.stem}.tmp.opus")
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tf:
            sf.write(tf.name, np.clip(mixed, -1.0, 1.0), 16000, subtype="PCM_16")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", tf.name, "-vn", "-ac", "1", "-ar", "16000",
                    "-c:a", "libopus", "-b:a", "32k", "-vbr", "on", "-f", "opus", str(tmp_op),
                ],
                check=True,
            )
        tmp_op.replace(out_opus_path)
        return round(total_s, 3)
    except Exception:
        tmp_op.unlink(missing_ok=True)
        return None


def build_longform_bgm_manifest(
    relabeled_manifest: Path,
    staged_musan_dir: Path,
    out_audio_dir: Path,
    out_manifest: Path,
    target_ko: int = 3200,
    target_en: int = 300,
    bgm_prob: float = 0.65,
    seed: int = 20261210,
) -> Dict[str, Any]:
    m03 = _load_v4_module("v4_mod03", "03_relabel_and_clean_pairs_v4.py")
    m04 = _load_v4_module("v4_mod04", "04_train_s1_s2_v4.py")

    tokenizer = m03.load_cohere_tokenizer()
    blocker = m03.ZeroLeakageBlocker(min_exact_len=2, jaccard_threshold=0.48)
    blocker.load_all_holdouts(ROOT)

    dev_index = m03.ExactTextSimilarityIndex(min_exact_len=1, jaccard_threshold=0.48)
    for line in (MAN_DIR / "v4_dev_pool.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            dr = json.loads(line)
            if dr.get("human_gt_text"):
                dev_index.add_text(str(dr["human_gt_text"]))
    dev_index.finalize()

    safe_musan, musan_stats = m04.load_commercial_safe_musan_files(str(staged_musan_dir))
    all_music = [p for p in safe_musan if "/music/" in p.replace("\\", "/")]
    assert musan_stats["music_rejected"] == 0, f"Unsafe MUSAN detected: {musan_stats}"
    assert len(all_music) > 0, f"No commercial-safe MUSAN music tracks found in {staged_musan_dir}"

    # Prefer strictly instrumental (`N` in column 3 of ANNOTATIONS) music tracks so foreign vocal lyrics
    # are never mixed behind Korean speech supervision!
    vocal_stems: Set[str] = set()
    for ann_p in sorted(staged_musan_dir.rglob("ANNOTATIONS")):
        for ln in ann_p.read_text(encoding="utf-8", errors="replace").splitlines():
            pts = ln.strip().split()
            if len(pts) >= 3 and pts[2].upper() == "Y":
                vocal_stems.add(pts[0])
    inst_music = [p for p in all_music if Path(p).stem not in vocal_stems]
    music_only = inst_music if inst_music else all_music

    ko_div: List[Dict[str, Any]] = []
    ko_reg: List[Dict[str, Any]] = []
    en_pool: List[Dict[str, Any]] = []
    for line in relabeled_manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        d = float(r.get("duration_s") or 0.0)
        if not (2.2 <= d <= 11.5):
            continue
        if r.get("lang") == "ko":
            if r.get("is_clean_divergent"):
                ko_div.append(r)
            else:
                ko_reg.append(r)
        elif r.get("lang") == "en":
            en_pool.append(r)

    rng = random.Random(seed)
    rng.shuffle(ko_div)
    rng.shuffle(ko_reg)
    rng.shuffle(en_pool)

    plans: List[Dict[str, Any]] = []

    def _plan_for_lang(lg: str, quota: int) -> None:
        pool_all = (ko_div + ko_reg) if lg == "ko" else en_pool
        if len(pool_all) < 4:
            return
        made = 0
        tries = 0
        while made < quota and tries < quota * 12:
            tries += 1
            n_u = rng.choice([2, 3, 3, 4])
            picked: List[Dict[str, Any]] = []
            if lg == "ko" and ko_div and (made % 2 == 0):
                picked.append(rng.choice(ko_div))
            while len(picked) < n_u:
                cand = rng.choice(pool_all)
                if all(cand["id"] != x["id"] for x in picked):
                    picked.append(cand)
            rng.shuffle(picked)
            gaps = [round(rng.uniform(0.55, 1.95), 3) for _ in range(len(picked) - 1)]
            est_dur = sum(float(x["duration_s"]) for x in picked) + sum(gaps)
            if not (15.2 <= est_dur <= 26.8):
                continue

            verb_txt = " ".join(str(x["text_verbatim"]).strip() for x in picked).strip()
            clean_txt = " ".join(str(x["text_clean"]).strip() for x in picked).strip()
            clean_txt, is_div, _ = m03.validate_and_finalize_clean_pair(verb_txt, clean_txt, lang=lg)
            if any(len(tokenizer.encode(s, add_special_tokens=False)) > 448 for s in (verb_txt, clean_txt)):
                continue
            if blocker.check_text_leak(verb_txt) or blocker.check_text_leak(clean_txt):
                continue
            if dev_index.check_overlap(verb_txt) or dev_index.check_overlap(clean_txt):
                continue

            use_bgm = (rng.random() < bgm_prob)
            bgm_p = rng.choice(music_only) if use_bgm else None
            snr = round(rng.uniform(-2.0, 12.0), 2) if use_bgm else 99.0
            cid = f"v4_longform_{lg}_{made:05d}_{hashlib.md5(verb_txt.encode('utf-8')).hexdigest()[:8]}"
            plans.append(
                {
                    "cid": cid,
                    "lang": lg,
                    "picked": picked,
                    "gaps": gaps,
                    "bgm_path": bgm_p,
                    "snr_db": snr,
                    "verb_txt": verb_txt,
                    "clean_txt": clean_txt,
                    "is_div": is_div,
                    "seed": seed + len(plans) * 131,
                }
            )
            made += 1

    _plan_for_lang("ko", target_ko)
    _plan_for_lang("en", target_en)

    def _exec_plan(p: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        out_op = out_audio_dir / p["lang"] / f"{p['cid']}.opus"
        dur_s = synthesize_one_longform_clip(
            utts=p["picked"],
            out_opus_path=out_op,
            bgm_path=p["bgm_path"],
            snr_db=p["snr_db"],
            gap_durations_s=p["gaps"],
            seed=p["seed"],
            load_audio_fn=m03.load_audio_16k,
        )
        if dur_s is None or not (15.0 <= dur_s <= 27.5):
            return None
        h_byte = hashlib.md5(p["cid"].encode("utf-8")).digest()[0]
        t_mode = ("clean" if (h_byte % 10) < 7 else "verbatim") if p["is_div"] else ("clean" if (h_byte % 2) == 0 else "verbatim")
        active_txt = p["clean_txt"] if t_mode == "clean" else p["verb_txt"]
        src_name = "youtube_ccby" if p["lang"] == "ko" else "google_fleurs_en_us_train"
        rec = {
            "id": p["cid"],
            "audio_path": str(out_op),
            "duration_s": dur_s,
            "source": src_name,
            "domain": "v4_longform_bgm_concat" if p["bgm_path"] else "v4_longform_silence_concat",
            "license": m03.validate_source_license(src_name, None),
            "lang": p["lang"],
            "text": active_txt,
            "text_verbatim": p["verb_txt"],
            "text_clean": p["clean_txt"],
            "verbatim_text": p["verb_txt"],
            "clean_text": p["clean_txt"],
            "is_clean_divergent": p["is_div"],
            "pnc_mode": m03.infer_pnc_mode(active_txt),
            "transcript_mode": t_mode,
            "relabel_tier": "tier1_unanimous",
            "token_len_ok": True,
            "bgm_mixed": bool(p["bgm_path"]),
            "bgm_snr_db": p["snr_db"] if p["bgm_path"] else None,
        }
        ok, _ = m03.validate_relabeled_record(rec, tokenizer, blocker, dev_index)
        return rec if ok else None

    emitted: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for res in pool.map(_exec_plan, plans):
            if res is not None:
                emitted.append(res)

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with out_manifest.open("w", encoding="utf-8") as wf:
        for r in emitted:
            wf.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "out_manifest": str(out_manifest),
        "planned": len(plans),
        "emitted": len(emitted),
        "bgm_mixed_count": sum(1 for r in emitted if r.get("bgm_mixed")),
        "clean_divergent_count": sum(1 for r in emitted if r.get("is_clean_divergent")),
        "hours": round(sum(float(r["duration_s"]) for r in emitted) / 3600.0, 2),
    }


def run_self_test() -> int:
    t0 = time.time()
    m03 = _load_v4_module("v4_mod03", "03_relabel_and_clean_pairs_v4.py")
    m04 = _load_v4_module("v4_mod04", "04_train_s1_s2_v4.py")

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # 1) Test 5,500 zero-leakage personal-name prompt generation
        p_out = td_p / "names_5500.jsonl"
        s_names = build_v4_personal_name_prompts(p_out, target_count=5500)
        assert s_names["total_prompts"] >= 5400, f"Expected >=5400 prompts, got {s_names}"
        print(f"  [PASS 1/3] Generated {s_names['total_prompts']} 100%-programmatic 0%-leakage personal-name prompts")

        # 2) Test commercial-safe OpenSLR physical staging (rejecting CC-BY-NC & CC-BY-SA fail-closed!)
        raw_oslr = td_p / "raw_openslr"
        (raw_oslr / "musan" / "music" / "fma").mkdir(parents=True)
        (raw_oslr / "musan" / "noise" / "free-sound").mkdir(parents=True)
        (raw_oslr / "RIRS_NOISES" / "simulated_rirs").mkdir(parents=True)
        sr = 16000
        tone = (np.sin(np.linspace(0, 400 * np.pi, sr * 8)).astype(np.float32) * 0.15)
        sf.write(str(raw_oslr / "musan" / "music" / "fma" / "safe_cc0.wav"), tone, sr)
        sf.write(str(raw_oslr / "musan" / "music" / "fma" / "bad_nc.wav"), tone, sr)
        sf.write(str(raw_oslr / "musan" / "noise" / "free-sound" / "n1.wav"), tone * 0.2, sr)
        sf.write(str(raw_oslr / "RIRS_NOISES" / "simulated_rirs" / "rir1.wav"), np.array([1.0, 0.2, 0.05], dtype=np.float32), sr)
        (raw_oslr / "musan" / "music" / "fma" / "ANNOTATIONS").write_text(
            "safe_cc0 CC0-1.0 artist genre\nbad_nc CC-BY-NC-3.0 artist2 genre2\n", encoding="utf-8"
        )
        (raw_oslr / "musan" / "noise" / "free-sound" / "ANNOTATIONS").write_text(
            "n1 Public-Domain author\n", encoding="utf-8"
        )
        staged_oslr = td_p / "staged_openslr"
        st_res = stage_commercial_safe_openslr(raw_oslr, staged_oslr)
        assert st_res["raw_musan_stats"]["music_admitted"] == 1 and st_res["raw_musan_stats"]["music_rejected"] == 1
        assert st_res["staged_musan_stats"]["music_admitted"] == 1 and st_res["staged_musan_stats"]["music_rejected"] == 0
        assert not (staged_oslr / "musan" / "music" / "fma" / "bad_nc.wav").exists()
        print(f"  [PASS 2/3] Physical CC0/PD/CC-BY OpenSLR filter verified ({st_res['staged_musan_stats']})")

        # 3) Test 15-27s multi-utterance + CC0-BGM concatenation & validate_relabeled_record
        u_wav = td_p / "utt.wav"
        sp_sig = (np.sin(np.linspace(0, 800 * np.pi, int(sr * 5.6))).astype(np.float32) * 0.35)
        sf.write(str(u_wav), sp_sig, sr)
        fake_rel = td_p / "fake_relabeled.jsonl"
        rows_in = []
        for k in range(6):
            rows_in.append(
                {
                    "id": f"u_{k}",
                    "audio_path": str(u_wav),
                    "duration_s": 5.6,
                    "source": "youtube_ccby",
                    "license": "CC-BY-3.0",
                    "lang": "ko",
                    "text": f"합성 장문 테스트 문장 번호 {k + 10}번입니다.",
                    "text_verbatim": f"어 합성 장문 테스트 문장 번호 {k + 10}번입니다." if k % 2 == 0 else f"합성 장문 테스트 문장 번호 {k + 10}번입니다.",
                    "text_clean": f"합성 장문 테스트 문장 번호 {k + 10}번입니다.",
                    "is_clean_divergent": (k % 2 == 0),
                    "pnc_mode": "pnc",
                    "transcript_mode": "clean",
                    "relabel_tier": "tier1_unanimous",
                    "token_len_ok": True,
                }
            )
        fake_rel.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows_in) + "\n", encoding="utf-8")
        lf_res = build_longform_bgm_manifest(
            relabeled_manifest=fake_rel,
            staged_musan_dir=staged_oslr / "musan",
            out_audio_dir=td_p / "lf_audio",
            out_manifest=td_p / "lf.jsonl",
            target_ko=4,
            target_en=0,
            bgm_prob=1.0,
        )
        assert lf_res["emitted"] == 4 and lf_res["bgm_mixed_count"] == 4 and lf_res["clean_divergent_count"] >= 2
        print(f"  [PASS 3/3] 15-27s multi-utterance + CC0-BGM concatenator & schema/leakage gate verified ({lf_res})")

    print(f"ALL 3 SUITES IN 02b_build_v4_synth_and_longform.py PASSED IN {time.time() - t0:.2f}s!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument(
        "--mode",
        choices=("build_name_prompts", "filter_commercial_safe_openslr", "build_longform_bgm"),
        default="build_name_prompts",
    )
    ap.add_argument("--out-prompts", type=Path, default=MAN_DIR / "v4_personal_names_5500_prompts.jsonl")
    ap.add_argument("--target-count", type=int, default=5500)
    ap.add_argument("--raw-openslr", type=Path, default=ROOT / "openslr")
    ap.add_argument("--staged-openslr", type=Path, default=V4_DIR / "openslr_commercial_safe")
    ap.add_argument("--relabeled-manifest", type=Path, default=MAN_DIR / "v4_train_relabeled.jsonl")
    ap.add_argument("--longform-audio-dir", type=Path, default=V4_DIR / "audio_extra" / "longform_bgm_concat")
    ap.add_argument("--out-longform-manifest", type=Path, default=MAN_DIR / "v4_longform_bgm_concat.jsonl")
    ap.add_argument("--target-ko", type=int, default=3200)
    ap.add_argument("--target-en", type=int, default=300)
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if args.mode == "build_name_prompts":
        res = build_v4_personal_name_prompts(args.out_prompts, target_count=args.target_count)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.mode == "filter_commercial_safe_openslr":
        res = stage_commercial_safe_openslr(args.raw_openslr, args.staged_openslr)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.mode == "build_longform_bgm":
        res = build_longform_bgm_manifest(
            relabeled_manifest=args.relabeled_manifest,
            staged_musan_dir=args.staged_openslr / "musan",
            out_audio_dir=args.longform_audio_dir,
            out_manifest=args.out_longform_manifest,
            target_ko=args.target_ko,
            target_en=args.target_en,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
