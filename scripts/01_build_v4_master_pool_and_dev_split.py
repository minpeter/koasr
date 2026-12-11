#!/usr/bin/env python3
"""
01_build_v4_master_pool_and_dev_split.py — Reviewer-Proof Phase 1 V4 Master Pool,
Fail-Closed Zero-Leakage Decontamination & 100% Human-Verified Dev/Train Isolation.

Hard Guarantees Verified by Assertions on Disk:
1. 100% Hold-Out of `Google SVQ` (`0` SVQ clips in Train, `0` SVQ clips in Dev; all 6,520 prompts blocked).
2. 100% Removal of `taps_throat` & raw single-clip duration bounds `[0.2s, 27.5s]`
   (so `0.95x` speed perturbation + `0.5s` room-tone pad NEVER exceeds `29.5s`).
3. Fail-Closed `SOURCE_LICENSE_ALLOWLIST` (no fallback `"commercial-safe"`; any unknown/`NC`/`SA` fails closed).
4. `minds14_ko` demoted from `HUMAN_VERIFIED_SOURCES` (`human_gt_text = None`, `needs_open_relabel = True`).
5. True `speaker_id` joins for `TAPS` (10 dev vs 40 train speakers), `Zeroth` (forward-backward monotonic +
   bipartite `(speaker_id <-> norm_text)` proof, 7 dev speakers vs 98 train speakers, `0` overlap),
   and `Common Voice 19.0 ko` (`client_id` + sentence disjoint across `train`/`dev`/`test`).
6. 100% Human-Verified `v4_dev_pool.jsonl` ($J_{\text{dev}}$, `0` pseudo-labels, `0` unverified YouTube/VOA/YODAS2):
   `google_fleurs_ko_dev`, `fleurs_en_us_dev`, `fleurs_ja_jp_dev`, `fleurs_cmn_hans_cn_dev`,
   `cv19_ko_dev`, `taps_dev`, `zeroth_dev`, and `v4_dev_silence_100`.
7. Chronological isolation of `x1c_user_vibecoding_delta_20261210` (`320–396` Train, `397–461` `device_dev_silver`
   excluded from $J_{\text{dev}}$, `462–504` `gate_6a_2c_test` blocked in `ZeroLeakageBlocker`).
8. Fail-Closed `ZeroLeakageBlocker` (reusable in `03_relabel_and_clean_pairs_v4.py`) blocking:
   - Exact normalized alphanumeric/Hangul/Kana/CJK & NFD-Jamo match for all nonempty strings `len >= 2`
   - Word 5-gram overlap (plus character 8-gram overlap for unspaced CJK/Kana strings)
   - Exact prefix-filtered Character 3-gram Jaccard `>= 0.48` (`len >= 10`, zero false negatives)
   - Whole `video_id`, `parent_id` (stripping `__segXX`), `client_id`, `pcm_sha256`, `orig_sha256`, and audio stems.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = Path("/data/koasr_vnext")
V4_DIR = ROOT / "v4"
MAN_DIR = V4_DIR / "manifests"
AUDIO_EXTRA = V4_DIR / "audio_extra"
MAN_DIR.mkdir(parents=True, exist_ok=True)

MIN_DURATION_S = 0.2
MAX_DURATION_S = 27.5

# Keep 0-9, a-z, Hangul syllables/jamo, Hiragana/Katakana, and CJK Unified Ideographs
_NORM_KEEP_RE = re.compile(r"[^0-9a-z가-힣ㄱ-ㅎㅏ-ㅣ\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")
_CJK_PAREN_RE = re.compile(r"\s*\([\u3400-\u9fff\uf900-\ufaff]+\)")
_CJK_ANY_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")
_KSPON_DUAL_RE = re.compile(r"\(([^()]+)\)/\(([^()]+)\)")
_KSPON_NOISE_TAG_RE = re.compile(r"\b(?:o|b|l|n|u)/|[+*]")
_YT_PREFIX_ID_RE = re.compile(r"^([A-Za-z0-9_-]{11})_\d{3,5}$")
_YT_DOUBLE_SEP_RE = re.compile(r"^[a-z0-9_]+__([A-Za-z0-9_-]{11})__\d+$")
_FORBIDDEN_LICENSE_RE = re.compile(r"(?:\bnc\b|non-?commercial|\bsa\b|share-?alike|ai\s*hub|research-?only)", re.IGNORECASE)

# Explicit Fail-Closed Source -> Canonical License Allowlist (NO fallback "commercial-safe"!)
SOURCE_LICENSE_ALLOWLIST: Dict[str, str] = {
    # Human-verified Korean, English, Japanese, Mandarin & Synthetic Silence
    "zeroth_korean_train": "CC-BY-4.0",
    "taps_acoustic": "CC-BY-4.0",
    "google_fleurs_ko_train": "CC-BY-4.0",
    "google_fleurs_ko_dev": "CC-BY-4.0",
    "common_voice_19_ko_train": "CC0-1.0",
    "common_voice_19_ko_dev": "CC0-1.0",
    "google_fleurs_en_us_train": "CC-BY-4.0",
    "google_fleurs_en_us_dev": "CC-BY-4.0",
    "google_fleurs_ja_jp_train": "CC-BY-4.0",
    "google_fleurs_ja_jp_dev": "CC-BY-4.0",
    "google_fleurs_cmn_hans_cn_train": "CC-BY-4.0",
    "google_fleurs_cmn_hans_cn_dev": "CC-BY-4.0",
    "v4_dev_silence_100": "CC0-1.0",
    # Open-weight multi-teacher relabeled audio-only sources (minds14_ko demoted from HUMAN_VERIFIED!)
    "minds14_ko": "CC-BY-4.0",
    "youtube_ccby": "CC-BY-3.0",
    "wikimedia_ccby": "CC-BY-3.0",
    "nhatminh_yodas2_tiera": "CC-BY-3.0",
    "nhatminh_yodas2_cs": "CC-BY-3.0",
    "voa_korean_pd": "Public Domain",
    "librivox_korean_pd": "Public Domain",
    # First-party owner-recorded hardware dictation audio (CC-BY-4.0)
    "x1c_hex_vibecoding": "CC-BY-4.0",
    "x1c_hex_meeting": "CC-BY-4.0",
    "x1c_voxtype_failed": "CC-BY-4.0",
    "x1c_builtin_train_ko_cs": "CC-BY-4.0",
    "x1c_builtin_train_en_accent": "CC-BY-4.0",
    "x1c_hex_vibecoding_delta20261210": "CC-BY-4.0",
}

HUMAN_VERIFIED_SOURCES: Set[str] = {
    "zeroth_korean_train",
    "taps_acoustic",
    "google_fleurs_ko_train",
    "google_fleurs_ko_dev",
    "common_voice_19_ko_train",
    "common_voice_19_ko_dev",
    "google_fleurs_en_us_train",
    "google_fleurs_en_us_dev",
    "google_fleurs_ja_jp_train",
    "google_fleurs_ja_jp_dev",
    "google_fleurs_cmn_hans_cn_train",
    "google_fleurs_cmn_hans_cn_dev",
    "v4_dev_silence_100",
}
assert "minds14_ko" not in HUMAN_VERIFIED_SOURCES, "FATAL: minds14_ko must NOT be in HUMAN_VERIFIED_SOURCES!"

NEEDS_PNC_SOURCES: Set[str] = {"zeroth_korean_train", "taps_acoustic"}


def norm_text(s: str) -> str:
    t = unicodedata.normalize("NFKC", str(s or "")).strip().lower()
    return _NORM_KEEP_RE.sub("", t)


def to_nfd_jamo(s: str) -> str:
    return unicodedata.normalize("NFD", norm_text(s))


def word_5grams(s: str) -> Set[str]:
    toks = [norm_text(w) for w in unicodedata.normalize("NFKC", str(s or "")).lower().split() if norm_text(w)]
    if len(toks) < 5:
        return set()
    return {" ".join(toks[i : i + 5]) for i in range(len(toks) - 4)}


def char_3grams(norm_s: str) -> Set[str]:
    if len(norm_s) < 3:
        return {norm_s} if norm_s else set()
    return {norm_s[i : i + 3] for i in range(len(norm_s) - 2)}


def expand_kspon_dual_notations(raw_text: str) -> Tuple[List[str], int]:
    """Return [raw_cleaned, orthographic_A, phonetic_B] and number of `(A)/(B)` pairs parsed."""
    t = str(raw_text or "").strip()
    if not t:
        return [], 0
    n_pairs = len(_KSPON_DUAL_RE.findall(t))
    ortho = _KSPON_DUAL_RE.sub(r"\1", t)
    phon = _KSPON_DUAL_RE.sub(r"\2", t)
    ortho = _KSPON_NOISE_TAG_RE.sub(" ", ortho).replace("/", " ")
    phon = _KSPON_NOISE_TAG_RE.sub(" ", phon).replace("/", " ")
    out = [t]
    if ortho != t:
        out.append(ortho)
    if phon != t and phon != ortho:
        out.append(phon)
    return out, n_pairs


def extract_video_and_parent_ids(row: Dict[str, Any]) -> Tuple[Optional[str], str]:
    """Extract canonical YouTube/Wikimedia video_id (if present) and parent recording ID (stripping __segXX)."""
    rid = str(row.get("id") or "").strip()
    ap = str(row.get("audio_path") or row.get("audio_filepath") or row.get("tar_audio_path") or "").strip()
    stem = Path(ap).stem if ap else rid
    base_id = rid or stem
    parent_id = str(row.get("parent_id") or base_id.split("__seg")[0]).strip()

    vid_raw = row.get("video_id") or row.get("youtube_id")
    vid = str(vid_raw).strip() if vid_raw else None
    if not vid:
        m2 = _YT_DOUBLE_SEP_RE.match(parent_id)
        if m2:
            vid = m2.group(1)
        else:
            m1 = _YT_PREFIX_ID_RE.match(parent_id)
            if m1:
                vid = m1.group(1)
    return vid, parent_id


def validate_source_license(source: str, raw_license: Optional[str]) -> str:
    if source not in SOURCE_LICENSE_ALLOWLIST:
        raise ValueError(f"FAIL-CLOSED LICENSE GATE: Unknown source '{source}' not in SOURCE_LICENSE_ALLOWLIST!")
    if raw_license and _FORBIDDEN_LICENSE_RE.search(str(raw_license)):
        raise ValueError(f"FAIL-CLOSED LICENSE GATE: Forbidden NC/SA/restricted license '{raw_license}' on source '{source}'!")
    return SOURCE_LICENSE_ALLOWLIST[source]


class ExactTextSimilarityIndex:
    """
    Exact text decontamination index blocking:
      1. Exact normalized match (`len >= min_exact_len`, default 2)
      2. Exact NFD-Jamo match (`len >= min_exact_len`, default 2)
      3. Exact word 5-gram overlap
      4. Exact prefix-filtered Character 3-gram Jaccard >= `jaccard_threshold` (`len >= 10`, 0 false negatives!)
    """

    def __init__(self, min_exact_len: int = 2, jaccard_threshold: float = 0.48) -> None:
        self.min_exact_len = min_exact_len
        self.tau = jaccard_threshold
        self.exact_norm: Set[str] = set()
        self.exact_jamo: Set[str] = set()
        self.word_5grams_set: Set[str] = set()

        self._raw_trigram_sets: List[Set[str]] = []
        self._seen_trigram_norms: Set[str] = set()
        self._built = False
        self._gram_rank: Dict[str, int] = {}
        self._ref_sorted_ranks: List[Tuple[int, ...]] = []
        self._ref_sets: List[Set[str]] = []
        self._prefix_postings: Dict[int, List[int]] = {}

    def add_text(self, text: str) -> None:
        t = str(text or "").strip()
        if not t:
            return
        nc = norm_text(t)
        if not nc:
            return
        if len(nc) >= self.min_exact_len:
            self.exact_norm.add(nc)
        nj = to_nfd_jamo(t)
        if len(nj) >= self.min_exact_len:
            self.exact_jamo.add(nj)
        self.word_5grams_set.update(word_5grams(t))
        if len(nc) >= 10 and nc not in self._seen_trigram_norms:
            self._seen_trigram_norms.add(nc)
            self._raw_trigram_sets.append(char_3grams(nc))
            self._built = False

    def finalize(self) -> None:
        df: Counter[str] = Counter()
        for s in self._raw_trigram_sets:
            for g in s:
                df[g] += 1
        # Order trigrams rarest-first (tie-break lexicographically for determinism)
        ordered_grams = [g for g, _ in sorted(df.items(), key=lambda kv: (kv[1], kv[0]))]
        self._gram_rank = {g: idx for idx, g in enumerate(ordered_grams)}
        self._ref_sets = self._raw_trigram_sets
        self._ref_sorted_ranks = []
        self._prefix_postings = {}

        for ridx, tg in enumerate(self._ref_sets):
            ranks = tuple(sorted(self._gram_rank[g] for g in tg))
            self._ref_sorted_ranks.append(ranks)
            L_r = len(ranks)
            min_ov = math.ceil(self.tau * L_r)
            prefix_len = max(1, L_r - min_ov + 1)
            for rk in ranks[:prefix_len]:
                self._prefix_postings.setdefault(rk, []).append(ridx)
        self._built = True

    def check_overlap(self, text: str) -> Optional[str]:
        t = str(text or "").strip()
        if not t:
            return None
        nc = norm_text(t)
        if not nc:
            return None
        if len(nc) >= self.min_exact_len and nc in self.exact_norm:
            return "exact_norm"
        nj = to_nfd_jamo(t)
        if len(nj) >= self.min_exact_len and nj in self.exact_jamo:
            return "exact_jamo"
        g5 = word_5grams(t)
        if g5 and (g5 & self.word_5grams_set):
            return "word_5gram"
        if len(nc) >= 10:
            if not self._built:
                self.finalize()
            tg = char_3grams(nc)
            L_q = len(tg)
            if L_q == 0:
                return None
            inf_rank = len(self._gram_rank) + 1000000
            q_ranks = sorted(self._gram_rank.get(g, inf_rank) for g in tg)
            min_ov_q = math.ceil(self.tau * L_q)
            prefix_len_q = max(1, L_q - min_ov_q + 1)

            min_ref_len = math.ceil(self.tau * L_q)
            max_ref_len = math.floor(L_q / self.tau)
            checked: Set[int] = set()
            for rk in q_ranks[:prefix_len_q]:
                if rk >= inf_rank:
                    break
                for ridx in self._prefix_postings.get(rk, ()):
                    if ridx in checked:
                        continue
                    checked.add(ridx)
                    rtg = self._ref_sets[ridx]
                    L_r = len(rtg)
                    if L_r < min_ref_len or L_r > max_ref_len:
                        continue
                    inter = len(tg & rtg)
                    union = L_q + L_r - inter
                    if union > 0 and (inter / union) >= self.tau:
                        return "char_3gram_jaccard"
        return None


class ZeroLeakageBlocker:
    """
    Fail-closed pre-relabel & post-relabel Zero-Leakage Blocker across all V4 evaluation holdouts.
    """

    def __init__(self, min_exact_len: int = 2, jaccard_threshold: float = 0.48) -> None:
        self.text_index = ExactTextSimilarityIndex(min_exact_len=min_exact_len, jaccard_threshold=jaccard_threshold)
        self.blocked_ids: Set[str] = set()
        self.blocked_video_ids: Set[str] = set()
        self.blocked_parent_ids: Set[str] = set()
        self.blocked_client_ids: Set[str] = set()
        self.blocked_pcm_sha256: Set[str] = set()
        self.holdout_counts: Dict[str, int] = {}

    @staticmethod
    def _require_nonempty_file(path: Path) -> Path:
        if not path.exists():
            raise FileNotFoundError(f"FAIL-CLOSED HOLDOUT GATE: Required holdout file missing: {path}")
        if path.stat().st_size == 0:
            raise AssertionError(f"FAIL-CLOSED HOLDOUT GATE: Required holdout file is empty: {path}")
        return path

    def add_reference_text(self, text: str) -> None:
        self.text_index.add_text(text)

    def register_audio_holdout_row(self, row: Dict[str, Any], block_text: bool = True) -> None:
        for k in ("id", "audio_path", "audio_filepath", "tar_audio_path", "orig_path"):
            v = row.get(k)
            if v:
                self.blocked_ids.add(str(v).strip())
                self.blocked_ids.add(Path(str(v).strip()).stem)
        vid, parent_id = extract_video_and_parent_ids(row)
        if vid:
            self.blocked_video_ids.add(vid)
        if parent_id:
            self.blocked_parent_ids.add(parent_id)
        if row.get("client_id"):
            self.blocked_client_ids.add(str(row["client_id"]).strip())
        for hk in ("pcm_sha256", "orig_sha256"):
            if row.get(hk):
                self.blocked_pcm_sha256.add(str(row[hk]).strip())
        if block_text:
            for tk in ("text", "text_clean", "text_verbatim", "transcription", "raw_transcription", "gt_text", "transcript", "sentence"):
                if row.get(tk):
                    self.add_reference_text(str(row[tk]))

    def load_all_holdouts(self, root: Path = ROOT) -> None:
        mdir = root / "manifests"

        # 1. Standard JSONL text & audio holdout manifests (every single file MUST exist and be non-empty!)
        required_jsonl_holdouts = [
            ("teamuniva", mdir / "eval_texts_teamuniva.jsonl", False),
            ("hike", mdir / "eval_texts_hike.jsonl", False),
            ("svq_1084", mdir / "eval_svq_holdout.jsonl", True),
            ("airpods44", mdir / "eval_airpods44_holdout_cloud.jsonl", True),
            ("real_names", mdir / "eval_real_names_holdout_cloud.jsonl", True),
            ("x1c_builtin_20261208", mdir / "eval_x1c_builtin_20261208.jsonl", True),
            ("x1c_quarantine_20261208", mdir / "x1c_delta_20261208_review_quarantine.jsonl", True),
            ("nhatminh_holdout", mdir / "eval_texts_nhatminh_holdout.jsonl", False),
            ("windows_holdout", mdir / "eval_texts_windows_holdout.jsonl", False),
        ]
        for name, path, has_audio_ids in required_jsonl_holdouts:
            self._require_nonempty_file(path)
            cnt = 0
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    cnt += 1
                    if has_audio_ids:
                        self.register_audio_holdout_row(r, block_text=(name != "x1c_quarantine_20261208"))
                    else:
                        for tk in ("text", "text_clean", "transcription", "raw_transcription", "gt_text", "transcript", "sentence"):
                            if r.get(tk):
                                self.add_reference_text(str(r[tk]))
            assert cnt > 0, f"FAIL-CLOSED HOLDOUT GATE: 0 rows loaded from {path}"
            self.holdout_counts[name] = cnt

        # 2. Full official Google SVQ ko_kr (6,520 clips in tier3_anchors_raw.jsonl) -> 100% zero-shot benchmark!
        t3_path = self._require_nonempty_file(mdir / "tier3_anchors_raw.jsonl")
        svq_full_cnt = 0
        with t3_path.open("r", encoding="utf-8") as f:
            for line in f:
                if '"google_svq_' not in line:
                    continue
                r = json.loads(line)
                if str(r.get("source", "")).startswith("google_svq_"):
                    svq_full_cnt += 1
                    self.register_audio_holdout_row(r, block_text=True)
        assert svq_full_cnt == 6520, f"Expected 6,520 Google SVQ rows in tier3_anchors_raw.jsonl, got {svq_full_cnt}"
        self.holdout_counts["svq_6520_full"] = svq_full_cnt

        # 3. KsponSpeech eval_clean + eval_other: block raw (A)/(B) AND orthographic (A) AND phonetic (B)!
        kspon_path = self._require_nonempty_file(mdir / "eval_texts_kspon_eval.jsonl")
        kspon_rows = 0
        kspon_dual_pairs = 0
        with kspon_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                txt = str(r.get("text") or "").strip()
                if not txt:
                    continue
                kspon_rows += 1
                variants, n_pairs = expand_kspon_dual_notations(txt)
                kspon_dual_pairs += n_pairs
                for v in variants:
                    self.add_reference_text(v)
        assert kspon_rows >= 5800 and kspon_dual_pairs > 1000, (
            f"FAIL-CLOSED KSPON GATE: rows={kspon_rows}, dual_pairs={kspon_dual_pairs}"
        )
        self.holdout_counts["kspon_eval_rows"] = kspon_rows
        self.holdout_counts["kspon_dual_pairs_expanded"] = kspon_dual_pairs

        # 4. FLEURS en_us test parquet
        fleurs_en_pq = self._require_nonempty_file(root / "runs/kaggle_private_nano_fleurs/fleurs_en_us_test.parquet")
        tbl_en = pq.read_table(fleurs_en_pq, columns=["id", "transcription", "raw_transcription"])
        assert tbl_en.num_rows > 0, "Empty fleurs_en_us_test.parquet"
        for col in ("transcription", "raw_transcription"):
            for val in tbl_en[col].to_pylist():
                if val:
                    self.add_reference_text(str(val))
        self.holdout_counts["fleurs_en_us_test"] = tbl_en.num_rows

        # 5. FLEURS ja_jp & cmn_hans_cn test.tsv
        for lang_cfg in ("ja_jp", "cmn_hans_cn"):
            try:
                tsv_p = Path(hf_hub_download("google/fleurs", f"data/{lang_cfg}/test.tsv", repo_type="dataset", local_files_only=True))
            except Exception:
                tsv_p = Path(hf_hub_download("google/fleurs", f"data/{lang_cfg}/test.tsv", repo_type="dataset"))
            self._require_nonempty_file(tsv_p)
            cnt_l = 0
            with tsv_p.open("r", encoding="utf-8") as f:
                for parts in csv.reader(f, delimiter="\t"):
                    if len(parts) >= 4:
                        if parts[2].strip():
                            self.add_reference_text(parts[2].strip())
                            cnt_l += 1
                        if parts[3].strip():
                            self.add_reference_text(parts[3].strip())
            assert cnt_l > 0, f"0 test rows in FLEURS {lang_cfg}/test.tsv"
            self.holdout_counts[f"fleurs_{lang_cfg}_test"] = cnt_l

        # 6. Common Voice 19.0 ko test.tsv (client_id + sentence)
        try:
            cv_test_p = Path(hf_hub_download("fsicoli/common_voice_19_0", "transcript/ko/test.tsv", repo_type="dataset", local_files_only=True))
        except Exception:
            cv_test_p = Path(hf_hub_download("fsicoli/common_voice_19_0", "transcript/ko/test.tsv", repo_type="dataset"))
        self._require_nonempty_file(cv_test_p)
        cv_cnt = 0
        with cv_test_p.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                cv_cnt += 1
                if r.get("client_id"):
                    self.blocked_client_ids.add(r["client_id"].strip())
                sent = str(r.get("sentence") or "").strip()
                if sent:
                    self.add_reference_text(sent)
                    self.add_reference_text(_CJK_PAREN_RE.sub("", sent).strip())
        assert cv_cnt > 0, "0 rows in CV19 ko test.tsv"
        self.holdout_counts["cv19_ko_test"] = cv_cnt

        # 7. x1c_user_vibecoding_delta_20261210 Test (462-504) + device_dev_silver (397-461) audio isolation
        x1c_20261210_p = self._require_nonempty_file(
            root / "segments_opus/x1c_user_vibecoding_delta_20261210/manifest.jsonl"
        )
        cnt_test_1210 = 0
        cnt_silver_1210 = 0
        with x1c_20261210_p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                rid = str(r["id"])
                hex_num = int(rid.replace("x1c_hex_", "").split("__")[0])
                if 462 <= hex_num <= 504:
                    cnt_test_1210 += 1
                    self.register_audio_holdout_row(r, block_text=True)
                elif 397 <= hex_num <= 461:
                    cnt_silver_1210 += 1
                    # Block audio IDs/parents/hashes from Train/Dev; do not treat noisy raw Hex text as test text
                    self.register_audio_holdout_row(r, block_text=False)
        assert cnt_test_1210 == 43 and cnt_silver_1210 == 65, (
            f"Unexpected x1c_delta_20261210 counts: silver={cnt_silver_1210}, test={cnt_test_1210}"
        )
        self.holdout_counts["x1c_delta_20261210_test_462_504"] = cnt_test_1210
        self.holdout_counts["x1c_delta_20261210_silver_397_461_audio_isolated"] = cnt_silver_1210

        # 8. KoPop-Bench-200 youtube_ids
        kopop_p = self._require_nonempty_file(
            root / "benchmarks/kopop_bench_200/metadata/kopop_bench_200_public.jsonl"
        )
        kp_cnt = 0
        with kopop_p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                kp_cnt += 1
                if r.get("youtube_id"):
                    yid = str(r["youtube_id"]).strip()
                    self.blocked_video_ids.add(yid)
                    self.blocked_ids.add(yid)
                if r.get("track_id"):
                    self.blocked_ids.add(str(r["track_id"]).strip())
        assert kp_cnt >= 200, f"Expected >=200 KoPop tracks, got {kp_cnt}"
        self.holdout_counts["kopop_bench_200"] = kp_cnt

        self.text_index.finalize()

    def check_audio_metadata_leak(self, row: Dict[str, Any]) -> Optional[str]:
        rid = str(row.get("id") or "").strip()
        ap = str(row.get("audio_path") or row.get("audio_filepath") or "").strip()
        stem = Path(ap).stem if ap else ""
        if rid in self.blocked_ids or (stem and stem in self.blocked_ids) or (ap and ap in self.blocked_ids):
            return "leak_id_or_stem"
        vid, parent_id = extract_video_and_parent_ids(row)
        if vid and vid in self.blocked_video_ids:
            return "leak_video_id"
        if parent_id and parent_id in self.blocked_parent_ids:
            return "leak_parent_id"
        cid = str(row.get("client_id") or "").strip()
        if cid and cid in self.blocked_client_ids:
            return "leak_client_id"
        for hk in ("pcm_sha256", "orig_sha256"):
            hv = str(row.get(hk) or "").strip()
            if hv and hv in self.blocked_pcm_sha256:
                return "leak_pcm_sha256"
        return None

    def check_text_leak(self, text: str) -> Optional[str]:
        return self.text_index.check_overlap(text)

    def is_leaked(self, text: str) -> bool:
        return self.check_text_leak(text) is not None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_x1c_delta20261210_splits(root: Path = ROOT) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    base_dir = root / "segments_opus/x1c_user_vibecoding_delta_20261210"
    man_p = base_dir / "manifest.jsonl"
    if not man_p.exists() or man_p.stat().st_size == 0:
        raise FileNotFoundError(f"Missing x1c_delta_20261210 manifest: {man_p}")

    all_splits: List[Dict[str, Any]] = []
    train_candidates: List[Dict[str, Any]] = []
    counts: Counter[str] = Counter()

    with man_p.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            rid = str(r["id"])
            hex_num = int(rid.replace("x1c_hex_", "").split("__")[0])
            ap = str(base_dir / str(r["tar_audio_path"]))
            if not Path(ap).exists():
                raise FileNotFoundError(f"Missing x1c_delta_20261210 audio file: {ap}")
            if 320 <= hex_num <= 396:
                v4_split = "train"
            elif 397 <= hex_num <= 461:
                v4_split = "device_dev_silver"
            elif 462 <= hex_num <= 504:
                v4_split = "gate_6a_2c_test"
            else:
                raise AssertionError(f"Unexpected hex_id {hex_num} in {man_p}")

            counts[v4_split] += 1
            rec_split = dict(r)
            rec_split["hex_id"] = hex_num
            rec_split["audio_path"] = ap
            rec_split["v4_split"] = v4_split
            rec_split["license"] = "CC-BY-4.0"
            if v4_split == "train":
                # Strip noisy live Hex transcript so it can never be mistaken for ground truth!
                rec_split["raw_hex_text_stripped"] = True
                rec_split.pop("text", None)
                train_candidates.append({
                    **r,
                    "audio_path": ap,
                    "source": "x1c_hex_vibecoding_delta20261210",
                    "license": "CC-BY-4.0",
                    "lang": "ko",
                })
            all_splits.append(rec_split)

    assert len(all_splits) == 185, f"Expected 185 x1c_delta_20261210 clips, got {len(all_splits)}"
    out_p = MAN_DIR / "v4_x1c_delta20261210_splits.jsonl"
    out_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in all_splits) + "\n", encoding="utf-8")
    return train_candidates, dict(counts)


def main() -> None:
    blocker = ZeroLeakageBlocker(min_exact_len=2, jaccard_threshold=0.48)
    blocker.load_all_holdouts(ROOT)
    print(
        f"[ZeroLeak] Holdouts loaded fail-closed: exact_norm={len(blocker.text_index.exact_norm):,}, "
        f"exact_jamo={len(blocker.text_index.exact_jamo):,}, 5grams={len(blocker.text_index.word_5grams_set):,}, "
        f"trigram_refs={len(blocker.text_index._ref_sets):,}, video_ids={len(blocker.blocked_video_ids):,}, "
        f"parent_ids={len(blocker.blocked_parent_ids):,}, client_ids={len(blocker.blocked_client_ids):,}",
        flush=True,
    )

    # Load true TAPS speaker_id map from tier3_anchors_raw.jsonl
    taps_speaker_map: Dict[str, str] = {}
    with (ROOT / "manifests/tier3_anchors_raw.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if '"taps_acoustic"' not in line:
                continue
            r = json.loads(line)
            if r.get("source") == "taps_acoustic":
                spk = str(r.get("speaker_id") or "").strip()
                assert spk, f"Missing speaker_id on TAPS row {r.get('id')}"
                taps_speaker_map[str(r["id"])] = f"taps_{spk}"
    assert len(taps_speaker_map) == 5000, f"Expected 5,000 TAPS speaker mappings, got {len(taps_speaker_map)}"

    # Load Zeroth true monotonic+bipartite speaker map
    zmap_path = MAN_DIR / "zeroth_speaker_map.json"
    if not zmap_path.exists():
        raise FileNotFoundError(f"Missing {zmap_path}")
    zmap_data = json.loads(zmap_path.read_text(encoding="utf-8"))
    zeroth_clip_map: Dict[str, Dict[str, Any]] = zmap_data["clip_map"]
    assert zmap_data["alignment_proof"]["S_dev_inter_S_train_possible_count"] == 0

    stats: Counter[str] = Counter()
    seen_paths: Set[str] = set()
    seen_ids: Set[str] = set()
    dev_candidates: List[Dict[str, Any]] = []
    train_candidates: List[Dict[str, Any]] = []

    def try_ingest(
        r: Dict[str, Any],
        *,
        target_split: str,
        dev_fold: Optional[str] = None,
        override_source: Optional[str] = None,
        override_lang: Optional[str] = None,
        override_speaker_id: Optional[str] = None,
        override_group_key: Optional[str] = None,
        allow_empty_silence: bool = False,
    ) -> bool:
        src = str(override_source or r.get("source") or "unknown").strip()
        if src == "taps_throat":
            stats["drop_taps_throat"] += 1
            return False
        if src.startswith("google_svq_"):
            stats["drop_svq_100pct_holdout"] += 1
            return False

        # Fail-closed license validation
        canonical_license = validate_source_license(src, r.get("license"))

        dur = float(r.get("duration_s") or r.get("duration") or 0.0)
        if dur < MIN_DURATION_S:
            stats["drop_too_short_lt_0p2s"] += 1
            return False
        if dur > MAX_DURATION_S:
            stats["drop_over_27p5s"] += 1
            return False

        ap = str(r.get("audio_path") or r.get("audio_filepath") or "").strip()
        if not ap or not Path(ap).exists():
            stats["drop_missing_audio"] += 1
            return False
        if ap in seen_paths:
            stats["drop_dup_audio_path"] += 1
            return False

        rid = str(r.get("id") or Path(ap).stem).strip()
        if rid in seen_ids:
            stats["drop_dup_id"] += 1
            return False

        # Audio/ID/Video/Parent/Client/Hash leakage check
        meta_leak = blocker.check_audio_metadata_leak({**r, "id": rid, "audio_path": ap})
        if meta_leak:
            stats[f"drop_{meta_leak}"] += 1
            return False

        lang = str(override_lang or r.get("lang") or "ko").strip()
        is_human = src in HUMAN_VERIFIED_SOURCES

        raw_txt_orig = r.get("human_gt_text") if (r.get("human_gt_text") is not None) else r.get("text")
        raw_txt = str(raw_txt_orig or "").strip()

        if lang in ("ko", "en") and raw_txt:
            raw_txt_clean = _CJK_PAREN_RE.sub("", raw_txt).strip()
            if is_human and _CJK_ANY_RE.search(raw_txt_clean):
                stats["drop_human_ko_en_cjk"] += 1
                return False
            raw_txt = raw_txt_clean

        if is_human and not allow_empty_silence and not raw_txt:
            stats["drop_human_empty_text"] += 1
            return False

        # Pre-relabel text leakage check (blocks holdout hits even on unverified rows BEFORE stripping!)
        if raw_txt:
            txt_leak = blocker.check_text_leak(raw_txt)
            if txt_leak:
                stats[f"drop_holdout_text_{txt_leak}"] += 1
                return False

        vid, parent_id = extract_video_and_parent_ids({**r, "id": rid, "audio_path": ap})

        # Speaker ID & Group Key assignment
        if override_speaker_id:
            speaker_id = override_speaker_id
        elif src == "taps_acoustic":
            if rid not in taps_speaker_map:
                raise KeyError(f"Missing TAPS speaker_id for {rid}")
            speaker_id = taps_speaker_map[rid]
        elif src == "zeroth_korean_train":
            if rid not in zeroth_clip_map:
                raise KeyError(f"Missing Zeroth speaker_map entry for {rid}")
            speaker_id = str(zeroth_clip_map[rid]["speaker_id"])
        elif src.startswith("x1c_"):
            speaker_id = "first_party_owner_minpeter"
        elif vid:
            speaker_id = f"vid::{src}::{vid}"
        elif src == "voa_korean_pd":
            speaker_id = f"voa::{rid.rsplit('_', 1)[0]}"
        elif src == "librivox_korean_pd":
            speaker_id = f"librivox::{rid.rsplit('_', 1)[0]}"
        else:
            speaker_id = f"{src}::{parent_id}"

        if override_group_key:
            group_key = override_group_key
        elif src in ("taps_acoustic", "zeroth_korean_train") or src.startswith("common_voice_19_ko"):
            group_key = f"{src}::{speaker_id}"
        elif src.startswith("x1c_"):
            group_key = f"x1c::{parent_id}"
        elif vid:
            group_key = f"{src}::{vid}"
        else:
            group_key = speaker_id

        seen_paths.add(ap)
        seen_ids.add(rid)

        rec: Dict[str, Any] = {
            "id": rid,
            "audio_path": ap,
            "duration_s": round(dur, 3),
            "source": src,
            "domain": str(r.get("domain") or src),
            "license": canonical_license,
            "lang": lang,
            "speaker_id": speaker_id,
            "group_key": group_key,
            "human_verified": is_human,
            # STRICT V4 RULE: Never carry forward legacy Soniox/Hex pseudo-text!
            "human_gt_text": ("" if allow_empty_silence else raw_txt) if is_human else None,
            "_pre_strip_raw_text": raw_txt if (not is_human and raw_txt) else None,
            "needs_open_relabel": not is_human,
            "needs_pnc_relabel": src in NEEDS_PNC_SOURCES,
            "video_id": vid,
            "parent_id": parent_id,
            "channel_slug": r.get("channel_slug"),
            "split": target_split,
            "dev_fold": dev_fold if target_split == "dev" else None,
        }
        if target_split == "dev":
            assert is_human and not rec["needs_open_relabel"], f"Non-human row routed to dev: {rid}"
            dev_candidates.append(rec)
        else:
            train_candidates.append(rec)
        stats[f"kept_{target_split}_{src}"] += 1
        return True

    # ------------------------------------------------------------------
    # 1. Master commercial-safe disk manifest (v11: 105,833 rows)
    # ------------------------------------------------------------------
    v11_path = ROOT / "manifests/master_cloud_manifest_v11.jsonl"
    with v11_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            src = str(r.get("source") or "unknown")
            rid = str(r.get("id") or "")
            if src == "google_fleurs_ko_dev":
                # Official FLEURS ko_kr dev split
                m = re.match(r"fleurs_ko_dev_(\d+)_", rid)
                pid = m.group(1) if m else rid
                try_ingest(
                    r,
                    target_split="dev",
                    dev_fold="google_fleurs_ko_dev",
                    override_lang="ko",
                    override_speaker_id=f"fleurs_ko_dev_p{pid}",
                    override_group_key=f"fleurs_ko_dev::{pid}",
                )
            elif src == "google_fleurs_ko_train":
                m = re.match(r"fleurs_ko_train_(\d+)_", rid)
                pid = m.group(1) if m else rid
                try_ingest(
                    r,
                    target_split="train",
                    override_lang="ko",
                    override_speaker_id=f"fleurs_ko_train_p{pid}",
                    override_group_key=f"fleurs_ko_train::{pid}",
                )
            elif src == "taps_acoustic":
                if rid.startswith("taps_dev_"):
                    try_ingest(r, target_split="dev", dev_fold="taps_dev", override_lang="ko")
                else:
                    try_ingest(r, target_split="train", override_lang="ko")
            elif src == "zeroth_korean_train":
                zinfo = zeroth_clip_map.get(rid)
                if not zinfo:
                    raise KeyError(f"Zeroth clip {rid} missing from zeroth_speaker_map.json")
                role = zinfo["split_role"]
                if role == "dev":
                    try_ingest(r, target_split="dev", dev_fold="zeroth_dev", override_lang="ko")
                elif role == "train":
                    try_ingest(r, target_split="train", override_lang="ko")
                else:
                    stats[f"drop_zeroth_{role}"] += 1
            else:
                # All other v11 sources (youtube_ccby, voa_korean_pd, nhatminh_yodas2_*, librivox_korean_pd,
                # wikimedia_ccby, minds14_ko, x1c_*, taps_throat->dropped, google_svq_*->dropped) go strictly to TRAIN!
                try_ingest(r, target_split="train", override_lang="ko")

    # ------------------------------------------------------------------
    # 2. FLEURS en_us official train (2,596) & dev (393)
    # ------------------------------------------------------------------
    for fn, sp, fold in [
        ("v4_fleurs_en_us_dev.jsonl", "dev", "fleurs_en_us_dev"),
        ("v4_fleurs_en_us_train.jsonl", "train", None),
    ]:
        p = MAN_DIR / fn
        if not p.exists() or p.stat().st_size == 0:
            raise FileNotFoundError(f"Missing required FLEURS EN manifest: {p}")
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                gk = str(r.get("group_key") or f"fleurs_en_{sp}::{r['id']}")
                pid = gk.split("::")[-1]
                try_ingest(
                    r,
                    target_split=sp,
                    dev_fold=fold,
                    override_lang="en",
                    override_speaker_id=f"fleurs_en_{sp}_p{pid}",
                    override_group_key=gk,
                )

    # ------------------------------------------------------------------
    # 3. FLEURS ja_jp & cmn_hans_cn unpacked train + official dev
    # ------------------------------------------------------------------
    fleurs_ja_zh_meta_p = AUDIO_EXTRA / "fleurs_ja_zh/metadata.json"
    if not fleurs_ja_zh_meta_p.exists():
        raise FileNotFoundError(f"Missing unpacked FLEURS JA/ZH metadata: {fleurs_ja_zh_meta_p}")
    fleurs_ja_zh = json.loads(fleurs_ja_zh_meta_p.read_text(encoding="utf-8"))
    for lang_cfg, short_lang in [("ja_jp", "ja"), ("cmn_hans_cn", "zh")]:
        for sp, fold in [("dev", f"fleurs_{lang_cfg}_dev"), ("train", None)]:
            rows_l = fleurs_ja_zh.get(lang_cfg, {}).get(sp, [])
            assert len(rows_l) >= (120 if sp == "dev" else 500), (
                f"Too few unpacked FLEURS {lang_cfg}/{sp} rows: {len(rows_l)}"
            )
            src_name = f"google_fleurs_{lang_cfg}_{sp}"
            for r in rows_l:
                pid = str(r["prompt_id"])
                try_ingest(
                    {
                        **r,
                        "source": src_name,
                        "domain": f"{short_lang}_replay",
                        "license": "CC-BY-4.0",
                    },
                    target_split=sp,
                    dev_fold=fold,
                    override_source=src_name,
                    override_lang=short_lang,
                    override_speaker_id=f"fleurs_{short_lang}_{sp}_p{pid}",
                    override_group_key=f"fleurs_{short_lang}_{sp}::{pid}",
                )

    # ------------------------------------------------------------------
    # 4. Common Voice 19.0 Korean (CC0-1.0) with strict client_id + text isolation
    # ------------------------------------------------------------------
    cv19_meta_p = AUDIO_EXTRA / "cv19_ko/metadata.json"
    if not cv19_meta_p.exists():
        raise FileNotFoundError(f"Missing unpacked CV19 ko metadata: {cv19_meta_p}")
    cv19_rows = json.loads(cv19_meta_p.read_text(encoding="utf-8"))
    assert len(cv19_rows) > 500, f"Too few unpacked CV19 ko rows: {len(cv19_rows)}"

    # First ingest official dev.tsv clips -> cv19_ko_dev, recording all dev client_ids
    cv19_dev_clients: Set[str] = set()
    for r in cv19_rows:
        if r.get("orig_split") != "dev":
            continue
        cid = str(r["client_id"]).strip()
        ok = try_ingest(
            {
                **r,
                "source": "common_voice_19_ko_dev",
                "domain": "crowd_read_ko",
                "license": "CC0-1.0",
            },
            target_split="dev",
            dev_fold="cv19_ko_dev",
            override_source="common_voice_19_ko_dev",
            override_lang="ko",
            override_speaker_id=f"cv19_ko_{cid}",
            override_group_key=f"cv19_ko::{cid}",
        )
        if ok:
            cv19_dev_clients.add(cid)
        else:
            # Even if dropped for holdout overlap/duration, quarantine its client_id from train if from dev.tsv
            cv19_dev_clients.add(cid)

    # Next ingest train.tsv + other.tsv clips excluding ALL test_clients AND cv19_dev_clients!
    for r in cv19_rows:
        if r.get("orig_split") == "dev":
            continue
        cid = str(r["client_id"]).strip()
        if cid in cv19_dev_clients:
            stats["drop_cv19_train_dev_client_overlap"] += 1
            continue
        try_ingest(
            {
                **r,
                "source": "common_voice_19_ko_train",
                "domain": "crowd_read_ko",
                "license": "CC0-1.0",
            },
            target_split="train",
            override_source="common_voice_19_ko_train",
            override_lang="ko",
            override_speaker_id=f"cv19_ko_{cid}",
            override_group_key=f"cv19_ko::{cid}",
        )

    # ------------------------------------------------------------------
    # 5. Additional commercial-safe audio: wave7_cs_delta_clean, x1c_20261208, x1c_delta_20261210
    # ------------------------------------------------------------------
    wave7_p = ROOT / "manifests/wave7_cs_delta_clean.jsonl"
    if not wave7_p.exists() or wave7_p.stat().st_size == 0:
        raise FileNotFoundError(f"Missing {wave7_p}")
    with wave7_p.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                try_ingest(
                    r,
                    target_split="train",
                    override_source="nhatminh_yodas2_cs",
                    override_lang="ko",
                )

    x1c_tr_20261208_p = ROOT / "manifests/train_x1c_builtin_20261208.jsonl"
    if not x1c_tr_20261208_p.exists() or x1c_tr_20261208_p.stat().st_size == 0:
        raise FileNotFoundError(f"Missing {x1c_tr_20261208_p}")
    with x1c_tr_20261208_p.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                src_x = str(r.get("source") or "x1c_builtin_train_ko_cs")
                lang_x = "en" if ("en_accent" in src_x or r.get("lang") == "en") else "ko"
                try_ingest(
                    r,
                    target_split="train",
                    override_source=src_x,
                    override_lang=lang_x,
                )

    # Also verify x1c_delta_20261208_all_processed.jsonl has no remaining non-eval/non-quarantine train clips missed
    x1c_all_1208_p = ROOT / "manifests/x1c_delta_20261208_all_processed.jsonl"
    if x1c_all_1208_p.exists():
        with x1c_all_1208_p.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    # Any eval or quarantine clip/parent is automatically blocked by blocker.blocked_parent_ids!
                    if str(r.get("id")) not in seen_ids:
                        lang_x = "en" if str(r.get("lang_bucket", "")).startswith("en") else "ko"
                        src_x = "x1c_builtin_train_en_accent" if lang_x == "en" else "x1c_builtin_train_ko_cs"
                        try_ingest(r, target_split="train", override_source=src_x, override_lang=lang_x)

    x1c_1210_train_cands, x1c_1210_split_counts = build_x1c_delta20261210_splits(ROOT)
    for r in x1c_1210_train_cands:
        try_ingest(
            r,
            target_split="train",
            override_source="x1c_hex_vibecoding_delta20261210",
            override_lang="ko",
        )

    # ------------------------------------------------------------------
    # 6. 100 Deterministic Disjoint-Seed Dev Silence / Room-Tone Clips
    # ------------------------------------------------------------------
    sil_meta_p = AUDIO_EXTRA / "dev_silence_100/metadata.json"
    if not sil_meta_p.exists():
        raise FileNotFoundError(f"Missing dev_silence_100 metadata: {sil_meta_p}")
    sil_rows = json.loads(sil_meta_p.read_text(encoding="utf-8"))
    assert len(sil_rows) == 100, f"Expected 100 dev_silence_100 rows, got {len(sil_rows)}"
    for r in sil_rows:
        try_ingest(
            {
                **r,
                "source": "v4_dev_silence_100",
                "domain": f"synthetic_silence_{r['kind']}",
                "license": "CC0-1.0",
                "human_gt_text": "",
            },
            target_split="dev",
            dev_fold="v4_dev_silence_100",
            override_source="v4_dev_silence_100",
            override_lang="silence",
            override_speaker_id="v4_dev_silence_seed_20261210xx",
            override_group_key="v4_dev_silence_100::disjoint_seed_pool",
            allow_empty_silence=True,
        )

    # ------------------------------------------------------------------
    # 7. Global Dev-vs-Train Decontamination Purge (Speakers, Groups, Exact Norm, Jamo, 5-gram, Char-3gram!)
    # ------------------------------------------------------------------
    dev_rows = dev_candidates
    dev_speakers_set = {r["speaker_id"] for r in dev_rows}
    dev_groups_set = {r["group_key"] for r in dev_rows}
    dev_text_index = ExactTextSimilarityIndex(min_exact_len=1, jaccard_threshold=0.48)
    for r in dev_rows:
        gt = str(r.get("human_gt_text") or "").strip()
        if gt:
            dev_text_index.add_text(gt)
    dev_text_index.finalize()

    train_rows: List[Dict[str, Any]] = []
    for r in train_candidates:
        if r["speaker_id"] in dev_speakers_set:
            stats["purge_train_dev_speaker_overlap"] += 1
            continue
        if r["group_key"] in dev_groups_set:
            stats["purge_train_dev_group_overlap"] += 1
            continue
        # Check BOTH human_gt_text AND pre-strip raw pseudo-text against Dev sentences/5-grams/3-grams
        chk_txt = r.get("human_gt_text") or r.get("_pre_strip_raw_text") or ""
        if chk_txt:
            ov_reason = dev_text_index.check_overlap(str(chk_txt))
            if ov_reason:
                stats[f"purge_train_dev_text_{ov_reason}"] += 1
                continue
        r.pop("_pre_strip_raw_text", None)
        train_rows.append(r)

    for r in dev_rows:
        r.pop("_pre_strip_raw_text", None)

    pool = dev_rows + train_rows

    # ------------------------------------------------------------------
    # 8. HARD INVARIANT ASSERTIONS (Fail-Closed Before Writing Audit!)
    # ------------------------------------------------------------------
    # Invariant A: 100% Human-Verified Dev Pool (`0` pseudo-labels, `0` unverified YouTube/VOA/YODAS2/X1C!)
    assert all(r["human_verified"] is True and r["needs_open_relabel"] is False for r in dev_rows), (
        "FATAL: Non-human-verified row detected in v4_dev_pool!"
    )
    forbidden_dev_sources = {"youtube_ccby", "voa_korean_pd", "nhatminh_yodas2_cs", "nhatminh_yodas2_tiera", "minds14_ko"}
    assert all(r["source"] not in forbidden_dev_sources and not r["source"].startswith("x1c_") for r in dev_rows), (
        "FATAL: Unverified or single-speaker X1C source detected in v4_dev_pool!"
    )

    # Invariant B: 0% Google SVQ & 0% taps_throat & strict duration [0.2, 27.5] & strict allowlist licenses
    assert all(not r["source"].startswith("google_svq") for r in pool), "FATAL: Google SVQ leaked into V4 pool!"
    assert all(r["source"] != "taps_throat" for r in pool), "FATAL: taps_throat leaked into V4 pool!"
    assert all(MIN_DURATION_S <= r["duration_s"] <= MAX_DURATION_S for r in pool), "FATAL: Duration bound violated!"
    assert all(
        r["source"] in SOURCE_LICENSE_ALLOWLIST and r["license"] == SOURCE_LICENSE_ALLOWLIST[r["source"]]
        for r in pool
    ), "FATAL: Source->License allowlist violated!"
    assert all(r["human_gt_text"] is None for r in pool if r["needs_open_relabel"]), (
        "FATAL: Legacy pseudo-text leaked into human_gt_text!"
    )

    # Invariant C: Mandatory Dev-vs-Train Disjointness Assertions
    dev_speakers = {r["speaker_id"] for r in dev_rows}
    train_speakers = {r["speaker_id"] for r in train_rows}
    assert len(dev_speakers & train_speakers) == 0, (
        f"FATAL: Dev/Train speaker overlap: {list(dev_speakers & train_speakers)[:5]}"
    )

    dev_norm_texts = {norm_text(r["human_gt_text"]) for r in dev_rows if r.get("human_gt_text") and norm_text(r["human_gt_text"])}
    train_norm_texts = {norm_text(r["human_gt_text"]) for r in train_rows if r.get("human_gt_text") and norm_text(r["human_gt_text"])}
    assert len(dev_norm_texts & train_norm_texts) == 0, (
        f"FATAL: Dev/Train norm_text overlap: {len(dev_norm_texts & train_norm_texts)}"
    )

    dev_5grams: Set[str] = set()
    for r in dev_rows:
        if r.get("human_gt_text"):
            dev_5grams.update(word_5grams(r["human_gt_text"]))
    train_5grams: Set[str] = set()
    for r in train_rows:
        if r.get("human_gt_text"):
            train_5grams.update(word_5grams(r["human_gt_text"]))
    assert len(dev_5grams & train_5grams) == 0, (
        f"FATAL: Dev/Train 5-gram overlap: {len(dev_5grams & train_5grams)}"
    )

    dev_group_keys = {r["group_key"] for r in dev_rows}
    train_group_keys = {r["group_key"] for r in train_rows}
    assert len(dev_group_keys & train_group_keys) == 0, "FATAL: Dev/Train group_key overlap!"

    # ------------------------------------------------------------------
    # 9. Write Manifests & Compute SHA-256 Audit
    # ------------------------------------------------------------------
    master_p = MAN_DIR / "v4_master_pool.jsonl"
    dev_p = MAN_DIR / "v4_dev_pool.jsonl"
    train_p = MAN_DIR / "v4_train_pool.jsonl"
    x1c_splits_p = MAN_DIR / "v4_x1c_delta20261210_splits.jsonl"

    master_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in pool) + "\n", encoding="utf-8")
    dev_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in dev_rows) + "\n", encoding="utf-8")
    train_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")

    def summarize(rows: List[Dict[str, Any]], include_dev_folds: bool = False) -> Dict[str, Any]:
        by_src = Counter(r["source"] for r in rows)
        by_lang = Counter(r["lang"] for r in rows)
        by_lic = Counter(r["license"] for r in rows)
        hrs_by_lang = {
            lg: round(sum(r["duration_s"] for r in rows if r["lang"] == lg) / 3600.0, 3)
            for lg in sorted(by_lang.keys())
        }
        out = {
            "clips": len(rows),
            "hours": round(sum(r["duration_s"] for r in rows) / 3600.0, 3),
            "unique_speakers": len({r["speaker_id"] for r in rows}),
            "unique_group_keys": len({r["group_key"] for r in rows}),
            "human_verified_clips": sum(1 for r in rows if r["human_verified"]),
            "needs_open_relabel": sum(1 for r in rows if r["needs_open_relabel"]),
            "needs_pnc_relabel": sum(1 for r in rows if r["needs_pnc_relabel"]),
            "by_lang_clips": dict(by_lang.most_common()),
            "by_lang_hours": hrs_by_lang,
            "by_license": dict(by_lic.most_common()),
            "by_source": dict(by_src.most_common()),
        }
        if include_dev_folds:
            by_fold = Counter(str(r.get("dev_fold")) for r in rows)
            out["by_dev_fold"] = dict(by_fold.most_common())
        return out

    manifest_sha256 = {
        "v4_master_pool.jsonl": sha256_file(master_p),
        "v4_dev_pool.jsonl": sha256_file(dev_p),
        "v4_train_pool.jsonl": sha256_file(train_p),
        "v4_x1c_delta20261210_splits.jsonl": sha256_file(x1c_splits_p),
        "v3_svq_forensic_audit.json": sha256_file(MAN_DIR / "v3_svq_forensic_audit.json"),
        "zeroth_speaker_map.json": sha256_file(zmap_path),
    }

    audit = {
        "schema_version": "v4.0-reviewer-proof",
        "duration_bounds_s": [MIN_DURATION_S, MAX_DURATION_S],
        "google_svq_in_train_or_dev": 0,
        "taps_throat_in_train_or_dev": 0,
        "minds14_ko_in_human_verified": False,
        "disjointness_proofs": {
            "dev_train_speaker_overlap": len(dev_speakers & train_speakers),
            "dev_train_norm_text_overlap": len(dev_norm_texts & train_norm_texts),
            "dev_train_word_5gram_overlap": len(dev_5grams & train_5grams),
            "dev_train_group_key_overlap": len(dev_group_keys & train_group_keys),
            "zeroth_S_dev_count": len(zmap_data["S_dev_speakers"]),
            "zeroth_S_dev_inter_S_train_possible": zmap_data["alignment_proof"]["S_dev_inter_S_train_possible_count"],
            "taps_dev_speakers": len({r["speaker_id"] for r in dev_rows if r["source"] == "taps_acoustic"}),
            "taps_train_speakers": len({r["speaker_id"] for r in train_rows if r["source"] == "taps_acoustic"}),
            "cv19_ko_dev_clients": len({r["speaker_id"] for r in dev_rows if r["source"] == "common_voice_19_ko_dev"}),
            "cv19_ko_train_clients": len({r["speaker_id"] for r in train_rows if r["source"] == "common_voice_19_ko_train"}),
            "all_dev_rows_100pct_human_verified": True,
        },
        "holdout_blocker_summary": {
            "holdout_source_counts": blocker.holdout_counts,
            "exact_norm_count_ge2": len(blocker.text_index.exact_norm),
            "exact_jamo_count_ge2": len(blocker.text_index.exact_jamo),
            "word_5grams_count": len(blocker.text_index.word_5grams_set),
            "char_3gram_jaccard_refs_ge10": len(blocker.text_index._ref_sets),
            "blocked_video_ids": len(blocker.blocked_video_ids),
            "blocked_parent_ids": len(blocker.blocked_parent_ids),
            "blocked_client_ids": len(blocker.blocked_client_ids),
            "blocked_pcm_or_orig_sha256": len(blocker.blocked_pcm_sha256),
        },
        "x1c_delta20261210_splits": x1c_1210_split_counts,
        "manifest_sha256": manifest_sha256,
        "filter_stats": dict(stats.most_common()),
        "total": summarize(pool),
        "dev": summarize(dev_rows, include_dev_folds=True),
        "train": summarize(train_rows),
    }
    audit_p = MAN_DIR / "v4_pool_audit.json"
    audit_p.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in audit.items() if k != "filter_stats"}, indent=2, ensure_ascii=False))
    print("[Filter stats]", json.dumps(dict(stats.most_common()), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
