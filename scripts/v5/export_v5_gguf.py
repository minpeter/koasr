#!/usr/bin/env python3
"""
export_v5_gguf.py — Wrapper invoking `transcribe.cpp/scripts/convert-cohere_v2.py` against
KoASR V5 `transformers 5.28` checkpoints (stripping `model.` prefix and untied duplicate
`proj_out.weight` into a temporary snapshot) without modifying `transcribe.cpp/`.
"""
from __future__ import annotations
import importlib.util
import re
import shutil
import sys
import tempfile
import unicodedata
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers.models.cohere_asr_v2 import processing_cohere_asr_v2 as P

P.SPM_WORD_START = "\u2581"
P.TRANSCRIPT_MODES = ("verbatim", "clean")
P.CTC_UNKNOWN_PIECE = "<unk>"

_BYTE_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")


def _norm_ctc_piece(piece: str) -> str:
    if _BYTE_RE.match(piece):
        return piece
    has_lead = piece.startswith("\u2581")
    core = piece[1:] if has_lead else piece
    s = unicodedata.normalize("NFKC", core).casefold()
    out = []
    for ch in s:
        if ch.isspace() or ch == "\u2581":
            out.append("\u2581")
        elif ch == "\u066b":
            out.append(".")
        elif ch == "." or unicodedata.category(ch)[0] not in ("C", "P", "S"):
            out.append(ch)
    cleaned = "".join(out)
    if not cleaned or all(c == "\u2581" for c in cleaned):
        return ""
    return ("\u2581" + cleaned) if has_lead else cleaned


P._normalize_ctc_piece = _norm_ctc_piece

src_dir = Path(sys.argv[1]).resolve()
tmp_dir = Path(tempfile.mkdtemp(prefix="cohere_v2_v5_src_"))
try:
    for item in src_dir.iterdir():
        if item.name == "model.safetensors":
            continue
        dst = tmp_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)
    sd = load_file(str(src_dir / "model.safetensors"))
    # Use exact trained LM head `proj_out.weight` as the tied token_embedding matrix (NEVER blend!).
    emb_key = "model.transf_decoder._decoder.embedding.token_embedding.weight"
    if emb_key in sd and "proj_out.weight" in sd:
        sd[emb_key] = sd["proj_out.weight"].clone()
        del sd["proj_out.weight"]
    # For pruned SubNano14 models where word_timestamp_layer was remapped (e.g. 8 -> 5),
    # rename aux_ctc.heads.<old>.* to aux_ctc.heads.<ts_layer>.* so convert-cohere_v2.py maps 100%!
    import json as _json
    cfg_j = _json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    ts_layer = (cfg_j.get("alignment_head_config") or {}).get("word_timestamp_layer")
    if ts_layer is not None:
        ts_layer = int(ts_layer)
        renamed = {}
        for k, v in sd.items():
            m = re.match(r"^(.*aux_ctc\.heads\.)(\d+)(\..*)$", k)
            if m and int(m.group(2)) != ts_layer:
                renamed[f"{m.group(1)}{ts_layer}{m.group(3)}"] = v
            else:
                renamed[k] = v
        sd = renamed

    nemo_sd = {
        (k[len("model.") :] if k.startswith("model.") else k): (
            v.to(torch.bfloat16) if v.is_floating_point() and v.dtype != torch.bfloat16 else v
        )
        for k, v in sd.items()
    }
    save_file(nemo_sd, str(tmp_dir / "model.safetensors"))

    TRANSCRIBE_CPP = Path("./transcribe.cpp")
    sys.path.insert(0, str(TRANSCRIBE_CPP / "scripts"))
    spec = importlib.util.spec_from_file_location("conv_cohere_v2", str(TRANSCRIBE_CPP / "scripts" / "convert-cohere_v2.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    argv = [sys.argv[0], str(tmp_dir)] + sys.argv[2:]
    rc = mod.main(argv)
finally:
    shutil.rmtree(tmp_dir, ignore_errors=True)
raise SystemExit(rc)
