#!/usr/bin/env python3
"""
Wrapper invoking `transcribe.cpp/scripts/convert-cohere_v2.py` against `transformers 5.28`
checkpoints (stripping `save_pretrained()`'s residual `model.` prefix into a temp snapshot)
without modifying any file inside `transcribe.cpp/` or `v4_final_stage4/`.
"""
from __future__ import annotations
import importlib.util
import os
import re
import shutil
import sys
import tempfile
import torch
import unicodedata
from pathlib import Path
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
tmp_dir = Path(tempfile.mkdtemp(prefix="cohere_v2_nemo_src_"))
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
    nemo_sd = {
        (k[len("model."):] if k.startswith("model.") else k): (
            v.to(torch.bfloat16) if v.is_floating_point() and v.dtype != torch.bfloat16 else v
        )
        for k, v in sd.items()
    }
    save_file(nemo_sd, str(tmp_dir / "model.safetensors"))

    TRANSCRIBE_CPP = Path("/home/minpeter/github.com/anomalyco/transcribe.cpp")
    sys.path.insert(0, str(TRANSCRIBE_CPP / "scripts"))
    spec = importlib.util.spec_from_file_location("conv_cohere_v2", str(TRANSCRIBE_CPP / "scripts" / "convert-cohere_v2.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    argv = [sys.argv[0], str(tmp_dir)] + sys.argv[2:]
    rc = mod.main(argv)
finally:
    shutil.rmtree(tmp_dir, ignore_errors=True)
raise SystemExit(rc)
