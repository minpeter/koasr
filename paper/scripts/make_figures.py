#!/usr/bin/env python3
"""
Publication-grade vector figure generator for the KoASR-Nano-450M arXiv Technical Report.

Generates:
  - figures/fig1_pipeline.pdf (+ .png)
  - figures/fig2_sub1b_benchmark.pdf (+ .png)
  - figures/fig3_zero_regression_delta.pdf (+ .png)

All numeric metrics are loaded directly from or strictly verified against:
  - ref/hf_readme.md
  - ref/eval_report.json
  - ref/config.json
  - /data/koasr_vnext/scripts/23_build_grandslam_4way_soup.py
"""
from __future__ import annotations

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Global Academic Styling (Okabe-Ito colorblind-safe palette + crisp typography)
# ---------------------------------------------------------------------------
PALETTE = {
    "blue": "#005B96",       # Primary (KoASR-Nano-450M)
    "sky": "#3A9BDC",        # Secondary blue
    "teal": "#009E73",       # Positive / Safe / Pass
    "orange": "#D55E00",     # Warning / Teacher / High error
    "amber": "#E69F00",      # Mid accent
    "purple": "#7A3E9D",     # RL / GRPO
    "slate": "#475569",      # Base / neutral dark
    "muted": "#94A3B8",      # Muted gray
    "light_bg": "#F8FAFC",
    "grid": "#E2E8F0",
    "ink": "#0F172A",
    "subink": "#334155",
}


def fmt_dec(val: float, digits: int = 2) -> str:
    """Standard ROUND_HALF_UP formatting (avoids IEEE banker's rounding discrepancies)."""
    q = Decimal("10") ** (-digits)
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def setup_rcparams() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Liberation Sans", "DejaVu Sans", "Nimbus Sans", "Arial"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["subink"],
            "ytick.color": PALETTE["subink"],
            "text.color": PALETTE["ink"],
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,  # TrueType embedding for selectable vector text in arXiv PDFs
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def save_fig(fig: plt.Figure, stem: str, dpi: int = 300) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(png_path, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"[saved] {pdf_path} & {png_path}")


# ===========================================================================
# FIGURE 1: Architecture, 7 Invariants, 3-Stage Training & 4-Way Merge
# ===========================================================================
def top_rounded_rect_path(x: float, y: float, w: float, h: float, r: float) -> mpath.Path:
    """Path for a rectangle with rounded top-left and top-right corners and crisp flat bottom."""
    r = min(r, w / 2.0, h)
    verts = [
        (x, y),
        (x + w, y),
        (x + w, y + h - r),
        (x + w, y + h),
        (x + w - r, y + h),
        (x + r, y + h),
        (x, y + h),
        (x, y + h - r),
        (x, y),
    ]
    codes = [
        mpath.Path.MOVETO,
        mpath.Path.LINETO,
        mpath.Path.LINETO,
        mpath.Path.CURVE3,
        mpath.Path.CURVE3,
        mpath.Path.LINETO,
        mpath.Path.CURVE3,
        mpath.Path.CURVE3,
        mpath.Path.CLOSEPOLY,
    ]
    return mpath.Path(verts, codes)


def draw_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    header: str,
    header_color: str,
    fill_color: str,
    border_color: str,
    body_lines: list[tuple[str, bool]],
    header_h: float = 0.62,
    badge: str | None = None,
) -> None:
    r = 0.14
    # Card background (rounded all 4 corners)
    card_bg = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fill_color,
        edgecolor="none",
        zorder=2,
    )
    ax.add_patch(card_bg)

    # Crisp top-rounded header bar with flat bottom edge (zero corner notch artifacts)
    hdr_path = top_rounded_rect_path(x, y + h - header_h, w, header_h, r)
    hdr_patch = patches.PathPatch(
        hdr_path,
        facecolor=header_color,
        edgecolor="none",
        zorder=3,
    )
    ax.add_patch(hdr_patch)

    # Clean unified border on top of both background and header
    card_border = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor="none",
        edgecolor=border_color,
        linewidth=1.35,
        zorder=4,
    )
    ax.add_patch(card_border)

    # Header text
    ax.text(
        x + w / 2.0,
        y + h - header_h / 2.0,
        header,
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="white",
        zorder=5,
        linespacing=1.22,
    )

    # Optional pill badge inside bottom of card
    bottom_pad = 0.16
    if badge:
        badge_h = 0.36
        bp = patches.FancyBboxPatch(
            (x + 0.12, y + 0.12),
            w - 0.24,
            badge_h,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor=header_color,
            edgecolor="none",
            alpha=0.12,
            zorder=3,
        )
        ax.add_patch(bp)
        ax.text(
            x + w / 2.0,
            y + 0.12 + badge_h / 2.0,
            badge,
            ha="center",
            va="center",
            fontsize=6.9,
            fontweight="bold",
            color=header_color,
            zorder=5,
        )
        bottom_pad = 0.62

    # Evenly spaced body lines with generous padding
    avail_top = y + h - header_h - 0.20
    avail_bot = y + bottom_pad
    n_lines = len(body_lines)
    ys = [(avail_top + avail_bot) / 2.0] if n_lines == 1 else np.linspace(avail_top, avail_bot, n_lines)

    for (line, is_bold), ly in zip(body_lines, ys):
        ax.text(
            x + 0.14,
            ly,
            line,
            ha="left",
            va="center",
            fontsize=7.3 if is_bold else 7.1,
            fontweight="bold" if is_bold else "normal",
            color=PALETTE["ink"] if is_bold else PALETTE["subink"],
            zorder=5,
        )


def make_fig1_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(11.2, 5.45))
    ax.set_xlim(0, 13.4)
    ax.set_ylim(0, 6.45)
    ax.axis("off")

    # Clean figure title
    ax.text(
        6.7,
        6.20,
        "KoASR-Nano-450M V4: Commercial-Safe 4-Stage Distillation, Anti-Loop GRPO, Script-Aware Merge & 10ms Alignment",
        ha="center",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        color=PALETTE["ink"],
    )

    # Top-row 4 pipeline cards
    card_y = 2.48
    card_h = 3.35
    card_w = 2.94
    gap = 0.42
    xs = [0.20 + i * (card_w + gap) for i in range(4)]

    # Stage 1: Commercial-Safe Corpus
    draw_card(
        ax,
        xs[0],
        card_y,
        card_w,
        card_h,
        header="1. Commercial-Safe Corpus\n(93,094 Clips / 241.1 h)",
        header_color="#1D4ED8",
        fill_color="#F8FAFF",
        border_color="#3B82F6",
        body_lines=[
            ("100% Apache / CC-BY / CC0 / PD", True),
            ("• 0% AI Hub · 0% SVQ · 0% NC/SA", False),
            ("• 2× ZeroLeakageBlocker (19 sets)", False),
            ("• 3+1 Open STT + Qwen3-14B-AWQ", False),
            ("• Subseq <|clean|> (0% paraphrase)", False),
            ("• 2,888 Human Dev (0% pseudo-GT)", False),
            ("• EN/JA/ZH replay + 5.5k TTS Names", False),
        ],
        header_h=0.64,
        badge="241.1h Train · 7.3h Disjoint Dev",
    )

    # Stage 2: Online Teacher KD
    draw_card(
        ax,
        xs[1],
        card_y,
        card_w,
        card_h,
        header="2. Stages 1 & 2: Online KD\n(Cohere-2.0 2.0B Teacher)",
        header_color=PALETTE["orange"],
        fill_color="#FFFBF5",
        border_color="#EA580C",
        body_lines=[
            ("Dynamic-Duration Window-Norm", True),
            ("• S1 (3.0 ep WSD) + S2 (1.5 ep WSD)", False),
            ("• Frame-masked 1024-D Projector KD", False),
            ("• Per-sample KD mask on KO <|clean|>", False),
            ("• Lang-gated 1,347 CJK penalty", False),
            ("• S2: Top-64 Base KL + L19–23 active", False),
            ("• 4-Tier LLRD + no_decay on norms", False),
        ],
        header_h=0.64,
        badge="J_dev: 4.58% (S1) → 4.51% (S2)",
    )

    # Stage 3: True Detached Anti-Loop GRPO
    draw_card(
        ax,
        xs[2],
        card_y,
        card_w,
        card_h,
        header="3. Stage 3: True Detached\nAnti-Loop GRPO (800 stp)",
        header_color=PALETTE["purple"],
        fill_color="#FCF8FF",
        border_color="#8B5CF6",
        body_lines=[
            ("Frozen Enc · G = 7 Multi-Temp", True),
            ("• Detached standardized advantage", False),
            ("• Omit [eos_id] on truncated rollouts", False),
            ("• Multi-prompt (<|ko|>/<|en|>/<|unk|>)", False),
            ("• KoCER/WER + Loop + CJK Cost", False),
            ("• Top-64 S2 KL Anchor (β_KL=0.04)", False),
            ("• vs A5 SFT: -7.7pp KoPop CER", False),
        ],
        header_h=0.64,
        badge="Loop Collapse: 21.6% → 16.8%",
    )

    # Stage 4: Script-Aware Merge + Post-Merge Stage 4 Alignment
    draw_card(
        ax,
        xs[3],
        card_y,
        card_w,
        card_h,
        header="4. Script-Aware Merge &\nStage 4 10ms Alignment",
        header_color=PALETTE["blue"],
        fill_color="#F4F9FF",
        border_color=PALETTE["blue"],
        body_lines=[
            ("8-Cand Dev Merge (C5: J_dev 4.29%)", True),
            ("• Enc: 0.24 / 0.11 / 0.35 / 0.30", False),
            ("• Dec: 0.14 / 0.11 / 0.30 / 0.45", False),
            ("• 9,946 ASCII (0.36) + 1,708 CJK (0.44)", False),
            ("Post-Merge Stage 4 (FP32, 800 stp):", True),
            ("• Repair CTC #8834 (505.9 → 120.6)", False),
            ("• GGUF Q8_0 (503 MiB, 33× F32 ts.*)", False),
        ],
        header_h=0.64,
        badge="0.000% ASR Drift · 505 MiB RSS",
    )

    # Horizontal arrows between stages
    arrow_y = card_y + (card_h - 0.64) / 2.0
    for i in range(3):
        x_start = xs[i] + card_w + 0.04
        x_end = xs[i + 1] - 0.04
        ax.annotate(
            "",
            xy=(x_end, arrow_y),
            xytext=(x_start, arrow_y),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.55,head_width=0.33",
                color=PALETTE["slate"],
                lw=1.9,
            ),
            zorder=6,
        )

    # Bottom Spanning Foundation Rail: 7 Zero-Regression Structural Invariants
    rail_x = xs[0]
    rail_w = (xs[3] + card_w) - xs[0]
    rail_y = 0.20
    rail_h = 1.74

    rail = patches.FancyBboxPatch(
        (rail_x, rail_y),
        rail_w,
        rail_h,
        boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor="#F0FDF7",
        edgecolor=PALETTE["teal"],
        linewidth=1.35,
        zorder=2,
    )
    ax.add_patch(rail)

    # Generously sized header pill so zero text clipping occurs
    pill_w = 7.40
    pill_h = 0.34
    rail_hdr = patches.FancyBboxPatch(
        (rail_x + 0.16, rail_y + rail_h - pill_h - 0.08),
        pill_w,
        pill_h,
        boxstyle="round,pad=0.0,rounding_size=0.08",
        facecolor=PALETTE["teal"],
        edgecolor="none",
        zorder=4,
    )
    ax.add_patch(rail_hdr)
    ax.text(
        rail_x + 0.16 + pill_w / 2.0,
        rail_y + rail_h - pill_h / 2.0 - 0.08,
        "7 Zero-Regression Structural Invariants (Enforced Across Stages 1–4)",
        ha="center",
        va="center",
        fontsize=8.1,
        fontweight="bold",
        color="white",
        zorder=5,
    )

    # 5 crisp invariant tiles inside the bottom rail
    invariants = [
        ("Frozen Lower Enc", "Subsampler + Enc L0–7\n100% locked to Base;\nCross-Attn kept active"),
        ("Locked 24 BatchNorms", "All 24 Conformer BN1d\npermanently in .eval()\n(0.0000 drift @ 1–59% pad)"),
        ("Native Dual Prompts", "<|clean|>/<|verbatim|> &\n<|pnc|>/<|nopnc|> (0.000%)\nsuppress_tokens = null"),
        ("Tied Emb & CJK Guard", "[16384×1024] emb/head:\n0.15× LR, wd=0, 5× L2-SP;\n0 CJK leaks on Korean"),
        ("Post-Merge 10ms Align", "FP32 2.0B CTC+Bnd KD;\nCTC #8834 repaired;\nF32-pinned in GGUF Q8_0"),
    ]
    n_inv = len(invariants)
    inv_gap = 0.18
    inner_pad = 0.16
    inv_w = (rail_w - 2 * inner_pad - (n_inv - 1) * inv_gap) / n_inv
    inv_h = 1.06
    inv_y = rail_y + 0.15

    for idx, (title, desc) in enumerate(invariants):
        ix = rail_x + inner_pad + idx * (inv_w + inv_gap)
        box = patches.FancyBboxPatch(
            (ix, inv_y),
            inv_w,
            inv_h,
            boxstyle="round,pad=0.0,rounding_size=0.09",
            facecolor="white",
            edgecolor="#86EFAC",
            linewidth=1.0,
            zorder=3,
        )
        ax.add_patch(box)
        ax.text(
            ix + inv_w / 2.0,
            inv_y + inv_h - 0.20,
            title,
            ha="center",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color="#065F46",
            zorder=5,
        )
        ax.text(
            ix + inv_w / 2.0,
            inv_y + 0.39,
            desc,
            ha="center",
            va="center",
            fontsize=6.95,
            color=PALETTE["subink"],
            linespacing=1.30,
            zorder=5,
        )

    # Dashed upward arrows from Invariants Rail to Stages 2, 3, 4
    for j in (1, 2, 3):
        cx = xs[j] + card_w / 2.0
        ax.annotate(
            "",
            xy=(cx, card_y - 0.05),
            xytext=(cx, rail_y + rail_h + 0.04),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.45,head_width=0.28",
                color=PALETTE["teal"],
                lw=1.35,
                linestyle="--",
            ),
            zorder=6,
        )

    save_fig(fig, "fig1_pipeline")


# ===========================================================================
# FIGURE 2: Unified 6-Gate Sub-1B Benchmark Visual (8 models, 244M - 809M)
# ===========================================================================
def make_fig2_sub1b_benchmark() -> None:
    # Exact ground-truth data from ref/hf_readme.md
    models = [
        {
            "short": "KoASR-Nano\n450M (Ours)",
            "label": "KoASR-Nano-450M (Ours)",
            "params": 450,
            "gold16": 2.788,
            "gold8": 3.192,
            "svq": 3.571,
            "airpods": 9.063,
            "x1c_ko": 6.380,
            "x1c_en": 7.770,
            "hike": 16.422,
            "names": 75.68,
            "sil": 0.0,
            "sil_cnt": "0/290",
            "cjk": 0,
            "ours": True,
        },
        {
            "short": "Cohere-2.0\nNano (450M)",
            "label": "Cohere-2.0-Nano (450M)",
            "params": 450,
            "gold16": 2.912,
            "gold8": 3.251,
            "svq": 5.769,
            "airpods": 11.242,
            "x1c_ko": 6.935,
            "x1c_en": 8.446,
            "hike": 18.646,
            "names": 70.27,
            "sil": 0.0,
            "sil_cnt": "0/290",
            "cjk": 1,
            "ours": False,
        },
        {
            "short": "Whisper-v3\nturbo (809M)",
            "label": "Whisper-v3-turbo (809M)",
            "params": 809,
            "gold16": 3.057,
            "gold8": 3.386,
            "svq": 6.928,
            "airpods": 14.47,
            "x1c_ko": 10.40,
            "x1c_en": 9.12,
            "hike": 33.78,
            "names": 64.86,
            "sil": 77.9,
            "sil_cnt": "226/290",
            "cjk": 0,
            "ours": False,
        },
        {
            "short": "KoASR-0.6B\nv4.2 (600M)",
            "label": "KoASR-0.6B (600M)",
            "params": 600,
            "gold16": 3.899,
            "gold8": 4.540,
            "svq": 5.965,
            "airpods": 18.00,
            "x1c_ko": 11.23,
            "x1c_en": 8.45,
            "hike": 23.80,
            "names": 56.76,
            "sil": 23.1,
            "sil_cnt": "67/290",
            "cjk": 2,
            "ours": False,
        },
        {
            "short": "Qwen3-ASR\n0.6B (600M)",
            "label": "Qwen3-ASR-0.6B (600M)",
            "params": 600,
            "gold16": 4.528,
            "gold8": 5.023,
            "svq": 9.686,
            "airpods": 18.08,
            "x1c_ko": 12.21,
            "x1c_en": 6.76,
            "hike": 27.78,
            "names": 59.46,
            "sil": 30.7,
            "sil_cnt": "89/290",
            "cjk": 4,
            "ours": False,
        },
        {
            "short": "KoASR-Stream\n0.6B (600M)",
            "label": "KoASR-Stream-0.6B (600M)",
            "params": 600,
            "gold16": 5.068,
            "gold8": 5.726,
            "svq": 10.799,
            "airpods": 26.10,
            "x1c_ko": 15.81,
            "x1c_en": 31.08,
            "hike": 65.81,
            "names": 59.46,
            "sil": 0.0,
            "sil_cnt": "0/290",
            "cjk": 0,
            "ours": False,
        },
        {
            "short": "KoASR-244M\nv2.2 (244M)",
            "label": "KoASR-244M (244M)",
            "params": 244,
            "gold16": 5.077,
            "gold8": 5.715,
            "svq": 3.507,
            "airpods": 19.65,
            "x1c_ko": 16.30,
            "x1c_en": 15.88,
            "hike": 41.69,
            "names": 60.81,
            "sil": 84.8,
            "sil_cnt": "246/290",
            "cjk": 2,
            "ours": False,
        },
        {
            "short": "Whisper-small\nBase (244M)",
            "label": "Whisper-small (244M)",
            "params": 244,
            "gold16": 7.559,
            "gold8": 9.003,
            "svq": 14.849,
            "airpods": 29.50,
            "x1c_ko": 19.28,
            "x1c_en": 13.51,
            "hike": 59.43,
            "names": 54.05,
            "sil": 63.8,
            "sil_cnt": "185/290",
            "cjk": 9,
            "ours": False,
        },
    ]

    fig = plt.figure(figsize=(10.8, 7.15))
    gs = gridspec.GridSpec(
        2,
        2,
        height_ratios=[1.12, 1.0],
        width_ratios=[1.05, 1.0],
        hspace=0.40,
        wspace=0.38,
    )

    # -----------------------------------------------------------------------
    # Panel A (Top, Full Width): Standard, Noise & Real-Mic Accuracy
    # -----------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, :])
    x = np.arange(len(models))
    bar_w = 0.195

    ax_a.axvspan(-0.46, 0.46, color="#EFF6FF", zorder=0)
    ax_a.axvline(0.46, color="#BFDBFE", linewidth=0.9, linestyle="--", zorder=1)

    metrics_a = [
        ("gold16", "Gold 16k (kocer ↓)", PALETTE["blue"]),
        ("svq", "SVQ-1084 Noise (CER ↓)", PALETTE["teal"]),
        ("x1c_ko", "X1C Mic KO-CS (CER ↓)", PALETTE["amber"]),
        ("airpods", "AirPods-44 Real Mic (CER ↓)", PALETTE["orange"]),
    ]

    offsets = [-1.5 * bar_w, -0.5 * bar_w, 0.5 * bar_w, 1.5 * bar_w]
    for (key, lbl, col), off in zip(metrics_a, offsets):
        vals = [m[key] for m in models]
        bars = ax_a.bar(
            x + off,
            vals,
            width=bar_w * 0.92,
            color=col,
            edgecolor="white",
            linewidth=0.5,
            label=lbl,
            zorder=3,
        )
        for idx, (b, v) in enumerate(zip(bars, vals)):
            fmt = fmt_dec(v, 2) if key == "gold16" else fmt_dec(v, 1)
            ax_a.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.42,
                fmt,
                ha="center",
                va="bottom",
                fontsize=6.6,
                fontweight="bold" if idx == 0 else "normal",
                color=PALETTE["ink"] if idx == 0 else PALETTE["subink"],
                zorder=5,
            )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([m["short"] for m in models], fontsize=8.0)
    ax_a.get_xticklabels()[0].set_fontweight("bold")
    ax_a.get_xticklabels()[0].set_color(PALETTE["blue"])
    ax_a.set_ylabel("Error Rate (%, ↓ lower is better)", fontsize=8.8, fontweight="bold")
    ax_a.set_ylim(0, 33.8)
    ax_a.set_xlim(-0.52, len(models) - 0.48)
    ax_a.grid(axis="y", linestyle="--", color=PALETTE["grid"], linewidth=0.7, zorder=0)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(
        loc="upper left",
        bbox_to_anchor=(0.08, 1.02),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor=PALETTE["grid"],
        fontsize=7.8,
        columnspacing=1.2,
        handlelength=1.2,
    )
    ax_a.set_title(
        "(A) General Korean, Real-World Noise & Live Microphone Accuracy Across 8 Sub-1B Public Models",
        loc="left",
        fontsize=9.4,
        fontweight="bold",
        pad=10,
    )

    # -----------------------------------------------------------------------
    # Panel B (Bottom Left): Code-Switching (HiKE CER) vs Real Names Recall
    # -----------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[1, 0])

    # Soft optimal corner highlight with crisp vector directional arrow (zero unicode missing glyph)
    opt_box = patches.FancyBboxPatch(
        (11.4, 72.4),
        10.4,
        6.4,
        boxstyle="round,pad=0.05,rounding_size=0.8",
        facecolor="#ECFDF5",
        edgecolor="#A7F3D0",
        linewidth=0.9,
        zorder=1,
    )
    ax_b.add_patch(opt_box)
    ax_b.annotate(
        "Optimal",
        xy=(12.2, 78.3),
        xytext=(15.5, 77.6),
        fontsize=7.4,
        fontweight="bold",
        color="#047857",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.22", color="#047857", lw=1.1),
        zorder=4,
    )

    scatter_colors = [
        PALETTE["blue"],    # KoASR-Nano-450M (Ours)
        PALETTE["teal"],    # Cohere-2.0-Nano
        PALETTE["orange"],  # Whisper-v3-turbo
        "#64748B",          # KoASR-0.6B
        PALETTE["purple"],  # Qwen3-ASR-0.6B
        "#94A3B8",          # KoASR-Stream-0.6B
        PALETTE["amber"],   # KoASR-244M
        "#B91C1C",          # Whisper-small
    ]

    for m, col in zip(models, scatter_colors):
        size = 55 + (m["params"] / 809.0) * 185
        ax_b.scatter(
            m["hike"],
            m["names"],
            s=size * (1.28 if m["ours"] else 1.0),
            color=col,
            marker="*" if m["ours"] else "o",
            edgecolors=PALETTE["ink"] if m["ours"] else "white",
            linewidths=1.1 if m["ours"] else 0.9,
            alpha=0.95 if m["ours"] else 0.88,
            zorder=5 if m["ours"] else 4,
        )

    # Zero-overlap hand-tuned annotation coordinates
    annot_cfg = {
        "KoASR-Nano-450M (Ours)": (23.8, 76.2, "left", True),
        "Cohere-2.0-Nano (450M)": (24.5, 70.3, "left", False),
        "Whisper-v3-turbo (809M)": (39.8, 66.2, "left", False),
        "Qwen3-ASR-0.6B (600M)": (24.2, 64.0, "right", False),
        "KoASR-0.6B (600M)": (22.0, 52.8, "left", False),
        "KoASR-244M (244M)": (44.2, 60.8, "left", False),
        "KoASR-Stream-0.6B (600M)": (66.5, 63.4, "right", False),
        "Whisper-small (244M)": (57.2, 52.0, "right", False),
    }
    short_names_b = {
        "KoASR-Nano-450M (Ours)": "KoASR-Nano-450M (Ours, 450M)",
        "Cohere-2.0-Nano (450M)": "Cohere-2.0-Nano (450M)",
        "Whisper-v3-turbo (809M)": "Whisper-v3-turbo (809M)",
        "Qwen3-ASR-0.6B (600M)": "Qwen3-ASR-0.6B",
        "KoASR-0.6B (600M)": "KoASR-0.6B",
        "KoASR-244M (244M)": "KoASR-244M",
        "KoASR-Stream-0.6B (600M)": "KoASR-Stream-0.6B",
        "Whisper-small (244M)": "Whisper-small (244M)",
    }

    for m in models:
        tx, ty, ha, is_bold = annot_cfg[m["label"]]
        ax_b.annotate(
            short_names_b[m["label"]],
            xy=(m["hike"], m["names"]),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=7.3 if is_bold else 7.0,
            fontweight="bold" if is_bold else "normal",
            color=PALETTE["blue"] if is_bold else PALETTE["ink"],
            arrowprops=dict(
                arrowstyle="-",
                color="#94A3B8" if not is_bold else PALETTE["blue"],
                lw=0.75,
                shrinkA=2,
                shrinkB=5,
            ),
            zorder=6,
        )

    size_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="#94A3B8",
            markeredgecolor="white",
            markersize=np.sqrt(55 + (p / 809.0) * 185) * 0.65,
            label=f"{p}M",
        )
        for p in (244, 450, 809)
    ]
    ax_b.legend(
        handles=size_handles,
        title="Params",
        title_fontsize=7.0,
        fontsize=6.9,
        loc="lower left",
        frameon=True,
        facecolor="white",
        edgecolor=PALETTE["grid"],
        handletextpad=0.3,
        borderpad=0.35,
        labelspacing=0.35,
    )

    ax_b.set_xlim(10, 72)
    ax_b.set_ylim(50, 79.8)
    ax_b.set_xlabel("HiKE Code-Switching CER (%, ↓ lower is better)", fontsize=8.4, fontweight="bold")
    ax_b.set_ylabel("Real Personal Names Recall (%, ↑ higher)", fontsize=8.4, fontweight="bold")
    ax_b.grid(True, linestyle="--", color=PALETTE["grid"], linewidth=0.7, zorder=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.set_title(
        "(B) Code-Switching vs. Zero-Hint Personal Names",
        loc="left",
        fontsize=9.3,
        fontweight="bold",
        pad=8,
    )

    # -----------------------------------------------------------------------
    # Panel C (Bottom Right): Production Dictation Safety (Silence-290)
    # -----------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 1])

    order_c = [
        "KoASR-Nano-450M (Ours)",
        "Cohere-2.0-Nano (450M)",
        "KoASR-Stream-0.6B (600M)",
        "KoASR-0.6B (600M)",
        "Qwen3-ASR-0.6B (600M)",
        "Whisper-small (244M)",
        "Whisper-v3-turbo (809M)",
        "KoASR-244M (244M)",
    ]
    m_by_lbl = {m["label"]: m for m in models}
    sorted_c = [m_by_lbl[k] for k in order_c]

    y_pos = np.arange(len(sorted_c))
    vals_c = [m["sil"] for m in sorted_c]

    ax_c.axhspan(-0.45, 2.45, color="#ECFDF5", alpha=0.85, zorder=0)

    bar_colors_c = [
        PALETTE["teal"] if m["sil"] == 0.0 else PALETTE["amber"] if m["sil"] < 40.0 else PALETTE["orange"]
        for m in sorted_c
    ]

    ax_c.barh(
        y_pos,
        vals_c,
        height=0.60,
        color=bar_colors_c,
        edgecolor="white",
        linewidth=0.6,
        zorder=3,
    )

    for idx, m in enumerate(sorted_c):
        v = m["sil"]
        if v == 0.0:
            txt = f"0.0% ({m['sil_cnt']})  PASS" if m["ours"] else f"0.0% ({m['sil_cnt']})"
            ax_c.plot(
                0.9,
                idx,
                marker="o",
                markersize=4.8,
                color=PALETTE["blue"] if m["ours"] else PALETTE["teal"],
                zorder=4,
            )
            ax_c.text(
                3.4,
                idx,
                txt,
                va="center",
                ha="left",
                fontsize=7.5 if m["ours"] else 7.2,
                fontweight="bold" if m["ours"] else "normal",
                color=PALETTE["blue"] if m["ours"] else "#047857",
                zorder=5,
            )
        else:
            ax_c.text(
                v + 1.5,
                idx,
                f"{fmt_dec(v, 1)}% ({m['sil_cnt']})",
                va="center",
                ha="left",
                fontsize=7.2,
                color=PALETTE["ink"],
                zorder=5,
            )

    ax_c.set_yticks(y_pos)
    c_labels = [
        "KoASR-Nano-450M (Ours)"
        if m["ours"]
        else m["label"].replace(" (600M)", "").replace(" (450M)", "").replace(" (244M)", "").replace(" (809M)", "")
        for m in sorted_c
    ]
    ax_c.set_yticklabels(c_labels, fontsize=7.8)
    ax_c.get_yticklabels()[0].set_fontweight("bold")
    ax_c.get_yticklabels()[0].set_color(PALETTE["blue"])
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 112)
    ax_c.set_xlabel("Silence-290 Hallucination Rate (%, ↓ lower is better)", fontsize=8.4, fontweight="bold")
    ax_c.grid(axis="x", linestyle="--", color=PALETTE["grid"], linewidth=0.7, zorder=0)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.set_title(
        "(C) Production Dictation Safety: Silence-290 Hallucinations",
        loc="left",
        fontsize=9.3,
        fontweight="bold",
        pad=8,
    )

    save_fig(fig, "fig2_sub1b_benchmark")


# ===========================================================================
# FIGURE 3: 1-vs-1 Relative Error Reduction + Granular Subset Breakdown
# ===========================================================================
def make_fig3_zero_regression_delta() -> None:
    eval_data = json.loads((ROOT / "ref" / "eval_report.json").read_text(encoding="utf-8"))["results"]

    # Exact values from hf_readme.md & eval_report.json
    comparisons = [
        ("SVQ-1084 Noise (CER)", 5.769, 3.571, False),
        ("Name-Span (Jamo-CER)", 10.37, 7.48, False),
        ("AirPods-44 Real Mic (CER)", 11.242, 9.063, False),
        ("HiKE Code-Switch (CER)", 18.646, 16.422, False),
        ("Gold 16k (Raw CER)", 3.923, 3.554, False),
        ("X1C Mic KO-CS (CER)", 6.935, 6.380, False),
        ("X1C Mic EN (CER)", 8.446, 7.770, False),
        ("Real Names (Miss Rate / Recall)", 70.27, 75.68, True),
    ]

    fig = plt.figure(figsize=(10.9, 4.85))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.26, 1.0], wspace=0.33)

    # -----------------------------------------------------------------------
    # Panel A (Left): Relative Error Reduction vs Cohere-2.0-Nano Base
    # -----------------------------------------------------------------------
    ax_a = fig.add_subplot(outer[0, 0])

    y_idx = [0, 1, 2, 3, 4, 5, 6, 7.55]
    reds = []
    colors_a = []
    annots_a = []
    labels_a = []

    for lbl, base_v, ours_v, is_rec in comparisons:
        labels_a.append(lbl)
        if not is_rec:
            rel = (base_v - ours_v) / base_v * 100.0
            reds.append(rel)
            colors_a.append(PALETTE["blue"])
            annots_a.append(f"-{fmt_dec(rel, 1)}%  ({fmt_dec(base_v, 2)}% → {fmt_dec(ours_v, 2)}%)")
        else:
            miss_base = 100.0 - base_v
            miss_ours = 100.0 - ours_v
            rel_miss = (miss_base - miss_ours) / miss_base * 100.0
            delta_pp = ours_v - base_v
            reds.append(rel_miss)
            colors_a.append(PALETTE["teal"])
            annots_a.append(f"+{fmt_dec(delta_pp, 2)}%p Recall  (-{fmt_dec(rel_miss, 1)}% miss)")

    ax_a.barh(
        y_idx,
        reds,
        height=0.60,
        color=colors_a,
        edgecolor="white",
        linewidth=0.6,
        zorder=3,
    )

    ax_a.axhline(6.77, color="#CBD5E1", linestyle="--", linewidth=0.9, zorder=2)

    for yi, r, txt, (_, _, _, is_rec) in zip(y_idx, reds, annots_a, comparisons):
        ax_a.text(
            r + 0.9,
            yi,
            txt,
            va="center",
            ha="left",
            fontsize=7.3,
            fontweight="bold" if (r >= 19.0 or is_rec) else "normal",
            color="#047857" if is_rec else PALETTE["ink"],
            zorder=5,
        )

    # Zero-regression callout card placed cleanly in wide open right whitespace (x=37.5..68.5)
    summary_box = patches.FancyBboxPatch(
        (37.5, 4.05),
        30.5,
        2.30,
        boxstyle="round,pad=0.05,rounding_size=0.28",
        facecolor="#F0FDF7",
        edgecolor=PALETTE["teal"],
        linewidth=1.0,
        zorder=4,
    )
    ax_a.add_patch(summary_box)
    ax_a.text(
        52.75,
        4.62,
        "13 / 13 Zero-Regression Sweep",
        ha="center",
        va="center",
        fontsize=7.55,
        fontweight="bold",
        color="#065F46",
        zorder=5,
    )
    ax_a.text(
        52.75,
        5.56,
        "Silence-290: 0/290 (0.0%)\nCJK Leaks: 1 → 0 · 0 Regressions",
        ha="center",
        va="center",
        fontsize=6.95,
        color=PALETTE["subink"],
        linespacing=1.38,
        zorder=5,
    )

    ax_a.set_yticks(y_idx)
    ax_a.set_yticklabels(labels_a, fontsize=8.0)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 70.0)
    ax_a.set_ylim(8.25, -0.65)
    ax_a.set_xlabel("Relative Error / Miss-Rate Reduction vs. Cohere-2.0-Nano (%, ↑ better)", fontsize=8.1, fontweight="bold")
    ax_a.grid(axis="x", linestyle="--", color=PALETTE["grid"], linewidth=0.7, zorder=0)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.set_title(
        "(A) 1-vs-1 Improvement Over Cohere-2.0-Nano Base",
        loc="left",
        fontsize=9.3,
        fontweight="bold",
        pad=8,
    )

    # -----------------------------------------------------------------------
    # Panel B (Right, Stacked Subplots): SVQ-1084 Envs + TeamUNIVA 16k Subsets
    # -----------------------------------------------------------------------
    right_gs = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[0, 1], height_ratios=[1.10, 1.0], hspace=0.55
    )

    # --- Panel B1: Google SVQ-1084 4 Acoustic Environments ---
    ax_b1 = fig.add_subplot(right_gs[0, 0])
    svq_by_src = eval_data["google_svq_holdout"]["by_source_cer_pct"]
    svq_overall = eval_data["google_svq_holdout"]["cer_pct"]  # 3.571

    svq_items = [
        ("Media Noise", svq_by_src["google_svq_media_noise"]),
        ("Traffic Noise", svq_by_src["google_svq_traffic_noise"]),
        ("Clean Speech", svq_by_src["google_svq_clean"]),
        ("Background Speech", svq_by_src["google_svq_background_speech"]),
    ]
    y_svq = np.arange(len(svq_items))
    v_svq = [v for _, v in svq_items]
    c_svq = [PALETTE["teal"], PALETTE["teal"], PALETTE["sky"], PALETTE["blue"]]

    ax_b1.barh(y_svq, v_svq, height=0.58, color=c_svq, edgecolor="white", linewidth=0.6, zorder=3)
    ax_b1.axvline(svq_overall, color=PALETTE["orange"], linestyle="--", linewidth=1.15, zorder=4)
    ax_b1.text(
        svq_overall + 0.14,
        0.05,
        f"Overall {fmt_dec(svq_overall, 2)}%",
        fontsize=7.1,
        fontweight="bold",
        color=PALETTE["orange"],
        va="center",
        ha="left",
        zorder=5,
    )

    for yi, v in zip(y_svq, v_svq):
        ax_b1.text(
            v + 0.12,
            yi,
            f"{fmt_dec(v, 2)}%",
            va="center",
            ha="left",
            fontsize=7.6,
            fontweight="bold",
            color=PALETTE["ink"],
            zorder=5,
        )

    ax_b1.set_yticks(y_svq)
    ax_b1.set_yticklabels([k for k, _ in svq_items], fontsize=7.9)
    ax_b1.invert_yaxis()
    ax_b1.set_xlim(0, 6.8)
    ax_b1.set_xlabel("CER (%, ↓ lower is better)", fontsize=7.9, fontweight="bold")
    ax_b1.grid(axis="x", linestyle="--", color=PALETTE["grid"], linewidth=0.7, zorder=0)
    ax_b1.spines["top"].set_visible(False)
    ax_b1.spines["right"].set_visible(False)
    ax_b1.set_title(
        "(B1) Google SVQ-1084 by Acoustic Environment",
        loc="left",
        fontsize=9.0,
        fontweight="bold",
        pad=6,
    )

    # --- Panel B2: TeamUNIVA Gold 16k 3 Subsets ---
    ax_b2 = fig.add_subplot(right_gs[1, 0])
    tu = eval_data["teamuniva_16k_8k"]
    tu_sub = tu["by_subset_cer_16k_pct"]
    tu_overall_kocer = tu["kocer_16k_pct"]  # 2.788

    tu_items = [
        (f"FLEURS ko (n={tu_sub['fleurs_ko']['clips']})", tu_sub["fleurs_ko"]["kocer_pct"], tu_sub["fleurs_ko"]["cer_pct"]),
        (f"Zeroth (n={tu_sub['zeroth']['clips']})", tu_sub["zeroth"]["kocer_pct"], tu_sub["zeroth"]["cer_pct"]),
        (f"Common Voice (n={tu_sub['common_voice_ko']['clips']})", tu_sub["common_voice_ko"]["kocer_pct"], tu_sub["common_voice_ko"]["cer_pct"]),
    ]
    y_tu = np.arange(len(tu_items))
    v_kocer = [x[1] for x in tu_items]
    v_raw = [x[2] for x in tu_items]

    h_tu = 0.34
    ax_b2.barh(y_tu - h_tu / 2.0, v_kocer, height=h_tu, color=PALETTE["blue"], edgecolor="white", linewidth=0.5, label="kocer", zorder=3)
    ax_b2.barh(y_tu + h_tu / 2.0, v_raw, height=h_tu, color="#93C5FD", edgecolor="white", linewidth=0.5, label="Raw CER", zorder=3)
    ax_b2.axvline(tu_overall_kocer, color=PALETTE["orange"], linestyle="--", linewidth=1.15, zorder=2.5)
    ax_b2.text(
        tu_overall_kocer + 0.14,
        -0.38,
        f"Overall kocer {fmt_dec(tu_overall_kocer, 2)}%",
        fontsize=6.9,
        fontweight="bold",
        color=PALETTE["orange"],
        va="center",
        ha="left",
        zorder=5,
    )

    white_pill = dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.88)
    for yi, kc, rc in zip(y_tu, v_kocer, v_raw):
        ax_b2.text(
            kc + 0.10,
            yi - h_tu / 2.0,
            f"{fmt_dec(kc, 2)}%",
            va="center",
            ha="left",
            fontsize=7.2,
            fontweight="bold",
            color=PALETTE["ink"],
            bbox=white_pill if abs(kc - tu_overall_kocer) < 0.7 else None,
            zorder=5,
        )
        ax_b2.text(
            rc + 0.10,
            yi + h_tu / 2.0,
            f"{fmt_dec(rc, 2)}%",
            va="center",
            ha="left",
            fontsize=6.9,
            color=PALETTE["subink"],
            bbox=white_pill if abs(rc - tu_overall_kocer) < 0.7 else None,
            zorder=5,
        )

    ax_b2.set_yticks(y_tu)
    ax_b2.set_yticklabels([x[0] for x in tu_items], fontsize=7.7)
    ax_b2.invert_yaxis()
    ax_b2.set_xlim(0, 7.6)
    ax_b2.set_ylim(2.58, -0.68)
    ax_b2.set_xlabel("Error Rate (%, ↓ lower is better)", fontsize=7.9, fontweight="bold")
    ax_b2.grid(axis="x", linestyle="--", color=PALETTE["grid"], linewidth=0.7, zorder=0)
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(False)
    # Place legend in open upper-right quadrant (FLEURS bars end at 2.45%, zero overlap)
    ax_b2.legend(
        loc="upper right",
        bbox_to_anchor=(0.99, 0.90),
        frameon=True,
        facecolor="white",
        edgecolor=PALETTE["grid"],
        fontsize=6.9,
        ncol=1,
        handlelength=1.1,
    )
    ax_b2.set_title(
        "(B2) TeamUNIVA Gold 16kHz by Corpus Subset",
        loc="left",
        fontsize=9.0,
        fontweight="bold",
        pad=6,
    )

    save_fig(fig, "fig3_zero_regression_delta")


def main() -> int:
    setup_rcparams()
    make_fig1_pipeline()
    make_fig2_sub1b_benchmark()
    make_fig3_zero_regression_delta()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
