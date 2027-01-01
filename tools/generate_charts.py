#!/usr/bin/env python3
"""Generate 2x-retina publication charts for ArcFlash-Mistral5-4M-2x-Spark v1.3.0.

Run with:
    uv run --with matplotlib --with numpy python3 tools/generate_charts.py

Visual honesty convention (matching ArcFlash-DSV41-1214-4M-2x-Spark):
- SOLID bars / solid lines = Exact 5-bit target weights + pure FP8 KV (or paired unpruned reference)
- HATCHED (///) bars / dashed lines = max profile with decode-only 3.5-bit dense shadows
  (prefill and prompt NLL stay exact 5-bit) or self-reported reduced-quant external runs.

All measurements come directly from archived hardware runs on 2x NVIDIA DGX Spark (GB10, TP=2):
- SMB P6 v1.3.0 (bench-v13-final/smb, engine 97c5dcaefca1, commit 72f446aa23ed): Protocol 6 (1b4dde429f57),
  SparkIndex 2.3 = 95.0 (94.98 #1 on 1b4dde4 anchors, prefill=15.0 / decode=12.0 / concurrency=8.0 MAX, c4=19.9),
  160/160 FQ3P5, 47/47 Option-C, AF_GDP_OWNER_WO=1, AF_LAZY_NCCL=1, 6/6 caps (1M ctx + vision),
  12/12 Quality in 474.9 s (fastest), 24/24 needles (105.55 s), 41.43 s staggered C4 (3.98 s 1st TTFT),
  8/8+8/8 unified generation, 55.30 code (4/5) / 49.70 prose (5/5) / 65.19 structured (5/5, record),
  3,837 / 4,020 / 3,961 / 3,891 / 3,792 cold prefill, 1.08M-6.92M warm replay, 165.14 C8 median (166.8 peak, record)
- SMB P6 v1.2.0 (bench-v12/smb, engine 1167122463d1, commit 57447dd8): re-scored 94.52 SI 2.3 on 1b4dde4,
  12/12 Quality (478.3 s), 24/24 needles (106.53 s), 41.27 s staggered C4, 55.87/50.75/64.70 decode, 142.01 C8
- SMB P6 Mia v1.1 (bench-mia-v11/smb, stock MiaAI-Lab/NemoChonk-Engine@7d65671): Protocol 6 on same 2x Sparks,
  SparkIndex 2.3 = 78.01 on 1b4dde4, 5/6 caps, 12/12 Quality (516.8 s), 24/24 needles (130.60 s), 44.88 s staggered C4
  (21.29 s 1st TTFT), 50.47 / 43.30 / 49.58 decode, C1 44.88 / C2 70.41 / C4 112.88 / C8 106.98 (4.03 s TTFT)
- RB 0.4.1 v1.3.0 (bench-v13-final/rb, engine 97c5dcaefca1, commit 72f446aa23ed): 46/46 PASS (level: valid),
  99.0 / 92.0 Tool-Eval Hard Mode (new all-time record, 0 ungraded), 3,880.3 cold -> 133.9 ms warm (54.17x, record),
  58.53 C1d, 53.11 C1a, 110.92 C4, 158.60 C8, 241/585 ms TTFT, 52.5/117.3 ms ITL, 1.5531 NLL, 97.28% C8-vs-C1 (7/8 100%)
- RB 0.4.1 v1.2.0 (bench-v12/rb, engine 1167122463d1, commit 57447dd8): 46/46 PASS (level: valid),
  58.83 C1d, 52.88 C1a, 113.82 C4, 159.72 C8, 99/91 Tool-Eval, 52.63x 32K replay, 97.68% C8-vs-C1 parity
- RB 0.4.1 v1.1.0 (bench-v11/rb, engine ea850116ab53, commit 783df658): 46/46 PASS (level: valid),
  60.35 C1d, 52.64 C1a, 115.62 C4, 157.68 C8, 81.4 ms stagger, 98/89 Tool-Eval, 97.33% C8-vs-C1 parity
- ABBA #86 v1.1 (v11-pkg/gate_*): AF_MOE_HYBRID_M16=1 C4 115.43 -> 120.70 (+4.6%), C8 158.90 -> 167.67 (+5.5%)
- h2h-v2     (h2h-20261229-231549): ArcFlash max (dafb8c31d291) vs Stock Mia 0febf4b (0a1db92b7709)
- h2h8-v2    (h2h8-20261229-211650): ArcFlash max (5dc57182b22c) vs Stock Mia upstream (8 slots)
- checks-v2  (checks-20261229-222628): ArcFlash max (dafb8c31d291) vs sprint (PASSED, 236/236 crosstalk)
- pf4k-owner (pf4k-owner-20261229-195629): Opt-in spark-attic 26K + owner-local FFN (4a390f7844a8)
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "images"
OUT.mkdir(parents=True, exist_ok=True)

# Clean editorial light theme (aligned with ArcFlash-DSV41-1214-4M-2x-Spark)
BG_FIG   = "#ffffff"
BG_AX    = "#f8fafc"
GRID_C   = "#e2e8f0"
SPINE_C  = "#cbd5e1"
TXT_DARK = "#0f172a"
TXT_MID  = "#475569"
C_MIA    = "#94a3b8"   # neutral slate for Stock Mia upstream
C_SOLID  = "#047857"   # deep emerald for solid exact 5-bit / pure FP8 KV
C_TEAL   = "#0d9488"   # secondary teal
C_BLUE   = "#1d4ed8"   # royal blue for ArcFlash v1.1 max
C_SKY    = "#2563eb"   # bright blue for concurrency / active throughput
C_ATTIC  = "#ea580c"   # vibrant orange for opt-in spark-attic / 160/160
C_GREEN  = "#15803d"   # pass / target accent
C_AMBER  = "#d97706"   # caution / wait accent
C_RED    = "#dc2626"   # floor line
C_COMP   = "#cbd5e1"   # hatched self-reported external community bars

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": BG_FIG,
    "axes.facecolor": BG_AX,
    "axes.edgecolor": SPINE_C,
    "axes.linewidth": 0.9,
    "axes.labelcolor": TXT_DARK,
    "xtick.color": TXT_MID,
    "ytick.color": TXT_MID,
    "text.color": TXT_DARK,
    "savefig.facecolor": BG_FIG,
    "savefig.dpi": 200,
})


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.7, color=GRID_C, alpha=0.95)


# ---------------------------------------------------------------------------
# 1. Hero 4-panel Scorecard (images/scorecard.png)
# ---------------------------------------------------------------------------
def make_scorecard():
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.4))
    fig.suptitle(
        "ArcFlash Mistral 5 Flash v1.3.0 on 2x DGX Spark (GB10 TP=2 RoCE v2)",
        fontsize=15.5, fontweight="bold", y=0.975, color=TXT_DARK,
    )
    fig.text(
        0.5, 0.938,
        "SMB P6: 94.98 SI 2.3 (#1) | 4,020 32K PF | 65.2 Struct | 165.1 C8 | 105.6 s Needles | RB 0.4.1: 46/46 PASS, 99/92 Tool-Eval, 54.2x Replay",
        ha="center", fontsize=9.1, color=TXT_MID,
    )

    # Panel A: Cold Prefill (32K & 128K) - Exact 5-bit prefill (SOLID bars)
    ax = axes[0, 0]
    style_ax(ax, "y")
    labels = ["32K Cold Prefill", "128K Cold Prefill"]
    mia_v   = [3263.0, 3137.6]
    v13_v   = [4020.4, 3891.4]
    attic_v = [4096.6, 4002.5]
    x = np.arange(len(labels))
    w = 0.25
    b0 = ax.bar(x - w, mia_v,   w, color=C_MIA,   label="Stock Mia (Dec 29, 1.64M KV)")
    b1 = ax.bar(x,     v13_v,   w, color=C_SOLID, label="ArcFlash v1.3.0 SMB P6 (16K + GDP_OWNER_WO)")
    b2 = ax.bar(x + w, attic_v, w, color=C_ATTIC, label="ArcFlash + 26K chunks (exact 5-bit PF)")
    ax.axhline(4000, color=C_GREEN, linestyle="--", linewidth=1.1, alpha=0.8)
    ax.set_title("A. Cold Prefill Throughput (Exact 5-Bit Prefill, Solid)", fontsize=11.0, fontweight="bold", pad=10)
    ax.set_ylabel("Throughput (tok/s, higher is better)", fontsize=9.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax.set_ylim(2800, 4480)
    for rect, v in zip(b0, mia_v):
        ax.text(rect.get_x() + rect.get_width()/2, v + 28, f"{v:,.0f}", ha="center", va="bottom", fontsize=8.5, color=TXT_MID, fontweight="bold")
    for rect, v in zip(b1, v13_v):
        ax.text(rect.get_x() + rect.get_width()/2, v + 28, f"{v:,.0f}", ha="center", va="bottom", fontsize=8.8, color=C_SOLID, fontweight="bold")
    for rect, v in zip(b2, attic_v):
        ax.text(rect.get_x() + rect.get_width()/2, v + 28, f"{v:,.1f}", ha="center", va="bottom", fontsize=8.8, color=C_ATTIC, fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.94, edgecolor=SPINE_C)

    # Panel B: Independent & Paired Decode Throughput (hatched = 3.5-bit decode shadows in max)
    ax = axes[0, 1]
    style_ax(ax, "y")
    labels_b = ["SMB\nCode", "RB C1\nDraftable", "SMB\nStruct.", "RB C4\nAgg", "RB C8\nAgg", "SMB C8\nAgg"]
    vals_b   = [55.3, 58.5, 65.2, 110.9, 158.6, 165.1]
    cols_b   = [C_SKY, C_BLUE, C_SKY, C_BLUE, C_BLUE, C_ATTIC]
    x = np.arange(len(labels_b))
    bars_b = ax.bar(x, vals_b, width=0.58, color=cols_b, hatch="///", edgecolor="#ffffff", linewidth=0.9)
    ax.set_title("B. Verified Decode Throughput (v1.3.0 max 160/160, Hatched = 3.5b)", fontsize=10.3, fontweight="bold", pad=10)
    ax.set_ylabel("Tokens / sec (higher is better)", fontsize=9.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_b, fontsize=8.6, fontweight="bold")
    ax.set_ylim(0, 204)
    for rect, v, c in zip(bars_b, vals_b, cols_b):
        ax.text(rect.get_x() + rect.get_width()/2, v + 3.2, f"{v:.1f}", ha="center", va="bottom", fontsize=9.0, color=c, fontweight="bold")
    ax.legend(handles=[
        mpatches.Patch(facecolor=C_BLUE,  hatch="///", edgecolor="#ffffff", label="ReceiptBench 0.4.1 / SMB Protocol 6 (locked v1.3.0)"),
        mpatches.Patch(facecolor=C_ATTIC, hatch="///", edgecolor="#ffffff", label="SMB Protocol 6 C8 median 165.1 (peak 166.8 tok/s)"),
    ], loc="upper left", fontsize=7.8, framealpha=0.94, edgecolor=SPINE_C)

    # Panel C: Same-Hardware SMB P6 Wall-Time Wins (Stock Mia v1.1 vs ArcFlash v1.1 vs v1.3.0)
    ax = axes[1, 0]
    style_ax(ax, "y")
    labels_c = ["2-Hop Needles\n(24/24, s)", "Staggered C4\nWall (s)", "Staggered C4\n1st TTFT (s)"]
    mia_c = [130.60, 44.88, 21.29]
    v11_c = [165.18, 49.50,  4.03]
    v13_c = [105.55, 41.43,  3.98]
    x = np.arange(len(labels_c))
    w2 = 0.25
    b0 = ax.bar(x - w2, mia_c, w2, color=C_MIA,   label="Stock Mia v1.1 (7d65671)")
    b1 = ax.bar(x,      v11_c, w2, color=C_TEAL,  label="ArcFlash v1.1.0 (max)")
    b2 = ax.bar(x + w2, v13_c, w2, color=C_SOLID, label="ArcFlash v1.3.0 (max)")
    ax.set_title("C. SMB P6 Long-Context & Stagger Latency (lower is better)", fontsize=10.8, fontweight="bold", pad=10)
    ax.set_ylabel("Seconds (lower is better)", fontsize=9.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_c, fontsize=9.2, fontweight="bold")
    ax.set_ylim(0, 198)
    for rect, v in zip(b0, mia_c):
        ax.text(rect.get_x() + rect.get_width()/2, v + 3.0, f"{v:.1f}s", ha="center", va="bottom", fontsize=8.0, color=TXT_MID, fontweight="bold")
    for rect, v in zip(b1, v11_c):
        ax.text(rect.get_x() + rect.get_width()/2, v + 3.0, f"{v:.1f}s", ha="center", va="bottom", fontsize=8.0, color=C_TEAL, fontweight="bold")
    for rect, v in zip(b2, v13_c):
        ax.text(rect.get_x() + rect.get_width()/2, v + 3.0, f"{v:.1f}s", ha="center", va="bottom", fontsize=8.3, color=C_SOLID, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92, edgecolor=SPINE_C)

    # Panel D: v1.3.0 Verification & Feature Gates
    ax = axes[1, 1]
    ax.set_facecolor(BG_FIG)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("D. v1.3.0 Verification & Feature Gates (97c5dcaefca1)", fontsize=11.0, fontweight="bold", pad=10)
    gates = [
        ("[PASS] SparkModelBench:", "P6 (1b4dde4): 94.98 SI 2.3 (#1), PF/Dec/Conc MAX, 165.1 C8"),
        ("[PASS] ReceiptBench:",    "0.4.1: 46/46 valid, 99/92 Tool-Eval (record), 54.2x 32K replay"),
        ("[PASS] Quality & Needles:", "12/12 Quality in 474.9 s (fastest); 24/24 needles in 105.6 s"),
        ("[PASS] 0-ULP Prefill:",   "AF_GDP_OWNER_WO=1 -> 4,020 32K / 3,891 128K (16K chunks)"),
        ("[PASS] JSON + Tools:",    "mixed_str_ids (0/2,260 masked) + key-order preserve -> 99/92"),
        ("[PASS] Lazy NCCL + K:",   "AF_LAZY_NCCL (+500 MiB/rank) + ran_long_slice overlap K=2"),
        ("[PASS] Exact Profiles:",  "Exact 5-bit weights preserved in turbo, agents, quality, sprint"),
        ("[INFO] Scale:",           "750 commits, 73 src/af files, 215 knobs, 42 matrices"),
    ]
    y0 = 0.91
    for tag, desc in gates:
        is_info = tag.startswith("[INFO]")
        ax.text(0.01, y0, tag, fontsize=8.6, fontweight="bold", fontfamily="DejaVu Sans Mono",
                color=C_BLUE if is_info else C_SOLID, va="top", transform=ax.transAxes)
        ax.text(0.39, y0, desc, fontsize=8.3, color=TXT_DARK, va="top", transform=ax.transAxes)
        y0 -= 0.115

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT / "scorecard.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Cold Prefill Scaling 8K -> 256K (images/cold_prefill.png)
# ---------------------------------------------------------------------------
def make_cold_prefill():
    fig, ax = plt.subplots(figsize=(12.6, 5.8))
    style_ax(ax, "both")
    fig.suptitle(
        "Cold Prefill Scaling (8K to 256K) on 2x DGX Spark (TP=2)",
        fontsize=14.2, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.922,
        "All prefill paths run exact 5-bit weights (SOLID lines) | Zero cached tokens verified | 4.19M shared pure FP8 KV pool",
        ha="center", fontsize=9.5, color=TXT_MID,
    )

    depths = [0, 1, 2, 3, 4]
    labels = ["8K", "32K", "64K", "128K", "256K"]

    # Measured SMB Protocol 6 full curve (16K chunks + AF_GDP_OWNER_WO=1, locked v1.3.0)
    smb_v13 = [3837.5, 4020.4, 3961.3, 3891.4, 3792.1]
    # Paired ABBA points at 32K & 128K
    attic_pts_x = [1, 3]
    attic_pts_y = [4096.6, 4002.5]
    def_pts_x   = [1, 3]
    def_pts_y   = [3985.6, 3842.6]
    mia_pts_x   = [1, 3]
    mia_pts_y   = [3263.0, 3137.6]

    ax.axhline(4000, color=C_GREEN, linestyle="--", linewidth=1.1, alpha=0.75, zorder=1)
    ax.plot(depths, smb_v13, marker="o", markersize=8, linewidth=2.8, color=C_SOLID,
            label="ArcFlash v1.3.0 (SparkModelBench P6, 4.19M KV, 16K + AF_GDP_OWNER_WO=1)", zorder=4)
    ax.plot(attic_pts_x, attic_pts_y, marker="D", markersize=8, linewidth=2.4, color=C_ATTIC,
            label="ArcFlash + spark-attic (26,624-row chunks + owner-local FFN, paired)", zorder=5)
    ax.plot(def_pts_x, def_pts_y, marker="s", markersize=7, linewidth=2.0, linestyle=":", color=C_BLUE,
            label="ArcFlash Default max (paired vs Stock Mia, 0.0% control spread)", zorder=3)
    ax.plot(mia_pts_x, mia_pts_y, marker="X", markersize=8, linewidth=2.4, color=C_MIA,
            label="Stock Mia (Dec 29, 1.64M replicated KV, paired)", zorder=3)

    # Clean annotations
    for xi, yi in zip(depths, smb_v13):
        dy = -125 if xi in (1, 2, 3) else 65
        ax.text(xi, yi + dy, f"{yi:,.0f}", ha="center", va="center", fontsize=9.2, fontweight="bold", color=C_SOLID,
                bbox=dict(facecolor=BG_AX, edgecolor="none", pad=0.8))
    for xi, yi, tag in zip(attic_pts_x, attic_pts_y, ["4,097 (+25.5%)", "4,003 (+27.6%)"]):
        ax.text(xi, yi + 75, tag, ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=C_ATTIC,
                bbox=dict(facecolor=BG_AX, edgecolor="none", pad=0.8))
    ax.text(1, 3263.0 + 75, "3,263", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=TXT_MID)
    ax.text(3, 3137.6 - 75, "3,138", ha="center", va="top", fontsize=9.0, fontweight="bold", color=TXT_MID)

    ax.set_xticks(depths)
    ax.set_xticklabels(labels, fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Prompt Length (Zero Cached Tokens Verified)", fontsize=10)
    ax.set_ylabel("Cold Prefill Throughput (tok/s, higher is better)", fontsize=10)
    ax.set_ylim(2750, 4420)
    ax.set_xlim(-0.25, 4.25)
    ax.legend(loc="lower left", fontsize=8.4, framealpha=0.95, edgecolor=SPINE_C)

    plt.tight_layout(rect=[0, 0.01, 1, 0.89])
    fig.savefig(OUT / "cold_prefill.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Warm Prefix Cache Replay 8K -> 256K (images/warm_prefix_replay.png)
# ---------------------------------------------------------------------------
def make_warm_prefix_replay():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.suptitle(
        "Warm Prefix Cache Replay (8K to 256K) on 2x DGX Spark (ArcFlash v1.3.0)",
        fontsize=14.0, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.922,
        "Measured SparkModelBench Protocol 6 immediate replay (4.19M split FP8 KV pool, AF_SESSION_DISK=0) | Up to 6.92M tok/s (19.0 ms at 128K)",
        ha="center", fontsize=9.4, color=TXT_MID,
    )

    labels = ["8K", "32K", "64K", "128K", "256K"]
    x = np.arange(len(labels))
    ttft_ms = [8.0, 11.0, 18.0, 19.0, 54.0]
    speed_m = [1.08, 2.93, 3.65, 6.92, 4.90]

    # Left: Warm TTFT (ms, lower is better)
    style_ax(ax1, "y")
    b1 = ax1.bar(x, ttft_ms, width=0.52, color=C_SOLID)
    ax1.set_title("A. Warm Prefix Replay TTFT (milliseconds, lower is better)", fontsize=10.8, fontweight="bold", pad=8)
    ax1.set_ylabel("Time to First Token (ms)", fontsize=9.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 66)
    for r, v in zip(b1, ttft_ms):
        ax1.text(r.get_x() + r.get_width()/2, v + 1.1, f"{v:.1f} ms", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=C_SOLID)

    # Right: Effective Warm Replay Rate (M tok/s)
    style_ax(ax2, "y")
    b2 = ax2.bar(x, speed_m, width=0.52, color=C_BLUE)
    ax2.set_title("B. Effective Warm Replay Rate (million tok/s, higher is better)", fontsize=10.8, fontweight="bold", pad=8)
    ax2.set_ylabel("Effective Throughput (Million tok/s)", fontsize=9.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 8.5)
    for r, v in zip(b2, speed_m):
        ax2.text(r.get_x() + r.get_width()/2, v + 0.16, f"{v:.2f}M\ntok/s", ha="center", va="bottom", fontsize=8.9, fontweight="bold", color=C_BLUE)

    fig.text(
        0.5, 0.015,
        "ReceiptBench 0.4.1 32K prefix replay independently verified 54.17x speedup (7,250.8 ms cold -> 133.9 ms warm, 99.94% reuse, replay parity match: true).",
        ha="center", fontsize=8.3, color=TXT_MID,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.89])
    fig.savefig(OUT / "warm_prefix_replay.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Multi-Stream Concurrency Scaling C1 -> C8 (images/concurrency_scaling.png)
# ---------------------------------------------------------------------------
def make_concurrency_scaling():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.3))
    fig.suptitle(
        "Multi-Stream Concurrency Scaling (1 to 8 Clients) on 2x DGX Spark (TP=2)",
        fontsize=14.0, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.922,
        "SparkModelBench Protocol 6 + ReceiptBench 0.4.1 SparkLab vs Stock Mia v1.1 (7d65671) | Hatched = v1.3.0 max (160/160 FQ3P5 + SAME_BITS Blackwell)",
        ha="center", fontsize=9.1, color=TXT_MID,
    )

    # Left: Aggregate tok/s across C1, C2, C4, C8
    style_ax(ax1, "both")
    xs = [1, 2, 4, 8]
    smb_agg = [48.70, 73.36, 110.50, 165.14]
    rb_xs   = [1, 4, 8]
    rb_agg  = [58.53, 110.92, 158.60]
    mia_xs  = [1, 2, 4, 8]
    mia_agg = [44.88, 70.41, 112.88, 106.98]

    ax1.plot(rb_xs,  rb_agg,  marker="D", markersize=8, linewidth=2.6, linestyle="--", color=C_ATTIC, label="ArcFlash v1.3.0 (ReceiptBench 0.4.1 SparkLab, 46/46 PASS)")
    ax1.plot(xs,     smb_agg, marker="o", markersize=8, linewidth=2.6, linestyle="--", color=C_BLUE,  label="ArcFlash v1.3.0 (SMB P6 median, C8 r3=166.8 / C4 r1=116.9)")
    ax1.plot(mia_xs, mia_agg, marker="X", markersize=8, linewidth=2.2, linestyle="-",  color=C_MIA,   label="Stock Mia v1.1 (7d65671, same-hardware SMB P6)")

    ax1.text(1, 58.53 + 5.5, "58.5", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_ATTIC)
    ax1.text(4, 110.92 + 5.5, "110.9", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_ATTIC)
    ax1.text(8, 158.60 - 11.5, "158.6", ha="center", va="top", fontsize=8.8, fontweight="bold", color=C_ATTIC)
    ax1.text(2, 73.36 + 5.5, "73.4", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_BLUE)
    ax1.text(8, 165.14 + 5.5, "165.1", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_BLUE)
    for x, y in zip(mia_xs, mia_agg):
        dy = -9.5 if x != 4 else -13.0
        ax1.text(x, y + dy, f"{y:.1f}", ha="center", va="top", fontsize=8.4, fontweight="bold", color=TXT_MID)

    ax1.set_xticks(xs)
    ax1.set_xticklabels(["C=1", "C=2", "C=4", "C=8"], fontsize=10, fontweight="bold")
    ax1.set_ylabel("Aggregate Throughput (tok/s, higher is better)", fontsize=9.5)
    ax1.set_title("A. Aggregate Serving Throughput (C=1 to C=8)", fontsize=10.8, fontweight="bold", pad=8)
    ax1.set_ylim(20, 198)
    ax1.legend(loc="upper left", fontsize=7.8, framealpha=0.95, edgecolor=SPINE_C)

    # Right: Per-stream speed & TTFT (SMB Protocol 6)
    style_ax(ax2, "y")
    x = np.arange(4)
    per_stream = [51.05, 39.92, 30.52, 22.89]
    ttfts      = [0.26, 0.32, 0.42, 0.82]
    bars = ax2.bar(x, per_stream, width=0.52, color=C_BLUE, hatch="///", edgecolor="#ffffff", linewidth=0.9)
    ax2.set_title("B. Per-Stream Decode Speed & TTFT (SMB Protocol 6)", fontsize=10.8, fontweight="bold", pad=8)
    ax2.set_ylabel("Per-Stream Decode Speed (tok/s)", fontsize=9.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["C=1", "C=2", "C=4", "C=8"], fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 68)
    for r, v, t in zip(bars, per_stream, ttfts):
        ax2.text(r.get_x() + r.get_width()/2, v + 1.4, f"{v:.1f} tok/s\n({t:.2f}s TTFT)", ha="center", va="bottom",
                 fontsize=8.6, fontweight="bold", color=C_BLUE)

    plt.tight_layout(rect=[0, 0.01, 1, 0.89])
    fig.savefig(OUT / "concurrency_scaling.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Shared FP8 KV Pool Capacity Horizontal Bars (images/kv_capacity.png)
# ---------------------------------------------------------------------------
def make_kv_capacity():
    fig, ax = plt.subplots(figsize=(12.6, 4.3))
    style_ax(ax, "x")
    fig.suptitle(
        "Shared FP8 KV + Indexer Pool Capacity on 2x DGX Spark (1M Native Context)",
        fontsize=14.0, fontweight="bold", y=0.96,
    )
    fig.text(
        0.5, 0.885,
        "Solid = Exact 5-bit weights + Pure FP8 KV | Hatched (///) = Decode-only 3.5-bit dense shadows (prefill stays exact 5-bit)",
        ha="center", fontsize=9.3, color=TXT_MID,
    )

    labels = [
        "Stock Mia v1.1 (7d65671, 4 slots, replicated)",
        "ArcFlash v1.3.0 sprint (8 slots, replicated)",
        "ArcFlash v1.3.0 max (8 slots, split FP8 KV)",
        "ArcFlash v1.3.0 turbo / quality / agents (8 slots, split FP8 KV)",
    ]
    vals = [1.6384, 1.6384, 4.194304, 4.194304]
    cols = [C_MIA, C_TEAL, C_BLUE, C_SOLID]
    hatches = ["", "", "///", ""]
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, height=0.58, color=cols)
    for b, ht in zip(bars, hatches):
        if ht:
            b.set_hatch(ht)
            b.set_edgecolor("#ffffff")
            b.set_linewidth(0.9)
    notes = [
        "1.64M tokens (13.09 GiB/rank)",
        "1.64M tokens (exact reference)",
        "4.19M tokens (2.56x, deterministic 160/160 w/ attic)",
        "4.19M tokens (2.56x, exact 5-bit weights)",
    ]
    for b, v, note, col in zip(bars, vals, notes, [TXT_MID, C_TEAL, C_BLUE, C_SOLID]):
        ax.text(v + 0.08, b.get_y() + b.get_height()/2, note, va="center", ha="left", fontsize=9.0, fontweight="bold", color=col)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.2, fontweight="bold")
    ax.set_xlim(0, 8.7)
    ax.set_xlabel("Total Live Shared Pure FP8 KV + Indexer Pool Capacity (Million Tokens)", fontsize=9.5)
    plt.tight_layout(rect=[0, 0.01, 1, 0.85])
    fig.savefig(OUT / "kv_capacity.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Group Delivery & Last-Client TTFT (images/group_delivery_ttft.png)
# ---------------------------------------------------------------------------
def make_group_delivery():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))
    fig.suptitle(
        "Multi-Client Serving: Group Delivery & Tail Wait (Stock Mia vs ArcFlash v1.3.0)",
        fontsize=14, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.922,
        "Paired same-hardware benchmarks on 2x DGX Spark | Burst scheduling + prompt packing eliminates 24-27s startup stalls",
        ha="center", fontsize=9.5, color=TXT_MID,
    )

    style_ax(ax1, "y")
    cats = ["1 Client", "4 Clients", "8 Clients", "8 Clients\n+ System"]
    mia = [42.7, 76.7, 94.6, 56.7]
    af  = [44.5, 97.9, 136.3, 107.4]
    x = np.arange(len(cats))
    w = 0.35
    b1 = ax1.bar(x - w/2, mia, w, color=C_MIA,  label="Stock Mia (Dec 29)")
    b2 = ax1.bar(x + w/2, af,  w, color=C_BLUE, hatch="///", edgecolor="#ffffff", linewidth=0.9, label="ArcFlash Default max (paired)")
    ax1.set_title("End-to-End Group Delivery (tokens/sec)", fontsize=11, fontweight="bold", pad=8)
    ax1.set_ylabel("Tokens / sec (request start to last token)", fontsize=9.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0, 188)
    for r, v in zip(b1, mia):
        ax1.text(r.get_x() + r.get_width()/2, v + 2.5, f"{v:.1f}", ha="center", va="bottom", fontsize=9, color=TXT_MID, fontweight="bold")
    for r, v, d, c in zip(b2, af, ["+5.0%\nnoisy", "+27.4%\nWIN", "+44.0%\nWIN", "+89.4%\nWIN"], [C_AMBER, C_BLUE, C_BLUE, C_BLUE]):
        ax1.text(r.get_x() + r.get_width()/2, v + 2.5, f"{v:.1f}\n{d}", ha="center", va="bottom", fontsize=8.5, color=c, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.2, framealpha=0.92, edgecolor=SPINE_C)

    style_ax(ax2, "x")
    cats2 = ["8 Clients\n+ System", "8 Clients", "4 Clients"]
    mia2 = [27.05, 23.94, 9.09]
    af2  = [ 6.06,  2.77, 1.53]
    y = np.arange(len(cats2))
    h = 0.34
    r1 = ax2.barh(y + h/2, mia2, h, color=C_MIA,   label="Stock Mia (Dec 29)")
    r2 = ax2.barh(y - h/2, af2,  h, color=C_SOLID, label="ArcFlash Default max (paired)")
    ax2.set_title("Last-Client Wait Time (TTFT, lower is better)", fontsize=11, fontweight="bold", pad=8)
    ax2.set_xlabel("Seconds until last client sees first token", fontsize=9.5)
    ax2.set_yticks(y)
    ax2.set_yticklabels(cats2, fontsize=9.5, fontweight="bold")
    ax2.set_xlim(0, 34.0)
    for r, v in zip(r1, mia2):
        ax2.text(v + 0.45, r.get_y() + r.get_height()/2, f"{v:.2f} s", va="center", ha="left", fontsize=9.2, color=TXT_MID, fontweight="bold")
    for r, v, m in zip(r2, af2, ["4.5x faster", "8.7x faster", "5.9x faster"]):
        ax2.text(v + 0.45, r.get_y() + r.get_height()/2, f"{v:.2f} s ({m})", va="center", ha="left", fontsize=9.2, color=C_SOLID, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.6, framealpha=0.92, edgecolor=SPINE_C)

    fig.text(
        0.5, 0.015,
        "v1.3.0 adds AF_GDP_OWNER_WO=1 + AF_LAZY_NCCL=1 + ran_long_slice overlap K=2: SMB C8 hits 165.14 tok/s median (166.8 peak), SMB Staggered C4 41.43 s.",
        ha="center", fontsize=8.1, color=TXT_MID,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.89])
    fig.savefig(OUT / "group_delivery_ttft.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 7. Smoothness, Lockstep Startup & Stability (images/smoothness_stability.png)
# ---------------------------------------------------------------------------
def make_smoothness_stability():
    fig = plt.figure(figsize=(13.5, 7.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.42, wspace=0.28)
    fig.suptitle(
        "Smoothness, Lockstep Startup & Production Stability (Measured v1.3.0)",
        fontsize=14.5, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.93,
        "Measured request timestamps on 2x DGX Spark: startup wait vs simultaneous streaming window, startup spread, and inter-token consistency",
        ha="center", fontsize=9.5, color=TXT_MID,
    )

    ax_top = fig.add_subplot(gs[0, :])
    style_ax(ax_top, "x")
    rows = [
        ("8 Clients · ArcFlash max", 2.77, 19.88, 7.41, 30.06, "30.1 s total (-13.2 s, 2.77 s last TTFT)"),
        ("8 Clients · Stock Mia",    23.94, 0.0,  19.33, 43.27, "43.3 s total (0 all-8 overlaps)"),
        ("4 Clients · ArcFlash max", 1.53, 17.41, 1.98, 20.92, "20.9 s total (-5.8 s, 7.3 ms lockstep)"),
        ("4 Clients · Stock Mia",    9.09,  9.56, 8.05, 26.70, "26.7 s total (4.71 s startup spread)"),
    ]
    ys = [0, 1, 2.4, 3.4]
    h = 0.62
    for y, (lbl, wait, ov, tail, tot, note) in zip(ys, rows):
        ax_top.barh(y, wait, height=h, left=0, color=C_AMBER, alpha=0.88)
        if ov > 0:
            ax_top.barh(y, ov, height=h, left=wait, color=C_SOLID, alpha=0.92)
        ax_top.barh(y, tail, height=h, left=wait + ov, color="#94a3b8", alpha=0.75)
        if wait >= 6.0:
            ax_top.text(wait / 2, y, f"wait {wait:.1f}s", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#ffffff")
        if ov >= 12.0:
            ax_top.text(wait + ov / 2, y, f"all streaming together: {ov:.1f}s", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#ffffff")
        elif ov >= 7.0:
            ax_top.text(wait + ov / 2, y, f"streaming: {ov:.1f}s", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#ffffff")
        col = C_SOLID if "ArcFlash" in lbl else TXT_MID
        ax_top.text(tot + 0.5, y, note, ha="left", va="center", fontsize=8.7, fontweight="bold", color=col)

    ax_top.set_yticks(ys)
    ax_top.set_yticklabels([r[0] for r in rows], fontsize=9.3, fontweight="bold")
    ax_top.set_xlim(0, 62.0)
    ax_top.set_xlabel("Elapsed Wall Time from Request Burst Start (seconds)", fontsize=9.3)
    ax_top.set_title("1. Multi-Client Timeline Anatomy: Startup Wait vs Synchronized Streaming Window", fontsize=11, fontweight="bold", pad=8)
    ax_top.legend(handles=[
        mpatches.Patch(color=C_AMBER, alpha=0.88, label="Staggered startup wait (0 -> last client TTFT)"),
        mpatches.Patch(color=C_SOLID, alpha=0.92, label="All clients streaming simultaneously"),
        mpatches.Patch(color="#94a3b8", alpha=0.75, label="Tail drain (partial clients finishing)"),
    ], loc="upper right", fontsize=8.3, framealpha=0.95, edgecolor=SPINE_C)

    ax_bl = fig.add_subplot(gs[1, 0])
    style_ax(ax_bl, "x")
    db_rows = [
        ("8 Clients ArcFlash", 1.76, 2.77, C_SOLID, "1.76 -> 2.77s (1.01s, 13x tighter)"),
        ("8 Clients Mia",     10.57, 23.94, C_MIA,  "10.57 -> 23.94s (13.4s spread)"),
        ("4 Clients ArcFlash", 1.53, 1.53, C_SOLID, "1.53 -> 1.53s (7.3 ms lockstep!)"),
        ("4 Clients Mia",      4.38,  9.09, C_MIA,  "4.38 -> 9.09s (4.71s spread)"),
    ]
    for i, (lbl, m, l, col, txt) in enumerate(db_rows):
        ax_bl.plot([m, l], [i, i], color=col, linewidth=4.0, solid_capstyle="round", zorder=3)
        ax_bl.scatter([m], [i], color=col, s=55, zorder=4)
        ax_bl.scatter([l], [i], color=C_AMBER if col == C_MIA else C_GREEN, s=60, zorder=5)
        ax_bl.text(l + 0.9, i, txt, va="center", ha="left", fontsize=8.3,
                   fontweight="bold" if col == C_SOLID else "normal", color=C_SOLID if col == C_SOLID else TXT_MID)
    ax_bl.set_yticks(range(len(db_rows)))
    ax_bl.set_yticklabels([r[0] for r in db_rows], fontsize=9.0, fontweight="bold")
    ax_bl.set_xlim(0, 41.0)
    ax_bl.set_xlabel("Time to First Token (seconds)", fontsize=9.2)
    ax_bl.set_title("2. Client Startup Spread (Median -> Last TTFT)", fontsize=10.8, fontweight="bold", pad=8)

    ax_br = fig.add_subplot(gs[1, 1])
    style_ax(ax_br, "y")
    cats_g = ["1-Client p95 Gap\n(ms, lower better)", "4-Client p95 Gap\n(ms, lower better)"]
    x = np.arange(2)
    w = 0.34
    b1 = ax_br.bar(x - w/2, [55.8, 106.5], w, color=C_MIA,   label="Stock Mia (Dec 29)")
    b2 = ax_br.bar(x + w/2, [51.1,  97.0], w, color=C_SOLID, label="ArcFlash Default max (paired)")
    ax_br.set_title("3. Steady Inter-Token p95 Gap (lower = smoother)", fontsize=10.8, fontweight="bold", pad=8)
    ax_br.set_ylabel("p95 Inter-Token Gap (ms)", fontsize=9.2)
    ax_br.set_xticks(x)
    ax_br.set_xticklabels(cats_g, fontsize=9.2, fontweight="bold")
    ax_br.set_ylim(0, 158)
    for r, v in zip(b1, [55.8, 106.5]):
        ax_br.text(r.get_x() + r.get_width()/2, v + 2.5, f"{v:.1f} ms", ha="center", va="bottom", fontsize=8.8, color=TXT_MID, fontweight="bold")
    for r, v, d in zip(b2, [51.1, 97.0], ["-8.4%", "-8.9%"]):
        ax_br.text(r.get_x() + r.get_width()/2, v + 2.5, f"{v:.1f} ms\n({d})", ha="center", va="bottom", fontsize=8.8, color=C_SOLID, fontweight="bold")
    ax_br.text(0.50, 0.96, "v1.3.0 Stag C4: 41.4 s (3.98 s 1st TTFT, 0.17 s gap)\nRB C8 p95 ITL: 117.3 ms (-20.9% vs v1.1) | opt-in GAP_CAP",
               transform=ax_br.transAxes, ha="center", va="top", fontsize=7.5, fontweight="bold", color=C_GREEN,
               bbox=dict(boxstyle="round,pad=0.25", facecolor="#ecfdf5", edgecolor="#a7f3d0"))
    ax_br.legend(loc="upper left", bbox_to_anchor=(0.01, 0.78), fontsize=8.2, framealpha=0.92, edgecolor=SPINE_C)

    fig.subplots_adjust(left=0.19, right=0.97, top=0.86, bottom=0.08)
    fig.savefig(OUT / "smoothness_stability.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 8. Lowest Free RAM Headroom Across v1.1 Runs (images/kv_memory_headroom.png)
# ---------------------------------------------------------------------------
def make_kv_memory():
    fig, ax = plt.subplots(figsize=(12.8, 5.3))
    style_ax(ax, "y")
    fig.suptitle(
        "Unified RAM Headroom Across Measured v1.3.0 Runs (2x DGX Spark)",
        fontsize=14, fontweight="bold", y=0.97,
    )
    fig.text(
        0.5, 0.915,
        "Measured Linux MemAvailable on 2x 128 GB UMA Sparks | 4.19M split FP8 KV + AF_LAZY_NCCL=1 (+~500 MiB/rank) + AF_GDP_OWNER_WO=1 (+172.8 MiB/rank)",
        ha="center", fontsize=9.0, color=TXT_MID,
    )

    runs = [
        "Stock Mia\n(Dec 29, 1.64M KV)",
        "Portable max\n(Reserve 5 GiB)",
        "v1.3.0 160/160\nReady (Booted)",
        "v1.3.0 160/160\nPost-256K PF",
        "600K Context\nStress (2.41M KV)",
        "v1.3.0 160/160\nPost-SMB+1M+C8",
    ]
    r0 = [7.81, 3.93, 4.80, 3.80, 3.59, 2.60]
    r1 = [5.42, 4.71, 5.50, 4.40, 4.64, 3.30]
    x = np.arange(len(runs))
    w = 0.35
    b0 = ax.bar(x - w/2, r0, w, color=C_BLUE, label="ArcFlash Rank 0 (primary, API head)")
    b1 = ax.bar(x + w/2, r1, w, color=C_TEAL, label="ArcFlash Rank 1 (worker)")
    b0[0].set_color(C_MIA); b1[0].set_color("#cbd5e1")
    ax.axhline(3.0, color=C_AMBER, linestyle="--", linewidth=1.2, label="3.0 GiB target headroom")
    ax.axhline(2.0, color=C_RED,   linestyle=":",  linewidth=1.3, label="2.0 GiB memguard floor")
    ax.set_ylabel("Observed MemAvailable (GiB)", fontsize=9.6)
    ax.set_xticks(x)
    ax.set_xticklabels(runs, fontsize=8.8, fontweight="bold")
    ax.set_ylim(0, 9.4)
    for r, v in zip(b0, r0):
        ax.text(r.get_x() + r.get_width()/2, v + 0.14, f"{v:.2f}", ha="center", va="bottom", fontsize=8.7, color=TXT_DARK, fontweight="bold")
    for r, v in zip(b1, r1):
        ax.text(r.get_x() + r.get_width()/2, v + 0.14, f"{v:.2f}", ha="center", va="bottom", fontsize=8.7, color=TXT_MID, fontweight="bold")
    ax.legend(handles=[
        mpatches.Patch(color=C_BLUE, label="ArcFlash v1.3.0 Rank 0 (measured)"),
        mpatches.Patch(color=C_TEAL, label="ArcFlash v1.3.0 Rank 1 (measured)"),
        mpatches.Patch(color=C_MIA,  label="Stock Mia (Dec 29, R0 / R1)"),
        plt.Line2D([0], [0], color=C_AMBER, linestyle="--", linewidth=1.2, label="3.0 GiB steady target"),
        plt.Line2D([0], [0], color=C_RED,   linestyle=":",  linewidth=1.3, label="2.0 GiB memguard floor"),
    ], loc="upper right", fontsize=8.1, framealpha=0.95, edgecolor=SPINE_C)

    fig.text(
        0.5, 0.014,
        "Note: v1.3.0 160/160 FQ3P5 + AF_LAZY_NCCL=1 + AF_GDP_OWNER_WO=1 holds 3.8/4.4 GiB post-256K and 2.6/3.3 GiB after full SMB P6 + live 1M probe + C8 (0 OOMs).",
        ha="center", fontsize=7.9, color=TXT_MID,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.88])
    fig.savefig(OUT / "kv_memory_headroom.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 9. Quality, Likelihood & Batch Parity (images/quality_verification.png)
# ---------------------------------------------------------------------------
def make_quality():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.suptitle(
        "Quality Verification: NLL Drift, Batch Parity & Agreement (ArcFlash v1.3.0)",
        fontsize=14, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.92,
        "SMB P6: 12/12 Quality (474.9 s), 24/24 needles (105.6 s), 0.9173 NLL, 8/8+8/8 gen | RB 0.4.1: 46/46 PASS (valid), 99/92 Tool-Eval (record)",
        ha="center", fontsize=9.0, color=TXT_MID,
    )

    style_ax(ax1, "x")
    tests = ["32K Interleaved\n(paused prefill)", "128K Interleaved\n(paused prefill)", "64K Long Text\n(prompt NLL)", "16K Multi-Turn\n(3 turns)"]
    deltas = [-0.000735, -0.000202, 0.000255, -0.001629]
    colors = [C_AMBER if d > 0 else C_SOLID for d in deltas]
    y = np.arange(len(tests))
    bars = ax1.barh(y, [d * 1000 for d in deltas], height=0.52, color=colors)
    ax1.axvline(0, color=TXT_DARK, linewidth=1.0)
    ax1.set_title("Delta NLL vs Exact Reference (millinats/token, lower is better)", fontsize=10.5, fontweight="bold", pad=8)
    ax1.set_xlabel("Delta NLL (millinats / token)", fontsize=9.5)
    ax1.set_yticks(y)
    ax1.set_yticklabels(tests, fontsize=9.3, fontweight="bold")
    ax1.set_xlim(-2.35, 1.35)
    for r, d in zip(bars, deltas):
        val = d * 1000
        ha = "left" if val >= 0 else "right"
        pad = 0.06 if val >= 0 else -0.06
        ax1.text(val + pad, r.get_y() + r.get_height()/2, f"{d:+.6f}", va="center", ha=ha, fontsize=9.0, fontweight="bold", color=TXT_DARK)

    style_ax(ax2, "y")
    modes = ["1-Client\nPF vs Dec", "8-Client\nPF vs Dec", "v1.3.0 RB\nC8 vs C1", "v1.3-rc1 RB\nC8 vs C1"]
    vals  = [97.66, 96.73, 97.28, 99.61]
    cols  = [C_BLUE, C_SKY, C_AMBER, C_SOLID]
    x = np.arange(len(modes))
    bars2 = ax2.bar(x, vals, width=0.54, color=cols)
    ax2.axhline(98.0, color=C_GREEN, linestyle="--", linewidth=1.0, alpha=0.75, label="98% RB strict parity bar")
    ax2.set_title("Top-1 Token Agreement & Batch Parity (%)", fontsize=10.5, fontweight="bold", pad=8)
    ax2.set_ylabel("Top-1 Token Match (%)", fontsize=9.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(modes, fontsize=8.8, fontweight="bold")
    ax2.set_ylim(94.5, 101.2)
    for r, v in zip(bars2, vals):
        ax2.text(r.get_x() + r.get_width()/2, v - 0.35, f"{v:.2f}%", ha="center", va="top", fontsize=9.1, color="#ffffff", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.2, framealpha=0.92, edgecolor=SPINE_C)

    fig.text(
        0.5, 0.014,
        "v1.3.0 RB C8-vs-C1 greedy parity: 250/257 (97.28%; 7/8 prompts matched 100.0%, prompt #6 21/28; bundle passed 46/46 valid). Use turbo/quality for exact 5-bit decode.",
        ha="center", fontsize=8.0, color=TXT_MID,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.89])
    fig.savefig(OUT / "quality_verification.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 10. 2x DGX Spark Ecosystem Comparison (images/competition_comparison.png)
# ---------------------------------------------------------------------------
def make_competition_comparison():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 6.0))
    fig.suptitle(
        "2x DGX Spark Ecosystem Comparison: NemoChonk-Flash-422B (TP=2)",
        fontsize=14.2, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.922,
        "Solid = Paired exact-5b prefill / Stock Mia | Colored Hatched = ArcFlash v1.3.0 decode (3.5b shadows) | Grey Hatched = Self-reported external runs",
        ha="center", fontsize=9.1, color=TXT_MID,
    )

    # Left: Cold Prefill (exact 5-bit on ArcFlash = SOLID)
    style_ax(ax1, "x")
    pf_labels = [
        "Warpgrid*\n(EXL3 3.0b, 16.5K)",
        "Stock Mia (Dec 29)\n(128K)",
        "Stock Mia (Dec 29)\n(32K)",
        "PlusTen-AI v1.0.23*\n(FITQ2 3.5b, 128K)",
        "PlusTen-AI v1.0.23*\n(FITQ2 3.5b, 32K)",
        "ArcFlash v1.3.0 SMB P6\n(16K + GDP_WO, 128K)",
        "ArcFlash v1.3.0 SMB P6\n(16K + GDP_WO, 32K)",
        "ArcFlash + 26K chunks\n(+ spark-attic, 128K)",
        "ArcFlash + 26K chunks\n(+ spark-attic, 32K)",
    ]
    pf_vals = [2534.0, 3137.6, 3263.0, 3544.0, 3618.0, 3891.4, 4020.4, 4002.5, 4096.6]
    pf_cols = [C_COMP, C_MIA, C_MIA, C_COMP, C_COMP, C_TEAL, C_SOLID, "#fb923c", C_ATTIC]
    pf_hatch = ["///", "", "", "///", "///", "", "", "", ""]
    y = np.arange(len(pf_labels))
    bars = ax1.barh(y, pf_vals, height=0.64, color=pf_cols)
    for b, ht in zip(bars, pf_hatch):
        if ht:
            b.set_hatch(ht)
            b.set_edgecolor("#475569")
            b.set_linewidth(0.7)
    ax1.axvline(4000, color=C_GREEN, linestyle="--", linewidth=1.1, alpha=0.75, zorder=1)
    ax1.set_yticks(y)
    ax1.set_yticklabels(pf_labels, fontsize=8.3, fontweight="bold")
    ax1.set_xlim(0, 4880)
    ax1.set_xlabel("Cold Prefill Throughput (tok/s, higher is better)", fontsize=9.3)
    ax1.set_title("A. Cold Prefill (Exact 5-Bit Prefill, Solid)", fontsize=11, fontweight="bold", pad=8)
    for b, v, ht in zip(bars, pf_vals, pf_hatch):
        col = TXT_MID if ht else (C_ATTIC if v >= 4000 else (C_SOLID if v >= 3800 else TXT_DARK))
        ax1.text(v + 48, b.get_y() + b.get_height()/2, f"{int(v + 0.5):,} tok/s", va="center", ha="left",
                 fontsize=8.6, fontweight="bold", color=col,
                 bbox=dict(facecolor=BG_AX, edgecolor="none", pad=0.6))

    # Right: Decode Throughput (C1, C4 & C8)
    style_ax(ax2, "x")
    dec_labels = [
        "Aktor Lab* (Dec 20, 3b)\n1-Client decode",
        "Warpgrid* (EXL3 3.0b)\n1-Client QA (MTP-3)",
        "Stock Mia v1.1 (7d65671)\n1-Client SMB (code/prose)",
        "PlusTen-AI v1.0.23*\n1-Client code / prose",
        "ArcFlash v1.3.0 max\n1-Client SMB / RB",
        "Warpgrid* (EXL3 3.0b)\n4-Client aggregate",
        "Stock Mia v1.1 (7d65671)\n4-Client SMB P6",
        "PlusTen-AI v1.0.23*\n4-Client code / prose",
        "ArcFlash v1.3.0 max\n4-Client SMB r1 / RB",
        "Stock Mia v1.1 (7d65671)\n8-Client SMB P6",
        "ArcFlash v1.3.0 max\n8-Client SMB / RB",
    ]
    dec_vals  = [27.6, 44.8, 50.5, 57.4, 65.2, 69.9, 112.9, 114.6, 116.9, 107.0, 165.1]
    dec_notes = ["27.6 (40.2 burst)", "44.8", "50.5 code / 43.3 prose", "57.4 code / 43.9 prose", "65.2 struct / 58.5 RB / 55.3 code",
                 "69.9", "112.9 (0.43 s TTFT)", "114.6 code / 110.7 prose", "116.9 SMB r1 / 110.9 RB", "107.0 (4.03 s TTFT)", "165.1 SMB (166.8 pk) / 158.6 RB"]
    dec_cols  = [C_COMP, C_COMP, C_MIA, C_COMP, C_ATTIC, C_COMP, C_MIA, C_COMP, C_ATTIC, C_MIA, C_BLUE]
    dec_hatch = ["///", "///", "", "///", "///", "///", "", "///", "///", "", "///"]
    y2 = np.arange(len(dec_labels))
    bars2 = ax2.barh(y2, dec_vals, height=0.64, color=dec_cols)
    for b, ht, col in zip(bars2, dec_hatch, dec_cols):
        if ht:
            b.set_hatch(ht)
            b.set_edgecolor("#475569" if col == C_COMP else "#ffffff")
            b.set_linewidth(0.8)
    ax2.axhline(4.5, color=SPINE_C, linewidth=1.2)
    ax2.axhline(8.5, color=SPINE_C, linewidth=1.2)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(dec_labels, fontsize=7.8, fontweight="bold")
    ax2.set_xlim(0, 275)
    ax2.set_xlabel("Decode Throughput (tok/s, higher is better)", fontsize=9.3)
    ax2.set_title("B. Single-User (C=1), 4-Client (C=4) & 8-Client (C=8) Decode", fontsize=10.6, fontweight="bold", pad=8)
    for b, v, note, col in zip(bars2, dec_vals, dec_notes, dec_cols):
        tcol = TXT_MID if col == C_COMP else (C_ATTIC if col == C_ATTIC else (C_BLUE if col == C_BLUE else TXT_DARK))
        ax2.text(v + 2.4, b.get_y() + b.get_height()/2, note, va="center", ha="left",
                 fontsize=7.6, fontweight="bold", color=tcol)

    fig.text(
        0.5, 0.010,
        "*Self-reported published numbers (different harnesses/quants): PlusTen-AI/Mistral-5-Flash-TP2 v1.0.23 (Dec 31, bench_lite, FITQ2 3.5b + NVFP4 drafter),\n"
        "Warpgrid (EXL3 3.0b), Aktor Lab @lasse_ai (Dec 20, 3b). Stock Mia v1.1 & ArcFlash v1.3.0 measured on our 2x DGX Sparks.",
        ha="center", fontsize=7.6, color=TXT_MID,
    )
    plt.tight_layout(rect=[0, 0.055, 1, 0.89])
    fig.savefig(OUT / "competition_comparison.png")
    plt.close(fig)


if __name__ == "__main__":
    make_scorecard()
    make_cold_prefill()
    make_warm_prefix_replay()
    make_concurrency_scaling()
    make_kv_capacity()
    make_group_delivery()
    make_smoothness_stability()
    make_kv_memory()
    make_quality()
    make_competition_comparison()
    print("Generated 10 v1.3.0 charts in", OUT)
