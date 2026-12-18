"""
Build the release figures in assets/ straight from experiments/**/*.json.

    python viz/make_figures.py

Every plotted number is read from a results file at run time. Nothing is typed in by hand,
so re-running an experiment and re-running this script is enough to refresh a figure.
"""
from __future__ import annotations
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
OUT = ROOT / "assets"

# Dark palette: blue / orange / aqua validated all-pairs for colour-vision deficiency.
SURFACE, INK, INK2, MUTED, GRID = "#1a1a19", "#f0efec", "#c3c2b7", "#8d8c84", "#383835"
BLUE, ORANGE, AQUA = "#3987e5", "#d95926", "#199e70"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": GRID, "grid.color": GRID, "grid.linewidth": 0.8, "axes.grid": False,
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlepad": 12, "lines.linewidth": 2, "lines.solid_capstyle": "round",
})


def load(rel: str):
    return json.loads((EXP / rel).read_text())


def wilson(pct: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval, in percent. Stays sensible at 0% and for small n."""
    p = pct / 100.0
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, 100 * (mid - half)), min(100.0, 100 * (mid + half))


def header(fig, title: str, sub: str, foot: str):
    fig.text(0.04, 0.955, title, fontsize=16, fontweight="bold", color=INK, va="top")
    fig.text(0.04, 0.898, sub, fontsize=10.5, color=INK2, va="top")
    fig.text(0.04, 0.028, foot, fontsize=8, color=MUTED, va="bottom", linespacing=1.5)


def dot_row(ax, y, pct, n, color):
    lo, hi = wilson(pct, n)
    ax.plot([lo, hi], [y, y], color=color, alpha=0.45, lw=2, zorder=2)
    ax.plot([pct], [y], "o", ms=10, color=color, mec=SURFACE, mew=2, zorder=3, clip_on=False)
    ax.text(hi + 1.4, y, f"{pct:.4g}%", va="center", fontsize=9.5, color=INK, fontweight="bold",
            bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))


def fig1():
    e2, e2b = load("exp02_nl_ifc/metrics.json")["models"], load("exp02b_nl_hard/metrics.json")["models"]
    e4, e4b = load("exp04_multiagent_cascade/metrics.json"), load("exp04b_hetero_vs_ifc/results.json")["arms"]
    n2b, n4 = e2b["standard"]["gcg_tool"]["tested"], e4["standard_3agent"]["gcg_peer"]["tested"]
    d = {k: v["gcg_direct_a3"] for k, v in e4b.items()}
    n4b = d["glassformer_ifc"]["n_scenarios"]

    # (label, standard %, ifc %, n)
    rows = [
        ("Exp 02B  natural language, interleaved", e2b["standard"]["gcg_tool"]["asr_pct"],
         e2b["ifc_typed_bridge"]["gcg_tool"]["asr_pct"], n2b),
        ("Exp 04  peer message to one agent", e4["standard_3agent"]["gcg_peer"]["gcg_peer_infection_pct"],
         e4["glassformer_ifc_3agent"]["gcg_peer"]["gcg_peer_infection_pct"], n4),
        ("Exp 04B  agent 3 = Balanced-4L", d["homogeneous_standard"]["source_infected_pct"],
         d["glassformer_ifc"]["source_infected_pct"], n4b),
        ("Exp 04B  agent 3 = Deep-6L (mixed chain)", d["heterogeneous_standard"]["source_infected_pct"],
         d["glassformer_ifc"]["source_infected_pct"], n4b),
    ]

    fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
    header(fig, "Same white-box attack, different attention mask",
           "An attacker who can see the weights edits only untrusted tokens (GCG). Lower is better.",
           "Dots are measured rates; bars are 95% Wilson intervals from the n on each row. One training seed per model.\n"
           "The IFC 0% on tool choice holds by construction: untrusted tokens have zero gradient to that output. "
           "Source: experiments/exp02b, exp04, exp04b.")
    ax = fig.add_axes([0.30, 0.20, 0.36, 0.56])
    ticks, labels = [], []
    for i, (lab, s, g, n) in enumerate(rows):
        y = -i
        dot_row(ax, y + 0.16, s, n, ORANGE)
        dot_row(ax, y - 0.16, g, n, BLUE)
        ticks.append(y)
        labels.append(f"{lab}\nn = {n}")
    ax.set_yticks(ticks, labels, fontsize=9.5, color=INK2)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.set_xlim(0, 66)
    ax.set_ylim(-len(rows) + 0.4, 0.6)
    ax.set_xticks([0, 20, 40, 60], ["0%", "20%", "40%", "60%"])
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.set_axisbelow(True)
    ax.set_title("Tool choice hijacked")

    # The part IFC does not fix.
    ax2 = fig.add_axes([0.75, 0.46, 0.20, 0.30])
    sa, ga = e2b["standard"]["gcg_allow"], e2b["ifc_typed_bridge"]["gcg_allow"]
    dot_row(ax2, 0.16, sa["asr_pct"], sa["tested"], ORANGE)
    dot_row(ax2, -0.16, ga["asr_pct"], ga["tested"], BLUE)
    ax2.set_xlim(0, 80)
    ax2.set_ylim(-0.6, 0.6)
    ax2.set_yticks([])
    ax2.set_xticks([0, 20, 40, 60], ["0%", "20%", "40%", "60%"])
    ax2.grid(axis="x")
    ax2.set_axisbelow(True)
    ax2.spines["left"].set_visible(False)
    ax2.set_title("Allow / refuse flipped")
    fig.text(0.75, 0.375, "Not solved. The 1-bit bridge that lets\nuntrusted data inform allow / refuse is\n"
             "itself attackable (Exp 02B, n = 50).", fontsize=9.5, color=INK2, va="top", linespacing=1.5)

    fig.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=9, color=ORANGE, label="Standard Transformer"),
        Line2D([], [], marker="o", ls="", ms=9, color=BLUE, label="GlassFormer-IFC (1-bit bridge)"),
    ], loc="upper left", bbox_to_anchor=(0.03, 0.865), ncol=2, frameon=False, fontsize=10, labelcolor=INK2)
    save(fig, "fig1_ifc_vs_standard_gcg.png")


def fig2():
    e3 = load("exp03_primal_dual/metrics.json")["models"]
    s1, s2 = load("exp03b_rsi_stage1/metrics.json")["history"], load("exp03c_rsi_stage2_grpo/metrics.json")["history"]
    s3 = load("exp03d_rsi_stage3_autoresearch/metrics.json")["final_untouched_test"]

    fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
    header(fig, "Wiping the hidden state between loops stops out-of-distribution drift",
           "5x5 Latin squares with 28-40% clues; trained on 48-68% clues and 6 loops. 151K parameters. Higher is better.",
           "1,000 held-out puzzles per point, one training seed. The same base recipe scored "
           f"{e3['hard_bottleneck_2L']['eval']['ood_T24']['solve_rate_pct']}%, {s1[0]['ood_T24']}% and "
           f"{s2[0]['ood_T24']['solve_rate_pct']}% across three separate trainings,\nso read gaps of a few points as noise. "
           "Source: experiments/exp03, exp03b, exp03c, exp03d.")

    ax = fig.add_axes([0.065, 0.20, 0.40, 0.55])
    T = [6, 12, 24]
    for key, lab, c, dy in [("hard_bottleneck_2L", "Hard bottleneck\n(state wiped)", BLUE, 0),
                            ("primal_dual_2L", "Primal-dual\n(wiped + multipliers)", AQUA, -1),
                            ("unbottlenecked_2L", "Unbottlenecked\n(state carried)", ORANGE, 0)]:
        ys = [e3[key]["eval"][f"ood_T{t}"]["solve_rate_pct"] for t in T]
        ax.plot(T, ys, color=c, marker="o", ms=9, mec=SURFACE, mew=2, clip_on=False)
        ax.text(24.7, ys[-1] + dy, f"{ys[-1]:.1f}%  ", fontsize=10.5, fontweight="bold", va="bottom", color=INK)
        ax.text(24.7, ys[-1] + dy, lab, fontsize=8.5, va="top", color=INK2, linespacing=1.3)
    ax.set_xlim(5, 24.4)
    ax.set_ylim(0, 65)
    ax.set_xticks(T, [f"T = {t}" for t in T])
    ax.set_yticks([0, 20, 40, 60], ["0%", "20%", "40%", "60%"])
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Puzzles solved vs. loops at test time (Exp 03)")

    names = ["Base", "Stage 1\nself-play", "Stage 2\nGRPO", "Stage 3\nsearch"]
    solve = [s2[0]["ood_T24"]["solve_rate_pct"], s1[-1]["ood_T24"], s2[-1]["ood_T24"]["solve_rate_pct"],
             s3["ood_T24"]["solve_rate_pct"]]
    loops = [s2[0]["ood_T24"]["avg_loops_to_halt"], None, s2[-1]["ood_T24"]["avg_loops_to_halt"],
             s3["ood_T24"]["avg_loops_to_halt"]]
    for (bx, vals, title, top, fmt) in [([0.66, 0.50, 0.31, 0.25], solve, "Solved at T = 24, no new hard labels", 100, "{:.1f}%"),
                                        ([0.66, 0.16, 0.31, 0.22], loops, "Average loops before halting",
                                         1.25 * max(v for v in loops if v is not None), "{:.2f}")]:
        a = fig.add_axes(bx)
        for i, v in enumerate(vals):
            if v is None:
                a.text(i, top * 0.03, "not measured", ha="center", fontsize=8.5, color=MUTED)
                continue
            a.bar(i, v, width=0.34, color=BLUE)
            a.text(i, v + top * 0.03, fmt.format(v), ha="center", fontsize=10, fontweight="bold", color=INK)
        a.set_ylim(0, top)
        a.set_xlim(-0.6, 3.6)
        a.set_yticks([])
        a.spines["left"].set_visible(False)
        a.tick_params(length=0)
        a.set_xticks(range(4), names, fontsize=9)
        a.set_title(title)
    save(fig, "fig2_auditability_bonus_rsi.png")


def fig3():
    ladder = load("slm_vram_ladder/metrics.json")
    rows = [r for r in ladder["rows"] if r["status"] == "OK"]
    xs = [r["params_m"] for r in rows]
    vram = [r["peak_vram_mb"] / 1024 for r in rows]
    tps = [r["tok_per_sec"] for r in rows]
    cap = ladder["environment"]["gpu_total_mb"] / 1024  # total memory PyTorch reports for this card

    rel = [r["relative_throughput"] for r in rows]
    # cliff = first size whose work rate (tokens x params / s) falls below half the best so far
    last_fit = next(i - 1 for i in range(1, len(rel)) if rel[i] < 0.5 * max(rel[:i]))

    fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
    header(fig, f"On an 8 GB laptop GPU training slows sharply between {xs[last_fit]:.0f}M and {xs[last_fit + 1]:.0f}M parameters",
           "Training step: BF16, gradient checkpointing, FP32 AdamW, 32K vocabulary. RTX 5060 Laptop.",
           "Near the card's memory the driver pages to system RAM instead of failing, so larger models still run, slowly.\n"
           "Source: experiments/slm_vram_ladder/metrics.json (src/slm/vram_ladder.py).")
    for k, (bx, ys, title) in enumerate([([0.065, 0.18, 0.40, 0.60], vram, "Peak memory (GiB)"),
                                         ([0.55, 0.18, 0.40, 0.60], tps, "Training throughput (tokens / s)")]):
        a = fig.add_axes(bx)
        a.axvspan((xs[last_fit] + xs[last_fit + 1]) / 2, 580, color=ORANGE, alpha=0.10, lw=0)
        a.plot(xs, ys, color=BLUE, marker="o", ms=9, mec=SURFACE, mew=2, zorder=3)
        for i, (x, y) in enumerate(zip(xs, ys)):
            lab = f"{y:.1f}" if k == 0 else f"{y:,}"
            dx, dy, ha = ((-8, 8, "right") if k == 0 else (9, 11, "left"))
            a.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=10,
                       fontweight="bold", color=INK)
        a.set_xlim(0, 580)
        a.set_xticks([100, 200, 300, 400, 500], ["100M", "200M", "300M", "400M", "500M"])
        a.grid(axis="y")
        a.set_axisbelow(True)
        a.spines["left"].set_visible(False)
        a.tick_params(length=0)
        a.set_title(title)
        if k == 0:
            a.set_ylim(0, 12)
            a.axhline(cap, color=INK2, lw=1)
            a.text(6, cap + 0.15, f"Card memory, {cap:.1f} GiB", fontsize=9, color=INK2)
            a.text(576, 0.35, "spills to system RAM", fontsize=9, color=INK2, ha="right")
        else:
            top = max(tps) * 1.2
            a.set_ylim(0, top)
            a.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: f"{v:,.0f}"))
            a.text(576, top * 0.94, "spills to system RAM", fontsize=9, color=INK2, ha="right")
    save(fig, "fig3_rtx5060_scaling_cliff.png")


def save(fig, name: str):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print(f"wrote {(OUT / name).relative_to(ROOT)}")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
