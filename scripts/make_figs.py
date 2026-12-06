#!/usr/bin/env python3
"""Generate Hero Figure 1, Ablation Figure 2, and Scaling Figure 3 from verified DualSize v0.2 JSONs."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PAPER = ROOT / "paper"
PAPER.mkdir(parents=True, exist_ok=True)

ORDER5 = ["aes_cipher_top", "aes_cipher_top_v2", "jpeg_encoder", "jpeg_encoder_v2", "ariane"]
ALL8 = ORDER5 + ["ariane_v2", "bsg_chip", "bsg_chip_v2"]

PUB_RT = {
    "aes_cipher_top": {"IRISLab": 340.64, "PTSD": 19.38, "HLFC": 24.56, "RSZ": 54.0},
    "aes_cipher_top_v2": {"IRISLab": 378.90, "PTSD": 57.12, "HLFC": 132.10, "RSZ": 116.0},
    "jpeg_encoder": {"IRISLab": 774.46, "PTSD": 153.05, "HLFC": 102.94, "RSZ": 205.0},
    "jpeg_encoder_v2": {"IRISLab": 746.44, "PTSD": 32.98, "HLFC": 66.95, "RSZ": 214.0},
    "ariane": {"IRISLab": 1581.67, "PTSD": 1279.69, "HLFC": 1313.73, "RSZ": 792.0},
    "ariane_v2": {"IRISLab": 1240.62, "PTSD": 1523.53, "HLFC": 2579.78, "RSZ": 1323.0},
    "bsg_chip": {"IRISLab": 4580.50, "PTSD": 2259.31, "HLFC": 4384.53, "RSZ": 1851.0},
    "bsg_chip_v2": {"IRISLab": 6346.50, "PTSD": 1744.01, "HLFC": 3983.74, "RSZ": 1185.0},
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
})


def _inst_counts(bd: dict) -> tuple[int, int]:
    full = bd["runs"]["full"]
    post_i = int(round(full["or_csv"]["total_insts"]))
    if "input_insts" in full:
        return int(full["input_insts"]), post_i
    bufs = int(full["opt_stats"].get("bufs_inserted", 0))
    if "sizing_only" in bd["runs"] and bd["runs"]["sizing_only"].get("or_csv", {}).get("total_insts"):
        inp_i = int(round(bd["runs"]["sizing_only"]["or_csv"]["total_insts"]))
    else:
        inp_i = post_i - bufs
    return inp_i, post_i


def _fmt_cnt(n: int) -> str:
    return f"{n/1e6:.2f}M" if n >= 1_000_000 else f"{n/1e3:.0f}K"


def make_fig1_hero(all_b: dict):
    fig = plt.figure(figsize=(15.4, 4.5), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.02, 0.96, 1.72], wspace=0.26)

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_xlim(0, 10)
    ax0.set_ylim(0, 10)
    ax0.axis("off")
    ax0.set_title("(a) DualSize GPU Pipeline", pad=8)

    boxes = [
        (5.0, 8.7, 9.2, 1.4, "#E8F0FE", "#1A73E8", "Placed Netlist + ASAP7 Liberty/LEF\n(Multi-Clock SDC, SOFT Blockages, SRAMs)"),
        (5.0, 6.7, 9.2, 1.4, "#FEF7E0", "#E37400", "SDC-Fanout Root-Isolated Buffering\n+ Native C++17 Binary-Search Legalizer"),
        (5.0, 4.5, 9.2, 1.8, "#E6F4EA", "#137333", "Template-Indexed GPU Levelized STA\n40-Step Primal-Dual Soft-Simplex Relaxation\n(CUDA-Graphed / Checkpointed LUTs)"),
        (5.0, 2.3, 9.2, 1.3, "#F3E8FD", "#7627BB", "Proximal Rounding + KKT Polish\n+ C++17 Legalizer + Verilog Bus Rewriter"),
        (5.0, 0.65, 9.2, 1.0, "#FCE8E6", "#C5221F", "Official OpenROAD GR + Formal LEC (5/5)"),
    ]
    for cx, cy, w, h, fc, ec, txt in boxes:
        rect = mpatches.FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h,
            boxstyle="round,pad=0.12,rounding_size=0.22",
            facecolor=fc, edgecolor=ec, linewidth=1.4,
        )
        ax0.add_patch(rect)
        ax0.text(cx, cy, txt, ha="center", va="center", fontsize=7.4, fontweight="bold" if ec == "#137333" else "normal", color="#1F1F1F")
    for y_top, y_bot in [(8.0, 7.45), (5.95, 5.45), (3.55, 3.0), (1.6, 1.2)]:
        ax0.annotate("", xy=(5.0, y_bot), xytext=(5.0, y_top), arrowprops=dict(arrowstyle="->", lw=1.4, color="#444444"))

    ax1 = fig.add_subplot(gs[0, 1])
    means, tots = {}, {}
    for m in ("RSZ", "HLFC", "PTSD", "IRISLab", "DualSize"):
        sc_list, rt_list = [], []
        for b in ALL8:
            bd = all_b[b]
            if m == "RSZ":
                sc_list.append(bd["rsz_pub"]["score"])
                rt_list.append(PUB_RT[b]["RSZ"])
            elif m == "DualSize":
                s_runs = [bd["runs"][k] for k in bd["runs"] if k == "full" or k.startswith("full_seed")]
                sc_list.append(float(np.mean([x["ispd26_score"] for x in s_runs])))
                rt_list.append(bd["runs"]["full"]["cold_tool_rt_s"])
            else:
                sc_list.append(bd["winners_pub"][m])
                rt_list.append(PUB_RT[b][m])
        means[m] = float(np.mean(sc_list))
        tots[m] = float(np.sum(rt_list))

    styles = {
        "RSZ": ("#7F8C8D", "s", 85, (-22, 10)),
        "HLFC": ("#F39C12", "^", 95, (-16, -18)),
        "PTSD": ("#2980B9", "D", 85, (-64, 6)),
        "IRISLab": ("#8E44AD", "o", 95, (-84, 8)),
        "DualSize": ("#16A085", "*", 250, (10, -4)),
    }
    for m, (col, mk, sz, off) in styles.items():
        ax1.scatter(tots[m], means[m], c=col, marker=mk, s=sz, zorder=5, edgecolors="#111111", linewidths=0.8)
        lbl = f"{m}\n({means[m]:.2f}, {tots[m]:.0f}s)" if m in ("DualSize", "IRISLab", "RSZ") else f"{m} ({means[m]:.1f})"
        ax1.annotate(lbl, (tots[m], means[m]), xytext=off, textcoords="offset points", fontsize=7.3,
                     fontweight="bold" if m == "DualSize" else "normal", color="#111111")

    ax1.set_xscale("log")
    ax1.set_xlim(220, 32000)
    ax1.set_ylim(72, 122)
    ax1.set_xlabel("All-8-Design Total Runtime (s, log)")
    ax1.set_ylabel("All-8-Design Mean Contest Score")
    ax1.set_title("(b) All-8 Score vs. Runtime", pad=8)
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    sp_iris = tots["IRISLab"] / tots["DualSize"]
    ax1.annotate(
        f"{sp_iris:.0f}x faster\nthan IRISLab",
        xy=(tots["DualSize"] * 1.15, means["DualSize"] - 1.2),
        xytext=(2100, 91),
        arrowprops=dict(arrowstyle="->", color="#16A085", lw=1.5),
        fontsize=8.0, fontweight="bold", color="#0E6251", ha="center",
    )

    ax2 = fig.add_subplot(gs[0, 2])
    x = np.arange(len(ALL8))
    w = 0.16

    short_lbl = {
        "aes_cipher_top": "aes",
        "aes_cipher_top_v2": "aes_v2",
        "jpeg_encoder": "jpeg",
        "jpeg_encoder_v2": "jpeg_v2",
        "ariane": "ariane",
        "ariane_v2": "ariane_v2",
        "bsg_chip": "bsg",
        "bsg_chip_v2": "bsg_v2*",
    }
    labels8 = [f"{short_lbl[b]}\n({_fmt_cnt(_inst_counts(all_b[b])[0])})" for b in ALL8]

    s_rsz = [all_b[b]["rsz_pub"]["score"] for b in ALL8]
    s_hlfc = [all_b[b]["winners_pub"]["HLFC"] for b in ALL8]
    s_ptsd = [all_b[b]["winners_pub"]["PTSD"] for b in ALL8]
    s_iris = [all_b[b]["winners_pub"]["IRISLab"] for b in ALL8]
    s_ours = [float(np.mean([all_b[b]["runs"][k]["ispd26_score"] for k in all_b[b]["runs"] if k == "full" or k.startswith("full_seed")])) for b in ALL8]

    ax2.bar(x - 2 * w, s_rsz, w, label="RSZ", color="#95A5A6", edgecolor="#333333", lw=0.5)
    ax2.bar(x - 1 * w, s_hlfc, w, label="HLFC (3rd)", color="#F39C12", edgecolor="#333333", lw=0.5)
    ax2.bar(x + 0 * w, s_ptsd, w, label="PTSD (2nd)", color="#5DADE2", edgecolor="#333333", lw=0.5)
    ax2.bar(x + 1 * w, s_iris, w, label="IRISLab (1st)", color="#AF7AC5", edgecolor="#333333", lw=0.5)
    bars = ax2.bar(x + 2 * w, s_ours, w, label="DualSize", color="#16A085", edgecolor="#111111", lw=0.8)
    for bar, v in zip(bars, s_ours):
        ax2.text(bar.get_x() + bar.get_width() / 2 + 0.04, v + 2.2, f"{v:.1f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#0E6251")

    ax2.axvline(6.5, color="#555555", linestyle=":", lw=1.1)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels8, fontsize=7.0)
    ax2.set_ylim(0, 185)
    ax2.set_ylabel("Official ISPD 2026 Score")
    ax2.set_title("(c) All Eight Public Benchmarks (*Held-Out)", pad=8)
    ax2.legend(loc="upper center", fontsize=6.9, ncol=3, frameon=True, framealpha=0.95)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.subplots_adjust(left=0.025, right=0.99, top=0.90, bottom=0.14)
    fig.savefig(PAPER / "fig1_hero.pdf", bbox_inches="tight")
    fig.savefig(PAPER / "fig1_hero.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig2_ablations(p5: dict, ab: dict):
    fig, ax = plt.subplots(figsize=(9.2, 3.8), dpi=300)
    x = np.arange(len(ORDER5))
    w = 0.14
    short_lbl = {
        "aes_cipher_top": "aes",
        "aes_cipher_top_v2": "aes_v2",
        "jpeg_encoder": "jpeg",
        "jpeg_encoder_v2": "jpeg_v2",
        "ariane": "ariane",
    }
    labels5 = [f"{short_lbl[b]}\n({_inst_counts(p5['benchmarks'][b])[0]/1e3:.1f}K)" for b in ORDER5]
    arms = [
        ("buf", "Buf-Only", "#F5B041", lambda b: p5["benchmarks"][b]["runs"]["buffering_only"]["ispd26_score"]),
        ("rvt", "Pure-RVT+Pol", "#85C1E9", lambda b: ab["benchmarks"][b]["runs"]["pure_rvt_plus_polish"]["ispd26_score"]),
        ("zpd", "0-PD+Pol", "#D7BDE2", lambda b: ab["benchmarks"][b]["runs"]["zero_pd_plus_polish"]["ispd26_score"]),
        ("td2", "TD-NoSel", "#EC7063", lambda b: ab["benchmarks"][b]["runs"]["timing_detached_no_selector"]["ispd26_score"]),
        ("nopol", "Full (No Pol)", "#48C9B0", lambda b: ab["benchmarks"][b]["runs"]["full_no_polish"]["ispd26_score"]),
        ("full", "DualSize (Full)", "#0E6251", lambda b: p5["benchmarks"][b]["runs"]["full"]["ispd26_score"]),
    ]
    for idx, (k, lbl, col, fn) in enumerate(arms):
        vals = [fn(b) for b in ORDER5]
        offset = (idx - 2.5) * w
        bars = ax.bar(x + offset, vals, w, label=lbl, color=col, edgecolor="#222222", lw=0.6 if k != "full" else 0.9)
        if k == "full":
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#0E6251")

    ax.axhline(0.0, color="#333333", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels5, fontsize=8.4)
    ax.set_ylim(-30, 182)
    ax.set_ylabel("Official ISPD 2026 Score")
    ax.set_title("Ablation Study Across Five Primary ISPD 2026 Benchmarks (s=0)")
    ax.legend(loc="upper center", ncol=6, fontsize=7.2, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(PAPER / "fig2_ablations.pdf", bbox_inches="tight")
    fig.savefig(PAPER / "fig2_ablations.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig3_scaling(all_b: dict):
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.8, 4.1), dpi=300)

    short_lbl = {
        "aes_cipher_top": "aes",
        "aes_cipher_top_v2": "aes_v2",
        "jpeg_encoder": "jpeg",
        "jpeg_encoder_v2": "jpeg_v2",
        "ariane": "ariane",
        "ariane_v2": "ariane_v2",
        "bsg_chip": "bsg_chip",
        "bsg_chip_v2": "bsg_v2*",
    }
    post_counts = [_inst_counts(all_b[b])[1] for b in ALL8]
    names = [f"{short_lbl[b]}\n{_fmt_cnt(post_counts[i])}" for i, b in enumerate(ALL8)]

    stages = {"I/O": [], "Buf": [], "Legalize": [], "Graph": [], "GPU PD": [], "Polish": []}
    vram_alloc, vram_res, pd_times = [], [], []

    for b in ALL8:
        r0 = all_b[b]["runs"]["full"]
        st = r0["opt_stats"]
        tot = max(1e-6, r0["cold_tool_rt_s"])
        io_s = r0.get("load_s", 0.0) + r0.get("write_s", 0.0)
        leg_s = st.get("leg1_s", 0.0) + st.get("leg2_s", 0.0)
        stages["I/O"].append(100.0 * io_s / tot)
        stages["Buf"].append(100.0 * st.get("buf_s", 0.0) / tot)
        stages["Legalize"].append(100.0 * leg_s / tot)
        stages["Graph"].append(100.0 * st.get("graph_s", 0.0) / tot)
        stages["GPU PD"].append(100.0 * st.get("pd_s", 0.0) / tot)
        stages["Polish"].append(100.0 * st.get("polish_s", 0.0) / tot)
        vram_alloc.append(r0.get("peak_vram_allocated_gb", r0.get("peak_vram_gb", 0.0)) * 1e9 / (1024**3))
        vram_res.append(r0.get("peak_vram_reserved_gb", r0.get("peak_vram_gb", 0.0)) * 1e9 / (1024**3))
        pd_times.append(st.get("pd_s", 0.0))

    y = np.arange(len(names))
    left = np.zeros(len(names))
    colors = {"I/O": "#95A5A6", "Buf": "#F5B041", "Legalize": "#E74C3C", "Graph": "#5DADE2", "GPU PD": "#16A085", "Polish": "#AF7AC5"}
    for k in ("I/O", "Buf", "Graph", "GPU PD", "Polish", "Legalize"):
        vals = np.array(stages[k])
        ax0.barh(y, vals, left=left, label=k, color=colors[k], edgecolor="#222222", lw=0.4)
        left += vals
    ax0.set_yticks(y)
    ax0.set_yticklabels(names, fontsize=7.8)
    ax0.set_xlim(0, 100)
    ax0.set_xlabel("Share of End-to-End Runtime (%)")
    ax0.set_title("(a) Stage Breakdown (15.2K to 1.51M Post-Buf)")
    ax0.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=3, fontsize=7.6, frameon=True)

    ax1_r = ax1.twinx()
    l1 = ax1.plot(post_counts, pd_times, "o-", color="#16A085", lw=2.0, markersize=6, label="GPU Primal-Dual (s)")
    l2 = ax1_r.plot(post_counts, vram_alloc, "s--", color="#2980B9", lw=1.8, markersize=5.5, label="VRAM Alloc (GiB)")
    l3 = ax1_r.plot(post_counts, vram_res, "^:", color="#8E44AD", lw=1.5, markersize=5.0, label="VRAM Reserved (GiB)")
    l4 = ax1_r.axhline(24.0, color="#C0392B", linestyle=":", lw=1.3, label="24 GiB (right axis)")
    ax1_r.text(post_counts[0] * 1.05, 24.4, "24 GiB (right axis)", fontsize=7.0, color="#C0392B", fontweight="bold")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Post-Buffering Instance Count (log)")
    ax1.set_ylabel("GPU Primal-Dual Time (s, log)", color="#0E6251")
    ax1_r.set_ylabel("Peak GPU VRAM (GiB)", color="#1F618D")
    ax1_r.set_ylim(0, 27.5)
    ax1.set_title("(b) GPU Runtime & VRAM Scaling up to 1.51M Cells")
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper left", bbox_to_anchor=(0.0, 0.87), fontsize=7.4, frameon=True)

    fig.tight_layout()
    fig.savefig(PAPER / "fig3_scaling.pdf", bbox_inches="tight")
    fig.savefig(PAPER / "fig3_scaling.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def main():
    p5 = json.loads((RESULTS / "primary_5bench.json").read_text())
    ls = json.loads((RESULTS / "ariane_v2_and_bsg_chip.json").read_text())
    b2 = json.loads((RESULTS / "bsg_chip_v2_heldout.json").read_text())
    ab = json.loads((RESULTS / "ablations.json").read_text())

    all_b = {}
    all_b.update(p5["benchmarks"])
    all_b.update(ls["benchmarks"])
    all_b.update(b2["benchmarks"])

    make_fig1_hero(all_b)
    make_fig2_ablations(p5, ab)
    make_fig3_scaling(all_b)
    print("Figures generated -> paper/fig{1_hero,2_ablations,3_scaling}.{pdf,png}")


if __name__ == "__main__":
    main()
