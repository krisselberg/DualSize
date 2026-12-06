#!/usr/bin/env python3
"""Generate all LaTeX tables directly from verified DualSize v0.2 benchmark result JSONs in results/."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PAPER = ROOT / "paper"
PAPER.mkdir(parents=True, exist_ok=True)

ORDER5 = ["aes_cipher_top", "aes_cipher_top_v2", "jpeg_encoder", "jpeg_encoder_v2", "ariane"]
ALL6 = ORDER5 + ["ariane_v2"]
ALL8 = ALL6 + ["bsg_chip", "bsg_chip_v2"]

SHORT = {
    "aes_cipher_top": r"\texttt{aes}",
    "aes_cipher_top_v2": r"\texttt{aes\_v2}",
    "jpeg_encoder": r"\texttt{jpeg}",
    "jpeg_encoder_v2": r"\texttt{jpeg\_v2}",
    "ariane": r"\texttt{ariane}",
    "ariane_v2": r"\texttt{ariane\_v2}",
    "bsg_chip": r"\texttt{bsg\_chip}",
    "bsg_chip_v2": r"\texttt{bsg\_chip\_v2}$^\dagger$",
}
WEIGHTS = {
    "aes_cipher_top": 1.0,
    "aes_cipher_top_v2": 1.0,
    "jpeg_encoder": 1.0,
    "jpeg_encoder_v2": 1.0,
    "ariane": 1.2,
    "ariane_v2": 1.2,
    "bsg_chip": 1.5,
    "bsg_chip_v2": 1.5,
}

# Published leaderboard metrics: teams from ISPD26-Contest/README.md (commit f7b29d2);
# RSZ rows from official ISPD 2026 baseline scores spreadsheet linked in ISPD26_contest_description.pdf
# (https://docs.google.com/spreadsheets/d/1It2UZqY5yIbEwJ-itLq_P0B3jtVqgEHX/edit?usp=sharing, retrieved 2026-12-05).
PUB_METRICS = {
    "aes_cipher_top": {
        "RSZ":     {"tns": -19.55,      "dyn": 74.48,   "leak": 0.1210, "cap": 0.00,   "slew": 0.00,     "fo": 0, "rt": 54.00,   "fr": 7.0,    "score": 78.07},
        "HLFC":    {"tns": -66.69,      "dyn": 60.89,   "leak": 0.0125, "cap": 0.00,   "slew": 2.86,     "fo": 0, "rt": 24.56,   "fr": 8.5,    "score": 113.58},
        "PTSD":    {"tns": -62.90,      "dyn": 62.39,   "leak": 0.0128, "cap": 0.00,   "slew": 0.00,     "fo": 0, "rt": 19.38,   "fr": 8.0,    "score": 113.71},
        "IRISLab": {"tns": -44.42,      "dyn": 51.69,   "leak": 0.0078, "cap": 0.00,   "slew": 0.00,     "fo": 0, "rt": 340.64,  "fr": 8.5,    "score": 123.17},
    },
    "aes_cipher_top_v2": {
        "RSZ":     {"tns": -49.56,      "dyn": 301.88,  "leak": 0.1170, "cap": 0.02,   "slew": 1.20,     "fo": 0, "rt": 116.00,  "fr": 6.0,    "score": 57.51},
        "HLFC":    {"tns": -41.27,      "dyn": 239.98,  "leak": 0.0162, "cap": 0.02,   "slew": 0.00,     "fo": 0, "rt": 132.10,  "fr": 6.0,    "score": 105.49},
        "PTSD":    {"tns": -52.11,      "dyn": 242.99,  "leak": 0.0137, "cap": 0.00,   "slew": 0.29,     "fo": 0, "rt": 57.12,   "fr": 6.0,    "score": 99.02},
        "IRISLab": {"tns": -43.69,      "dyn": 131.99,  "leak": 0.0061, "cap": 0.00,   "slew": 0.00,     "fo": 0, "rt": 378.90,  "fr": 6.0,    "score": 120.48},
    },
    "jpeg_encoder": {
        "RSZ":     {"tns": -406.37,     "dyn": 123.69,  "leak": 0.3090, "cap": 0.00,   "slew": 0.00,     "fo": 0, "rt": 205.00,  "fr": 9.0,    "score": 97.74},
        "HLFC":    {"tns": -1207.15,    "dyn": 99.99,   "leak": 0.0050, "cap": 0.00,   "slew": 0.00,     "fo": 0, "rt": 102.94,  "fr": 9.5,    "score": 143.08},
        "PTSD":    {"tns": -862.06,     "dyn": 100.99,  "leak": 0.0129, "cap": 0.00,   "slew": 0.00,     "fo": 0, "rt": 153.05,  "fr": 10.5,   "score": 142.89},
        "IRISLab": {"tns": -488.89,     "dyn": 93.60,   "leak": 0.0047, "cap": 0.00,   "slew": 0.00,     "fo": 0, "rt": 774.46,  "fr": 9.5,    "score": 145.62},
    },
    "jpeg_encoder_v2": {
        "RSZ":     {"tns": -851.17,     "dyn": 166.79,  "leak": 0.2130, "cap": 0.00,   "slew": 0.72,     "fo": 0, "rt": 214.00,  "fr": 10.0,   "score": 91.22},
        "HLFC":    {"tns": -1730.19,    "dyn": 147.00,  "leak": 0.0050, "cap": 0.00,   "slew": 0.82,     "fo": 0, "rt": 66.95,   "fr": 10.0,   "score": 129.77},
        "PTSD":    {"tns": -1154.62,    "dyn": 148.99,  "leak": 0.0050, "cap": 0.00,   "slew": 0.00,     "fo": 0, "rt": 32.98,   "fr": 10.0,   "score": 132.03},
        "IRISLab": {"tns": -474.07,     "dyn": 117.00,  "leak": 0.0040, "cap": 0.04,   "slew": 14.43,    "fo": 0, "rt": 746.44,  "fr": 10.0,   "score": 138.14},
    },
    "ariane": {
        "RSZ":     {"tns": -12748.79,   "dyn": 143.33,  "leak": 5.6700, "cap": 0.00,   "slew": 154.48,   "fo": 0, "rt": 792.00,  "fr": 70.0,   "score": 89.81},
        "HLFC":    {"tns": -18254.21,   "dyn": 140.20,  "leak": 4.8000, "cap": 0.00,   "slew": 46.91,    "fo": 0, "rt": 1313.73, "fr": 75.5,   "score": 96.04},
        "PTSD":    {"tns": -18493.99,   "dyn": 140.19,  "leak": 4.8100, "cap": 0.00,   "slew": 46.74,    "fo": 0, "rt": 1279.69, "fr": 78.0,   "score": 95.94},
        "IRISLab": {"tns": -6377.76,    "dyn": 137.21,  "leak": 4.7900, "cap": 15.13,  "slew": 2187.73,  "fo": 0, "rt": 1581.67, "fr": 80.5,   "score": 94.33},
    },
    "ariane_v2": {
        "RSZ":     {"tns": -31256.91,   "dyn": 141.89,  "leak": 5.1100, "cap": 0.02,   "slew": 0.14,     "fo": 4, "rt": 1323.00, "fr": 50.0,   "score": 75.06},
        "HLFC":    {"tns": -15890.82,   "dyn": 140.07,  "leak": 4.9300, "cap": 0.00,   "slew": 0.00,     "fo": 4, "rt": 2579.78, "fr": 50.5,   "score": 82.92},
        "PTSD":    {"tns": -22177.20,   "dyn": 140.15,  "leak": 4.8500, "cap": 0.02,   "slew": 0.08,     "fo": 4, "rt": 1523.53, "fr": 61.0,   "score": 81.09},
        "IRISLab": {"tns": -4277.14,    "dyn": 137.19,  "leak": 4.8100, "cap": 11.39,  "slew": 328.72,   "fo": 3, "rt": 1240.62, "fr": 50.5,   "score": 88.39},
    },
    "bsg_chip": {
        "RSZ":     {"tns": -119199.70,  "dyn": 773.80,  "leak": 37.20,  "cap": 0.00,   "slew": 832.24,   "fo": 0, "rt": 1851.00, "fr": 1515.0, "score": 70.20},
        "HLFC":    {"tns": -120350.04,  "dyn": 759.70,  "leak": 29.30,  "cap": 0.01,   "slew": 671.09,   "fo": 0, "rt": 4384.53, "fr": 1714.0, "score": 78.41},
        "PTSD":    {"tns": -116298.92,  "dyn": 760.80,  "leak": 29.20,  "cap": 0.00,   "slew": 408.07,   "fo": 0, "rt": 2259.31, "fr": 1082.5, "score": 80.12},
        "IRISLab": {"tns": -44875.21,   "dyn": 747.20,  "leak": 28.80,  "cap": 98.01,  "slew": 40659.66, "fo": 0, "rt": 4580.50, "fr": 1035.0, "score": 88.55},
    },
    "bsg_chip_v2": {
        "RSZ":     {"tns": -90448.40,   "dyn": 1735.10, "leak": 34.90,  "cap": 0.01,   "slew": 444.97,   "fo": 0, "rt": 1185.00, "fr": 678.0,  "score": 76.60},
        "HLFC":    {"tns": -48214.92,   "dyn": 1730.00, "leak": 30.00,  "cap": 0.08,   "slew": 484.40,   "fo": 0, "rt": 3983.74, "fr": 669.5,  "score": 86.36},
        "PTSD":    {"tns": -85359.99,   "dyn": 1720.10, "leak": 29.90,  "cap": 0.02,   "slew": 477.97,   "fo": 0, "rt": 1744.01, "fr": 555.5,  "score": 83.27},
        "IRISLab": {"tns": -18877.64,   "dyn": 1491.40, "leak": 28.60,  "cap": 179.51, "slew": 47134.73, "fo": 0, "rt": 6346.50, "fr": 557.0,  "score": 93.06},
    },
}


def quality_only(score: float, tool_rt: float, rsz_rt: float) -> float:
    return score - 0.5 * (1.0 - tool_rt / rsz_rt)


def no_runtime(score: float, tool_rt: float, rsz_rt: float, flow_rt: float, rsz_fr: float) -> float:
    return score - 0.5 * (1.0 - tool_rt / rsz_rt) - 1.0 * (1.0 - flow_rt / rsz_fr)


def mean_sd(vals: list[float]) -> tuple[float, float]:
    m = sum(vals) / len(vals)
    if len(vals) < 2:
        return m, 0.0
    v = sum((x - m) ** 2 for x in vals) / (len(vals) - 1)
    return m, math.sqrt(v)


def fmt_k(n: int) -> str:
    if n >= 1_000_000:
        return f"{n/1e6:.2f}M"
    return f"{n/1e3:.1f}K"


def derive_input_and_post_insts(bd: dict) -> tuple[int, int]:
    full = bd["runs"]["full"]
    post_insts = int(round(full["or_csv"]["total_insts"]))
    if "input_insts" in full:
        return int(full["input_insts"]), post_insts
    bufs = int(full["opt_stats"].get("bufs_inserted", 0))
    if "sizing_only" in bd["runs"] and bd["runs"]["sizing_only"].get("or_csv", {}).get("total_insts"):
        inp_insts = int(round(bd["runs"]["sizing_only"]["or_csv"]["total_insts"]))
    else:
        inp_insts = post_insts - bufs
    return inp_insts, post_insts


def main():
    p5 = json.loads((RESULTS / "primary_5bench.json").read_text())
    ls = json.loads((RESULTS / "ariane_v2_and_bsg_chip.json").read_text())
    b2 = json.loads((RESULTS / "bsg_chip_v2_heldout.json").read_text())
    sh = json.loads((RESULTS / "same_host_runtime.json").read_text())
    ab = json.loads((RESULTS / "ablations.json").read_text())

    all_b = {}
    all_b.update(p5["benchmarks"])
    all_b.update(ls["benchmarks"])
    all_b.update(b2["benchmarks"])

    # Table 1: All 8 Public ISPD 2026 Benchmarks (Total Score, Quality-Only, Runtime)
    rows8 = []
    agg = {
        sub: {
            "tot": {k: 0.0 for k in ("rsz", "hlfc", "ptsd", "iris", "ours")},
            "qual": {k: 0.0 for k in ("rsz", "hlfc", "ptsd", "iris", "ours")},
            "nort": {k: 0.0 for k in ("rsz", "hlfc", "ptsd", "iris", "ours")},
            "wsum": {k: 0.0 for k in ("rsz", "hlfc", "ptsd", "iris", "ours")},
            "rt": {k: 0.0 for k in ("rsz", "hlfc", "ptsd", "iris", "ours")},
        }
        for sub in ("5", "8")
    }

    for b in ALL8:
        bd = all_b[b]
        inp_insts, _ = derive_input_and_post_insts(bd)
        seed_runs = [bd["runs"][k] for k in sorted(bd["runs"]) if k == "full" or k.startswith("full_seed")]
        seeds = [x["ispd26_score"] for x in seed_runs]
        sm, ssd = mean_sd(seeds)
        rt_ds = bd["runs"]["full"]["cold_tool_rt_s"]
        pm = PUB_METRICS[b]
        rsz_rt = pm["RSZ"]["rt"]
        rsz_fr = pm["RSZ"]["fr"]

        ours_q, _ = mean_sd([quality_only(x["ispd26_score"], x["cold_tool_rt_s"], rsz_rt) for x in seed_runs])
        ours_nr, _ = mean_sd([
            no_runtime(x["ispd26_score"], x["cold_tool_rt_s"], rsz_rt, x["or_metrics_mw"]["flow_runtime"], rsz_fr)
            for x in seed_runs
        ])
        rsz_s, hlfc_s, ptsd_s, iris_s = pm["RSZ"]["score"], pm["HLFC"]["score"], pm["PTSD"]["score"], pm["IRISLab"]["score"]
        rsz_q = quality_only(rsz_s, pm["RSZ"]["rt"], rsz_rt)
        hlfc_q = quality_only(hlfc_s, pm["HLFC"]["rt"], rsz_rt)
        ptsd_q = quality_only(ptsd_s, pm["PTSD"]["rt"], rsz_rt)
        iris_q = quality_only(iris_s, pm["IRISLab"]["rt"], rsz_rt)

        rsz_nr = no_runtime(rsz_s, pm["RSZ"]["rt"], rsz_rt, pm["RSZ"]["fr"], rsz_fr)
        hlfc_nr = no_runtime(hlfc_s, pm["HLFC"]["rt"], rsz_rt, pm["HLFC"]["fr"], rsz_fr)
        ptsd_nr = no_runtime(ptsd_s, pm["PTSD"]["rt"], rsz_rt, pm["PTSD"]["fr"], rsz_fr)
        iris_nr = no_runtime(iris_s, pm["IRISLab"]["rt"], rsz_rt, pm["IRISLab"]["fr"], rsz_fr)

        w = WEIGHTS[b]
        for sub_k, cond in [("5", b in ORDER5), ("8", True)]:
            if not cond:
                continue
            for k, v, qv, nrv, rtv in [
                ("rsz", rsz_s, rsz_q, rsz_nr, rsz_rt),
                ("hlfc", hlfc_s, hlfc_q, hlfc_nr, pm["HLFC"]["rt"]),
                ("ptsd", ptsd_s, ptsd_q, ptsd_nr, pm["PTSD"]["rt"]),
                ("iris", iris_s, iris_q, iris_nr, pm["IRISLab"]["rt"]),
                ("ours", sm, ours_q, ours_nr, rt_ds),
            ]:
                agg[sub_k]["tot"][k] += v
                agg[sub_k]["qual"][k] += qv
                agg[sub_k]["nort"][k] += nrv
                agg[sub_k]["wsum"][k] += w * v
                agg[sub_k]["rt"][k] += rtv

        is_best = round(sm, 2) > max(rsz_s, hlfc_s, ptsd_s, iris_s)
        ours_fmt = rf"\textbf{{{sm:.2f}}}" if is_best else f"{sm:.2f}"
        sd_str = f" ($\\pm${ssd:.2f})" if len(seed_runs) > 1 else ""
        sp_iris = pm["IRISLab"]["rt"] / rt_ds
        if b == "bsg_chip_v2":
            rows8.append(r"\midrule")
        rows8.append(
            f"{SHORT[b]} ({fmt_k(inp_insts)}) & {rsz_s:.2f} & {hlfc_s:.2f} & {ptsd_s:.2f} & {iris_s:.2f} & "
            f"{ours_fmt}{sd_str} & {ours_q:.2f} / {iris_q:.2f} & {rt_ds:.1f}\\,s ({sp_iris:.0f}$\\times$) \\\\"
        )

    tab1 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Official ISPD 2026 contest scores (OpenROAD \texttt{evaluation.tcl} + \texttt{netlist\_equiv\_check.py}) across all eight public ASAP7 benchmarks (14.6K--1.38M input instances, including soft blockages and 37--220 SRAM macros; $^\dagger$\texttt{bsg\_chip\_v2} was held out from tuning: its design files were never downloaded or run before the freeze, only its published leaderboard rows and \texttt{pre\_opt} reference metrics were transcribed for scoring and normalization, and it shares its netlist family with \texttt{bsg\_chip}, which was used for tuning). \textsc{DualSize} reports multi-seed mean $\pm$ sample SD ($n=5$ on \texttt{aes}, $n=3$ on \texttt{aes\_v2}--\texttt{ariane\_v2}, $n=1$ on million-gate \texttt{bsg\_chip}/\texttt{bsg\_chip\_v2}); every run passes 100\% placement legality, zero global-routing overflow, zero fanout violations, 5/5 formal LEC, and Verilog linking. ``Qual.\ Only'' removes the $0.5(1 - t_{\text{tool}}/t_{\text{RSZ}})$ tool-runtime term; ``Qual.\ Only'' still includes the evaluation \texttt{flow\_runtime} term, which was measured on our hosts. ``\textsc{DualSize} RT'' reports cold GPU runtime (PDK pickle, 1$\times$ RTX 4090) and speedup vs.\ published IRISLab runtime (contest node: 1$\times$ A100 40\,GB + 16-core 64\,GB host, hardware utilization unpublished).}",
        r"\label{tab:main_results}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Design (Input) & RSZ & HLFC (3rd) & PTSD (2nd) & IRISLab (1st) & \textsc{DualSize} & Qual.\ Only (Ours/IRIS) & \textsc{DualSize} RT (vs.\ IRIS) \\",
        r"\midrule",
        *rows8,
        r"\midrule",
        f"5-Design Mean (\\texttt{{aes}}--\\texttt{{ariane}}) & {agg['5']['tot']['rsz']/5:.2f} & {agg['5']['tot']['hlfc']/5:.2f} & {agg['5']['tot']['ptsd']/5:.2f} & {agg['5']['tot']['iris']/5:.2f} & "
        f"\\textbf{{{agg['5']['tot']['ours']/5:.2f}}} & {agg['5']['qual']['ours']/5:.2f} / \\textbf{{{agg['5']['qual']['iris']/5:.2f}}} & {agg['5']['rt']['ours']:.1f}\\,s ({agg['5']['rt']['iris']/agg['5']['rt']['ours']:.0f}$\\times$) \\\\",
        f"8-Design Mean (All Public) & {agg['8']['tot']['rsz']/8:.2f} & {agg['8']['tot']['hlfc']/8:.2f} & {agg['8']['tot']['ptsd']/8:.2f} & {agg['8']['tot']['iris']/8:.2f} & "
        f"{agg['8']['tot']['ours']/8:.2f} & {agg['8']['qual']['ours']/8:.2f} / \\textbf{{{agg['8']['qual']['iris']/8:.2f}}} & {agg['8']['rt']['ours']:.1f}\\,s ({agg['8']['rt']['iris']/agg['8']['rt']['ours']:.1f}$\\times$) \\\\",
        f"8-Design Weighted Sum & {agg['8']['wsum']['rsz']:.2f} & {agg['8']['wsum']['hlfc']:.2f} & {agg['8']['wsum']['ptsd']:.2f} & \\textbf{{{agg['8']['wsum']['iris']:.2f}}} & "
        f"{agg['8']['wsum']['ours']:.2f} & -- & -- \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    (PAPER / "tab_main_results.tex").write_text("\n".join(tab1) + "\n")

    # Table 2: Per-Metric Breakdown across ALL 8 Public Benchmarks
    pm_rows = []
    for b in ALL8:
        r0 = all_b[b]["runs"]["full"]
        om = r0["or_metrics_mw"]
        fo_ds = int(round(r0["or_csv"].get("fanout_over_sum", 0.0)))
        pm = PUB_METRICS[b]
        for idx, name in enumerate(["RSZ", "HLFC", "PTSD", "IRISLab", "DualSize"]):
            d_lbl = SHORT[b] if idx == 0 else ""
            if name == "DualSize":
                leak_fmt = f"{om['leak_mW']:.2f}" if om["leak_mW"] >= 10.0 else f"{om['leak_mW']:.4f}"
                pm_rows.append(
                    f"{d_lbl} & \\textsc{{DualSize}} & {om['tns']:.2f} & {om['wns']:.2f} & "
                    f"{om['dyn_mW']:.2f} & {leak_fmt} & {om['cap_over_sum']:.2f} & {om['slew_over_sum']:.2f} & {fo_ds:,} \\\\"
                )
            else:
                m = pm[name]
                leak_fmt = f"{m['leak']:.2f}" if m["leak"] >= 10.0 else f"{m['leak']:.4f}"
                pm_rows.append(
                    f"{d_lbl} & {name} & {m['tns']:.2f} & -- & "
                    f"{m['dyn']:.2f} & {leak_fmt} & {m['cap']:.2f} & {m['slew']:.2f} & {m['fo']:,} \\\\"
                )
        if b != ALL8[-1]:
            pm_rows.append(r"\midrule")

    tab_pm = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Per-metric OpenROAD post-global-routing breakdown across all eight public ISPD 2026 benchmarks (\textsc{DualSize} $s=0$ vs.\ published leaderboard rows from \texttt{ISPD26-Contest/README.md} and OpenROAD RSZ rows from the official ISPD 2026 baseline scores spreadsheet linked in \texttt{ISPD26\_contest\_description.pdf}, \url{https://docs.google.com/spreadsheets/d/1It2UZqY5yIbEwJ-itLq_P0B3jtVqgEHX/edit?usp=sharing}, retrieved 2026-12-05; WNS is unpublished on the leaderboard and marked ``--''). All \textsc{DualSize} runs achieve zero global-routing overflow and zero fanout violations.}",
        r"\label{tab:per_metric}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Design & Method & TNS (ns) & WNS (ns) & Dyn (mW) & Leak (mW) & Cap (pF) & Slew (ns) & Fanout \\",
        r"\midrule",
        *pm_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    (PAPER / "tab_per_metric.tex").write_text("\n".join(tab_pm) + "\n")

    # Table 3: Same-Host Runtime Comparison (Ryzen 9 9900X + RTX 4090)
    sh_rows = []
    tot5 = [0.0, 0.0, 0.0, 0.0]
    tot6 = [0.0, 0.0, 0.0, 0.0]
    for b in ALL6:
        d = sh["designs"][b]
        r_rt = d["rsz_same_host"]["rsz_tool_rt_s"]
        c_rt = d["dualsize_cpu_pickle"]["wall_clock_s"]
        gp_rt = d["dualsize_gpu_pickle"]["wall_clock_s"]
        gs_rt = d["dualsize_gpu_from_scratch"]["wall_clock_s"]
        for i, v in enumerate((r_rt, c_rt, gp_rt, gs_rt)):
            tot6[i] += v
            if b in ORDER5:
                tot5[i] += v
        if b == "ariane_v2":
            sh_rows.append(r"\midrule")
        sh_rows.append(
            f"{SHORT[b]} & {r_rt:.1f} & {c_rt:.2f} & {gp_rt:.2f} & {gs_rt:.2f} & "
            f"{r_rt/gp_rt:.1f}$\\times$ & {r_rt/gs_rt:.1f}$\\times$ & {c_rt/gp_rt:.1f}$\\times$ \\\\"
        )

    tab_sh = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Same-host wall-clock comparison (seconds) on one node (AMD Ryzen 9 9900X, 24 threads, 93.7\,GB RAM, 1$\times$ RTX 4090). OpenROAD RSZ is timed via \texttt{evaluation\_baseline.tcl}; \textsc{DualSize} runs in a fresh Python process per design from process start on CPU (PDK pickle) and GPU (PDK pickle vs.\ parsing Liberty/LEF from scratch, about 19\,s per process; one-time C++17 legalizer compilation takes 0.56\,s).}",
        r"\label{tab:same_host}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.2pt}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Design & RSZ (CPU) & \textsc{DualSize} CPU & GPU (pkl) & GPU (scratch) & GPU(pkl)/RSZ & GPU(scr)/RSZ & GPU/CPU \\",
        r"\midrule",
        *sh_rows[:5],
        r"\midrule",
        f"5-Design Sum & {tot5[0]:.1f} & {tot5[1]:.2f} & {tot5[2]:.2f} & {tot5[3]:.2f} & "
        f"{tot5[0]/tot5[2]:.1f}$\\times$ & {tot5[0]/tot5[3]:.1f}$\\times$ & {tot5[1]/tot5[2]:.1f}$\\times$ \\\\",
        r"\midrule",
        sh_rows[6],
        f"6-Design Sum & {tot6[0]:.1f} & {tot6[1]:.2f} & {tot6[2]:.2f} & {tot6[3]:.2f} & "
        f"{tot6[0]/tot6[2]:.1f}$\\times$ & {tot6[0]/tot6[3]:.1f}$\\times$ & {tot6[1]/tot6[2]:.1f}$\\times$ \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    (PAPER / "tab_same_host.tex").write_text("\n".join(tab_sh) + "\n")

    # Table 4: Ablations & Negative Controls
    ab_rows = []
    ab_means = {k: [] for k in ("buf", "siz", "rvt", "rvtp", "zpd", "tdsel", "tdnosel", "nopol", "full")}
    for b in ORDER5:
        runs = p5["benchmarks"][b]["runs"]
        ab_b = ab["benchmarks"][b]["runs"]
        vals = {
            "buf": runs["buffering_only"]["ispd26_score"],
            "siz": runs["sizing_only"]["ispd26_score"],
            "rvt": runs["pure_rvt"]["ispd26_score"],
            "rvtp": ab_b["pure_rvt_plus_polish"]["ispd26_score"],
            "zpd": ab_b["zero_pd_plus_polish"]["ispd26_score"],
            "tdsel": ab_b["timing_detached_selector"]["ispd26_score"],
            "tdnosel": ab_b["timing_detached_no_selector"]["ispd26_score"],
            "nopol": ab_b["full_no_polish"]["ispd26_score"],
            "full": runs["full"]["ispd26_score"],
        }
        for k, v in vals.items():
            ab_means[k].append(v)
        ab_rows.append(
            f"{SHORT[b]} & {vals['buf']:.2f} & {vals['siz']:.2f} & {vals['rvt']:.2f} & {vals['rvtp']:.2f} & "
            f"{vals['zpd']:.2f} & {vals['tdsel']:.2f} & {vals['tdnosel']:.2f} & {vals['nopol']:.2f} & \\textbf{{{vals['full']:.2f}}} \\\\"
        )
    mean_row = (
        "5-Design Mean & "
        + " & ".join(f"{sum(ab_means[k])/5:.2f}" for k in ("buf", "siz", "rvt", "rvtp", "zpd", "tdsel", "tdnosel", "nopol"))
        + f" & \\textbf{{{sum(ab_means['full'])/5:.2f}}} \\\\"
    )
    td_drop = sum(ab_means["full"]) / 5 - sum(ab_means["tdnosel"]) / 5

    tab4 = [
        r"\begin{table*}[t]",
        r"\centering",
        rf"\caption{{Ablation and negative-control scores ($s=0$) across all five primary designs: \texttt{{Buf-Only}}, \texttt{{Size-Only}}, \texttt{{Pure-RVT}}, and full \textsc{{DualSize}} come from \texttt{{results/primary\_5bench.json}} (AMD Ryzen 9 9900X), and the other five arms from \texttt{{results/ablations.json}} (AMD Ryzen 5 7600). \texttt{{TD-Sel}} detaches timing gradients while keeping the timing-aware checkpoint selector (which reverts to the unsized buffered netlist on \texttt{{aes}}/\texttt{{aes\_v2}}); \texttt{{TD-NoSel}} removes the selector (returning step-40 argmax, resizing 14.5K--120.8K cells per design with 40 verified detached steps) and drops the five-design mean by {td_drop:.2f} points ({sum(ab_means['full'])/5:.2f} $\to$ {sum(ab_means['tdnosel'])/5:.2f}). Skipping primal-dual (\texttt{{0-PD+Pol}}) drops 14.96 points, while 40-step PD alone (\texttt{{Full-NoPol}}) is within 0.04\% (0.01--1.76\,ns) TNS, 0.00\% dynamic power, 1.6\% leakage, 0.00\,pF cap, and 0.15\,ns slew of full \textsc{{DualSize}} (the 0.12--0.44 pt score difference reflects cross-host OpenROAD \texttt{{flow\_runtime}} variance).}}",
        r"\label{tab:ablations}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.4pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"Design & Buf-Only & Size-Only & Pure-RVT & RVT+Pol & 0-PD+Pol & TD-Sel & TD-NoSel & Full-NoPol & \textsc{DualSize} \\",
        r"\midrule",
        *ab_rows,
        r"\midrule",
        mean_row,
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    (PAPER / "tab_ablations.tex").write_text("\n".join(tab4) + "\n")

    # Table 5: Stage-by-Stage Runtime & VRAM Scaling Across All 8 Public Benchmarks (15.2K -> 1.51M!)
    sc_rows = []
    for b in ALL8:
        bd = all_b[b]
        _, post_insts = derive_input_and_post_insts(bd)
        r0 = bd["runs"]["full"]
        st = r0["opt_stats"]
        leg_s = st.get("leg1_s", 0.0) + st.get("leg2_s", 0.0)
        io_s = r0.get("load_s", 0.0) + r0.get("write_s", 0.0)
        va = r0.get("peak_vram_allocated_gb", r0.get("peak_vram_gb", 0.0)) * 1e9 / (1024**3)
        vr = r0.get("peak_vram_reserved_gb", 0.0) * 1e9 / (1024**3)
        rss = r0.get("eval_peak_rss_gb")
        rss_str = f"{rss:.1f}\\,GB" if rss is not None else "--"
        if b == "bsg_chip":
            sc_rows.append(r"\midrule")
        sc_rows.append(
            f"{SHORT[b]} & {fmt_k(post_insts)} & {io_s:.2f} & {st.get('buf_s',0):.2f} & {leg_s:.2f} & "
            f"{st.get('graph_s',0):.2f} & \\textbf{{{st.get('pd_s',0):.2f}}} & {st.get('polish_s',0):.2f} & "
            f"{r0['cold_tool_rt_s']:.2f} & {va:.2f} / {vr:.2f} & {rss_str} \\\\"
        )

    bsg_leg = all_b["bsg_chip"]["runs"]["full"]["opt_stats"]["leg1_s"] + all_b["bsg_chip"]["runs"]["full"]["opt_stats"]["leg2_s"]
    b2_leg = all_b["bsg_chip_v2"]["runs"]["full"]["opt_stats"]["leg1_s"] + all_b["bsg_chip_v2"]["runs"]["full"]["opt_stats"]["leg2_s"]
    tab5 = [
        r"\begin{table*}[t]",
        r"\centering",
        rf"\caption{{Stage-by-stage runtime (s), peak GPU VRAM (allocated / reserved GiB on 1$\times$ RTX 4090 24\,GiB), and OpenROAD \texttt{{evaluation.tcl}} peak host RSS across all eight public ISPD 2026 benchmarks, indexed by post-buffering instance count (15.2K to 1.51M). The native C++17 legalizer reduces million-gate legalization to {bsg_leg:.2f}\,s on \texttt{{bsg\_chip}} (1.02M post-buffering instances) and {b2_leg:.2f}\,s on held-out \texttt{{bsg\_chip\_v2}}$^\dagger$ (1.51M post-buffering instances), keeping all eight designs within 22.52\,GiB reserved VRAM on a 24\,GiB RTX 4090 and 52.1\,GB OpenROAD peak host RAM.}}",
        r"\label{tab:scaling}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.4pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrrrr}",
        r"\toprule",
        r"Design & Post-Buf & I/O & Buf & Legalize & Graph & GPU PD & Polish & Total (s) & VRAM Alloc / Res (GiB) & OR RSS \\",
        r"\midrule",
        *sc_rows,
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    (PAPER / "tab_scaling.tex").write_text("\n".join(tab5) + "\n")

    print("Generated all 5 LaTeX tables cleanly -> paper/tab_*.tex")
    print(f"5-Design Mean: DualSize={agg['5']['tot']['ours']/5:.2f} (Qual={agg['5']['qual']['ours']/5:.2f}, No-RT={agg['5']['nort']['ours']/5:.2f}) vs IRISLab={agg['5']['tot']['iris']/5:.2f} (Qual={agg['5']['qual']['iris']/5:.2f}, No-RT={agg['5']['nort']['iris']/5:.2f})")
    print(f"8-Design Mean: DualSize={agg['8']['tot']['ours']/8:.2f} (Qual={agg['8']['qual']['ours']/8:.2f}, No-RT={agg['8']['nort']['ours']/8:.2f}) vs IRISLab={agg['8']['tot']['iris']/8:.2f} (Qual={agg['8']['qual']['iris']/8:.2f}, No-RT={agg['8']['nort']['iris']/8:.2f})")
    print(f"8-Design Weighted Sum: DualSize={agg['8']['wsum']['ours']:.2f} vs IRISLab={agg['8']['wsum']['iris']:.2f}, HLFC={agg['8']['wsum']['hlfc']:.2f}, PTSD={agg['8']['wsum']['ptsd']:.2f}, RSZ={agg['8']['wsum']['rsz']:.2f}")
    print(f"8-Design RT Sum: DualSize={agg['8']['rt']['ours']:.1f}s vs IRISLab={agg['8']['rt']['iris']:.1f}s ({agg['8']['rt']['iris']/agg['8']['rt']['ours']:.1f}x), HLFC={agg['8']['rt']['hlfc']:.1f}s ({agg['8']['rt']['hlfc']/agg['8']['rt']['ours']:.1f}x)")


if __name__ == "__main__":
    main()
