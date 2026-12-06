#!/usr/bin/env python3
"""Official ISPD 2026 Contest scoring, OpenROAD log/LEC parsers, and Verilog link checks."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Dict, Tuple

# Verified against ISPD26-Contest/baseline_scores.xlsx & README.md (0.00 diff across 8/9 winner rows)
OFFICIAL_REFS = {
    "aes_cipher_top": {
        "folder": "TCP_250_UTIL_0.40",
        "script_subdir": "aes_cipher_top",
        "top_module": "aes_cipher_top",
        "tns": -311.27,
        "dyn_mW": 70.091,
        "leak_mW": 0.1090,
        "cap_over_sum": 0.31,
        "slew_over_sum": 539.39,
        "fanout_over_sum": 0.0,
        "max_gr_overflow": 0.0,
        "total_gr_overflow": 0.0,
        "rsz_tool_rt": 54.0,
        "rsz_flow_rt": 7.0,
        "disp_um": 0.0,
    },
    "aes_cipher_top_v2": {
        "folder": "TCP_200_UTIL_0.40",
        "script_subdir": "aes_cipher_top",
        "top_module": "aes_cipher_top",
        "tns": -109.5143,
        "dyn_mW": 305.91183,
        "leak_mW": 0.11817,
        "cap_over_sum": 0.2828,
        "slew_over_sum": 259.873,
        "fanout_over_sum": 0.01,
        "max_gr_overflow": 0.01,
        "total_gr_overflow": 0.01,
        "rsz_tool_rt": 116.0,
        "rsz_flow_rt": 6.0,
        "disp_um": 0.3131,
    },
    "jpeg_encoder": {
        "folder": "TCP_350_UTIL_0.70",
        "script_subdir": "jpeg_encoder",
        "top_module": "jpeg_encoder",
        "tns": -19920.66,
        "dyn_mW": 185.719,
        "leak_mW": 0.2810,
        "cap_over_sum": 6.34,
        "slew_over_sum": 57206.73,
        "fanout_over_sum": 0.0,
        "max_gr_overflow": 0.0,
        "total_gr_overflow": 0.0,
        "rsz_tool_rt": 205.0,
        "rsz_flow_rt": 9.0,
        "disp_um": 0.0,
    },
    "jpeg_encoder_v2": {
        "folder": "TCP_450_UTIL_0.65",
        "script_subdir": "jpeg_encoder",
        "top_module": "jpeg_encoder",
        "tns": -16853.2842,
        "dyn_mW": 169.46083,
        "leak_mW": 0.21917,
        "cap_over_sum": 6.9589,
        "slew_over_sum": 21311.4747,
        "fanout_over_sum": 0.01,
        "max_gr_overflow": 0.01,
        "total_gr_overflow": 0.01,
        "rsz_tool_rt": 214.0,
        "rsz_flow_rt": 10.0,
        "disp_um": 0.0606,
    },
    "ariane": {
        "folder": "TCP_900_UTIL_0.30",
        "script_subdir": "ariane",
        "top_module": "ariane",
        "tns": -1097386.88,
        "dyn_mW": 147.38,
        "leak_mW": 5.62,
        "cap_over_sum": 50.99,
        "slew_over_sum": 1732406.820001,
        "fanout_over_sum": 0.0,
        "max_gr_overflow": 0.0,
        "total_gr_overflow": 0.0,
        "rsz_tool_rt": 792.0,
        "rsz_flow_rt": 70.0,
        "disp_um": 0.0,
    },
    "ariane_v2": {
        "folder": "TCP_950_UTIL_0.45",
        "script_subdir": "ariane",
        "top_module": "ariane",
        "tns": -192248.58,
        "dyn_mW": 132.92,
        "leak_mW": 5.08,
        "cap_over_sum": 78.79,
        "slew_over_sum": 278972.32,
        "fanout_over_sum": 146927.0,
        "max_gr_overflow": 0.0,
        "total_gr_overflow": 0.0,
        "rsz_tool_rt": 1323.0,
        "rsz_flow_rt": 50.0,
        "disp_um": 0.0,
    },
    "bsg_chip": {
        "folder": "TCP_1200_UTIL_0.30",
        "script_subdir": "bsg_chip",
        "top_module": "bsg_chip",
        "tns": -489273.31,
        "dyn_mW": 767.8,
        "leak_mW": 37.2,
        "cap_over_sum": 281.1,
        "slew_over_sum": 665351.730001,
        "fanout_over_sum": 0.0,
        "max_gr_overflow": 0.0,
        "total_gr_overflow": 0.0,
        "rsz_tool_rt": 1851.0,
        "rsz_flow_rt": 1515.0,
        "disp_um": 0.0,
    },
    "bsg_chip_v2": {
        "folder": "AUTO",
        "script_subdir": "bsg_chip",
        "top_module": "bsg_chip",
        "tns": -651923.75,
        "dyn_mW": 1645.2,
        "leak_mW": 34.8,
        "cap_over_sum": 561.03,
        "slew_over_sum": 1096020.610002,
        "fanout_over_sum": 0.0,
        "max_gr_overflow": 0.0,
        "total_gr_overflow": 0.0,
        "rsz_tool_rt": 1185.0,
        "rsz_flow_rt": 678.0,
        "disp_um": 0.0,
    },
}

OFFICIAL_RSZ = {
    "aes_cipher_top": {"score": 78.07, "tns": -19.55, "dyn_mW": 74.479, "leak_mW": 0.1210, "cap": 0.0, "slew": 0.0, "tool_rt": 54.0},
    "aes_cipher_top_v2": {"score": 57.51, "tns": -49.56, "dyn_mW": 301.883, "leak_mW": 0.1170, "cap": 0.02, "slew": 1.20, "tool_rt": 116.0},
    "jpeg_encoder": {"score": 97.74, "tns": -406.37, "dyn_mW": 123.691, "leak_mW": 0.3090, "cap": 0.0, "slew": 0.0, "tool_rt": 205.0},
    "jpeg_encoder_v2": {"score": 91.22, "tns": -851.17, "dyn_mW": 166.787, "leak_mW": 0.2130, "cap": 0.0, "slew": 0.72, "tool_rt": 214.0},
    "ariane": {"score": 89.81, "tns": -12748.79, "dyn_mW": 143.33, "leak_mW": 5.67, "cap": 0.0, "slew": 154.48, "tool_rt": 792.0},
    "ariane_v2": {"score": 75.06, "tns": -31256.91, "dyn_mW": 141.89, "leak_mW": 5.11, "cap": 0.02, "slew": 0.14, "tool_rt": 1323.0},
    "bsg_chip": {"score": 70.20, "tns": -119199.7, "dyn_mW": 773.8, "leak_mW": 37.2, "cap": 0.0, "slew": 832.24, "tool_rt": 1851.0},
    "bsg_chip_v2": {"score": 76.60, "tns": -90448.4, "dyn_mW": 1735.1, "leak_mW": 34.9, "cap": 0.01, "slew": 444.97, "tool_rt": 1185.0},
}

OFFICIAL_WINNERS = {
    "aes_cipher_top": {"IRISLab": 123.17, "PTSD": 113.71, "HLFC": 113.58},
    "aes_cipher_top_v2": {"IRISLab": 120.48, "PTSD": 99.02, "HLFC": 105.49},
    "jpeg_encoder": {"IRISLab": 145.62, "PTSD": 142.89, "HLFC": 143.08},
    "jpeg_encoder_v2": {"IRISLab": 138.14, "PTSD": 132.03, "HLFC": 129.77},
    "ariane": {"IRISLab": 94.33, "PTSD": 95.94, "HLFC": 96.04},
    "ariane_v2": {"IRISLab": 88.39, "PTSD": 81.09, "HLFC": 82.92},
    "bsg_chip": {"IRISLab": 88.55, "PTSD": 80.12, "HLFC": 78.41},
    "bsg_chip_v2": {"IRISLab": 93.06, "PTSD": 83.27, "HLFC": 86.36},
}


def run_cmd(cmd: str, env: dict | None = None, cwd: str | None = None) -> dict:
    merged = os.environ.copy()
    if env:
        merged.update(env)
    p = subprocess.run(cmd, shell=True, cwd=cwd, env=merged, capture_output=True, text=True)
    return {"rc": p.returncode, "stdout": p.stdout, "stderr": p.stderr}


def parse_csv_row(csv_text: str) -> dict:
    lines = [ln.strip() for ln in csv_text.strip().splitlines() if ln.strip()]
    if len(lines) < 2:
        return {}
    hdr = [h.strip() for h in lines[0].split(",")]
    vals = [v.strip() for v in lines[1].split(",")]
    out = {}
    for k, v in zip(hdr, vals):
        try:
            out[k] = float(v)
        except Exception:
            out[k] = v
    return out


def parse_equiv_avg_movement_um(equiv_stdout: str) -> float:
    m = re.search(r"Average movement:\s*([0-9]+(?:\.[0-9]+)?)", equiv_stdout)
    return float(m.group(1)) if m else 0.0


def extract_or_metrics_mw(or_csv: dict) -> dict:
    """Convert raw parse_log.py CSV dict into normalized mW/ns/pF units."""
    def _gf(k, default=0.0):
        v = or_csv.get(k, default)
        return float(v) if isinstance(v, (int, float)) else float(default)

    tot_pW = _gf("total_power")
    leak_pW = _gf("leakage_power")
    dyn_pW = _gf("dynamic_power") if isinstance(or_csv.get("dynamic_power"), (int, float)) else max(0.0, tot_pW - leak_pW)
    return {
        "tns": _gf("tns"),
        "wns": _gf("wns"),
        "dyn_mW": dyn_pW / 1e9,
        "leak_mW": leak_pW / 1e9,
        "cap_over_sum": _gf("cap_over_sum"),
        "slew_over_sum": _gf("slew_over_sum"),
        "fanout_over_sum": _gf("fanout_over_sum"),
        "max_gr_overflow": _gf("max_gr_overflow"),
        "total_gr_overflow": _gf("total_gr_overflow"),
        "flow_runtime": _gf("flow_runtime"),
    }


def compute_ispd26_score(design_name: str, m_mw: dict, tool_rt_s: float, disp_um: float) -> float:
    """Exact ISPD 2026 final design_score matching baseline_scores.xlsx + README.md."""
    r = OFFICIAL_REFS[design_name]
    flow_rt = float(m_mw.get("flow_runtime", r["rsz_flow_rt"]))
    return (
        80.0 * (1.0 - abs(m_mw["tns"]) / abs(r["tns"]))
        + 40.0 * (1.0 - m_mw["dyn_mW"] / r["dyn_mW"])
        + 40.0 * (1.0 - m_mw["leak_mW"] / r["leak_mW"])
        + (10.0 * (1.0 - m_mw["cap_over_sum"] / r["cap_over_sum"]) if r["cap_over_sum"] > 0 else 0.0)
        + (0.001 * (1.0 - m_mw["slew_over_sum"] / r["slew_over_sum"]) if r["slew_over_sum"] > 0 else 0.0)
        + (1.0 * (1.0 - m_mw["fanout_over_sum"] / r["fanout_over_sum"]) if r["fanout_over_sum"] > 0 else 0.0)
        + (1.0 * (1.0 - m_mw["max_gr_overflow"] / r["max_gr_overflow"]) if r["max_gr_overflow"] > 0 else 0.0)
        + (1.0 * (1.0 - m_mw["total_gr_overflow"] / r["total_gr_overflow"]) if r["total_gr_overflow"] > 0 else 0.0)
        + 0.5 * (1.0 - float(tool_rt_s) / r["rsz_tool_rt"])
        + 1.0 * (1.0 - flow_rt / r["rsz_flow_rt"])
        + (0.5 * (1.0 - float(disp_um) / r["disp_um"]) if r["disp_um"] > 0 else (-0.5 * float(disp_um) if disp_um > 0 else 0.0))
    )


def resolve_benchmark_folder(design_name: str, bench_root: str = "/ISPD26-Contest/Benchmarks") -> str:
    """Resolve benchmark TCP/UTIL subdirectory name (supports AUTO discovery for held-out designs)."""
    folder = OFFICIAL_REFS[design_name]["folder"]
    if folder and folder != "AUTO":
        return folder
    droot = Path(bench_root) / design_name
    cands = sorted(p.name for p in droot.iterdir() if p.is_dir() and p.name.startswith("TCP_"))
    if not cands:
        raise FileNotFoundError(f"Could not find TCP_* folder under {droot}")
    return cands[0]


def verify_openroad_all(
    design_name: str,
    out_def: Path,
    out_v: Path,
    tag: str,
    tool_rt_s: float,
) -> dict:
    """Run official evaluation.tcl, run_equiv_check.tcl, netlist_equiv_check.py, AND OpenROAD read_verilog link check."""
    ref = OFFICIAL_REFS[design_name]
    folder_name = resolve_benchmark_folder(design_name)
    script_dir = f"/ISPD26-Contest/scripts/{ref['script_subdir']}"
    os.makedirs(f"{script_dir}/{folder_name}", exist_ok=True)
    env = {
        "TOP_PROJ_DIR": "/ISPD26-Contest",
        "PROJ_DIR": "/ISPD26-Contest/scripts",
        "DESIGN_NAME": design_name,
        "FOLDER_NAME": folder_name,
        "CONGESTION_REPORT": f"{folder_name}/congestion_report_{tag}.rpt",
    }

    Path(f"{script_dir}/design_setup.tcl").write_text(
        f"set sdc_file ${{top_proj_dir}}/Benchmarks/${{design_name}}/${{folder}}/contest.sdc\n"
        f"set def_file {out_def}\n"
        f"set verilog_netlist {out_v}\n"
    )
    ev = run_cmd("/OpenROAD/build/bin/openroad -exit /ISPD26-Contest/scripts/evaluation.tcl", env=env, cwd=script_dir)
    log_p = f"{script_dir}/{folder_name}/{tag}_eval.log"
    Path(log_p).write_text(ev["stdout"] + "\n" + ev["stderr"])
    csv_p = f"{script_dir}/{folder_name}/{tag}_metrics.csv"
    run_cmd(f"python3 /ISPD26-Contest/scripts/parse_log.py {log_p} --csv {csv_p}", env=env, cwd=script_dir)
    or_csv = parse_csv_row(Path(csv_p).read_text()) if Path(csv_p).exists() else {}
    m_mw = extract_or_metrics_mw(or_csv) if or_csv else {}

    # Copy outputs to script_dir/folder_name/<design_name>.{def,v} as expected by run_equiv_check.tcl & netlist_equiv_check.py
    run_cmd(f"cp {out_def} {script_dir}/{folder_name}/{design_name}.def && cp {out_v} {script_dir}/{folder_name}/{design_name}.v")
    eq_tcl = run_cmd("/OpenROAD/build/bin/openroad -exit /ISPD26-Contest/scripts/run_equiv_check.tcl", env=env, cwd=script_dir)
    eq_py = run_cmd(
        f"python3 /ISPD26-Contest/equiv_check/netlist_equiv_check.py "
        f"--pre_opt /ISPD26-Contest/Benchmarks/{design_name}/{folder_name} "
        f"--post_opt {script_dir}/{folder_name} "
        f"--equiv_cells /ISPD26-Contest/equiv_check/asap7_equivalent_cell_list.csv",
        env=env,
        cwd="/ISPD26-Contest/equiv_check",
    )

    # Strict Verilog-only link_design check (catches escaped/bus syntax corruption that read_def-only ignores!)
    vlink_tcl = f"{script_dir}/check_vlink_{tag}.tcl"
    Path(vlink_tcl).write_text(
        "set top_proj_dir \"$::env(TOP_PROJ_DIR)\"\n"
        "source lib_setup.tcl\n"
        "foreach lef_file ${lefs} { read_lef $lef_file }\n"
        "foreach lib_file ${libbest} { read_liberty $lib_file }\n"
        f"read_verilog {out_v}\n"
        f"link_design {ref['top_module']}\n"
        "puts \"VLINK_OK\"\n"
    )
    vl = run_cmd(f"/OpenROAD/build/bin/openroad -exit {vlink_tcl}", env=env, cwd=script_dir)
    vlink_ok = (vl["rc"] == 0) and ("VLINK_OK" in vl["stdout"]) and ("Error:" not in vl["stdout"] + vl["stderr"])

    ev_all = ev["stdout"] + "\n" + ev["stderr"]
    dpl_warns = [ln for ln in ev_all.splitlines() if "DPL-" in ln or "Error:" in ln or "ERROR" in ln]
    legal_ok = (
        (ev["rc"] == 0)
        and not any("check_placement" in ln and "fail" in ln.lower() for ln in ev_all.splitlines())
        and not any("DPL-" in ln for ln in dpl_warns)
    )
    disp_um = parse_equiv_avg_movement_um(eq_py["stdout"])
    has_numeric_tns = isinstance(or_csv.get("tns"), (int, float))
    score = (
        compute_ispd26_score(design_name, m_mw, tool_rt_s, disp_um)
        if (ev["rc"] == 0 and has_numeric_tns and m_mw)
        else None
    )

    return {
        "eval_rc": ev["rc"],
        "legal_ok": legal_ok,
        "vlink_rc": vl["rc"],
        "vlink_ok": vlink_ok,
        "vlink_tail": (vl["stdout"] + "\n" + vl["stderr"])[-500:] if not vlink_ok else "VLINK_OK",
        "dpl_or_err_lines": dpl_warns[:20],
        "or_csv": or_csv,
        "or_metrics_mw": m_mw,
        "disp_um": round(disp_um, 4),
        "ispd26_score": round(score, 2) if score is not None else None,
        "equiv_tcl_rc": eq_tcl["rc"],
        "equiv_py_rc": eq_py["rc"],
        "equiv_py_stdout": eq_py["stdout"][-800:],
        "eval_tail": ev_all[-1000:],
    }
