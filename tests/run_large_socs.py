"""Large-SoC & Blind Held-Out Benchmark Suite (ariane_v2, bsg_chip, blind held-out bsg_chip_v2).

Runs on a >=128 GB RAM 1x RTX 4090 Vast.ai host:
  - ariane_v2: 3 seeds (full, full_seed1, full_seed2) + 4 controls (buffering_only, pure_rvt, scrambled_dual, sizing_only)
  - bsg_chip: full seed 0 + /usr/bin/time -v OpenROAD peak RSS + 5/5 formal LEC + strict Verilog link_design
  - bsg_chip_v2 (blind held-out): full seed 0 + /usr/bin/time -v OpenROAD peak RSS + 5/5 formal LEC + strict Verilog link_design
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
import torch

sys.path.insert(0, "/opt/dualsize/src")

import eval_utils  # noqa: E402
from pdk import ASAP7PDK  # noqa: E402
from design_io import load_design, write_def_and_v, _load_legalizer_lib  # noqa: E402
from primal_dual import optimize_design  # noqa: E402

PDK_DIR = "/ISPD26-Contest/Platform/ASAP7"
EQUIV_CSV = "/ISPD26-Contest/equiv_check/asap7_equivalent_cell_list.csv"
CACHE_PKL = "/opt/dualsize/cache/asap7_pdk.pkl"
OUT_JSON = Path("/tmp/large_socs_v02_result.json")


def collect_provenance(git_sha: str, docker_digest: str) -> dict:
    cpu_model = "unknown"
    try:
        for ln in Path("/proc/cpuinfo").read_text().splitlines():
            if ln.lower().startswith("model name"):
                cpu_model = ln.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    ram_gb = 0.0
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemTotal:"):
                ram_gb = round(int(ln.split()[1]) / (1024 * 1024), 2)
                break
    except Exception:
        pass
    ispd_sha = "unknown"
    try:
        p = subprocess.run(["git", "-C", "/ISPD26-Contest", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        if p.returncode == 0:
            ispd_sha = p.stdout.strip()
    except Exception:
        pass
    return {
        "git_sha": git_sha,
        "docker_image": "udxs/ispd26:v4",
        "docker_image_digest": docker_digest,
        "ispd26_contest_sha": ispd_sha,
        "host_cpu_model": cpu_model,
        "host_cpu_cores": os.cpu_count(),
        "host_ram_gb": ram_gb,
        "utc_start_time": dt.datetime.now(dt.timezone.utc).isoformat(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


def ensure_benchmark(design_name: str):
    if not Path("/ISPD26-Contest/scripts/evaluation.tcl").exists():
        eval_utils.run_cmd("rm -rf /ISPD26-Contest && git clone --depth 1 https://github.com/ABKGroup/ISPD26-Contest.git /ISPD26-Contest")
    Path("/ISPD26-Contest/Benchmarks").mkdir(parents=True, exist_ok=True)
    broot = Path(f"/ISPD26-Contest/Benchmarks/{design_name}")
    if broot.exists() and list(broot.glob("TCP_*/contest.def")):
        return
    print(f"[Setup] Downloading {design_name}.tar.gz...", flush=True)
    subprocess.run(
        f"wget -q -O /tmp/{design_name}.tar.gz https://vlsicad.ucsd.edu/ISPD26-Contest/Benchmarks/{design_name}.tar.gz && "
        f"tar -xzf /tmp/{design_name}.tar.gz -C /ISPD26-Contest/Benchmarks/",
        shell=True,
        check=True,
    )


def verify_openroad_with_rss(
    design_name: str,
    out_def: Path,
    out_v: Path,
    tag: str,
    tool_rt_s: float,
    eval_timeout_s: int = 5400,
) -> dict:
    ref = eval_utils.OFFICIAL_REFS[design_name]
    folder_name = eval_utils.resolve_benchmark_folder(design_name)
    script_dir = f"/ISPD26-Contest/scripts/{ref['script_subdir']}"
    os.makedirs(f"{script_dir}/{folder_name}", exist_ok=True)
    env = os.environ.copy()
    env.update({
        "TOP_PROJ_DIR": "/ISPD26-Contest",
        "PROJ_DIR": "/ISPD26-Contest/scripts",
        "DESIGN_NAME": design_name,
        "FOLDER_NAME": folder_name,
        "CONGESTION_REPORT": f"{folder_name}/congestion_report_{tag}.rpt",
    })
    Path(f"{script_dir}/design_setup.tcl").write_text(
        f"set sdc_file ${{top_proj_dir}}/Benchmarks/${{design_name}}/${{folder}}/contest.sdc\n"
        f"set def_file {out_def}\n"
        f"set verilog_netlist {out_v}\n"
    )
    t_ev0 = time.perf_counter()
    ev = subprocess.run(
        f"timeout {eval_timeout_s} /usr/bin/time -v /OpenROAD/build/bin/openroad -exit /ISPD26-Contest/scripts/evaluation.tcl",
        shell=True, cwd=script_dir, env=env, capture_output=True, text=True,
    )
    ev_wall = time.perf_counter() - t_ev0
    ev_all = ev.stdout + "\n" + ev.stderr
    m_rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", ev_all)
    peak_rss_gb = round(int(m_rss.group(1)) / (1024 * 1024), 2) if m_rss else None

    log_p = f"{script_dir}/{folder_name}/{tag}_eval.log"
    Path(log_p).write_text(ev_all)
    csv_p = f"{script_dir}/{folder_name}/{tag}_metrics.csv"
    subprocess.run(
        f"python3 /ISPD26-Contest/scripts/parse_log.py {log_p} --csv {csv_p}",
        shell=True, cwd=script_dir, env=env, capture_output=True, text=True,
    )
    or_csv = eval_utils.parse_csv_row(Path(csv_p).read_text()) if Path(csv_p).exists() else {}
    m_mw = eval_utils.extract_or_metrics_mw(or_csv) if or_csv else {}

    subprocess.run(
        f"cp {out_def} {script_dir}/{folder_name}/{design_name}.def && cp {out_v} {script_dir}/{folder_name}/{design_name}.v",
        shell=True, check=True,
    )
    eq_tcl = subprocess.run(
        "/OpenROAD/build/bin/openroad -exit /ISPD26-Contest/scripts/run_equiv_check.tcl",
        shell=True, cwd=script_dir, env=env, capture_output=True, text=True,
    )
    eq_py = subprocess.run(
        f"python3 /ISPD26-Contest/equiv_check/netlist_equiv_check.py "
        f"--pre_opt /ISPD26-Contest/Benchmarks/{design_name}/{folder_name} "
        f"--post_opt {script_dir}/{folder_name} "
        f"--equiv_cells /ISPD26-Contest/equiv_check/asap7_equivalent_cell_list.csv",
        shell=True, cwd="/ISPD26-Contest/equiv_check", env=env, capture_output=True, text=True,
    )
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
    vl = subprocess.run(
        f"/OpenROAD/build/bin/openroad -exit {vlink_tcl}",
        shell=True, cwd=script_dir, env=env, capture_output=True, text=True,
    )
    vlink_ok = (vl.returncode == 0) and ("VLINK_OK" in vl.stdout) and ("Error:" not in vl.stdout + vl.stderr)
    dpl_warns = [ln for ln in ev_all.splitlines() if "DPL-" in ln or "Error:" in ln or "ERROR" in ln]
    legal_ok = (ev.returncode == 0) and not any("DPL-" in ln for ln in dpl_warns)
    disp_um = eval_utils.parse_equiv_avg_movement_um(eq_py.stdout)
    has_tns = isinstance(or_csv.get("tns"), (int, float))
    score = round(eval_utils.compute_ispd26_score(design_name, m_mw, tool_rt_s, disp_um), 2) if (ev.returncode == 0 and has_tns and m_mw) else None

    return {
        "eval_rc": ev.returncode,
        "eval_wall_s": round(ev_wall, 1),
        "eval_peak_rss_gb": peak_rss_gb,
        "legal_ok": legal_ok,
        "vlink_rc": vl.returncode,
        "vlink_ok": vlink_ok,
        "vlink_tail": (vl.stdout + "\n" + vl.stderr)[-500:] if not vlink_ok else "VLINK_OK",
        "dpl_or_err_lines": dpl_warns[:20],
        "or_csv": or_csv,
        "or_metrics_mw": m_mw,
        "disp_um": round(disp_um, 4),
        "ispd26_score": score,
        "equiv_tcl_rc": eq_tcl.returncode,
        "equiv_py_rc": eq_py.returncode,
        "equiv_py_stdout": eq_py.stdout[-800:],
        "eval_tail": ev_all[-800:] if ev.returncode != 0 else "",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--git-sha", default="unknown")
    parser.add_argument(
        "--docker-digest",
        default="sha256:d4e0f47c5c9628aece8ff02ebcd70cc4dfa8a5442046720891841fc77e8afacb",
    )
    parser.add_argument("--designs", default="ariane_v2,bsg_chip,bsg_chip_v2")
    args = parser.parse_args()

    if not Path("/usr/bin/time").exists():
        subprocess.run("apt-get update -qq && apt-get install -y -qq time", shell=True, check=False)

    _load_legalizer_lib()
    designs = [d.strip() for d in args.designs.split(",") if d.strip()]
    for b in designs:
        ensure_benchmark(b)

    prov = collect_provenance(args.git_sha, args.docker_digest)
    print(f"[Large-SoCs v0.2] Provenance: {json.dumps(prov)}", flush=True)

    t_pdk = time.perf_counter()
    pdk = ASAP7PDK.load_or_build(PDK_DIR, EQUIV_CSV, CACHE_PKL)
    pdk_load_s = time.perf_counter() - t_pdk
    print(f"[Large-SoCs v0.2] PDK pickle load={pdk_load_s:.3f}s", flush=True)

    out_all = {**prov, "pdk_pickle_load_s": round(pdk_load_s, 4), "benchmarks": {}}

    for b in designs:
        ref = eval_utils.OFFICIAL_REFS[b]
        rsz = eval_utils.OFFICIAL_RSZ[b]
        folder = eval_utils.resolve_benchmark_folder(b)
        bdir = Path(f"/ISPD26-Contest/Benchmarks/{b}/{folder}")
        print(f"\n==================== LARGE SOC: {b} ({folder}) ====================", flush=True)

        if b == "ariane_v2":
            schedule = [
                ("buffering_only", "buffering_only", 0),
                ("pure_rvt", "pure_rvt", 0),
                ("scrambled_dual", "scrambled_dual", 0),
                ("sizing_only", "sizing_only", 0),
                ("full", "full", 0),
                ("full_seed1", "full", 1),
                ("full_seed2", "full", 2),
            ]
            ev_to = 1200
        else:
            schedule = [("full", "full", 0)]
            ev_to = 7200

        b_res = {
            "folder": folder,
            "rsz_pub": rsz,
            "winners_pub": eval_utils.OFFICIAL_WINNERS[b],
            "runs": {},
        }

        for tag, mode, seed in schedule:
            out_dir = Path(f"/tmp/large_socs_v02/{b}/{tag}")
            out_dir.mkdir(parents=True, exist_ok=True)
            out_def, out_v = out_dir / "contest.def", out_dir / "contest.v"

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            t_cold0 = time.perf_counter()
            d = load_design(bdir / "contest.def", bdir / "contest.v", bdir / "contest.sdc", pdk)
            load_s = time.perf_counter() - t_cold0
            input_insts = len(d.components)
            input_nets = len(d.nets)
            macro_types = sorted({c.master for c in d.components if pdk.get_cell(c.master).is_macro})
            num_macros = sum(1 for c in d.components if pdk.get_cell(c.master).is_macro)

            t_opt0 = time.perf_counter()
            opt_res = optimize_design(
                d,
                pdk,
                mode=mode,
                device="cuda" if torch.cuda.is_available() else "cpu",
                ref_tns_ns=abs(ref["tns"]),
                ref_dyn_mW=ref["dyn_mW"],
                ref_leak_mW=ref["leak_mW"],
                pd_steps=40,
                seed=seed,
            )
            t_wr0 = time.perf_counter()
            write_def_and_v(
                d,
                out_def,
                out_v,
                opt_res["new_wires"],
                opt_res["new_buffers"],
                opt_res["pin_net_overrides"],
            )
            write_s = time.perf_counter() - t_wr0
            warm_rt = time.perf_counter() - t_opt0
            cold_rt = (time.perf_counter() - t_cold0) + pdk_load_s
            peak_alloc_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
            peak_res_gb = (torch.cuda.max_memory_reserved() / 1e9) if torch.cuda.is_available() else 0.0

            print(
                f"  [{b}:{tag}] opt done: insts={input_insts:,}, macros={num_macros} ({len(macro_types)} types), "
                f"T_clk={d.clock_period_ps}ps, max_fanout={d.max_fanout}, bufs={opt_res['stats']['bufs_inserted']:,}, "
                f"coldRT={cold_rt:.2f}s, vram={peak_alloc_gb:.2f}/{peak_res_gb:.2f}GB — running OpenROAD...",
                flush=True,
            )
            ev = verify_openroad_with_rss(b, out_def, out_v, tag, cold_rt, eval_timeout_s=ev_to)
            om = ev["or_metrics_mw"]
            sp = rsz["tool_rt"] / max(0.01, cold_rt)
            print(
                f"  [{b}:{tag}] VERIFIED: Score={ev['ispd26_score']} (RSZ={rsz['score']}, winners={eval_utils.OFFICIAL_WINNERS[b]}) | "
                f"coldRT={cold_rt:.2f}s ({sp:.1f}x RSZ) | TNS={om.get('tns')} Dyn={om.get('dyn_mW')} Leak={om.get('leak_mW')} "
                f"Cap={om.get('cap_over_sum')} Slew={om.get('slew_over_sum')} Fanout={om.get('fanout_over_sum')} "
                f"GR={om.get('total_gr_overflow')} flowRT={om.get('flow_runtime')}s | "
                f"leg={ev['legal_ok']} eq={ev['equiv_py_rc']} vlink={ev['vlink_ok']} rss={ev['eval_peak_rss_gb']}GB",
                flush=True,
            )

            b_res["runs"][tag] = {
                "mode": mode,
                "seed": seed,
                "input_insts": input_insts,
                "input_nets": input_nets,
                "num_macros": num_macros,
                "macro_types": macro_types,
                "clock_period_ps": d.clock_period_ps,
                "sdc_max_fanout": d.max_fanout,
                "load_s": round(load_s, 3),
                "write_s": round(write_s, 3),
                "warm_tool_rt_s": round(warm_rt, 3),
                "cold_tool_rt_s": round(cold_rt, 3),
                "speedup_vs_rsz_pub": round(sp, 2),
                "peak_vram_allocated_gb": round(peak_alloc_gb, 3),
                "peak_vram_reserved_gb": round(peak_res_gb, 3),
                "opt_stats": opt_res["stats"],
                **ev,
            }
            out_all["benchmarks"][b] = b_res
            OUT_JSON.write_text(json.dumps(out_all, indent=2))

    print(f"\n[Large-SoCs v0.2] Wrote {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
