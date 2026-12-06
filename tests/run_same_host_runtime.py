"""Same-Host Runtime Comparison (RSZ baseline, DualSize CPU, DualSize GPU fresh-process).

Runs on ONE Vast.ai RTX 4090 host across all 5 main designs (plus ariane_v2):
  (a) Contest RSZ baseline (ISPD26-Contest/scripts/evaluation_baseline.tcl) timed on that CPU;
  (b) DualSize with device="cpu" (fresh subprocess per design);
  (c) DualSize on GPU from a fresh subprocess per design, wall-clock from process start:
      - variant 1: with PDK pickle cache
      - variant 2: parsing Liberty/LEF from scratch (ASAP7PDK.build)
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

PDK_DIR = "/ISPD26-Contest/Platform/ASAP7"
EQUIV_CSV = "/ISPD26-Contest/equiv_check/asap7_equivalent_cell_list.csv"
CACHE_PKL = "/opt/dualsize/cache/asap7_pdk.pkl"
OUT_JSON = Path("/tmp/same_host_runtime_result.json")

ARIANE_V2_REF = {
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
}


def run_single_dualsize(design: str, device: str, use_pickle: bool):
    """Subprocess entrypoint: timed externally from process start."""
    t_proc_inner0 = time.perf_counter()
    import torch
    sys.path.insert(0, "/opt/dualsize/src")
    import eval_utils
    from pdk import ASAP7PDK
    from design_io import load_design, write_def_and_v
    from primal_dual import optimize_design

    eval_utils.OFFICIAL_REFS["ariane_v2"] = ARIANE_V2_REF
    t_imp = time.perf_counter() - t_proc_inner0

    ref = eval_utils.OFFICIAL_REFS[design]
    folder = ref["folder"]
    bdir = Path(f"/ISPD26-Contest/Benchmarks/{design}/{folder}")
    out_dir = Path(f"/tmp/same_host_out/{design}/{device}_{'pkl' if use_pickle else 'scratch'}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_def, out_v = out_dir / "contest.def", out_dir / "contest.v"

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_pdk0 = time.perf_counter()
    if use_pickle:
        pdk = ASAP7PDK.load_or_build(PDK_DIR, EQUIV_CSV, CACHE_PKL)
    else:
        pdk = ASAP7PDK.build(PDK_DIR, EQUIV_CSV)
    pdk_s = time.perf_counter() - t_pdk0

    t_load0 = time.perf_counter()
    d = load_design(bdir / "contest.def", bdir / "contest.v", bdir / "contest.sdc", pdk)
    load_s = time.perf_counter() - t_load0

    t_opt0 = time.perf_counter()
    opt_res = optimize_design(
        d,
        pdk,
        mode="full",
        device=device,
        ref_tns_ns=abs(ref["tns"]),
        ref_dyn_mW=ref["dyn_mW"],
        ref_leak_mW=ref["leak_mW"],
        pd_steps=40,
        seed=0,
    )
    opt_s = time.perf_counter() - t_opt0

    t_wr0 = time.perf_counter()
    write_def_and_v(
        d, out_def, out_v,
        opt_res["new_wires"], opt_res["new_buffers"], opt_res["pin_net_overrides"],
    )
    write_s = time.perf_counter() - t_wr0

    peak_alloc = (torch.cuda.max_memory_allocated() / 1e9) if (device == "cuda" and torch.cuda.is_available()) else 0.0
    peak_res = (torch.cuda.max_memory_reserved() / 1e9) if (device == "cuda" and torch.cuda.is_available()) else 0.0

    rec = {
        "import_s": round(t_imp, 3),
        "pdk_s": round(pdk_s, 3),
        "load_s": round(load_s, 3),
        "opt_s": round(opt_s, 3),
        "write_s": round(write_s, 3),
        "inner_total_s": round(time.perf_counter() - t_proc_inner0, 3),
        "peak_vram_allocated_gb": round(peak_alloc, 3),
        "peak_vram_reserved_gb": round(peak_res, 3),
        "pd_s": round(float(opt_res["stats"].get("pd_s", 0.0)), 3),
        "graph_s": round(float(opt_res["stats"].get("graph_s", 0.0)), 3),
        "cuda_graphed": opt_res["stats"].get("cuda_graphed"),
    }
    print("SINGLE_RESULT_JSON:" + json.dumps(rec), flush=True)


def collect_provenance(git_sha: str, docker_digest: str) -> dict:
    import torch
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


def ensure_benchmarks(designs: list[str], refs: dict):
    sys.path.insert(0, "/opt/dualsize/src")
    import eval_utils
    if not Path("/ISPD26-Contest/scripts/evaluation_baseline.tcl").exists():
        eval_utils.run_cmd(
            "rm -rf /ISPD26-Contest && git clone --depth 1 https://github.com/ABKGroup/ISPD26-Contest.git /ISPD26-Contest"
        )
    eval_utils.run_cmd("mkdir -p /ISPD26-Contest/Benchmarks")
    for b in designs:
        sub = refs[b]["folder"]
        if not Path(f"/ISPD26-Contest/Benchmarks/{b}/{sub}/contest.def").exists():
            print(f"[Setup] Downloading {b}.tar.gz...", flush=True)
            eval_utils.run_cmd(
                f"wget -q -O /tmp/{b}.tar.gz https://vlsicad.ucsd.edu/ISPD26-Contest/Benchmarks/{b}.tar.gz && "
                f"tar -xzf /tmp/{b}.tar.gz -C /ISPD26-Contest/Benchmarks/"
            )


def run_rsz_baseline(design: str, ref: dict) -> dict:
    folder = ref["folder"]
    script_dir = f"/ISPD26-Contest/scripts/{ref['script_subdir']}"
    os.makedirs(f"{script_dir}/{folder}", exist_ok=True)
    bdir = f"/ISPD26-Contest/Benchmarks/{design}/{folder}"
    Path(f"{script_dir}/design_setup.tcl").write_text(
        f"set sdc_file {bdir}/contest.sdc\n"
        f"set def_file {bdir}/contest.def\n"
        f"set verilog_netlist {bdir}/contest.v\n"
    )
    env = os.environ.copy()
    env.update({
        "TOP_PROJ_DIR": "/ISPD26-Contest",
        "PROJ_DIR": "/ISPD26-Contest/scripts",
        "DESIGN_NAME": design,
        "FOLDER_NAME": folder,
        "CONGESTION_REPORT": f"{folder}/congestion_report_rsz_baseline.rpt",
    })
    t0 = time.perf_counter()
    p = subprocess.run(
        ["/OpenROAD/build/bin/openroad", "-exit", "/ISPD26-Contest/scripts/evaluation_baseline.tcl"],
        cwd=script_dir,
        env=env,
        capture_output=True,
        text=True,
    )
    wall_s = time.perf_counter() - t0
    out = p.stdout + "\n" + p.stderr
    m_rt = re.search(r"OR RSZ runtime:\s*([0-9]+(?:\.[0-9]+)?)\s*second", out)
    rsz_rt = float(m_rt.group(1)) if m_rt else None
    return {
        "rc": p.returncode,
        "rsz_tool_rt_s": rsz_rt,
        "rsz_total_wall_s": round(wall_s, 3),
        "tail": out[-400:],
    }


def run_dualsize_subprocess(design: str, device: str, use_pickle: bool) -> dict:
    cmd = [
        sys.executable,
        __file__,
        "--single-design", design,
        "--single-device", device,
        "--single-pickle", "1" if use_pickle else "0",
    ]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True)
    wall_s = time.perf_counter() - t0
    parsed = {}
    for ln in p.stdout.splitlines():
        if ln.startswith("SINGLE_RESULT_JSON:"):
            parsed = json.loads(ln[len("SINGLE_RESULT_JSON:"):])
    if p.returncode != 0:
        parsed["stderr_tail"] = p.stderr[-500:]
    return {
        "rc": p.returncode,
        "wall_clock_s": round(wall_s, 3),
        **parsed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--git-sha", default="54e891571cd21a8d61d77ae78440924427534663")
    parser.add_argument(
        "--docker-digest",
        default="sha256:d4e0f47c5c9628aece8ff02ebcd70cc4dfa8a5442046720891841fc77e8afacb",
    )
    parser.add_argument("--single-design", default=None)
    parser.add_argument("--single-device", default="cuda")
    parser.add_argument("--single-pickle", default="1")
    args = parser.parse_args()

    if args.single_design is not None:
        run_single_dualsize(args.single_design, args.single_device, args.single_pickle == "1")
        return

    sys.path.insert(0, "/opt/dualsize/src")
    import eval_utils
    from design_io import _load_legalizer_lib

    t_legc = time.perf_counter()
    leg_ok = _load_legalizer_lib() is not None
    leg_compile_s = round(time.perf_counter() - t_legc, 3)

    designs = [
        "aes_cipher_top",
        "aes_cipher_top_v2",
        "jpeg_encoder",
        "jpeg_encoder_v2",
        "ariane",
        "ariane_v2",
    ]
    ensure_benchmarks(designs, eval_utils.OFFICIAL_REFS)
    prov = collect_provenance(args.git_sha, args.docker_digest)
    print(f"[Same-Host Runtime] Provenance: {json.dumps(prov)}, native_legalizer={leg_ok} ({leg_compile_s}s)", flush=True)

    results = {**prov, "native_legalizer_loaded": leg_ok, "legalizer_compile_s": leg_compile_s, "designs": {}}
    for b in designs:
        ref = eval_utils.OFFICIAL_REFS[b]
        print(f"\n=== [Same-Host] {b} ({ref['folder']}) ===", flush=True)
        gpu_pkl = run_dualsize_subprocess(b, "cuda", True)
        print(f"  GPU (pickle):       wall={gpu_pkl['wall_clock_s']:6.2f}s (pdk={gpu_pkl.get('pdk_s')}s, opt={gpu_pkl.get('opt_s')}s, pd={gpu_pkl.get('pd_s')}s)", flush=True)
        gpu_scr = run_dualsize_subprocess(b, "cuda", False)
        print(f"  GPU (from-scratch): wall={gpu_scr['wall_clock_s']:6.2f}s (pdk={gpu_scr.get('pdk_s')}s, opt={gpu_scr.get('opt_s')}s)", flush=True)
        cpu_pkl = run_dualsize_subprocess(b, "cpu", True)
        print(f"  CPU (pickle):       wall={cpu_pkl['wall_clock_s']:6.2f}s (opt={cpu_pkl.get('opt_s')}s, pd={cpu_pkl.get('pd_s')}s)", flush=True)
        rsz_res = run_rsz_baseline(b, ref)
        print(f"  RSZ (same-host):    rsz_tool_rt={rsz_res['rsz_tool_rt_s']}s, total_wall={rsz_res['rsz_total_wall_s']}s, rc={rsz_res['rc']}", flush=True)

        sp_gpu_pkl = (rsz_res["rsz_tool_rt_s"] / gpu_pkl["wall_clock_s"]) if (rsz_res["rsz_tool_rt_s"] and gpu_pkl["wall_clock_s"] > 0) else None
        sp_gpu_scr = (rsz_res["rsz_tool_rt_s"] / gpu_scr["wall_clock_s"]) if (rsz_res["rsz_tool_rt_s"] and gpu_scr["wall_clock_s"] > 0) else None
        sp_gpu_vs_cpu = (cpu_pkl["wall_clock_s"] / gpu_pkl["wall_clock_s"]) if (cpu_pkl["wall_clock_s"] > 0 and gpu_pkl["wall_clock_s"] > 0) else None

        results["designs"][b] = {
            "rsz_same_host": rsz_res,
            "dualsize_cpu_pickle": cpu_pkl,
            "dualsize_gpu_pickle": gpu_pkl,
            "dualsize_gpu_from_scratch": gpu_scr,
            "speedup_gpu_pkl_vs_same_host_rsz": round(sp_gpu_pkl, 2) if sp_gpu_pkl else None,
            "speedup_gpu_scratch_vs_same_host_rsz": round(sp_gpu_scr, 2) if sp_gpu_scr else None,
            "speedup_gpu_vs_cpu_same_host": round(sp_gpu_vs_cpu, 2) if sp_gpu_vs_cpu else None,
        }
        OUT_JSON.write_text(json.dumps(results, indent=2))

    print(f"\n[Same-Host] Wrote {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
