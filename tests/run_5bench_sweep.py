"""Unified Clean-Commit 5-Benchmark Worker (ISPD 2026 primary 5-design benchmark sweep).

Runs aes_cipher_top (5 seeds + 4 controls), aes_cipher_top_v2 (3 seeds + 4 controls),
jpeg_encoder (3 seeds + 4 controls), jpeg_encoder_v2 (3 seeds + 4 controls), and
ariane (3 seeds + 4 controls) recording full provenance,
max_memory_allocated + max_memory_reserved, and measured PDK/LUT/macro stats.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import torch

sys.path.insert(0, "/opt/dualsize/src")

from pdk import ASAP7PDK  # noqa: E402
from design_io import load_design, write_def_and_v, _load_legalizer_lib  # noqa: E402
from primal_dual import optimize_design  # noqa: E402
from eval_utils import (  # noqa: E402
    OFFICIAL_REFS,
    OFFICIAL_RSZ,
    OFFICIAL_WINNERS,
    run_cmd,
    verify_openroad_all,
)

PDK_DIR = "/ISPD26-Contest/Platform/ASAP7"
EQUIV_CSV = "/ISPD26-Contest/equiv_check/asap7_equivalent_cell_list.csv"
CACHE_PKL = "/opt/dualsize/cache/asap7_pdk.pkl"
OUT_JSON = Path("/tmp/unified_5bench_v2_result.json")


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


def measure_pdk_lut_stats(pdk: ASAP7PDK) -> dict:
    macro_cells = sorted([c.name for c in pdk.cells.values() if c.is_macro])
    max_k = max((len(eg.cells) for eg in pdk.equiv_groups), default=0)
    unique_tpls = set()
    for eg in pdk.equiv_groups:
        c0 = pdk.get_cell(eg.cells[0])
        for op in eg.output_pins:
            pin_obj = c0.pins.get(op)
            if pin_obj is None:
                continue
            for arc in pin_obj.timing_arcs:
                if arc.timing_type == "combinational":
                    unique_tpls.add((eg.gid, arc.related_pin, op))
    u_count = len(unique_tpls)
    # 3 tensors (delay, slew, int_power) x 2 (rise/fall) x U x max_k x 7 x 7 x 4 bytes
    static_lut_bytes = 3 * 2 * u_count * max_k * 7 * 7 * 4
    return {
        "num_pdk_cells": len(pdk.cells),
        "num_equiv_groups": len(pdk.equiv_groups),
        "max_k": max_k,
        "num_macro_types": len(macro_cells),
        "macro_type_names": macro_cells,
        "unique_comb_arc_templates_U": u_count,
        "static_lut_table_mb": round(static_lut_bytes / 1e6, 3),
    }


def ensure_benchmarks(designs: list[str]):
    if not Path("/ISPD26-Contest/scripts/evaluation.tcl").exists():
        run_cmd("rm -rf /ISPD26-Contest && git clone --depth 1 https://github.com/ABKGroup/ISPD26-Contest.git /ISPD26-Contest")
    run_cmd("mkdir -p /ISPD26-Contest/Benchmarks")
    for b in designs:
        sub = OFFICIAL_REFS[b]["folder"]
        if not Path(f"/ISPD26-Contest/Benchmarks/{b}/{sub}/contest.def").exists():
            print(f"[Setup] Downloading {b}.tar.gz...", flush=True)
            run_cmd(
                f"wget -q -O /tmp/{b}.tar.gz https://vlsicad.ucsd.edu/ISPD26-Contest/Benchmarks/{b}.tar.gz && "
                f"tar -xzf /tmp/{b}.tar.gz -C /ISPD26-Contest/Benchmarks/"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--git-sha", default="unknown")
    parser.add_argument(
        "--docker-digest",
        default="sha256:d4e0f47c5c9628aece8ff02ebcd70cc4dfa8a5442046720891841fc77e8afacb",
    )
    args = parser.parse_args()

    _load_legalizer_lib()
    designs = ["aes_cipher_top", "aes_cipher_top_v2", "jpeg_encoder", "jpeg_encoder_v2", "ariane"]
    ensure_benchmarks(designs)
    prov = collect_provenance(args.git_sha, args.docker_digest)
    print(f"[Unified5-v2] Provenance: {json.dumps(prov)}", flush=True)

    t_pdk = time.perf_counter()
    pdk = ASAP7PDK.load_or_build(PDK_DIR, EQUIV_CSV, CACHE_PKL)
    pdk_load_s = time.perf_counter() - t_pdk
    pdk_stats = measure_pdk_lut_stats(pdk)
    print(f"[Unified5-v2] PDK cache load={pdk_load_s:.3f}s, stats={json.dumps(pdk_stats)}", flush=True)

    all_results = {
        **prov,
        "pdk_pickle_load_s": round(pdk_load_s, 4),
        "pdk_lut_stats": pdk_stats,
        "benchmarks": {},
    }

    for b in designs:
        ref = OFFICIAL_REFS[b]
        rsz = OFFICIAL_RSZ[b]
        folder = ref["folder"]
        bdir = Path(f"/ISPD26-Contest/Benchmarks/{b}/{folder}")
        print(f"\n==================== BENCHMARK: {b} ({folder}) ====================", flush=True)

        n_seeds = 5 if b == "aes_cipher_top" else 3
        schedule = [
            ("buffering_only", "buffering_only", 0),
            ("pure_rvt", "pure_rvt", 0),
            ("scrambled_dual", "scrambled_dual", 0),
            ("sizing_only", "sizing_only", 0),
            ("full", "full", 0),
        ] + [(f"full_seed{s}", "full", s) for s in range(1, n_seeds)]

        b_res = {
            "rsz_pub": rsz,
            "winners_pub": OFFICIAL_WINNERS[b],
            "runs": {},
        }

        for tag, mode, seed in schedule:
            out_dir = Path(f"/tmp/unified5_v2/{b}/{tag}")
            out_dir.mkdir(parents=True, exist_ok=True)
            out_def, out_v = out_dir / "contest.def", out_dir / "contest.v"

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            t_cold0 = time.perf_counter()
            d = load_design(bdir / "contest.def", bdir / "contest.v", bdir / "contest.sdc", pdk)
            load_s = time.perf_counter() - t_cold0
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

            ev = verify_openroad_all(b, out_def, out_v, tag, cold_rt)
            om = ev["or_metrics_mw"]
            st = opt_res["stats"]
            sp = rsz["tool_rt"] / max(0.01, cold_rt)
            print(
                f"  [{tag:15s}] coldRT={cold_rt:5.2f}s ({sp:5.1f}x RSZ) | "
                f"OR: TNS={om.get('tns', 0):9.2f} WNS={om.get('wns', 0):6.2f} "
                f"Dyn={om.get('dyn_mW', 0):6.2f} Leak={om.get('leak_mW', 0):.4f} "
                f"Cap={om.get('cap_over_sum', 0):5.2f} Slew={om.get('slew_over_sum', 0):7.2f} "
                f"disp={ev['disp_um']:.4f}um Score={ev['ispd26_score']} | "
                f"leg={ev['legal_ok']} eq={ev['equiv_py_rc']} vlink={ev['vlink_ok']} | "
                f"vram_alloc={peak_alloc_gb:.2f}GB vram_res={peak_res_gb:.2f}GB",
                flush=True,
            )

            b_res["runs"][tag] = {
                "mode": mode,
                "seed": seed,
                "load_s": round(load_s, 3),
                "write_s": round(write_s, 3),
                "warm_tool_rt_s": round(warm_rt, 3),
                "cold_tool_rt_s": round(cold_rt, 3),
                "speedup_vs_rsz_pub": round(sp, 2),
                "peak_vram_gb": round(peak_alloc_gb, 3),
                "peak_vram_allocated_gb": round(peak_alloc_gb, 3),
                "peak_vram_reserved_gb": round(peak_res_gb, 3),
                "opt_stats": st,
                **ev,
            }
            all_results["benchmarks"][b] = b_res
            OUT_JSON.write_text(json.dumps(all_results, indent=2))

    print(f"\n[Unified5-v2] Wrote {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
