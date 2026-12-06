"""Clean Unified Ablation Suite (seed 0, five primary designs) -> results/ablations.json.

Evaluates five ablation arms under identical OpenROAD evaluation.tcl + 5/5 formal LEC + vlink:
  1. full_no_polish: 40 PD steps + argmax, no discrete_erc_and_kkt_polish
  2. zero_pd_plus_polish: 0 PD steps (argmax of _build_initial_logits) + polish
  3. pure_rvt_plus_polish: _find_best_rvt_choices + polish
  4. timing_detached_no_selector: 40 PD steps with TNS/WNS detached & true power, step-40 argmax (no selector)
  5. timing_detached_selector: 40 PD steps with TNS/WNS detached & true power, with checkpoint selector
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
import torch.nn.functional as F

sys.path.insert(0, "/opt/dualsize/src")

import eval_utils  # noqa: E402
from pdk import ASAP7PDK  # noqa: E402
from design_io import PlacementLegalizer, load_design, write_def_and_v, _load_legalizer_lib  # noqa: E402
from buffering import insert_erc_buffer_trees  # noqa: E402
from gpu_sta import GPUTimingGraph  # noqa: E402
from primal_dual import (  # noqa: E402
    DualSizeOptimizer,
    _build_initial_logits,
    _find_best_rvt_choices,
    apply_discrete_choices_to_design,
)

PDK_DIR = "/ISPD26-Contest/Platform/ASAP7"
EQUIV_CSV = "/ISPD26-Contest/equiv_check/asap7_equivalent_cell_list.csv"
CACHE_PKL = "/opt/dualsize/cache/asap7_pdk.pkl"
OUT_JSON = Path("/tmp/ablations_v02_result.json")


class TimingDetachedOptimizer(DualSizeOptimizer):
    """Exact same Lagrangian loss as DualSizeOptimizer except TNS/WNS gradients are detached while power is true."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._detached_calls = 0

    def _compute_loss(
        self,
        logits: torch.Tensor,
        tau_t: torch.Tensor,
        beta_prox_t: torch.Tensor,
        mu_cap_t: torch.Tensor,
        mu_slew_t: torch.Tensor,
        rho_cap_t: torch.Tensor,
        rho_slew_t: torch.Tensor,
        scramble_mask: torch.Tensor | None = None,
    ):
        self._detached_calls += 1
        g = self.g
        valid = g.siz_valid_mask
        masked = torch.where(valid, logits, torch.full_like(logits, -1e4))
        w = torch.softmax(masked / tau_t, dim=-1)
        w = w * valid.float()
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        m = g.forward_eval(w)
        v_cap, v_slew = self._compute_guarded_erc(w, m["net_load_cap_fF"], m["pin_slew_max_ps"])

        tns_term = (self.w_tns * (-m["tns_ns"]) / self.tns_opt_scale).detach()
        wns_term = (self.w_wns * F.relu(-m["wns_ns"]) / self.t_clk_ns).detach()
        pow_term = (
            self.w_dyn * m["p_dyn_mW"] / self.ref_dyn_mW
            + self.w_leak * m["p_leak_mW"] / self.ref_leak_mW
        )
        erc_term = (
            (mu_cap_t * v_cap).sum()
            + 0.5 * rho_cap_t * (v_cap * v_cap).sum()
            + (mu_slew_t * v_slew).sum()
            + 0.5 * rho_slew_t * (v_slew * v_slew).sum()
        )
        prox_term = beta_prox_t * (1.0 - (w * w).sum(dim=-1)).mean()
        loss = tns_term + wns_term + pow_term + erc_term + prox_term
        return loss, m, v_cap, v_slew

    def run_primal_dual_no_selector(
        self,
        num_steps: int = 40,
        lr: float = 0.30,
        tau_start: float = 1.0,
        tau_end: float = 0.05,
        beta_max: float = 14.0,
        dual_lr: float = 1.5,
        seed: int = 0,
    ):
        g = self.g
        valid = g.siz_valid_mask
        logits = torch.nn.Parameter(_build_initial_logits(g, seed=seed))
        optimizer = torch.optim.Adam([logits], lr=lr, capturable=False)

        n_drv = max(1, g.siz_drv_net_ids.numel())
        n_pins = max(1, g.num_pins)
        tau_t = torch.tensor(tau_start, dtype=torch.float32, device=self.device)
        beta_prox_t = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        mu_cap_t = torch.zeros((n_drv,), dtype=torch.float32, device=self.device)
        mu_slew_t = torch.zeros((n_pins,), dtype=torch.float32, device=self.device)
        rho_cap_t = torch.tensor(8.0, dtype=torch.float32, device=self.device)
        rho_slew_t = torch.tensor(8.0, dtype=torch.float32, device=self.device)

        for step in range(num_steps):
            frac = step / max(1, num_steps - 1)
            tau_val = tau_start * ((tau_end / tau_start) ** frac)
            beta_val = 0.0 if frac < 0.50 else beta_max * ((frac - 0.50) / 0.50) ** 1.5
            with torch.no_grad():
                tau_t.fill_(tau_val)
                beta_prox_t.fill_(beta_val)

            optimizer.zero_grad(set_to_none=False)
            loss, _, vc, vs = self._compute_loss(
                logits, tau_t, beta_prox_t, mu_cap_t, mu_slew_t, rho_cap_t, rho_slew_t, None
            )
            loss.backward()
            optimizer.step()

            if (step + 1) % 5 == 0:
                with torch.no_grad():
                    mu_cap_t.add_(vc.detach(), alpha=dual_lr).clamp_(0.0, 80.0)
                    mu_slew_t.add_(vs.detach(), alpha=dual_lr).clamp_(0.0, 80.0)

        with torch.no_grad():
            k_final = logits.masked_fill(~valid, -1e4).argmax(dim=-1)
        return k_final, {
            "detached_calls": self._detached_calls,
            "num_steps": num_steps,
            "selector": "none_step40_argmax",
        }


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


def ensure_benchmarks(designs: list[str]):
    if not Path("/ISPD26-Contest/scripts/evaluation.tcl").exists():
        eval_utils.run_cmd("rm -rf /ISPD26-Contest && git clone --depth 1 https://github.com/ABKGroup/ISPD26-Contest.git /ISPD26-Contest")
    eval_utils.run_cmd("mkdir -p /ISPD26-Contest/Benchmarks")
    for b in designs:
        sub = eval_utils.OFFICIAL_REFS[b]["folder"]
        if not Path(f"/ISPD26-Contest/Benchmarks/{b}/{sub}/contest.def").exists():
            print(f"[Setup] Downloading {b}.tar.gz...", flush=True)
            eval_utils.run_cmd(
                f"wget -q -O /tmp/{b}.tar.gz https://vlsicad.ucsd.edu/ISPD26-Contest/Benchmarks/{b}.tar.gz && "
                f"tar -xzf /tmp/{b}.tar.gz -C /ISPD26-Contest/Benchmarks/"
            )


def run_ablation_arm(design, pdk, ref: dict, arm: str, device: str = "cuda") -> dict:
    t0 = time.perf_counter()
    new_wires, new_buffers, pin_net_overrides = insert_erc_buffer_trees(design, pdk)
    moved1, _, _ = PlacementLegalizer(design, pdk).legalize()
    g = GPUTimingGraph(design, pdk, device=device)

    has_macros = any(pdk.get_cell(c.master).is_macro for c in design.components)
    eff_cap_guard = 0.72 if has_macros else 0.85
    eff_slew_guard = 0.78 if has_macros else 0.82

    opt_cls = TimingDetachedOptimizer if arm.startswith("timing_detached") else DualSizeOptimizer
    opt = opt_cls(
        g,
        ref_tns_ns=abs(float(ref["tns"])),
        ref_dyn_mW=float(ref["dyn_mW"]),
        ref_leak_mW=float(ref["leak_mW"]),
        cap_guard=eff_cap_guard,
        slew_guard=eff_slew_guard,
    )

    pd_stats = {}
    polish_stats = {}
    use_cg = (device == "cuda" and g.num_sizable <= 300_000)

    if arm == "full_no_polish":
        k_best, pd_stats = opt.run_primal_dual(num_steps=40, seed=0, use_cuda_graph=use_cg)
    elif arm == "zero_pd_plus_polish":
        k_init_arg = _build_initial_logits(g, seed=0).argmax(dim=-1)
        k_best, polish_stats = opt.discrete_erc_and_kkt_polish(k_init_arg)
    elif arm == "pure_rvt_plus_polish":
        k_rvt = _find_best_rvt_choices(g)
        k_best, polish_stats = opt.discrete_erc_and_kkt_polish(k_rvt)
    elif arm == "timing_detached_no_selector":
        k_best, pd_stats = opt.run_primal_dual_no_selector(num_steps=40, seed=0)
        assert opt._detached_calls == 40, f"Expected 40 detached calls, got {opt._detached_calls}"
    elif arm == "timing_detached_selector":
        # Disable CUDA graph so every step invokes TimingDetachedOptimizer._compute_loss directly
        k_best, pd_stats = opt.run_primal_dual(num_steps=40, seed=0, use_cuda_graph=False)
        assert opt._detached_calls == 40, f"Expected 40 detached calls, got {opt._detached_calls}"
        pd_stats["detached_calls"] = opt._detached_calls
    else:
        raise ValueError(arm)

    cells_changed = apply_discrete_choices_to_design(design, pdk, g, k_best)
    if arm == "timing_detached_no_selector":
        assert cells_changed > 0, "Expected nontrivial cells_resized > 0 on timing_detached_no_selector!"
    moved2, _, _ = PlacementLegalizer(design, pdk).legalize()
    with torch.no_grad():
        m_final = g.forward_eval_discrete(k_best)

    return {
        "new_wires": new_wires,
        "new_buffers": new_buffers,
        "pin_net_overrides": pin_net_overrides,
        "stats": {
            "bufs_inserted": len(new_buffers),
            "cells_resized": cells_changed,
            "leg1_moved": moved1,
            "leg2_moved": moved2,
            "gpu_tns_ns": float(m_final["tns_ns"].item()),
            "gpu_dyn_mW": float(m_final["p_dyn_mW"].item()),
            "gpu_leak_mW": float(m_final["p_leak_mW"].item()),
            "total_opt_s": round(time.perf_counter() - t0, 3),
            **pd_stats,
            **polish_stats,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--git-sha", default="unknown")
    parser.add_argument(
        "--docker-digest",
        default="sha256:d4e0f47c5c9628aece8ff02ebcd70cc4dfa8a5442046720891841fc77e8afacb",
    )
    parser.add_argument("--arms", default="all")
    args = parser.parse_args()

    _load_legalizer_lib()
    designs = ["aes_cipher_top", "aes_cipher_top_v2", "jpeg_encoder", "jpeg_encoder_v2", "ariane"]
    ensure_benchmarks(designs)
    prov = collect_provenance(args.git_sha, args.docker_digest)
    print(f"[Ablations v0.2] Provenance: {json.dumps(prov)}", flush=True)

    t_pdk = time.perf_counter()
    pdk = ASAP7PDK.load_or_build(PDK_DIR, EQUIV_CSV, CACHE_PKL)
    pdk_load_s = time.perf_counter() - t_pdk

    all_arms = [
        "full_no_polish",
        "zero_pd_plus_polish",
        "pure_rvt_plus_polish",
        "timing_detached_no_selector",
        "timing_detached_selector",
    ]
    arms = all_arms if args.arms == "all" else [a.strip() for a in args.arms.split(",") if a.strip()]

    results = {**prov, "pdk_pickle_load_s": round(pdk_load_s, 4), "benchmarks": {}}
    for b in designs:
        ref = eval_utils.OFFICIAL_REFS[b]
        folder = ref["folder"]
        bdir = Path(f"/ISPD26-Contest/Benchmarks/{b}/{folder}")
        print(f"\n=== [Ablations v0.2] {b} ({folder}) ===", flush=True)
        b_res = {"runs": {}}
        for arm in arms:
            out_dir = Path(f"/tmp/ablations_v02/{b}/{arm}")
            out_dir.mkdir(parents=True, exist_ok=True)
            out_def, out_v = out_dir / "contest.def", out_dir / "contest.v"

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            t0 = time.perf_counter()
            d = load_design(bdir / "contest.def", bdir / "contest.v", bdir / "contest.sdc", pdk)
            opt_res = run_ablation_arm(d, pdk, ref, arm, device="cuda" if torch.cuda.is_available() else "cpu")
            write_def_and_v(
                d, out_def, out_v,
                opt_res["new_wires"], opt_res["new_buffers"], opt_res["pin_net_overrides"],
            )
            cold_rt = (time.perf_counter() - t0) + pdk_load_s
            ev = eval_utils.verify_openroad_all(b, out_def, out_v, arm, cold_rt)
            om = ev["or_metrics_mw"]
            print(
                f"  [{arm:30s}] Score={ev['ispd26_score']} | TNS={om.get('tns',0):9.2f} "
                f"Dyn={om.get('dyn_mW',0):6.2f} Leak={om.get('leak_mW',0):.4f} "
                f"Cap={om.get('cap_over_sum',0):5.2f} Slew={om.get('slew_over_sum',0):7.2f} "
                f"res={opt_res['stats'].get('cells_resized')} det={opt_res['stats'].get('detached_calls')} "
                f"leg={ev['legal_ok']} eq={ev['equiv_py_rc']}",
                flush=True,
            )
            b_res["runs"][arm] = {
                "cold_tool_rt_s": round(cold_rt, 3),
                "opt_stats": opt_res["stats"],
                **ev,
            }
            results["benchmarks"][b] = b_res
            OUT_JSON.write_text(json.dumps(results, indent=2))

    print(f"\n[Ablations v0.2] Wrote {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
