#!/usr/bin/env python3
"""GPU-Batched Topological Primal-Dual Lagrangian Gate Sizing, Vt Swapping & KKT Discrete Polish."""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from buffering import insert_erc_buffer_trees
from design_io import DesignData, PlacementLegalizer
from gpu_sta import GPUTimingGraph


def _build_initial_logits(g: GPUTimingGraph, seed: int = 0) -> torch.Tensor:
    """Initialize smooth logits biased slightly toward low-leakage RVT + current drive strength."""
    leak = g.siz_leak_mat.clamp_min(1.0)
    valid = g.siz_valid_mask
    # Minimum valid leakage per sizable instance
    big = torch.full_like(leak, 1e12)
    min_leak = torch.where(valid, leak, big).amin(dim=-1, keepdim=True).clamp_min(1.0)
    leak_penalty = torch.log10(leak / min_leak)  # 0 for _R, ~1 for _L, ~2 for _SL

    # Soft bias toward lower leakage + mild retention of initial drive strength
    logits = -0.55 * leak_penalty
    ar = torch.arange(g.num_sizable, device=g.device)
    logits[ar, g.siz_init_k_t] += 0.35
    if seed != 0:
        gen = torch.Generator(device=g.device).manual_seed(seed)
        logits = logits + 0.05 * torch.randn(logits.shape, generator=gen, device=g.device, dtype=logits.dtype)
    logits = torch.where(valid, logits, torch.full_like(logits, -1e4))
    return logits


def _find_best_rvt_choices(g: GPUTimingGraph) -> torch.Tensor:
    """Timing-blind baseline: pick lowest-leakage (RVT) valid option keeping >= original drive or min-cap feasible."""
    pdk = g.pdk
    k_init = g.siz_init_k_t.detach().cpu().numpy()
    # Measure current discrete net load cap so we don't trivially break max_cap if avoidable
    m_init = g.forward_eval_discrete(g.siz_init_k_t)
    net_cap_np = m_init["net_load_cap_fF"].detach().cpu().numpy()
    drv_net_by_sidx = {}
    for aid, sidx in zip(g.siz_drv_net_ids.tolist(), g.siz_drv_sidx.tolist()):
        drv_net_by_sidx[sidx] = aid

    out_k = np.copy(k_init)
    for sidx, gid in enumerate(g.siz_gid):
        eg = pdk.equiv_groups[gid]
        orig_cname = eg.cells[k_init[sidx]]
        orig_cm = pdk.get_cell(orig_cname)
        load_req = net_cap_np[drv_net_by_sidx[sidx]] * 1.05 if sidx in drv_net_by_sidx else 0.0

        # Prefer exact _R twin first if present in equiv group
        best_k = None
        best_key = None
        for k, cname in enumerate(eg.cells):
            cm = pdk.get_cell(cname)
            out_pins = eg.output_pins
            mcap = min((cm.pins[op].max_cap_fF for op in out_pins), default=1e9)
            cap_fail = 1 if mcap < load_req else 0
            # Match width/footprint if possible, prioritize lowest leakage
            diff_w = abs(cm.width_dbu - orig_cm.width_dbu)
            key = (cap_fail, 0 if cm.vt == "R" else 1, diff_w, cm.leakage_pW)
            if best_key is None or key < best_key:
                best_key = key
                best_k = k
        if best_k is not None:
            out_k[sidx] = best_k
    return torch.tensor(out_k, dtype=torch.long, device=g.device)


class DualSizeOptimizer:
    """CUDA-Graphed Topological Primal-Dual Optimizer + KKT Reduced-Cost Discrete Polish."""

    def __init__(
        self,
        g: GPUTimingGraph,
        ref_tns_ns: float,
        ref_dyn_mW: float,
        ref_leak_mW: float,
        w_tns: float = 80.0,
        w_dyn: float = 40.0,
        w_leak: float = 40.0,
        w_wns: float = 6.0,
        cap_guard: float = 0.88,
        slew_guard: float = 0.86,
    ):
        self.g = g
        self.device = g.device
        self.ref_tns_ns = max(10.0, abs(float(ref_tns_ns)))
        self.ref_dyn_mW = max(1e-3, float(ref_dyn_mW))
        self.ref_leak_mW = max(1e-5, float(ref_leak_mW))
        self.w_tns = w_tns
        self.w_dyn = w_dyn
        self.w_leak = w_leak
        self.w_wns = w_wns
        self.cap_guard = cap_guard
        self.slew_guard = slew_guard

        with torch.no_grad():
            m0 = g.forward_eval_discrete(g.siz_init_k_t)
        self.init_tns_ns = float(m0["tns_ns"].item())
        # Use uniform 0.65x contest-ref TNS scale across all designs (prevents huge-TNS overweighting on jpeg_encoder)
        self.tns_opt_scale = 0.65 * self.ref_tns_ns
        self.t_clk_ns = max(0.05, g.clock_period_ps / 1000.0)

        # Precompute per-equiv-group RVT twin and downsize+RVT cells
        pdk = g.pdk
        self.group_samew_rvt = {}
        self.group_small_rvt = {}
        for gid, eg in enumerate(pdk.equiv_groups):
            cells = eg.cells
            metas = [pdk.get_cell(cn) for cn in cells]
            sw_rvt, sm_rvt = [], []
            vt_rank = {"R": 0, "L": 1, "SL": 2}
            for cm in metas:
                sw_cands = [kk for kk, m2 in enumerate(metas) if m2.width_dbu == cm.width_dbu]
                sw_best = min(sw_cands, key=lambda kk: (vt_rank.get(metas[kk].vt, 3), metas[kk].leakage_pW))
                sw_rvt.append(sw_best)
                sm_cands = [kk for kk, m2 in enumerate(metas) if m2.width_dbu <= cm.width_dbu]
                sm_best = min(sm_cands, key=lambda kk: (vt_rank.get(metas[kk].vt, 3), metas[kk].width_dbu, metas[kk].leakage_pW))
                sm_rvt.append(sm_best)
            self.group_samew_rvt[gid] = np.array(sw_rvt, dtype=np.int64)
            self.group_small_rvt[gid] = np.array(sm_rvt, dtype=np.int64)

    def _compute_guarded_erc(
        self, w: torch.Tensor, net_load_cap: torch.Tensor, pin_slew_max: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        g = self.g
        if g.siz_drv_net_ids.numel() > 0:
            max_cap_n = (w[g.siz_drv_sidx] * g.siz_drv_maxcap_mat).sum(dim=-1)
            v_cap = F.relu(net_load_cap[g.siz_drv_net_ids] - self.cap_guard * max_cap_n) / 10.0
        else:
            v_cap = torch.zeros((1,), dtype=torch.float32, device=self.device)
        v_slew = F.relu(pin_slew_max - self.slew_guard * g.pin_max_trans_t) / 50.0
        return v_cap, v_slew

    def _compute_loss(
        self,
        logits: torch.Tensor,
        tau_t: torch.Tensor,
        beta_prox_t: torch.Tensor,
        mu_cap_t: torch.Tensor,
        mu_slew_t: torch.Tensor,
        rho_cap_t: torch.Tensor,
        rho_slew_t: torch.Tensor,
        scramble_mask: Optional[torch.Tensor] = None,
    ):
        g = self.g
        valid = g.siz_valid_mask
        masked = torch.where(valid, logits, torch.full_like(logits, -1e4))
        w = torch.softmax(masked / tau_t, dim=-1)
        w = w * valid.float()
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        m = g.forward_eval(w)
        v_cap, v_slew = self._compute_guarded_erc(w, m["net_load_cap_fF"], m["pin_slew_max_ps"])

        tns_term = self.w_tns * (-m["tns_ns"]) / self.tns_opt_scale
        wns_term = self.w_wns * F.relu(-m["wns_ns"]) / self.t_clk_ns
        if scramble_mask is not None:
            # Control mode: detach timing & swap power weights randomly across instances
            tns_term = tns_term.detach()
            wns_term = wns_term.detach()
            pow_term = (w * scramble_mask).sum()
        else:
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

    def _score_discrete_metrics(self, m: Dict[str, torch.Tensor], k_idx: Optional[torch.Tensor] = None) -> float:
        """Contest-aligned scalar evaluation score (higher is better; heavy penalty for ERC violation)."""
        g = self.g
        tns_val = float(m["tns_ns"].item())
        wns_val = float(m["wns_ns"].item())
        pdyn = float(m["p_dyn_mW"].item())
        pleak = float(m["p_leak_mW"].item())
        cap_ov = float(m["cap_over_pF"].item())
        slew_ov = float(m["slew_over_ns"].item())

        score = (
            self.w_tns * (1.0 - abs(tns_val) / self.ref_tns_ns)
            + self.w_dyn * (1.0 - pdyn / self.ref_dyn_mW)
            + self.w_leak * (1.0 - pleak / self.ref_leak_mW)
            - 0.25 * max(0.0, -wns_val) / self.t_clk_ns
        )
        if k_idx is not None and g.siz_drv_net_ids.numel() > 0:
            mc = g.siz_drv_maxcap_mat[
                torch.arange(g.siz_drv_sidx.numel(), device=self.device), k_idx[g.siz_drv_sidx]
            ]
            g_cap_v = float(F.relu(m["net_load_cap_fF"][g.siz_drv_net_ids] - self.cap_guard * mc).sum().item())
            score -= 5.0 * (g_cap_v / 10.0)
        g_slew_v = float(F.relu(m["pin_slew_max_ps"] - self.slew_guard * g.pin_max_trans_t).sum().item())
        score -= 5.0 * (g_slew_v / 50.0)
        if cap_ov > 0.0 or slew_ov > 0.0:
            score -= 500.0 + 100.0 * cap_ov + 20.0 * slew_ov
        return score

    def _optimize_obj_value(self, m: Dict[str, torch.Tensor], k_idx: Optional[torch.Tensor] = None) -> float:
        """Exact discrete optimization surrogate (tracks true trade-off + guarded ERC margins)."""
        g = self.g
        tns_val = float(m["tns_ns"].item())
        wns_val = float(m["wns_ns"].item())
        pdyn = float(m["p_dyn_mW"].item())
        pleak = float(m["p_leak_mW"].item())
        cap_ov = float(m["cap_over_pF"].item())
        slew_ov = float(m["slew_over_ns"].item())
        score = (
            self.w_tns * (1.0 - abs(tns_val) / self.tns_opt_scale)
            + self.w_dyn * (1.0 - pdyn / self.ref_dyn_mW)
            + self.w_leak * (1.0 - pleak / self.ref_leak_mW)
            - self.w_wns * max(0.0, -wns_val) / self.t_clk_ns
        )
        # Penalize thin ERC margins below guardband so OpenROAD -global_routing stays ERC-clean
        if k_idx is not None and g.siz_drv_net_ids.numel() > 0:
            mc = g.siz_drv_maxcap_mat[
                torch.arange(g.siz_drv_sidx.numel(), device=self.device), k_idx[g.siz_drv_sidx]
            ]
            g_cap_v = float(F.relu(m["net_load_cap_fF"][g.siz_drv_net_ids] - self.cap_guard * mc).sum().item())
            score -= 5.0 * (g_cap_v / 10.0)
        g_slew_v = float(F.relu(m["pin_slew_max_ps"] - self.slew_guard * g.pin_max_trans_t).sum().item())
        score -= 5.0 * (g_slew_v / 50.0)
        if cap_ov > 0.0 or slew_ov > 0.0:
            score -= 500.0 + 100.0 * cap_ov + 20.0 * slew_ov
        return score

    def run_primal_dual(
        self,
        num_steps: int = 40,
        lr: float = 0.30,
        tau_start: float = 1.0,
        tau_end: float = 0.05,
        beta_max: float = 14.0,
        dual_lr: float = 1.5,
        seed: int = 0,
        use_cuda_graph: bool = True,
        scramble: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        g = self.g
        valid = g.siz_valid_mask

        logits = torch.nn.Parameter(_build_initial_logits(g, seed=seed))
        optimizer = torch.optim.Adam([logits], lr=lr, capturable=(self.device.type == "cuda"))

        scramble_mask = None
        if scramble:
            # Keep area density realistic while scrambling timing/power dual structure across cells
            w_mat = np.ones((g.num_sizable, g.max_k), dtype=np.float32)
            for sidx, gid in enumerate(g.siz_gid):
                arr = g.group_width_dbu[gid]
                w0 = max(1.0, float(arr[g.siz_init_k[sidx]]))
                w_mat[sidx, : len(arr)] = arr / w0
            gen = torch.Generator(device=self.device).manual_seed(seed + 999)
            w_rat_t = torch.tensor(w_mat, dtype=torch.float32, device=self.device)
            scramble_mask = 0.025 * w_rat_t + torch.rand(logits.shape, generator=gen, device=self.device, dtype=torch.float32) * 0.03

        n_drv = max(1, g.siz_drv_net_ids.numel())
        n_pins = max(1, g.num_pins)
        tau_t = torch.tensor(tau_start, dtype=torch.float32, device=self.device)
        beta_prox_t = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        mu_cap_t = torch.zeros((n_drv,), dtype=torch.float32, device=self.device)
        mu_slew_t = torch.zeros((n_pins,), dtype=torch.float32, device=self.device)
        rho_cap_t = torch.tensor(8.0, dtype=torch.float32, device=self.device)
        rho_slew_t = torch.tensor(8.0, dtype=torch.float32, device=self.device)

        v_cap_buf = torch.zeros((n_drv,), dtype=torch.float32, device=self.device)
        v_slew_buf = torch.zeros((n_pins,), dtype=torch.float32, device=self.device)
        loss_buf = torch.zeros((), dtype=torch.float32, device=self.device)

        def _one_step():
            optimizer.zero_grad(set_to_none=False)
            loss, _, vc, vs = self._compute_loss(
                logits, tau_t, beta_prox_t, mu_cap_t, mu_slew_t, rho_cap_t, rho_slew_t, scramble_mask
            )
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                v_cap_buf.copy_(vc.detach())
                v_slew_buf.copy_(vs.detach())
                loss_buf.copy_(loss.detach())

        cuda_graph = None
        cuda_graph_err = None
        if use_cuda_graph and self.device.type == "cuda":
            try:
                # Warmup in side stream before CUDA Graph capture (avoids AccumulateGrad warning)
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(2):
                        _one_step()
                torch.cuda.current_stream().wait_stream(s)

                # Reset logits & Adam buffers cleanly after 2 warmup steps before capture
                with torch.no_grad():
                    logits.copy_(_build_initial_logits(g, seed=seed))
                    for st in optimizer.state.values():
                        for v in st.values():
                            if torch.is_tensor(v):
                                v.zero_()

                cuda_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cuda_graph):
                    _one_step()
            except Exception as e:
                cuda_graph = None
                cuda_graph_err = repr(e)

        best_k = g.siz_init_k_t.clone()
        with torch.no_grad():
            best_m = g.forward_eval_discrete(best_k)
        best_score = self._optimize_obj_value(best_m, best_k)

        max_mu_cap_seen = 0.0
        max_mu_slew_seen = 0.0
        max_v_cap_seen = 0.0
        max_v_slew_seen = 0.0

        for step in range(num_steps):
            frac = step / max(1, num_steps - 1)
            tau_val = tau_start * ((tau_end / tau_start) ** frac)
            beta_val = 0.0 if frac < 0.50 else beta_max * ((frac - 0.50) / 0.50) ** 1.5
            with torch.no_grad():
                tau_t.fill_(tau_val)
                beta_prox_t.fill_(beta_val)

            if cuda_graph is not None:
                cuda_graph.replay()
            else:
                _one_step()

            # Primal-Dual Lagrange multiplier ascent every 5 steps
            if (step + 1) % 5 == 0:
                with torch.no_grad():
                    mu_cap_t.add_(v_cap_buf, alpha=dual_lr).clamp_(0.0, 80.0)
                    mu_slew_t.add_(v_slew_buf, alpha=dual_lr).clamp_(0.0, 80.0)
                    max_mu_cap_seen = max(max_mu_cap_seen, float(mu_cap_t.max().item()))
                    max_mu_slew_seen = max(max_mu_slew_seen, float(mu_slew_t.max().item()))
                    max_v_cap_seen = max(max_v_cap_seen, float(v_cap_buf.max().item()))
                    max_v_slew_seen = max(max_v_slew_seen, float(v_slew_buf.max().item()))

            # Periodic exact discrete checkpoint projection
            if (step + 1) % 10 == 0 or step == num_steps - 1:
                with torch.no_grad():
                    k_cand = logits.masked_fill(~valid, -1e4).argmax(dim=-1)
                    mc = g.forward_eval_discrete(k_cand)
                    sc = self._optimize_obj_value(mc, k_cand)
                    if scramble or (sc > best_score):
                        best_score = sc
                        best_k = k_cand.clone()
                        best_m = mc

        stats = {
            "cuda_graphed": cuda_graph is not None,
            "cuda_graph_err": cuda_graph_err,
            "max_mu_cap": max_mu_cap_seen,
            "max_mu_slew": max_mu_slew_seen,
            "active_mu_cap_cnt": int((mu_cap_t > 0).sum().item()),
            "active_mu_slew_cnt": int((mu_slew_t > 0).sum().item()),
            "max_v_cap": max_v_cap_seen,
            "max_v_slew": max_v_slew_seen,
            "final_loss": float(loss_buf.item()),
            "pd_tns_ns": float(best_m["tns_ns"].item()),
            "pd_wns_ns": float(best_m["wns_ns"].item()),
            "pd_dyn_mW": float(best_m["p_dyn_mW"].item()),
            "pd_leak_mW": float(best_m["p_leak_mW"].item()),
            "pd_cap_over_pF": float(best_m["cap_over_pF"].item()),
            "pd_slew_over_ns": float(best_m["slew_over_ns"].item()),
        }
        return best_k, stats

    def discrete_erc_and_kkt_polish(
        self,
        k_init: torch.Tensor,
        max_kkt_iters: int = 8,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Fix any guarded ERC violators and run batched exact one-hot KKT reduced-cost polish."""
        g = self.g
        pdk = g.pdk
        k_cur = k_init.clone()
        ar = torch.arange(g.num_sizable, device=self.device)
        valid = g.siz_valid_mask

        # 1. Exact guarded ERC repair (ensure cap <= cap_guard*max_cap and slew <= slew_guard*max_slew)
        for _ in range(5):
            with torch.no_grad():
                m = g.forward_eval_discrete(k_cur)
                net_c = m["net_load_cap_fF"]
                pin_s = m["pin_slew_max_ps"]
                changed = False

                if g.siz_drv_net_ids.numel() > 0:
                    cur_maxc = g.siz_drv_maxcap_mat[
                        torch.arange(g.siz_drv_sidx.numel(), device=self.device), k_cur[g.siz_drv_sidx]
                    ]
                    bad_drv = (net_c[g.siz_drv_net_ids] > self.cap_guard * cur_maxc).nonzero(as_tuple=False).flatten()
                    if bad_drv.numel() > 0:
                        for idx_d in bad_drv.tolist():
                            sidx = int(g.siz_drv_sidx[idx_d].item())
                            req_c = float(net_c[g.siz_drv_net_ids[idx_d]].item()) / self.cap_guard
                            mc_row = g.siz_drv_maxcap_mat[idx_d].detach().cpu().numpy()
                            leak_row = g.siz_leak_mat[sidx].detach().cpu().numpy()
                            v_row = valid[sidx].detach().cpu().numpy()
                            feas = [kk for kk in range(len(v_row)) if v_row[kk] and mc_row[kk] >= req_c]
                            if feas:
                                best_kk = min(feas, key=lambda kk: leak_row[kk])
                                if best_kk != int(k_cur[sidx].item()):
                                    k_cur[sidx] = best_kk
                                    changed = True

                # Check pin slew violators against guarded limit (vectorized driver lookup)
                slew_viol = pin_s > self.slew_guard * g.pin_max_trans_t
                if bool(slew_viol.any().item()) and g.siz_drv_net_ids.numel() > 0:
                    bad_sink_mask = slew_viol[g.sink_pids]
                    bad_net_ids = g.sink_net_ids[bad_sink_mask]
                    if bad_net_ids.numel() > 0:
                        bad_net_mask = torch.zeros(g.num_nets, dtype=torch.bool, device=self.device)
                        bad_net_mask[bad_net_ids] = True
                        bad_drv_slew = bad_net_mask[g.siz_drv_net_ids].nonzero(as_tuple=False).flatten()
                        for idx_d in bad_drv_slew.tolist():
                            sidx = int(g.siz_drv_sidx[idx_d].item())
                            eg = pdk.equiv_groups[g.siz_gid[sidx]]
                            kk_cur = int(k_cur[sidx].item())
                            mc_cur = float(g.siz_drv_maxcap_mat[idx_d, kk_cur].item())
                            mc_row = g.siz_drv_maxcap_mat[idx_d].detach().cpu().numpy()
                            leak_row = g.siz_leak_mat[sidx].detach().cpu().numpy()
                            v_row = valid[sidx].detach().cpu().numpy()
                            cands = [kk for kk in range(len(eg.cells)) if v_row[kk] and mc_row[kk] > 1.25 * mc_cur]
                            if cands:
                                best_kk = min(cands, key=lambda kk: (abs(mc_row[kk] - 2.0 * mc_cur), leak_row[kk]))
                                k_cur[sidx] = best_kk
                                changed = True

                if not changed:
                    break

        # Prebuild GPU lookup tables for O(1) vectorized discrete polish moves
        N_s, K_m = g.num_sizable, g.max_k
        sw_mat = np.zeros((N_s, K_m), dtype=np.int64)
        sm_mat = np.zeros((N_s, K_m), dtype=np.int64)
        for sidx, gid in enumerate(g.siz_gid):
            a_sw = self.group_samew_rvt[gid]
            a_sm = self.group_small_rvt[gid]
            L = len(a_sw)
            sw_mat[sidx, :L] = a_sw
            sm_mat[sidx, :L] = a_sm
        sw_t = torch.tensor(sw_mat, dtype=torch.long, device=self.device)
        sm_t = torch.tensor(sm_mat, dtype=torch.long, device=self.device)

        with torch.no_grad():
            best_m = g.forward_eval_discrete(k_cur)
        best_score = self._score_discrete_metrics(best_m, k_cur)

        def _try_accept_batch(cand_mask: torch.Tensor, target_k: torch.Tensor, order_key: torch.Tensor, fracs):
            nonlocal k_cur, best_m, best_score
            idx = cand_mask.nonzero(as_tuple=False).flatten()
            if idx.numel() == 0:
                return False
            idx_sorted = idx[torch.argsort(order_key[idx], descending=True)]
            for frac in fracs:
                m_take = max(1, int(round(frac * idx_sorted.numel()))) if frac <= 1.0 else min(idx_sorted.numel(), int(frac))
                sub = idx_sorted[:m_take]
                k_try = k_cur.clone()
                k_try[sub] = target_k[sub]
                m_try = g.forward_eval_discrete(k_try)
                if float(m_try["cap_over_pF"].item()) > 0.0 or float(m_try["slew_over_ns"].item()) > 0.0:
                    continue
                sc_try = self._score_discrete_metrics(m_try, k_try)
                if sc_try > best_score + 1e-4:
                    best_score = sc_try
                    k_cur = k_try
                    best_m = m_try
                    return True
            return False

        # 2. Exact Backward-RAT Positive-Slack Same-Width RVT + Downsize Cleanup (< 0.25s)
        n_improved = 0
        for pass_kind, thresh_list in [("same_width_rvt", (35.0, 10.0)), ("downsize_rvt", (75.0,))]:
            tbl = sw_t if pass_kind == "same_width_rvt" else sm_t
            for sl_th in thresh_list:
                with torch.no_grad():
                    inst_slack, _, net_c = g.compute_pin_slack_discrete(k_cur)
                    cand_k = tbl[ar, k_cur]
                    diff_mask = (cand_k != k_cur) & (inst_slack > sl_th)
                    if g.siz_drv_net_ids.numel() > 0:
                        req_c_edge = net_c[g.siz_drv_net_ids]
                        cand_mc_edge = g.siz_drv_maxcap_mat[
                            torch.arange(g.siz_drv_sidx.numel(), device=self.device), cand_k[g.siz_drv_sidx]
                        ]
                        edge_ok = (req_c_edge <= self.cap_guard * cand_mc_edge).to(torch.int32)
                        inst_cap_ok = torch.ones((N_s,), dtype=torch.int32, device=self.device)
                        inst_cap_ok.scatter_reduce_(0, g.siz_drv_sidx, edge_ok, reduce="amin", include_self=True)
                        diff_mask = diff_mask & (inst_cap_ok == 1)
                    leak_save = g.siz_leak_mat[ar, k_cur] - g.siz_leak_mat[ar, cand_k]
                    order_k = inst_slack + 0.01 * leak_save
                    if _try_accept_batch(diff_mask, cand_k, order_k, (1.0, 0.35, 0.08)):
                        n_improved += 1

        # 3. Fast True-Score KKT Reduced-Cost Polish (captures multi-endpoint power vs delay knee)
        mu_c = torch.full((max(1, g.siz_drv_net_ids.numel()),), 12.0, dtype=torch.float32, device=self.device)
        mu_s = torch.full((max(1, g.num_pins),), 12.0, dtype=torch.float32, device=self.device)
        for _ in range(2):
            w_oh = torch.zeros((g.num_sizable, g.max_k), dtype=torch.float32, device=self.device)
            w_oh[ar, k_cur] = 1.0
            w_oh.requires_grad_(True)
            m = g.forward_eval(w_oh)
            v_cap, v_slew = self._compute_guarded_erc(w_oh, m["net_load_cap_fF"], m["pin_slew_max_ps"])
            loss_true = (
                self.w_tns * (-m["tns_ns"]) / self.ref_tns_ns
                + self.w_dyn * m["p_dyn_mW"] / self.ref_dyn_mW
                + self.w_leak * m["p_leak_mW"] / self.ref_leak_mW
                + 0.25 * F.relu(-m["wns_ns"]) / self.t_clk_ns
                + (mu_c * v_cap).sum()
                + 8.0 * (v_cap * v_cap).sum()
                + (mu_s * v_slew).sum()
                + 8.0 * (v_slew * v_slew).sum()
            )
            loss_true.backward()
            with torch.no_grad():
                grad = w_oh.grad
                cur_g = grad[ar, k_cur].unsqueeze(-1)
                rc = torch.where(valid, grad - cur_g, torch.full_like(grad, 1e9))
                best_rc, cand_k = rc.min(dim=-1)
                imp_mask = best_rc < -1e-4
                if not _try_accept_batch(imp_mask, cand_k, -best_rc, (0.40, 0.15, 0.05, 0.01)):
                    break
                n_improved += 1

        return k_cur, {
            "kkt_steps_accepted": n_improved,
            "final_tns_ns": float(best_m["tns_ns"].item()),
            "final_wns_ns": float(best_m["wns_ns"].item()),
            "final_dyn_mW": float(best_m["p_dyn_mW"].item()),
            "final_leak_mW": float(best_m["p_leak_mW"].item()),
            "final_cap_over_pF": float(best_m["cap_over_pF"].item()),
            "final_slew_over_ns": float(best_m["slew_over_ns"].item()),
        }


def apply_discrete_choices_to_design(design: DesignData, pdk, g: GPUTimingGraph, k_idx: torch.Tensor) -> int:
    """Commit chosen discrete library cell masters back onto DesignData.components."""
    k_np = k_idx.detach().cpu().numpy()
    changed = 0
    for sidx, ci in enumerate(g.siz_comp_indices):
        gid = g.siz_gid[sidx]
        new_master = pdk.equiv_groups[gid].cells[int(k_np[sidx])]
        if design.components[ci].master != new_master:
            design.components[ci].master = new_master
            changed += 1
    return changed


def optimize_design(
    design: DesignData,
    pdk,
    mode: str = "full",
    device: str = "cuda",
    ref_tns_ns: Optional[float] = None,
    ref_dyn_mW: Optional[float] = None,
    ref_leak_mW: Optional[float] = None,
    pd_steps: int = 40,
    seed: int = 0,
    cap_guard: float = 0.85,
    slew_guard: float = 0.82,
) -> Dict:
    """End-to-end DualSize-GPU optimizer with ablation modes.

    mode in {"full", "buffering_only", "sizing_only", "pure_rvt", "scrambled_dual"}
    """
    t0 = time.perf_counter()
    new_wires: List[str] = []
    new_buffers: List[Tuple[str, str, str, str]] = []
    pin_net_overrides: Dict[Tuple[str, str], str] = {}

    # 1. Pre-sizing Reference Baseline (if not supplied)
    t_buf0 = time.perf_counter()
    if mode != "sizing_only":
        new_wires, new_buffers, pin_net_overrides = insert_erc_buffer_trees(design, pdk)
    buf_s = time.perf_counter() - t_buf0

    # 2. Evict soft-blockage violators & snap new buffers to legal sites
    t_leg1 = time.perf_counter()
    moved1, maxd1, avgd1 = PlacementLegalizer(design, pdk).legalize()
    leg1_s = time.perf_counter() - t_leg1

    if mode == "buffering_only":
        tot_s = time.perf_counter() - t0
        return {
            "mode": mode,
            "new_wires": new_wires,
            "new_buffers": new_buffers,
            "pin_net_overrides": pin_net_overrides,
            "stats": {
                "bufs_inserted": len(new_buffers),
                "leg1_moved": moved1,
                "leg1_avg_dbu": avgd1,
                "cells_resized": 0,
                "leg2_moved": 0,
                "leg2_avg_dbu": 0.0,
                "buf_s": buf_s,
                "leg1_s": leg1_s,
                "total_opt_s": tot_s,
            },
        }

    # 3. Compile GPU Levelized Timing Graph
    t_g = time.perf_counter()
    g = GPUTimingGraph(design, pdk, device=device)
    with torch.no_grad():
        m_start = g.forward_eval_discrete(g.siz_init_k_t)
    graph_s = time.perf_counter() - t_g

    r_tns = abs(float(ref_tns_ns)) if ref_tns_ns is not None else abs(float(m_start["tns_ns"].item()))
    r_dyn = float(ref_dyn_mW) if ref_dyn_mW is not None else float(m_start["p_dyn_mW"].item())
    r_leak = float(ref_leak_mW) if ref_leak_mW is not None else float(m_start["p_leak_mW"].item())

    # Macro-rich SoCs incur 20-30% extra global-routing detour capacitance around SRAM channels;
    # tighten the internal capacitance/slew guardbands automatically when macros are present.
    has_macros = any(pdk.get_cell(c.master).is_macro for c in design.components)
    eff_cap_guard = min(cap_guard, 0.72) if has_macros else cap_guard
    eff_slew_guard = min(slew_guard, 0.78) if has_macros else slew_guard

    t_pd = time.perf_counter()
    opt = DualSizeOptimizer(
        g, ref_tns_ns=r_tns, ref_dyn_mW=r_dyn, ref_leak_mW=r_leak,
        cap_guard=eff_cap_guard, slew_guard=eff_slew_guard,
    )

    if mode == "pure_rvt":
        k_best = _find_best_rvt_choices(g)
        pd_stats = {}
        polish_stats = {}
        pd_s = time.perf_counter() - t_pd
        polish_s = 0.0
    else:
        k_pd, pd_stats = opt.run_primal_dual(
            num_steps=pd_steps, seed=seed, scramble=(mode == "scrambled_dual"), use_cuda_graph=(device == "cuda" and g.num_sizable <= 300_000)
        )
        pd_s = time.perf_counter() - t_pd
        t_pol = time.perf_counter()
        if mode == "scrambled_dual":
            k_best = k_pd
            polish_stats = {}
        else:
            k_best, polish_stats = opt.discrete_erc_and_kkt_polish(k_pd)
        polish_s = time.perf_counter() - t_pol

    # 4. Commit master swaps and re-legalize site widths cleanly
    cells_changed = apply_discrete_choices_to_design(design, pdk, g, k_best)
    t_leg2 = time.perf_counter()
    moved2, maxd2, avgd2 = PlacementLegalizer(design, pdk).legalize()
    leg2_s = time.perf_counter() - t_leg2

    # Final GPU verification after legalizer displacements
    with torch.no_grad():
        m_final = g.forward_eval_discrete(k_best)

    tot_s = time.perf_counter() - t0
    return {
        "mode": mode,
        "new_wires": new_wires,
        "new_buffers": new_buffers,
        "pin_net_overrides": pin_net_overrides,
        "stats": {
            "bufs_inserted": len(new_buffers),
            "leg1_moved": moved1,
            "leg1_avg_dbu": avgd1,
            "cells_resized": cells_changed,
            "leg2_moved": moved2,
            "leg2_avg_dbu": avgd2,
            "gpu_tns_ns": float(m_final["tns_ns"].item()),
            "gpu_wns_ns": float(m_final["wns_ns"].item()),
            "gpu_dyn_mW": float(m_final["p_dyn_mW"].item()),
            "gpu_leak_mW": float(m_final["p_leak_mW"].item()),
            "gpu_cap_over_pF": float(m_final["cap_over_pF"].item()),
            "gpu_slew_over_ns": float(m_final["slew_over_ns"].item()),
            "buf_s": buf_s,
            "leg1_s": leg1_s,
            "graph_s": graph_s,
            "pd_s": pd_s,
            "polish_s": polish_s,
            "leg2_s": leg2_s,
            "total_opt_s": tot_s,
            **pd_stats,
            **polish_stats,
        },
    }
