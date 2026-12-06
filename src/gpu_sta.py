#!/usr/bin/env python3
"""Vectorized Levelized GPU Static Timing, Slew, Capacitance & Power Engine for ASAP7.

Features:
- Exact 2D NLDM LUT bilinear interpolation with upper-tail linear extrapolation (stacked multi-table lookup)
- Switching activity propagation (matching OpenSTA Power.cc ensureActivities + FF/clock internal power)
- Continuous soft-simplex forward/backward (differentiable via autograd + CUDA Graph / torch.compile compatible)
- Fast discrete forward + backward RAT + KKT dual flow propagation + parallel level-batched discrete LR polish
"""

from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F


def _compute_idx_and_frac(idx: torch.Tensor, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return lower interval index i in [0, n-2] and interpolation fraction u >= 0 (linear extrapolation > idx[-1])."""
    n = idx.shape[-1]
    i = (x.unsqueeze(-1) >= idx[..., 1:-1]).sum(dim=-1)
    i0 = i.unsqueeze(-1)
    x0 = torch.gather(idx, -1, i0).squeeze(-1)
    x1 = torch.gather(idx, -1, i0 + 1).squeeze(-1)
    u = ((x - x0) / (x1 - x0).clamp_min(1e-9)).clamp(min=0.0)
    return i, u


def lookup_2d_multi(
    idx1: torch.Tensor,    # (..., 7)
    idx2: torch.Tensor,    # (..., 7)
    tables: torch.Tensor,  # (T, ..., 7, 7) stacked tables sharing idx1, idx2
    x1: torch.Tensor,      # (...)
    x2: torch.Tensor,      # (...)
    clamp_min_zero: bool = True,
) -> torch.Tensor:
    """Simultaneously interpolate T stacked 7x7 tables using shared (idx1, idx2) lookups -> returns (T, ...)."""
    n1, n2 = idx1.shape[-1], idx2.shape[-1]
    T = tables.shape[0]
    if n1 == 1 and n2 == 1:
        return tables[..., 0, 0].expand(T, *x1.shape)

    i, u = _compute_idx_and_frac(idx1, x1)
    j, v = _compute_idx_and_frac(idx2, x2)

    # Expand i, j to match leading T dim of tables: (T, *batch, 1, n2)
    bshape = i.shape
    i0_row = i.view(1, *bshape, 1, 1).expand(T, *bshape, 1, n2)
    row0 = torch.gather(tables, -2, i0_row).squeeze(-2)  # (T, *bshape, n2)
    row1 = torch.gather(tables, -2, i0_row + 1).squeeze(-2)

    j0 = j.view(1, *bshape, 1).expand(T, *bshape, 1)
    j1 = j0 + 1
    t00 = torch.gather(row0, -1, j0).squeeze(-1)
    t01 = torch.gather(row0, -1, j1).squeeze(-1)
    t10 = torch.gather(row1, -1, j0).squeeze(-1)
    t11 = torch.gather(row1, -1, j1).squeeze(-1)

    u_e = u.unsqueeze(0)
    v_e = v.unsqueeze(0)
    val = (1.0 - u_e) * (1.0 - v_e) * t00 + u_e * (1.0 - v_e) * t10 + (1.0 - u_e) * v_e * t01 + u_e * v_e * t11
    if clamp_min_zero:
        val = val.clamp_min(0.0)
    return val


def lookup_2d_multi_indexed(
    u_idx1: torch.Tensor,    # (U, K, 7)
    u_idx2: torch.Tensor,    # (U, K, 7)
    u_tables: torch.Tensor,  # (T, U, K, 7, 7)
    tpl_id: torch.Tensor,    # (B,) int64 in [0, U)
    x1: torch.Tensor,        # (B, K) if k_idx is None else (B,)
    x2: torch.Tensor,        # (B, K) if k_idx is None else (B,)
    k_idx: Optional[torch.Tensor] = None,  # (B,) int64 in [0, K) for discrete mode
    clamp_min_zero: bool = True,
) -> torch.Tensor:
    """Zero-copy template-indexed 2D bilinear lookup (avoids materializing (T, B, K, 7, 7))."""
    with torch.no_grad():
        if k_idx is None:
            idx1 = u_idx1[tpl_id]  # (B, K, 7)
            idx2 = u_idx2[tpl_id]  # (B, K, 7)
        else:
            idx1 = u_idx1[tpl_id, k_idx]  # (B, 7)
            idx2 = u_idx2[tpl_id, k_idx]  # (B, 7)
        i = (x1.unsqueeze(-1) >= idx1[..., 1:-1]).sum(dim=-1)
        j = (x2.unsqueeze(-1) >= idx2[..., 1:-1]).sum(dim=-1)
        i0 = i.unsqueeze(-1)
        j0 = j.unsqueeze(-1)
        x1_lo = torch.gather(idx1, -1, i0).squeeze(-1)
        inv_dx1 = 1.0 / (torch.gather(idx1, -1, i0 + 1).squeeze(-1) - x1_lo).clamp_min(1e-9)
        x2_lo = torch.gather(idx2, -1, j0).squeeze(-1)
        inv_dx2 = 1.0 / (torch.gather(idx2, -1, j0 + 1).squeeze(-1) - x2_lo).clamp_min(1e-9)
        del idx1, idx2, i0, j0

        if k_idx is None:
            tp = tpl_id.unsqueeze(-1)  # (B, 1)
            kr = torch.arange(x1.shape[-1], device=x1.device).unsqueeze(0)  # (1, K)
            t00 = u_tables[:, tp, kr, i, j]
            t01 = u_tables[:, tp, kr, i, j + 1]
            t10 = u_tables[:, tp, kr, i + 1, j]
            t11 = u_tables[:, tp, kr, i + 1, j + 1]
        else:
            t00 = u_tables[:, tpl_id, k_idx, i, j]
            t01 = u_tables[:, tpl_id, k_idx, i, j + 1]
            t10 = u_tables[:, tpl_id, k_idx, i + 1, j]
            t11 = u_tables[:, tpl_id, k_idx, i + 1, j + 1]
        del i, j

    u = ((x1 - x1_lo) * inv_dx1).clamp(min=0.0)
    v = ((x2 - x2_lo) * inv_dx2).clamp(min=0.0)
    u_e = u.unsqueeze(0)
    v_e = v.unsqueeze(0)
    val = (1.0 - u_e) * (1.0 - v_e) * t00 + u_e * (1.0 - v_e) * t10 + (1.0 - u_e) * v_e * t01 + u_e * v_e * t11
    if clamp_min_zero:
        val = val.clamp_min(0.0)
    return val


def lookup_1d_pair(
    idx1: torch.Tensor,  # (..., 7)
    t1: torch.Tensor,    # (..., 7)
    t2: torch.Tensor,    # (..., 7)
    x1: torch.Tensor,    # (...)
) -> Tuple[torch.Tensor, torch.Tensor]:
    i, u = _compute_idx_and_frac(idx1, x1)
    i0 = i.unsqueeze(-1)
    i1 = i0 + 1
    v1 = (1.0 - u) * torch.gather(t1, -1, i0).squeeze(-1) + u * torch.gather(t1, -1, i1).squeeze(-1)
    v2 = (1.0 - u) * torch.gather(t2, -1, i0).squeeze(-1) + u * torch.gather(t2, -1, i1).squeeze(-1)
    return v1.clamp_min(0.0), v2.clamp_min(0.0)


_FUNC_TT_CACHE: Dict[Tuple[str, Tuple[str, ...]], Optional[Tuple]] = {}


def _get_func_tt(func_expr: str, in_pins_t: Tuple[str, ...]):
    key = (func_expr, in_pins_t)
    cached = _FUNC_TT_CACHE.get(key, "MISS")
    if cached != "MISS":
        return cached

    n = len(in_pins_t)
    expr = func_expr.strip()
    if not expr or n == 0 or n > 8:
        _FUNC_TT_CACHE[key] = None
        return None
    if expr in ("0", "1"):
        val = ("const", 1.0 if expr == "1" else 0.0, n)
        _FUNC_TT_CACHE[key] = val
        return val

    grid = np.arange(1 << n, dtype=np.uint32)
    bits = {p: ((grid >> (n - 1 - i)) & 1).astype(bool) for i, p in enumerate(in_pins_t)}
    tok_expr = expr
    for p in sorted(in_pins_t, key=len, reverse=True):
        tok_expr = re.sub(rf"\b{re.escape(p)}\b", f"bits[{repr(p)}]", tok_expr)
    tok_expr = tok_expr.replace("!", "~").replace("*", "&").replace("+", "|")
    try:
        tt = eval(tok_expr, {"__builtins__": {}}, {"bits": bits})
        if isinstance(tt, (bool, np.bool_)):
            tt = np.full(1 << n, bool(tt), dtype=bool)
    except Exception:
        _FUNC_TT_CACHE[key] = None
        return None

    tt_b = [bool(x) for x in tt]
    if n == 2:
        t00, t01, t10, t11 = tt_b
        val = ("n2", t00, t01, t10, t11, t00 ^ t10, t01 ^ t11, t00 ^ t01, t10 ^ t11)
        _FUNC_TT_CACHE[key] = val
        return val

    # Precompile active minterms and per-pin Boolean-difference minterm pairs for pure-Python evaluation
    true_m = tuple(m for m, b in enumerate(tt_b) if b)
    diff_pairs = []
    for i in range(n):
        stride = 1 << (n - 1 - i)
        pairs = tuple(m for m in range(1 << n) if ((m & stride) == 0) and (tt_b[m] ^ tt_b[m | stride]))
        diff_pairs.append((stride, pairs))
    val = ("general", n, true_m, tuple(diff_pairs))
    _FUNC_TT_CACHE[key] = val
    return val


def _eval_func_prob_and_sens(func_expr: str, in_pins: List[str], in_duties: List[float]) -> Tuple[float, List[float]]:
    """Evaluate exact output static duty P(f=1) and Boolean-difference sensitivities P(df/dx_i = 1)
    under independent input duties (matching OpenSTA Power::evalBddActivity / evalBddDuty)."""
    n = len(in_pins)
    if not func_expr or n == 0 or n > 8:
        return 0.5, [1.0 / max(1, n)] * n
    if n == 1:
        expr = func_expr.strip()
        p0 = in_pins[0]
        if expr == p0:
            return float(in_duties[0]), [1.0]
        if expr == f"!{p0}" or expr == f"(!{p0})" or expr == f"!({p0})":
            return 1.0 - float(in_duties[0]), [1.0]

    cached = _get_func_tt(func_expr, tuple(in_pins))
    if cached is None:
        return 0.5, [1.0 / max(1, n)] * n

    kind = cached[0]
    if kind == "const":
        return cached[1], [0.0] * n
    if kind == "n2":
        _, t00, t01, t10, t11, d0a, d0b, d1a, d1b = cached
        d0, d1 = in_duties[0], in_duties[1]
        nd0, nd1 = 1.0 - d0, 1.0 - d1
        oduty = (
            (nd0 * nd1 if t00 else 0.0)
            + (nd0 * d1 if t01 else 0.0)
            + (d0 * nd1 if t10 else 0.0)
            + (d0 * d1 if t11 else 0.0)
        )
        s0 = (nd1 if d0a else 0.0) + (d1 if d0b else 0.0)
        s1 = (nd0 if d1a else 0.0) + (d0 if d1b else 0.0)
        return oduty, [s0, s1]

    _, _, true_m, diff_pairs = cached
    nd = [1.0 - d for d in in_duties]
    # Compute joint probabilities for 2^n states iteratively
    probs = [1.0]
    for i in range(n):
        d_i, nd_i = in_duties[i], nd[i]
        next_p = []
        for p in probs:
            next_p.append(p * nd_i)
            next_p.append(p * d_i)
        probs = next_p
    out_duty = sum(probs[m] for m in true_m)
    sens = []
    for i, (stride, pairs) in enumerate(diff_pairs):
        if not pairs:
            sens.append(0.0)
            continue
        di = in_duties[i]
        if di < 1.0 - 1e-9:
            inv_p = 1.0 / max(1e-9, 1.0 - di)
            sens.append(sum(probs[m] for m in pairs) * inv_p)
        else:
            inv_p = 1.0 / max(1e-9, di)
            sens.append(sum(probs[m | stride] for m in pairs) * inv_p)
    return out_duty, sens


@dataclass
class LevelArcBucket:
    k_max: int
    inst_idx: torch.Tensor       # (A,)
    k_mask: torch.Tensor         # (A, K_b)
    in_pin_idx: torch.Tensor     # (A,)
    out_pin_idx: torch.Tensor    # (A,)
    out_net_idx: torch.Tensor    # (A,)
    sense_code: torch.Tensor     # (A,) 0=pos, 1=neg, 2=non
    tpl_id: torch.Tensor         # (A,) int64 index into [0, U)
    tpl_rf_id: torch.Tensor      # (2A,) int64 precomputed cat([tpl_id, tpl_id + U])
    u_idx1_rf: torch.Tensor      # (2U, K_b, 7)
    u_idx2_rf: torch.Tensor      # (2U, K_b, 7)
    u_tables: torch.Tensor       # (3, 2U, K_b, 7, 7) -> rise [0:U] + fall [U:2U]
    arc_act_weight: torch.Tensor # (A,) out_net_act / num_inputs_of_out_pin


class GPUTimingGraph:
    """Levelized PyTorch STA + Power + ERC + Dual Graph compiled from DesignData + ASAP7PDK."""

    def __init__(
        self,
        design,
        pdk,
        device: str | torch.device = "cpu",
        steiner_alpha: float = 1.0,
        elmore_scale: float = 1.0,
        slew_wire_coeff: float = 2.2,
        pi_default_act: float = 0.1,
    ):
        self.design = design
        self.pdk = pdk
        self.device = torch.device(device)
        self.steiner_alpha = steiner_alpha
        self.elmore_scale = elmore_scale
        self.slew_wire_coeff = slew_wire_coeff
        self.pi_default_act = pi_default_act
        self.clock_period_ps = float(design.clock_period_ps)
        self.vdd = 0.7

        self._build_graph()

    def _build_graph(self):
        d = self.design
        pdk = self.pdk
        clk_ports = set(d.clock_ports)
        dbu_to_um = 1.0 / float(d.units_dbu_per_um)

        # 1. Identify sizable instances
        self.siz_comp_indices: List[int] = []
        self.comp_to_siz: Dict[int, int] = {}
        self.siz_init_k: List[int] = []
        self.siz_gid: List[int] = []
        self.siz_is_seq: List[bool] = []
        max_k = 1
        self.fixed_leak_pW: float = 0.0
        for c in d.components:
            cm = pdk.get_cell(c.master)
            if cm.equiv_gid >= 0 and not cm.is_macro and not c.fixed:
                eg = pdk.equiv_groups[cm.equiv_gid]
                sidx = len(self.siz_comp_indices)
                self.siz_comp_indices.append(c.idx)
                self.comp_to_siz[c.idx] = sidx
                self.siz_gid.append(cm.equiv_gid)
                self.siz_is_seq.append(cm.is_seq)
                self.siz_init_k.append(eg.cells.index(c.master))
                if len(eg.cells) > max_k:
                    max_k = len(eg.cells)
            else:
                self.fixed_leak_pW += float(cm.leakage_pW)

        self.num_sizable = len(self.siz_comp_indices)
        self.max_k = max_k

        self.group_leak_pW = []
        self.group_width_dbu = []
        self.group_pin_caps = []
        self.group_pin_max_cap = []
        self.group_pin_max_trans = []
        for eg in pdk.equiv_groups:
            kg = len(eg.cells)
            leaks = np.zeros(kg, dtype=np.float32)
            widths = np.zeros(kg, dtype=np.float32)
            pcaps = {pn: np.zeros(kg, dtype=np.float32) for pn in eg.input_pins}
            pmaxc = {pn: np.zeros(kg, dtype=np.float32) for pn in eg.output_pins}
            pmaxt = {pn: np.zeros(kg, dtype=np.float32) for pn in (eg.input_pins + eg.output_pins)}
            for k, cname in enumerate(eg.cells):
                cm = pdk.get_cell(cname)
                leaks[k] = cm.leakage_pW
                widths[k] = float(cm.width_dbu)
                for pn in eg.input_pins:
                    pcaps[pn][k] = cm.pins[pn].cap_fF
                    pmaxt[pn][k] = cm.pins[pn].max_trans_ps
                for pn in eg.output_pins:
                    pmaxc[pn][k] = cm.pins[pn].max_cap_fF
                    pmaxt[pn][k] = cm.pins[pn].max_trans_ps
            self.group_leak_pW.append(leaks)
            self.group_width_dbu.append(widths)
            self.group_pin_caps.append(pcaps)
            self.group_pin_max_cap.append(pmaxc)
            self.group_pin_max_trans.append(pmaxt)

        # 2. Index Pins and Active Nets
        self.pin_key_to_id: Dict[Tuple[str, str], int] = {}
        self.pin_is_driver: List[bool] = []
        self.pin_net_id: List[int] = []
        self.pin_comp_idx: List[int] = []
        self.pin_name_list: List[str] = []
        self.pin_x_um: List[float] = []
        self.pin_y_um: List[float] = []
        self.pin_fixed_cap_fF: List[float] = []
        self.pin_max_trans_ps: List[float] = []

        self.active_nets: List[int] = []
        self.net_orig_to_active: Dict[int, int] = {}
        net_drv_pin_id: List[int] = []
        net_sink_pin_ids: List[List[int]] = []
        net_wire_cap_fF: List[float] = []
        net_wire_res_kohm: List[float] = []

        clk_net_names = set()
        for cp in clk_ports:
            if cp in d.ports:
                clk_net_names.add(d.ports[cp].net_name)

        def _alloc_pin(key: Tuple[str, str], is_drv: bool, net_aid: int) -> int:
            if key in self.pin_key_to_id:
                return self.pin_key_to_id[key]
            pid = len(self.pin_key_to_id)
            self.pin_key_to_id[key] = pid
            self.pin_is_driver.append(is_drv)
            self.pin_net_id.append(net_aid)
            inst_tok, pin_tok = key
            self.pin_name_list.append(pin_tok)
            if inst_tok == "PIN":
                po = d.ports[pin_tok]
                self.pin_comp_idx.append(-1)
                self.pin_x_um.append(po.x * dbu_to_um)
                self.pin_y_um.append(po.y * dbu_to_um)
                self.pin_fixed_cap_fF.append(0.0)
                self.pin_max_trans_ps.append(320.0)
            else:
                ci = d.comp_by_name[inst_tok]
                co = d.components[ci]
                cm = pdk.get_cell(co.master)
                self.pin_comp_idx.append(ci)
                self.pin_x_um.append((co.x + 0.5 * cm.width_dbu) * dbu_to_um)
                self.pin_y_um.append((co.y + 0.5 * cm.height_dbu) * dbu_to_um)
                pinfo = cm.pins.get(pin_tok)
                self.pin_fixed_cap_fF.append(pinfo.cap_fF if pinfo else 0.0)
                self.pin_max_trans_ps.append(pinfo.max_trans_ps if pinfo else 320.0)
            return pid

        for n in d.nets:
            if n.name in clk_net_names:
                continue
            if n.driver is None or not n.sinks:
                continue
            aid = len(self.active_nets)
            self.active_nets.append(n.idx)
            self.net_orig_to_active[n.idx] = aid

            dpid = _alloc_pin(n.driver, True, aid)
            spids = [_alloc_pin(sk, False, aid) for sk in n.sinks]
            net_drv_pin_id.append(dpid)
            net_sink_pin_ids.append(spids)

            xs = [self.pin_x_um[dpid]] + [self.pin_x_um[sp] for sp in spids]
            ys = [self.pin_y_um[dpid]] + [self.pin_y_um[sp] for sp in spids]
            hpwl = (max(xs) - min(xs)) + (max(ys) - min(ys))
            k_fan = len(spids)
            alpha = 1.0 if k_fan <= 3 else (1.0 + 0.08 * math.sqrt(k_fan - 1)) * self.steiner_alpha
            L_um = alpha * hpwl
            net_wire_cap_fF.append(pdk.wire_c_fF_per_um * L_um)
            net_wire_res_kohm.append(pdk.wire_r_kohm_per_um * L_um)

        self.num_pins = len(self.pin_key_to_id)
        self.num_nets = len(self.active_nets)
        self.net_drv_pin = torch.tensor(net_drv_pin_id, dtype=torch.long, device=self.device)
        self.net_wire_cap_fF = torch.tensor(net_wire_cap_fF, dtype=torch.float32, device=self.device)
        self.net_wire_res_kohm = torch.tensor(net_wire_res_kohm, dtype=torch.float32, device=self.device)

        sink_pids, sink_drv_pids, sink_net_ids, sink_dist_um = [], [], [], []
        for aid in range(self.num_nets):
            dp = net_drv_pin_id[aid]
            dx, dy = self.pin_x_um[dp], self.pin_y_um[dp]
            for sp in net_sink_pin_ids[aid]:
                sink_pids.append(sp)
                sink_drv_pids.append(dp)
                sink_net_ids.append(aid)
                sink_dist_um.append(abs(self.pin_x_um[sp] - dx) + abs(self.pin_y_um[sp] - dy))

        self.sink_pids = torch.tensor(sink_pids, dtype=torch.long, device=self.device)
        self.sink_drv_pids = torch.tensor(sink_drv_pids, dtype=torch.long, device=self.device)
        self.sink_net_ids = torch.tensor(sink_net_ids, dtype=torch.long, device=self.device)
        self.sink_r_kohm = torch.tensor(np.array(sink_dist_um, dtype=np.float32) * pdk.wire_r_kohm_per_um, device=self.device)

        # 3. Map sizable pin caps & max_cap using pre-padded group rows
        self.pin_fixed_cap_t = torch.tensor(self.pin_fixed_cap_fF, dtype=torch.float32, device=self.device)
        pad_caps = {}
        pad_maxcaps = {}
        for gid, eg in enumerate(pdk.equiv_groups):
            for pn, arr in self.group_pin_caps[gid].items():
                row = np.zeros(self.max_k, dtype=np.float32)
                row[: len(arr)] = arr
                pad_caps[(gid, pn)] = row
            for pn, arr in self.group_pin_max_cap[gid].items():
                row = np.full(self.max_k, 1e9, dtype=np.float32)
                row[: len(arr)] = arr
                pad_maxcaps[(gid, pn)] = row

        siz_sink_pids, siz_sink_sidx, siz_sink_cap_rows = [], [], []
        for pid in sink_pids:
            ci = self.pin_comp_idx[pid]
            sidx = self.comp_to_siz.get(ci)
            if sidx is not None:
                row = pad_caps.get((self.siz_gid[sidx], self.pin_name_list[pid]))
                if row is not None:
                    siz_sink_pids.append(pid)
                    siz_sink_sidx.append(sidx)
                    siz_sink_cap_rows.append(row)
        self.siz_sink_pids = torch.tensor(siz_sink_pids, dtype=torch.long, device=self.device)
        self.siz_sink_sidx = torch.tensor(siz_sink_sidx, dtype=torch.long, device=self.device)
        self.siz_sink_cap_mat = (
            torch.tensor(np.stack(siz_sink_cap_rows), dtype=torch.float32, device=self.device)
            if siz_sink_cap_rows else torch.zeros((0, self.max_k), device=self.device)
        )

        siz_drv_net_ids, siz_drv_sidx, siz_drv_maxcap_rows = [], [], []
        for aid, dp in enumerate(net_drv_pin_id):
            ci = self.pin_comp_idx[dp]
            sidx = self.comp_to_siz.get(ci)
            if sidx is not None:
                row = pad_maxcaps.get((self.siz_gid[sidx], self.pin_name_list[dp]))
                if row is not None:
                    siz_drv_net_ids.append(aid)
                    siz_drv_sidx.append(sidx)
                    siz_drv_maxcap_rows.append(row)
        self.siz_drv_net_ids = torch.tensor(siz_drv_net_ids, dtype=torch.long, device=self.device)
        self.siz_drv_sidx = torch.tensor(siz_drv_sidx, dtype=torch.long, device=self.device)
        self.siz_drv_maxcap_mat = (
            torch.tensor(np.stack(siz_drv_maxcap_rows), dtype=torch.float32, device=self.device)
            if siz_drv_maxcap_rows else torch.zeros((0, self.max_k), device=self.device)
        )

        leak_mat = np.zeros((self.num_sizable, self.max_k), dtype=np.float32)
        valid_mask = np.zeros((self.num_sizable, self.max_k), dtype=bool)
        for sidx, gid in enumerate(self.siz_gid):
            arr = self.group_leak_pW[gid]
            leak_mat[sidx, : len(arr)] = arr
            valid_mask[sidx, : len(arr)] = True
        self.siz_leak_mat = torch.tensor(leak_mat, dtype=torch.float32, device=self.device)
        self.siz_valid_mask = torch.tensor(valid_mask, dtype=torch.bool, device=self.device)
        self.siz_init_k_t = torch.tensor(self.siz_init_k, dtype=torch.long, device=self.device)

        # 4. Launch Sources, Endpoints, and Topological Levelization
        pi_pids, pi_at_ps, po_pids, po_rat_ps = [], [], [], []
        for pname, po in d.ports.items():
            if pname in clk_ports:
                continue
            pid = self.pin_key_to_id.get(("PIN", pname))
            if pid is None:
                continue
            if po.direction == "INPUT":
                pi_pids.append(pid)
                pi_at_ps.append(d.input_delays_ps.get(pname, 0.0))
            elif po.direction == "OUTPUT":
                po_pids.append(pid)
                po_rat_ps.append(self.clock_period_ps - d.output_delays_ps.get(pname, 0.0))

        seq_launch_items, seq_ep_items, comb_insts = [], [], []
        comb_in_pins, comb_out_pins = {}, {}
        tie_pids = []
        for c in d.components:
            cm = pdk.get_cell(c.master)
            if cm.is_physical:
                continue
            if cm.is_seq or cm.is_macro:
                if c.idx in self.comp_to_siz:
                    sidx = self.comp_to_siz[c.idx]
                    eg = pdk.equiv_groups[self.siz_gid[sidx]]
                    for op in eg.output_pins:
                        pid = self.pin_key_to_id.get((c.name, op))
                        if pid is not None:
                            seq_launch_items.append((sidx, pid, self.pin_net_id[pid], op, eg))
                    for ip in eg.input_pins:
                        pid = self.pin_key_to_id.get((c.name, ip))
                        if pid is not None and cm.pins[ip].setup_arcs:
                            seq_ep_items.append((sidx, pid, ip, eg))
                else:
                    # Non-sizable sequential / SRAM macro: launch from output pins, capture at setup input pins
                    for pn, pinfo in cm.pins.items():
                        pid = self.pin_key_to_id.get((c.name, pn))
                        if pid is None:
                            continue
                        if pinfo.direction == "output":
                            clk_q = float(max(pinfo.timing_arcs[0].cell_rise.max(), pinfo.timing_arcs[0].cell_fall.max())) if pinfo.timing_arcs else 0.0
                            pi_pids.append(pid)
                            pi_at_ps.append(clk_q)
                        elif pinfo.direction == "input" and pinfo.setup_arcs:
                            su = float(max(pinfo.setup_arcs[0].rise_constraint.max(), pinfo.setup_arcs[0].fall_constraint.max()))
                            po_pids.append(pid)
                            po_rat_ps.append(self.clock_period_ps - su)
            elif cm.is_tie:
                for op, pinfo in cm.pins.items():
                    if pinfo.direction == "output":
                        pid = self.pin_key_to_id.get((c.name, op))
                        if pid is not None:
                            pi_pids.append(pid)
                            pi_at_ps.append(0.0)
                            tie_pids.append(pid)
            elif c.idx in self.comp_to_siz:
                comb_insts.append(c.idx)
                eg = pdk.equiv_groups[self.siz_gid[self.comp_to_siz[c.idx]]]
                comb_in_pins[c.idx] = [self.pin_key_to_id[(c.name, p)] for p in eg.input_pins if (c.name, p) in self.pin_key_to_id]
                comb_out_pins[c.idx] = [self.pin_key_to_id[(c.name, p)] for p in eg.output_pins if (c.name, p) in self.pin_key_to_id]

        self.pi_pids = torch.tensor(pi_pids, dtype=torch.long, device=self.device)
        self.pi_at_ps = torch.tensor(pi_at_ps, dtype=torch.float32, device=self.device)
        self.po_pids = torch.tensor(po_pids, dtype=torch.long, device=self.device)
        self.po_rat_ps = torch.tensor(po_rat_ps, dtype=torch.float32, device=self.device)

        # Levelize combinational DAG
        comb_set = set(comb_insts)
        adj = {ci: [] for ci in comb_insts}
        indeg = {ci: 0 for ci in comb_insts}
        for ci in comb_insts:
            for ipid in comb_in_pins[ci]:
                dpid = net_drv_pin_id[self.pin_net_id[ipid]]
                dci = self.pin_comp_idx[dpid]
                if dci in comb_set and dci != ci:
                    adj[dci].append(ci)
                    indeg[ci] += 1

        q = deque([ci for ci in comb_insts if indeg[ci] == 0])
        comp_level = {}
        topo_order = []
        while q:
            u = q.popleft()
            topo_order.append(u)
            lvl = comp_level.get(u, 0)
            for v in adj[u]:
                if comp_level.get(v, 0) < lvl + 1:
                    comp_level[v] = lvl + 1
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        for ci in comb_insts:
            if ci not in comp_level:
                comp_level[ci] = 0
                topo_order.append(ci)

        self.num_levels = (max(comp_level.values()) + 1) if comp_level else 0

        # 5. Propagate Switching Activity (exact Boolean difference matching OpenSTA Power.cc ensureActivities)
        net_act = np.zeros(self.num_nets, dtype=np.float32)
        net_duty = np.full(self.num_nets, 0.5, dtype=np.float32)
        tie_set = set(tie_pids)
        for pid in pi_pids:
            nid = self.pin_net_id[pid]
            if pid in tie_set:
                net_act[nid] = 0.0
                cm_t = pdk.get_cell(d.components[self.pin_comp_idx[pid]].master)
                net_duty[nid] = 1.0 if "TIEHI" in cm_t.name else 0.0
            else:
                net_act[nid] = self.pi_default_act
                net_duty[nid] = 0.5
        for sidx, qpid, qnet, op, eg in seq_launch_items:
            net_act[qnet] = self.pi_default_act
            net_duty[qnet] = 0.5
        comb_act_records = []
        for ci in topo_order:
            co = d.components[ci]
            cm = pdk.get_cell(co.master)
            in_pns = [self.pin_name_list[ipid] for ipid in comb_in_pins[ci]]
            in_nids = [self.pin_net_id[ipid] for ipid in comb_in_pins[ci]]
            out_specs = [
                (cm.pins[self.pin_name_list[opid]].func_expr, self.pin_net_id[opid])
                for opid in comb_out_pins[ci]
            ]
            comb_act_records.append((in_pns, in_nids, out_specs))

        seq_act_records = []
        for sidx, qpid, qnet, op, eg in seq_launch_items:
            co = d.components[self.siz_comp_indices[sidx]]
            dpid = self.pin_key_to_id.get((co.name, "D"))
            sepid = self.pin_key_to_id.get((co.name, "SE"))
            sipid = self.pin_key_to_id.get((co.name, "SI"))
            dnid = self.pin_net_id[dpid] if dpid is not None else -1
            senid = self.pin_net_id[sepid] if sepid is not None else -1
            sinid = self.pin_net_id[sipid] if sipid is not None else -1
            seq_act_records.append((qnet, op, dnid, senid, sinid))

        for _ in range(5):
            for in_pns, in_nids, out_specs in comb_act_records:
                in_acts = [float(net_act[ni]) for ni in in_nids]
                in_duties = [float(net_duty[ni]) for ni in in_nids]
                for fexpr, nid in out_specs:
                    oduty, sens_list = _eval_func_prob_and_sens(fexpr, in_pns, in_duties)
                    net_act[nid] = sum(a * s for a, s in zip(in_acts, sens_list))
                    net_duty[nid] = oduty
            for qnet, op, dnid, senid, sinid in seq_act_records:
                if dnid >= 0:
                    d_act = float(net_act[dnid])
                    if senid >= 0 and sinid >= 0:
                        d_act = 0.5 * d_act + 0.5 * float(net_act[sinid]) + 0.5 * float(net_act[senid])
                    net_act[qnet] = min(1.0, max(self.pi_default_act, d_act))
                    net_duty[qnet] = (1.0 - float(net_duty[dnid])) if op == "QN" else float(net_duty[dnid])

        self.net_act = torch.tensor(net_act, dtype=torch.float32, device=self.device)

        # 6. Pack LevelArcBuckets using cached per-group LUT templates
        if not hasattr(pdk, "_sta_comb_cache"):
            pdk._sta_comb_cache = {}
        if not hasattr(pdk, "_sta_seq_cache"):
            pdk._sta_seq_cache = {}
        if not hasattr(pdk, "_sta_ep_seq_cache"):
            pdk._sta_ep_seq_cache = {}
        comb_cache = pdk._sta_comb_cache

        def _get_comb_tpl(gid: int, kb: int, in_pn: str, out_pn: str):
            key = (gid, kb, in_pn, out_pn)
            res = comb_cache.get(key)
            if res is not None:
                return res
            eg = pdk.equiv_groups[gid]
            kg = len(eg.cells)
            kmask_row = np.zeros(kb, dtype=bool)
            kmask_row[:kg] = True
            idx1_row = np.zeros((kb, 7), dtype=np.float32)
            idx2_row = np.zeros((kb, 7), dtype=np.float32)
            rtab_row = np.zeros((3, kb, 7, 7), dtype=np.float32)
            ftab_row = np.zeros((3, kb, 7, 7), dtype=np.float32)
            for k, cname in enumerate(eg.cells):
                cm = pdk.get_cell(cname)
                p_out = cm.pins[out_pn]
                arc = next((ar for ar in p_out.timing_arcs if ar.related_pin == in_pn), None)
                if arc is not None:
                    n1, n2 = min(7, len(arc.idx1_slew)), min(7, len(arc.idx2_cap))
                    idx1_row[k, :n1] = arc.idx1_slew[:n1]
                    idx2_row[k, :n2] = arc.idx2_cap[:n2]
                    rtab_row[0, k, :n1, :n2] = arc.cell_rise[:n1, :n2]
                    rtab_row[1, k, :n1, :n2] = arc.rise_trans[:n1, :n2]
                    ftab_row[0, k, :n1, :n2] = arc.cell_fall[:n1, :n2]
                    ftab_row[1, k, :n1, :n2] = arc.fall_trans[:n1, :n2]
                ip = next((pw for pw in p_out.internal_powers if pw.related_pin == in_pn), None)
                if ip is not None:
                    n1, n2 = ip.rise_energy.shape
                    rtab_row[2, k, : min(7, n1), : min(7, n2)] = ip.rise_energy[:7, :7]
                    ftab_row[2, k, : min(7, n1), : min(7, n2)] = ip.fall_energy[:7, :7]
            res = (kmask_row, idx1_row, idx2_row, rtab_row, ftab_row)
            comb_cache[key] = res
            return res

        def _pack_arc_bucket(items, k_max_b: int) -> LevelArcBucket:
            A = len(items)
            inst_t = torch.tensor([x[0] for x in items], dtype=torch.long, device=self.device)
            in_t = torch.tensor([x[1] for x in items], dtype=torch.long, device=self.device)
            out_t = torch.tensor([x[2] for x in items], dtype=torch.long, device=self.device)
            net_t = torch.tensor([x[3] for x in items], dtype=torch.long, device=self.device)
            sense_t = torch.tensor([x[4] for x in items], dtype=torch.long, device=self.device)
            act_w = torch.tensor([x[8] for x in items], dtype=torch.float32, device=self.device)

            kmask = np.empty((A, k_max_b), dtype=bool)
            tpl_map: Dict[Tuple[int, str, str], int] = {}
            u_i1_list: List[np.ndarray] = []
            u_i2_list: List[np.ndarray] = []
            u_rt_list: List[np.ndarray] = []
            u_ft_list: List[np.ndarray] = []
            tpl_ids = np.empty((A,), dtype=np.int64)

            for a_i, (_, _, _, _, _, gid, in_pn, out_pn, _) in enumerate(items):
                kr, i1r, i2r, rtr, ftr = _get_comb_tpl(gid, k_max_b, in_pn, out_pn)
                kmask[a_i] = kr
                tkey = (gid, in_pn, out_pn)
                tid = tpl_map.get(tkey)
                if tid is None:
                    tid = len(u_i1_list)
                    tpl_map[tkey] = tid
                    u_i1_list.append(i1r)
                    u_i2_list.append(i2r)
                    u_rt_list.append(rtr)
                    u_ft_list.append(ftr)
                tpl_ids[a_i] = tid

            U = len(u_i1_list)
            u_i1 = np.stack(u_i1_list, axis=0)  # (U, K, 7)
            u_i2 = np.stack(u_i2_list, axis=0)  # (U, K, 7)
            u_i1_rf = np.concatenate([u_i1, u_i1], axis=0)  # (2U, K, 7)
            u_i2_rf = np.concatenate([u_i2, u_i2], axis=0)  # (2U, K, 7)
            u_rt = np.stack(u_rt_list, axis=1)  # (3, U, K, 7, 7)
            u_ft = np.stack(u_ft_list, axis=1)  # (3, U, K, 7, 7)
            u_tab = np.concatenate([u_rt, u_ft], axis=1)  # (3, 2U, K, 7, 7)
            tpl_t = torch.from_numpy(tpl_ids).to(self.device)
            tpl_rf_t = torch.cat([tpl_t, tpl_t + U], dim=0)

            return LevelArcBucket(
                k_max=k_max_b,
                inst_idx=inst_t,
                k_mask=torch.from_numpy(kmask).to(self.device),
                in_pin_idx=in_t,
                out_pin_idx=out_t,
                out_net_idx=net_t,
                sense_code=sense_t,
                tpl_id=tpl_t,
                tpl_rf_id=tpl_rf_t,
                u_idx1_rf=torch.from_numpy(u_i1_rf).to(self.device),
                u_idx2_rf=torch.from_numpy(u_i2_rf).to(self.device),
                u_tables=torch.from_numpy(u_tab).to(self.device),
                arc_act_weight=act_w,
            )

        self.level_buckets: List[List[LevelArcBucket]] = [[] for _ in range(self.num_levels)]
        self.level_sink_pids: List[torch.Tensor] = []
        self.level_sink_drv_pids: List[torch.Tensor] = []
        self.level_sink_net_ids: List[torch.Tensor] = []
        self.level_sink_r: List[torch.Tensor] = []
        sink_pid_to_pos = {pid: idx for idx, pid in enumerate(sink_pids)}

        for lvl in range(self.num_levels):
            lvl_comps = [ci for ci in comb_insts if comp_level[ci] == lvl]
            sp_list, sdp_list, sn_list, sr_list = [], [], [], []
            arc_by_bucket: Dict[int, List] = {}
            for ci in lvl_comps:
                sidx = self.comp_to_siz[ci]
                co = d.components[ci]
                eg = pdk.equiv_groups[self.siz_gid[sidx]]
                cm0 = pdk.get_cell(eg.cells[0])
                kg = len(eg.cells)
                kb = 12 if kg <= 12 else self.max_k
                n_in_pins = max(1, len(comb_in_pins[ci]))

                for ip_pn in eg.input_pins:
                    ipid = self.pin_key_to_id.get((co.name, ip_pn))
                    if ipid is None:
                        continue
                    pos = sink_pid_to_pos.get(ipid)
                    if pos is not None:
                        sp_list.append(ipid)
                        sdp_list.append(sink_drv_pids[pos])
                        sn_list.append(sink_net_ids[pos])
                        sr_list.append(sink_dist_um[pos] * pdk.wire_r_kohm_per_um)

                    for op_pn in eg.output_pins:
                        opid = self.pin_key_to_id.get((co.name, op_pn))
                        if opid is None:
                            continue
                        arc0 = next((ar for ar in cm0.pins[op_pn].timing_arcs if ar.related_pin == ip_pn), None)
                        if arc0 is None:
                            continue
                        scode = 0 if arc0.timing_sense == "positive_unate" else (1 if arc0.timing_sense == "negative_unate" else 2)
                        naid = self.pin_net_id[opid]
                        arc_w = float(net_act[naid]) / float(n_in_pins)
                        arc_by_bucket.setdefault(kb, []).append(
                            (sidx, ipid, opid, naid, scode, self.siz_gid[sidx], ip_pn, op_pn, arc_w)
                        )

            self.level_sink_pids.append(torch.tensor(sp_list, dtype=torch.long, device=self.device))
            self.level_sink_drv_pids.append(torch.tensor(sdp_list, dtype=torch.long, device=self.device))
            self.level_sink_net_ids.append(torch.tensor(sn_list, dtype=torch.long, device=self.device))
            self.level_sink_r.append(torch.tensor(sr_list, dtype=torch.float32, device=self.device))
            for kb, lst in sorted(arc_by_bucket.items()):
                self.level_buckets[lvl].append(_pack_arc_bucket(lst, kb))

        # Endpoint wire edges
        ep_sp, ep_sdp, ep_sn, ep_sr = [], [], [], []
        for pid in po_pids:
            pos = sink_pid_to_pos.get(pid)
            if pos is not None:
                ep_sp.append(pid); ep_sdp.append(sink_drv_pids[pos]); ep_sn.append(sink_net_ids[pos]); ep_sr.append(sink_dist_um[pos] * pdk.wire_r_kohm_per_um)
        for item in seq_ep_items:
            pid = item[1]
            pos = sink_pid_to_pos.get(pid)
            if pos is not None:
                ep_sp.append(pid); ep_sdp.append(sink_drv_pids[pos]); ep_sn.append(sink_net_ids[pos]); ep_sr.append(sink_dist_um[pos] * pdk.wire_r_kohm_per_um)
        self.ep_sink_pids = torch.tensor(ep_sp, dtype=torch.long, device=self.device)
        self.ep_sink_drv_pids = torch.tensor(ep_sdp, dtype=torch.long, device=self.device)
        self.ep_sink_net_ids = torch.tensor(ep_sn, dtype=torch.long, device=self.device)
        self.ep_sink_r = torch.tensor(ep_sr, dtype=torch.float32, device=self.device)

        # 7. Pack Sequential Launch & Setup Constraints (template-indexed, zero per-instance LUT copies)
        self.seq_sidx, self.seq_q_pid, self.seq_q_net = [], [], []
        seq_kmax = max((len(eg.cells) for eg in pdk.equiv_groups if eg.is_seq), default=12)
        seq_cache = pdk._sta_seq_cache
        n_seq_l = len(seq_launch_items)
        seq_tpl_map: Dict[Tuple[int, str, int], int] = {}
        seq_u_i1, seq_u_i2, seq_u_rt, seq_u_ft, seq_u_ce = [], [], [], [], []
        seq_tpl_ids = np.empty((n_seq_l,), dtype=np.int64)
        seq_q_act = []

        for idx_s, (sidx, qpid, naid, op, eg) in enumerate(seq_launch_items):
            self.seq_sidx.append(sidx)
            self.seq_q_pid.append(qpid)
            self.seq_q_net.append(naid)
            seq_q_act.append(float(net_act[naid]))
            gid = self.siz_gid[sidx]
            skey = (gid, op, seq_kmax)
            tpl = seq_cache.get(skey)
            if tpl is None:
                i1 = np.zeros((seq_kmax, 7), dtype=np.float32)
                i2 = np.zeros((seq_kmax, 7), dtype=np.float32)
                rtab = np.zeros((3, seq_kmax, 7, 7), dtype=np.float32)
                ftab = np.zeros((3, seq_kmax, 7, 7), dtype=np.float32)
                ce = np.zeros((seq_kmax,), dtype=np.float32)
                for k, cname in enumerate(eg.cells):
                    cm = pdk.get_cell(cname)
                    pout = cm.pins[op]
                    arc = pout.timing_arcs[0] if pout.timing_arcs else None
                    if arc is not None:
                        n1, n2 = min(7, len(arc.idx1_slew)), min(7, len(arc.idx2_cap))
                        i1[k, :n1] = arc.idx1_slew[:n1]
                        i2[k, :n2] = arc.idx2_cap[:n2]
                        rtab[0, k, :n1, :n2] = arc.cell_rise[:n1, :n2]
                        rtab[1, k, :n1, :n2] = arc.rise_trans[:n1, :n2]
                        ftab[0, k, :n1, :n2] = arc.cell_fall[:n1, :n2]
                        ftab[1, k, :n1, :n2] = arc.fall_trans[:n1, :n2]
                    ip = pout.internal_powers[0] if pout.internal_powers else None
                    if ip is not None:
                        n1, n2 = ip.rise_energy.shape
                        rtab[2, k, : min(7, n1), : min(7, n2)] = ip.rise_energy[:7, :7]
                        ftab[2, k, : min(7, n1), : min(7, n2)] = ip.fall_energy[:7, :7]
                    clk_p = cm.pins.get("CLK")
                    if clk_p and clk_p.internal_powers:
                        for cip in clk_p.internal_powers:
                            ce[k] += float(cip.rise_energy[0, 0]) + float(cip.fall_energy[0, 0])
                tpl = (i1, i2, rtab, ftab, ce)
                seq_cache[skey] = tpl
            tid = seq_tpl_map.get(skey)
            if tid is None:
                tid = len(seq_u_i1)
                seq_tpl_map[skey] = tid
                seq_u_i1.append(tpl[0])
                seq_u_i2.append(tpl[1])
                seq_u_rt.append(tpl[2])
                seq_u_ft.append(tpl[3])
                seq_u_ce.append(tpl[4])
            seq_tpl_ids[idx_s] = tid

        self.seq_sidx_t = torch.tensor(self.seq_sidx, dtype=torch.long, device=self.device)
        self.seq_q_pid_t = torch.tensor(self.seq_q_pid, dtype=torch.long, device=self.device)
        self.seq_q_net_t = torch.tensor(self.seq_q_net, dtype=torch.long, device=self.device)
        if self.seq_sidx:
            self.seq_tpl_id = torch.from_numpy(seq_tpl_ids).to(self.device)
            self.seq_u_idx1 = torch.from_numpy(np.stack(seq_u_i1, axis=0)).to(self.device)
            self.seq_u_idx2 = torch.from_numpy(np.stack(seq_u_i2, axis=0)).to(self.device)
            self.seq_u_rtab = torch.from_numpy(np.stack(seq_u_rt, axis=1)).to(self.device)
            self.seq_u_ftab = torch.from_numpy(np.stack(seq_u_ft, axis=1)).to(self.device)
            self.seq_u_clk_e = torch.from_numpy(np.stack(seq_u_ce, axis=0)).to(self.device)
            self.seq_q_act = torch.tensor(np.array(seq_q_act, dtype=np.float32), device=self.device)

        ep_seq_cache = pdk._sta_ep_seq_cache
        n_ep = len(seq_ep_items)
        self.ep_seq_sidx, self.ep_seq_pid = [], []
        ep_s_idx1 = np.empty((n_ep, seq_kmax, 7), dtype=np.float32)
        ep_s_rc = np.empty((n_ep, seq_kmax, 7), dtype=np.float32)
        ep_s_fc = np.empty((n_ep, seq_kmax, 7), dtype=np.float32)
        for idx_e, (sidx, pid, ip, eg) in enumerate(seq_ep_items):
            self.ep_seq_sidx.append(sidx)
            self.ep_seq_pid.append(pid)
            ekey = (self.siz_gid[sidx], ip, seq_kmax)
            tpl_e = ep_seq_cache.get(ekey)
            if tpl_e is None:
                i1 = np.zeros((seq_kmax, 7), dtype=np.float32)
                rc = np.zeros((seq_kmax, 7), dtype=np.float32)
                fc = np.zeros((seq_kmax, 7), dtype=np.float32)
                for k, cname in enumerate(eg.cells):
                    cm = pdk.get_cell(cname)
                    sa = cm.pins[ip].setup_arcs[0]
                    n1 = min(7, len(sa.idx1_data_slew))
                    i1[k, :n1] = sa.idx1_data_slew[:n1]
                    rc[k, :n1] = sa.rise_constraint[:n1, 0]
                    fc[k, :n1] = sa.fall_constraint[:n1, 0]
                tpl_e = (i1, rc, fc)
                ep_seq_cache[ekey] = tpl_e
            ep_s_idx1[idx_e], ep_s_rc[idx_e], ep_s_fc[idx_e] = tpl_e

        self.ep_seq_sidx_t = torch.tensor(self.ep_seq_sidx, dtype=torch.long, device=self.device)
        self.ep_seq_pid_t = torch.tensor(self.ep_seq_pid, dtype=torch.long, device=self.device)
        if self.ep_seq_sidx:
            self.ep_s_idx1 = torch.from_numpy(ep_s_idx1).to(self.device)
            self.ep_s_rc = torch.from_numpy(ep_s_rc).to(self.device)
            self.ep_s_fc = torch.from_numpy(ep_s_fc).to(self.device)

        self.pin_max_trans_t = torch.tensor(self.pin_max_trans_ps, dtype=torch.float32, device=self.device)

    def init_one_hot_weights(self) -> torch.Tensor:
        w = torch.zeros((self.num_sizable, self.max_k), dtype=torch.float32, device=self.device)
        w[torch.arange(self.num_sizable, device=self.device), self.siz_init_k_t] = 1.0
        return w

    def _prop_wires(self, spids, sdpids, snids, sr_kohm, pin_cap, net_load_cap, at_r, at_f, sl_r, sl_f):
        if spids.numel() == 0:
            return at_r, at_f, sl_r, sl_f
        wd = self.elmore_scale * sr_kohm * (0.5 * net_load_cap[snids] + 0.5 * pin_cap[spids])
        w_sl = self.slew_wire_coeff * wd
        s_sk_r = torch.sqrt(sl_r[sdpids] ** 2 + w_sl * w_sl + 1e-9)
        s_sk_f = torch.sqrt(sl_f[sdpids] ** 2 + w_sl * w_sl + 1e-9)
        at_r = at_r.index_copy(0, spids, at_r[sdpids] + wd)
        at_f = at_f.index_copy(0, spids, at_f[sdpids] + wd)
        sl_r = sl_r.index_copy(0, spids, s_sk_r)
        sl_f = sl_f.index_copy(0, spids, s_sk_f)
        return at_r, at_f, sl_r, sl_f

    def forward_eval(self, w: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Differentiable forward pass for soft simplex weights w: (N_siz, K_max)."""
        pin_cap = self.pin_fixed_cap_t.clone()
        if self.siz_sink_pids.numel() > 0:
            c_siz = (w[self.siz_sink_sidx] * self.siz_sink_cap_mat).sum(dim=-1)
            pin_cap = pin_cap.index_copy(0, self.siz_sink_pids, c_siz)

        net_sink_cap = torch.zeros((self.num_nets,), dtype=torch.float32, device=self.device)
        net_sink_cap.index_add_(0, self.sink_net_ids, pin_cap[self.sink_pids])
        net_load_cap = self.net_wire_cap_fF + net_sink_cap

        at_r = torch.full((self.num_pins,), -1e6, dtype=torch.float32, device=self.device)
        at_f = torch.full((self.num_pins,), -1e6, dtype=torch.float32, device=self.device)
        sl_r = torch.zeros((self.num_pins,), dtype=torch.float32, device=self.device)
        sl_f = torch.zeros((self.num_pins,), dtype=torch.float32, device=self.device)

        if self.pi_pids.numel() > 0:
            at_r = at_r.index_copy(0, self.pi_pids, self.pi_at_ps)
            at_f = at_f.index_copy(0, self.pi_pids, self.pi_at_ps)

        f_ghz = 1000.0 / self.clock_period_ps
        p_int_pW = torch.zeros((), dtype=torch.float32, device=self.device)

        if self.seq_sidx_t.numel() > 0:
            sk = self.seq_u_idx1.shape[1]
            w_seq = w[self.seq_sidx_t, :sk]
            c_seq = net_load_cap[self.seq_q_net_t].unsqueeze(-1).expand(-1, sk)
            zero_sl = torch.zeros_like(c_seq)
            r_vals = lookup_2d_multi_indexed(self.seq_u_idx1, self.seq_u_idx2, self.seq_u_rtab, self.seq_tpl_id, zero_sl, c_seq)
            f_vals = lookup_2d_multi_indexed(self.seq_u_idx1, self.seq_u_idx2, self.seq_u_ftab, self.seq_tpl_id, zero_sl, c_seq)

            at_r = at_r.index_copy(0, self.seq_q_pid_t, (w_seq * r_vals[0]).sum(dim=-1))
            at_f = at_f.index_copy(0, self.seq_q_pid_t, (w_seq * f_vals[0]).sum(dim=-1))
            sl_r = sl_r.index_copy(0, self.seq_q_pid_t, (w_seq * r_vals[1]).sum(dim=-1))
            sl_f = sl_f.index_copy(0, self.seq_q_pid_t, (w_seq * f_vals[1]).sum(dim=-1))

            e_q = 0.5 * (w_seq * (r_vals[2] + f_vals[2])).sum(dim=-1)
            e_clk = (w_seq * self.seq_u_clk_e[self.seq_tpl_id]).sum(dim=-1)
            p_int_pW = p_int_pW + ((e_q * self.seq_q_act + e_clk) * f_ghz * 1e6).sum()

        for lvl in range(self.num_levels):
            at_r, at_f, sl_r, sl_f = self._prop_wires(
                self.level_sink_pids[lvl], self.level_sink_drv_pids[lvl],
                self.level_sink_net_ids[lvl], self.level_sink_r[lvl],
                pin_cap, net_load_cap, at_r, at_f, sl_r, sl_f,
            )
            for b in self.level_buckets[lvl]:
                wb = w[b.inst_idx, : b.k_max]
                c_out = net_load_cap[b.out_net_idx].unsqueeze(-1).expand(-1, b.k_max)

                in_at_r, in_at_f = at_r[b.in_pin_idx], at_f[b.in_pin_idx]
                in_sl_r, in_sl_f = sl_r[b.in_pin_idx], sl_f[b.in_pin_idx]
                pos = (b.sense_code == 0)
                neg = (b.sense_code == 1)
                src_at_r = torch.where(pos, in_at_r, torch.where(neg, in_at_f, torch.maximum(in_at_r, in_at_f)))
                src_at_f = torch.where(pos, in_at_f, torch.where(neg, in_at_r, torch.maximum(in_at_r, in_at_f)))
                src_sl_r = torch.where(pos, in_sl_r, torch.where(neg, in_sl_f, torch.maximum(in_sl_r, in_sl_f)))
                src_sl_f = torch.where(pos, in_sl_f, torch.where(neg, in_sl_r, torch.maximum(in_sl_r, in_sl_f)))

                A = b.inst_idx.shape[0]
                def _eval_bucket_rf(wb_t, s_r, s_f, co_t, _b=b, _A=A):
                    sl_rf = torch.cat([s_r, s_f], dim=0).unsqueeze(-1).expand(-1, _b.k_max)
                    co_rf = torch.cat([co_t, co_t], dim=0)
                    rf_vals = lookup_2d_multi_indexed(_b.u_idx1_rf, _b.u_idx2_rf, _b.u_tables, _b.tpl_rf_id, sl_rf, co_rf)
                    r_v, f_v = rf_vals[:, :_A], rf_vals[:, _A:]
                    return (
                        (wb_t * r_v[0]).sum(dim=-1),
                        (wb_t * f_v[0]).sum(dim=-1),
                        (wb_t * r_v[1]).sum(dim=-1),
                        (wb_t * f_v[1]).sum(dim=-1),
                        0.5 * (wb_t * (r_v[2] + f_v[2])).sum(dim=-1),
                    )

                if self.num_sizable > 200_000 and w.requires_grad:
                    d_r, d_f, arc_sl_r, arc_sl_f, e_arc = torch.utils.checkpoint.checkpoint(
                        _eval_bucket_rf, wb, src_sl_r, src_sl_f, c_out, use_reentrant=False
                    )
                else:
                    d_r, d_f, arc_sl_r, arc_sl_f, e_arc = _eval_bucket_rf(wb, src_sl_r, src_sl_f, c_out)

                arc_at_r = src_at_r + d_r
                arc_at_f = src_at_f + d_f

                at_r = at_r.scatter_reduce(0, b.out_pin_idx, arc_at_r, reduce="amax", include_self=True)
                at_f = at_f.scatter_reduce(0, b.out_pin_idx, arc_at_f, reduce="amax", include_self=True)
                sl_r = sl_r.scatter_reduce(0, b.out_pin_idx, arc_sl_r, reduce="amax", include_self=True)
                sl_f = sl_f.scatter_reduce(0, b.out_pin_idx, arc_sl_f, reduce="amax", include_self=True)

                p_int_pW = p_int_pW + (e_arc * b.arc_act_weight * f_ghz * 1e6).sum()

        at_r, at_f, sl_r, sl_f = self._prop_wires(
            self.ep_sink_pids, self.ep_sink_drv_pids, self.ep_sink_net_ids, self.ep_sink_r,
            pin_cap, net_load_cap, at_r, at_f, sl_r, sl_f,
        )

        slacks_list = []
        if self.po_pids.numel() > 0:
            po_at = torch.maximum(at_r[self.po_pids], at_f[self.po_pids])
            slacks_list.append(self.po_rat_ps - po_at)
        if self.ep_seq_sidx_t.numel() > 0:
            sk_ep = self.ep_s_idx1.shape[1]
            w_ep = w[self.ep_seq_sidx_t, :sk_ep]
            d_sl_r = sl_r[self.ep_seq_pid_t].unsqueeze(-1).expand(-1, sk_ep)
            d_sl_f = sl_f[self.ep_seq_pid_t].unsqueeze(-1).expand(-1, sk_ep)
            i_r, u_r = _compute_idx_and_frac(self.ep_s_idx1, d_sl_r)
            i_f, u_f = _compute_idx_and_frac(self.ep_s_idx1, d_sl_f)
            t_set_r = (w_ep * ((1.0 - u_r) * torch.gather(self.ep_s_rc, -1, i_r.unsqueeze(-1)).squeeze(-1) + u_r * torch.gather(self.ep_s_rc, -1, i_r.unsqueeze(-1) + 1).squeeze(-1))).sum(dim=-1)
            t_set_f = (w_ep * ((1.0 - u_f) * torch.gather(self.ep_s_fc, -1, i_f.unsqueeze(-1)).squeeze(-1) + u_f * torch.gather(self.ep_s_fc, -1, i_f.unsqueeze(-1) + 1).squeeze(-1))).sum(dim=-1)
            slack_r = self.clock_period_ps - t_set_r - at_r[self.ep_seq_pid_t]
            slack_f = self.clock_period_ps - t_set_f - at_f[self.ep_seq_pid_t]
            slacks_list.append(torch.minimum(slack_r, slack_f))

        ep_slacks = torch.cat(slacks_list) if slacks_list else torch.zeros((1,), device=self.device)
        # Static valid-endpoint masking (no dynamic boolean indexing -> CUDA Graph safe!)
        valid_ep = ep_slacks < 5e5
        ep_slacks_safe = torch.where(valid_ep, ep_slacks, torch.zeros_like(ep_slacks))
        neg_slacks = F.relu(-ep_slacks_safe)
        tns_ps = -neg_slacks.sum()
        wns_ps = torch.where(valid_ep, ep_slacks, torch.full_like(ep_slacks, 1e9)).min()

        cap_over_fF = torch.zeros((self.num_nets,), dtype=torch.float32, device=self.device)
        if self.siz_drv_net_ids.numel() > 0:
            max_cap_n = (w[self.siz_drv_sidx] * self.siz_drv_maxcap_mat).sum(dim=-1)
            cap_v = F.relu(net_load_cap[self.siz_drv_net_ids] - max_cap_n)
            cap_over_fF = cap_over_fF.index_copy(0, self.siz_drv_net_ids, cap_v)
        cap_over_sum_pF = cap_over_fF.sum() / 1000.0

        pin_slew_max = torch.maximum(sl_r, sl_f)
        slew_over_ps = F.relu(pin_slew_max - self.pin_max_trans_t)
        slew_over_sum_ns = slew_over_ps.sum() / 1000.0

        p_sw_pW = (0.5 * net_load_cap * (self.vdd ** 2) * self.net_act * f_ghz * 1e6).sum()
        p_leak_pW = (w * self.siz_leak_mat).sum()
        p_dyn_pW = p_sw_pW + p_int_pW

        return {
            "wns_ns": wns_ps / 1000.0,
            "tns_ns": tns_ps / 1000.0,
            "ep_slacks_ps": ep_slacks_safe,
            "neg_slacks_ps": neg_slacks,
            "cap_over_pF": cap_over_sum_pF,
            "cap_viol_fF": cap_over_fF,
            "slew_over_ns": slew_over_sum_ns,
            "slew_viol_ps": slew_over_ps,
            "p_sw_mW": p_sw_pW / 1e9,
            "p_int_mW": p_int_pW / 1e9,
            "p_dyn_mW": p_dyn_pW / 1e9,
            "p_leak_mW": (p_leak_pW + self.fixed_leak_pW) / 1e9,
            "net_load_cap_fF": net_load_cap,
            "pin_slew_max_ps": pin_slew_max,
            "at_max_ps": torch.maximum(at_r, at_f),
        }

    @torch.no_grad()
    def forward_eval_discrete(self, k_idx: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Ultra-fast zero-expansion discrete STA + Power + ERC evaluation for integer choice k_idx: (N_siz,)."""
        pin_cap = self.pin_fixed_cap_t.clone()
        if self.siz_sink_pids.numel() > 0:
            c_siz = self.siz_sink_cap_mat[torch.arange(self.siz_sink_sidx.numel(), device=self.device), k_idx[self.siz_sink_sidx]]
            pin_cap = pin_cap.index_copy(0, self.siz_sink_pids, c_siz)

        net_sink_cap = torch.zeros((self.num_nets,), dtype=torch.float32, device=self.device)
        net_sink_cap.index_add_(0, self.sink_net_ids, pin_cap[self.sink_pids])
        net_load_cap = self.net_wire_cap_fF + net_sink_cap

        at_r = torch.full((self.num_pins,), -1e6, dtype=torch.float32, device=self.device)
        at_f = torch.full((self.num_pins,), -1e6, dtype=torch.float32, device=self.device)
        sl_r = torch.zeros((self.num_pins,), dtype=torch.float32, device=self.device)
        sl_f = torch.zeros((self.num_pins,), dtype=torch.float32, device=self.device)
        if self.pi_pids.numel() > 0:
            at_r.index_copy_(0, self.pi_pids, self.pi_at_ps)
            at_f.index_copy_(0, self.pi_pids, self.pi_at_ps)

        f_ghz = 1000.0 / self.clock_period_ps
        p_int_pW = torch.zeros((), dtype=torch.float32, device=self.device)

        if self.seq_sidx_t.numel() > 0:
            ks = k_idx[self.seq_sidx_t]
            c_seq = net_load_cap[self.seq_q_net_t]
            zero_sl = torch.zeros_like(c_seq)
            r_vals = lookup_2d_multi_indexed(self.seq_u_idx1, self.seq_u_idx2, self.seq_u_rtab, self.seq_tpl_id, zero_sl, c_seq, k_idx=ks)
            f_vals = lookup_2d_multi_indexed(self.seq_u_idx1, self.seq_u_idx2, self.seq_u_ftab, self.seq_tpl_id, zero_sl, c_seq, k_idx=ks)
            at_r.index_copy_(0, self.seq_q_pid_t, r_vals[0])
            at_f.index_copy_(0, self.seq_q_pid_t, f_vals[0])
            sl_r.index_copy_(0, self.seq_q_pid_t, r_vals[1])
            sl_f.index_copy_(0, self.seq_q_pid_t, f_vals[1])
            e_q = 0.5 * (r_vals[2] + f_vals[2])
            e_clk = self.seq_u_clk_e[self.seq_tpl_id, ks]
            p_int_pW = p_int_pW + ((e_q * self.seq_q_act + e_clk) * f_ghz * 1e6).sum()

        for lvl in range(self.num_levels):
            at_r, at_f, sl_r, sl_f = self._prop_wires(
                self.level_sink_pids[lvl], self.level_sink_drv_pids[lvl],
                self.level_sink_net_ids[lvl], self.level_sink_r[lvl],
                pin_cap, net_load_cap, at_r, at_f, sl_r, sl_f,
            )
            for b in self.level_buckets[lvl]:
                kb = k_idx[b.inst_idx]
                ar = torch.arange(kb.numel(), device=self.device)
                c_out = net_load_cap[b.out_net_idx]

                in_at_r, in_at_f = at_r[b.in_pin_idx], at_f[b.in_pin_idx]
                in_sl_r, in_sl_f = sl_r[b.in_pin_idx], sl_f[b.in_pin_idx]
                pos = (b.sense_code == 0)
                neg = (b.sense_code == 1)
                src_at_r = torch.where(pos, in_at_r, torch.where(neg, in_at_f, torch.maximum(in_at_r, in_at_f)))
                src_at_f = torch.where(pos, in_at_f, torch.where(neg, in_at_r, torch.maximum(in_at_r, in_at_f)))
                src_sl_r = torch.where(pos, in_sl_r, torch.where(neg, in_sl_f, torch.maximum(in_sl_r, in_sl_f)))
                src_sl_f = torch.where(pos, in_sl_f, torch.where(neg, in_sl_r, torch.maximum(in_sl_r, in_sl_f)))

                A = b.inst_idx.shape[0]
                kb2 = torch.cat([kb, kb], dim=0)
                rf_vals = lookup_2d_multi_indexed(
                    b.u_idx1_rf, b.u_idx2_rf, b.u_tables, b.tpl_rf_id,
                    torch.cat([src_sl_r, src_sl_f], dim=0), torch.cat([c_out, c_out], dim=0),
                    k_idx=kb2,
                )
                r_vals, f_vals = rf_vals[:, :A], rf_vals[:, A:]

                at_r.scatter_reduce_(0, b.out_pin_idx, src_at_r + r_vals[0], reduce="amax", include_self=True)
                at_f.scatter_reduce_(0, b.out_pin_idx, src_at_f + f_vals[0], reduce="amax", include_self=True)
                sl_r.scatter_reduce_(0, b.out_pin_idx, r_vals[1], reduce="amax", include_self=True)
                sl_f.scatter_reduce_(0, b.out_pin_idx, f_vals[1], reduce="amax", include_self=True)

                p_int_pW = p_int_pW + (0.5 * (r_vals[2] + f_vals[2]) * b.arc_act_weight * f_ghz * 1e6).sum()

        at_r, at_f, sl_r, sl_f = self._prop_wires(
            self.ep_sink_pids, self.ep_sink_drv_pids, self.ep_sink_net_ids, self.ep_sink_r,
            pin_cap, net_load_cap, at_r, at_f, sl_r, sl_f,
        )

        slacks_list = []
        if self.po_pids.numel() > 0:
            slacks_list.append(self.po_rat_ps - torch.maximum(at_r[self.po_pids], at_f[self.po_pids]))
        if self.ep_seq_sidx_t.numel() > 0:
            kep = k_idx[self.ep_seq_sidx_t]
            ar = torch.arange(kep.numel(), device=self.device)
            i1 = self.ep_s_idx1[ar, kep]
            rc_t = self.ep_s_rc[ar, kep]
            fc_t = self.ep_s_fc[ar, kep]
            i_r, u_r = _compute_idx_and_frac(i1, sl_r[self.ep_seq_pid_t])
            i_f, u_f = _compute_idx_and_frac(i1, sl_f[self.ep_seq_pid_t])
            t_set_r = (1.0 - u_r) * torch.gather(rc_t, -1, i_r.unsqueeze(-1)).squeeze(-1) + u_r * torch.gather(rc_t, -1, i_r.unsqueeze(-1) + 1).squeeze(-1)
            t_set_f = (1.0 - u_f) * torch.gather(fc_t, -1, i_f.unsqueeze(-1)).squeeze(-1) + u_f * torch.gather(fc_t, -1, i_f.unsqueeze(-1) + 1).squeeze(-1)
            slacks_list.append(torch.minimum(self.clock_period_ps - t_set_r - at_r[self.ep_seq_pid_t], self.clock_period_ps - t_set_f - at_f[self.ep_seq_pid_t]))

        ep_slacks = torch.cat(slacks_list) if slacks_list else torch.zeros((1,), device=self.device)
        valid_ep = ep_slacks < 5e5
        ep_slacks_safe = torch.where(valid_ep, ep_slacks, torch.zeros_like(ep_slacks))
        neg_slacks = F.relu(-ep_slacks_safe)
        tns_ps = -neg_slacks.sum()
        wns_ps = torch.where(valid_ep, ep_slacks, torch.full_like(ep_slacks, 1e9)).min()

        cap_over_fF = torch.zeros((self.num_nets,), dtype=torch.float32, device=self.device)
        if self.siz_drv_net_ids.numel() > 0:
            max_cap_n = self.siz_drv_maxcap_mat[torch.arange(self.siz_drv_sidx.numel(), device=self.device), k_idx[self.siz_drv_sidx]]
            cap_over_fF.index_copy_(0, self.siz_drv_net_ids, F.relu(net_load_cap[self.siz_drv_net_ids] - max_cap_n))

        pin_slew_max = torch.maximum(sl_r, sl_f)
        slew_over_ps = F.relu(pin_slew_max - self.pin_max_trans_t)
        p_sw_pW = (0.5 * net_load_cap * (self.vdd ** 2) * self.net_act * f_ghz * 1e6).sum()
        p_leak_pW = self.siz_leak_mat[torch.arange(self.num_sizable, device=self.device), k_idx].sum()

        return {
            "wns_ns": wns_ps / 1000.0,
            "tns_ns": tns_ps / 1000.0,
            "cap_over_pF": cap_over_fF.sum() / 1000.0,
            "cap_viol_fF": cap_over_fF,
            "slew_over_ns": slew_over_ps.sum() / 1000.0,
            "slew_viol_ps": slew_over_ps,
            "p_sw_mW": p_sw_pW / 1e9,
            "p_int_mW": p_int_pW / 1e9,
            "p_dyn_mW": (p_sw_pW + p_int_pW) / 1e9,
            "p_leak_mW": (p_leak_pW + self.fixed_leak_pW) / 1e9,
            "net_load_cap_fF": net_load_cap,
            "pin_slew_max_ps": pin_slew_max,
            "at_max_ps": torch.maximum(at_r, at_f),
        }

    @torch.no_grad()
    def compute_pin_slack_discrete(self, k_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact level-batched forward AT + backward RAT pass -> returns (inst_slack_ps, pin_slack_ps, net_load_cap_fF)."""
        pin_cap = self.pin_fixed_cap_t.clone()
        if self.siz_sink_pids.numel() > 0:
            c_siz = self.siz_sink_cap_mat[torch.arange(self.siz_sink_sidx.numel(), device=self.device), k_idx[self.siz_sink_sidx]]
            pin_cap = pin_cap.index_copy(0, self.siz_sink_pids, c_siz)

        net_sink_cap = torch.zeros((self.num_nets,), dtype=torch.float32, device=self.device)
        net_sink_cap.index_add_(0, self.sink_net_ids, pin_cap[self.sink_pids])
        net_load_cap = self.net_wire_cap_fF + net_sink_cap

        at_r = torch.full((self.num_pins,), -1e6, dtype=torch.float32, device=self.device)
        at_f = torch.full((self.num_pins,), -1e6, dtype=torch.float32, device=self.device)
        sl_r = torch.zeros((self.num_pins,), dtype=torch.float32, device=self.device)
        sl_f = torch.zeros((self.num_pins,), dtype=torch.float32, device=self.device)
        if self.pi_pids.numel() > 0:
            at_r.index_copy_(0, self.pi_pids, self.pi_at_ps)
            at_f.index_copy_(0, self.pi_pids, self.pi_at_ps)

        if self.seq_sidx_t.numel() > 0:
            ks = k_idx[self.seq_sidx_t]
            c_seq = net_load_cap[self.seq_q_net_t]
            zero_sl = torch.zeros_like(c_seq)
            r_vals = lookup_2d_multi_indexed(self.seq_u_idx1, self.seq_u_idx2, self.seq_u_rtab, self.seq_tpl_id, zero_sl, c_seq, k_idx=ks)
            f_vals = lookup_2d_multi_indexed(self.seq_u_idx1, self.seq_u_idx2, self.seq_u_ftab, self.seq_tpl_id, zero_sl, c_seq, k_idx=ks)
            at_r.index_copy_(0, self.seq_q_pid_t, r_vals[0])
            at_f.index_copy_(0, self.seq_q_pid_t, f_vals[0])
            sl_r.index_copy_(0, self.seq_q_pid_t, r_vals[1])
            sl_f.index_copy_(0, self.seq_q_pid_t, f_vals[1])

        lvl_wire_d: List[Optional[torch.Tensor]] = []
        lvl_arc_d: List[List[Tuple[torch.Tensor, torch.Tensor]]] = [[] for _ in range(self.num_levels)]

        for lvl in range(self.num_levels):
            spids = self.level_sink_pids[lvl]
            if spids.numel() > 0:
                sdpids = self.level_sink_drv_pids[lvl]
                snids = self.level_sink_net_ids[lvl]
                wd = self.elmore_scale * self.level_sink_r[lvl] * (0.5 * net_load_cap[snids] + 0.5 * pin_cap[spids])
                w_sl = self.slew_wire_coeff * wd
                at_r.index_copy_(0, spids, at_r[sdpids] + wd)
                at_f.index_copy_(0, spids, at_f[sdpids] + wd)
                sl_r.index_copy_(0, spids, torch.sqrt(sl_r[sdpids] ** 2 + w_sl * w_sl + 1e-9))
                sl_f.index_copy_(0, spids, torch.sqrt(sl_f[sdpids] ** 2 + w_sl * w_sl + 1e-9))
                lvl_wire_d.append(wd)
            else:
                lvl_wire_d.append(None)

            for b in self.level_buckets[lvl]:
                kb = k_idx[b.inst_idx]
                ar = torch.arange(kb.numel(), device=self.device)
                c_out = net_load_cap[b.out_net_idx]
                in_at_r, in_at_f = at_r[b.in_pin_idx], at_f[b.in_pin_idx]
                in_sl_r, in_sl_f = sl_r[b.in_pin_idx], sl_f[b.in_pin_idx]
                pos = (b.sense_code == 0)
                neg = (b.sense_code == 1)
                src_at_r = torch.where(pos, in_at_r, torch.where(neg, in_at_f, torch.maximum(in_at_r, in_at_f)))
                src_at_f = torch.where(pos, in_at_f, torch.where(neg, in_at_r, torch.maximum(in_at_r, in_at_f)))
                src_sl_r = torch.where(pos, in_sl_r, torch.where(neg, in_sl_f, torch.maximum(in_sl_r, in_sl_f)))
                src_sl_f = torch.where(pos, in_sl_f, torch.where(neg, in_sl_r, torch.maximum(in_sl_r, in_sl_f)))
                A = b.inst_idx.shape[0]
                kb2 = torch.cat([kb, kb], dim=0)
                rf_vals = lookup_2d_multi_indexed(
                    b.u_idx1_rf, b.u_idx2_rf, b.u_tables, b.tpl_rf_id,
                    torch.cat([src_sl_r, src_sl_f], dim=0), torch.cat([c_out, c_out], dim=0),
                    k_idx=kb2,
                )
                r_vals, f_vals = rf_vals[:, :A], rf_vals[:, A:]
                at_r.scatter_reduce_(0, b.out_pin_idx, src_at_r + r_vals[0], reduce="amax", include_self=True)
                at_f.scatter_reduce_(0, b.out_pin_idx, src_at_f + f_vals[0], reduce="amax", include_self=True)
                sl_r.scatter_reduce_(0, b.out_pin_idx, r_vals[1], reduce="amax", include_self=True)
                sl_f.scatter_reduce_(0, b.out_pin_idx, f_vals[1], reduce="amax", include_self=True)
                lvl_arc_d[lvl].append((r_vals[0], f_vals[0]))

        ep_wd = None
        if self.ep_sink_pids.numel() > 0:
            spids, sdpids, snids = self.ep_sink_pids, self.ep_sink_drv_pids, self.ep_sink_net_ids
            ep_wd = self.elmore_scale * self.ep_sink_r * (0.5 * net_load_cap[snids] + 0.5 * pin_cap[spids])
            w_sl = self.slew_wire_coeff * ep_wd
            at_r.index_copy_(0, spids, at_r[sdpids] + ep_wd)
            at_f.index_copy_(0, spids, at_f[sdpids] + ep_wd)
            sl_r.index_copy_(0, spids, torch.sqrt(sl_r[sdpids] ** 2 + w_sl * w_sl + 1e-9))
            sl_f.index_copy_(0, spids, torch.sqrt(sl_f[sdpids] ** 2 + w_sl * w_sl + 1e-9))

        # Backward RAT propagation
        rat_r = torch.full((self.num_pins,), 1e6, dtype=torch.float32, device=self.device)
        rat_f = torch.full((self.num_pins,), 1e6, dtype=torch.float32, device=self.device)
        if self.po_pids.numel() > 0:
            rat_r.scatter_reduce_(0, self.po_pids, self.po_rat_ps, reduce="amin", include_self=True)
            rat_f.scatter_reduce_(0, self.po_pids, self.po_rat_ps, reduce="amin", include_self=True)
        if self.ep_seq_sidx_t.numel() > 0:
            kep = k_idx[self.ep_seq_sidx_t]
            ar = torch.arange(kep.numel(), device=self.device)
            i1, rc_t, fc_t = self.ep_s_idx1[ar, kep], self.ep_s_rc[ar, kep], self.ep_s_fc[ar, kep]
            i_r, u_r = _compute_idx_and_frac(i1, sl_r[self.ep_seq_pid_t])
            i_f, u_f = _compute_idx_and_frac(i1, sl_f[self.ep_seq_pid_t])
            t_set_r = (1.0 - u_r) * torch.gather(rc_t, -1, i_r.unsqueeze(-1)).squeeze(-1) + u_r * torch.gather(rc_t, -1, i_r.unsqueeze(-1) + 1).squeeze(-1)
            t_set_f = (1.0 - u_f) * torch.gather(fc_t, -1, i_f.unsqueeze(-1)).squeeze(-1) + u_f * torch.gather(fc_t, -1, i_f.unsqueeze(-1) + 1).squeeze(-1)
            rat_r.scatter_reduce_(0, self.ep_seq_pid_t, self.clock_period_ps - t_set_r, reduce="amin", include_self=True)
            rat_f.scatter_reduce_(0, self.ep_seq_pid_t, self.clock_period_ps - t_set_f, reduce="amin", include_self=True)

        if ep_wd is not None:
            rat_r.scatter_reduce_(0, self.ep_sink_drv_pids, rat_r[self.ep_sink_pids] - ep_wd, reduce="amin", include_self=True)
            rat_f.scatter_reduce_(0, self.ep_sink_drv_pids, rat_f[self.ep_sink_pids] - ep_wd, reduce="amin", include_self=True)

        for lvl in range(self.num_levels - 1, -1, -1):
            for bi, b in enumerate(self.level_buckets[lvl]):
                d_r, d_f = lvl_arc_d[lvl][bi]
                out_rr, out_rf = rat_r[b.out_pin_idx], rat_f[b.out_pin_idx]
                pos = (b.sense_code == 0)
                neg = (b.sense_code == 1)
                c_rr = out_rr - d_r
                c_ff = out_rf - d_f
                c_rf = out_rf - d_f
                c_fr = out_rr - d_r
                req_r = torch.where(pos, c_rr, torch.where(neg, c_rf, torch.minimum(c_rr, c_rf)))
                req_f = torch.where(pos, c_ff, torch.where(neg, c_fr, torch.minimum(c_ff, c_fr)))
                rat_r.scatter_reduce_(0, b.in_pin_idx, req_r, reduce="amin", include_self=True)
                rat_f.scatter_reduce_(0, b.in_pin_idx, req_f, reduce="amin", include_self=True)

            wd = lvl_wire_d[lvl]
            if wd is not None:
                spids, sdpids = self.level_sink_pids[lvl], self.level_sink_drv_pids[lvl]
                rat_r.scatter_reduce_(0, sdpids, rat_r[spids] - wd, reduce="amin", include_self=True)
                rat_f.scatter_reduce_(0, sdpids, rat_f[spids] - wd, reduce="amin", include_self=True)

        pin_slack = torch.minimum(rat_r - at_r, rat_f - at_f)
        inst_slack = torch.full((self.num_sizable,), 1e6, dtype=torch.float32, device=self.device)
        for lvl in range(self.num_levels):
            for b in self.level_buckets[lvl]:
                inst_slack.scatter_reduce_(0, b.inst_idx, pin_slack[b.out_pin_idx], reduce="amin", include_self=True)
        if self.seq_sidx_t.numel() > 0:
            inst_slack.scatter_reduce_(0, self.seq_sidx_t, pin_slack[self.seq_q_pid_t], reduce="amin", include_self=True)
        if self.ep_seq_sidx_t.numel() > 0:
            inst_slack.scatter_reduce_(0, self.ep_seq_sidx_t, pin_slack[self.ep_seq_pid_t], reduce="amin", include_self=True)

        return inst_slack, pin_slack, net_load_cap
