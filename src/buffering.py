#!/usr/bin/env python3
"""Spatial Steiner/K-Means Buffer Tree Synthesis & Critical-Net Sink Isolation for ISPD26 ASAP7."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from design_io import Component, DesignData, NetConn


def _parse_verilog_assign_nets(design: DesignData) -> Set[str]:
    """Identify nets referenced by `assign` statements so we never split or rename them."""
    import re
    txt = design.v_path.read_text()
    assign_nets = set()
    for m in re.finditer(r"^\s*assign\s+[^=]+=\s*([^;]+);", txt, re.M):
        tok = m.group(1).strip()
        if tok.startswith("\\"):
            tok = tok[1:].strip()
        assign_nets.add(tok)
    return assign_nets


def _spatial_split(
    pts: List[Tuple[str, str, int, int, float]],
    num_clusters: int,
) -> List[List[Tuple[str, str, int, int, float]]]:
    """Deterministic recursive longest-axis spatial partition of sinks into `num_clusters` balanced groups."""
    if num_clusters <= 1 or len(pts) <= 1:
        return [pts]
    if num_clusters >= len(pts):
        return [[p] for p in pts]

    xs = [p[2] for p in pts]
    ys = [p[3] for p in pts]
    span_x = max(xs) - min(xs)
    span_y = max(ys) - min(ys)
    axis = 2 if span_x >= span_y else 3
    sorted_pts = sorted(pts, key=lambda p: (p[axis], p[5 - axis], p[0], p[1]))

    # Balanced split by count (and cap) into two halves, recurse
    left_k = num_clusters // 2
    right_k = num_clusters - left_k
    split_idx = max(1, min(len(sorted_pts) - 1, round(len(sorted_pts) * left_k / num_clusters)))
    return _spatial_split(sorted_pts[:split_idx], left_k) + _spatial_split(sorted_pts[split_idx:], right_k)


def _clamp_away_from_macros(x: int, y: int, design: DesignData, macro_boxes: List[Tuple[int, int, int, int]]) -> Tuple[int, int]:
    x0, y0, x1, y1 = design.diearea
    pad = 540
    cx = max(x0 + pad, min(x1 - pad, x))
    cy = max(y0 + pad, min(y1 - pad, y))
    for mx0, my0, mx1, my1 in macro_boxes:
        if mx0 <= cx <= mx1 and my0 <= cy <= my1:
            # Push to nearest edge of macro box
            opts = [
                (abs(cx - mx0), mx0 - 270, cy),
                (abs(mx1 - cx), mx1 + 270, cy),
                (abs(cy - my0), cx, my0 - 270),
                (abs(my1 - cy), cx, my1 + 270),
            ]
            _, cx, cy = min(opts, key=lambda t: t[0])
            cx = max(x0 + pad, min(x1 - pad, cx))
            cy = max(y0 + pad, min(y1 - pad, cy))
    return int(cx), int(cy)


def insert_erc_buffer_trees(
    design: DesignData,
    pdk,
    max_fanout: int = 14,
    leaf_cap_limit_fF: float = 48.0,
    max_wire_span_um: float = 33.0,
    buf_master: str = "BUFx2_ASAP7_75t_R",
) -> Tuple[List[str], List[Tuple[str, str, str, str]], Dict[Tuple[str, str], str]]:
    """Insert spatial buffer trees for high-cap, high-fanout, or long-wire nets.

    Preserves all original net names (never renames existing nets or detaches PIN ports).
    Returns (new_wires, new_buffers, pin_net_overrides).
    """
    # Honor SDC set_max_fanout when present (e.g., ariane_v2 enforces max_fanout=10).
    if design.max_fanout is not None and design.max_fanout > 0:
        max_fanout = min(max_fanout, int(design.max_fanout))
    # Scale repeater wire span smoothly with target clock period (unchanged for <=450ps designs;
    # prevents excessive 2-pin repeater bloat on large-die >=900ps SoCs, and lifts the trigger on
    # million-gate SoCs so legal short wires do not inflate global-routing congestion while
    # capacitance-driven buffering (`tot_cap > drv_cap_thresh`) still protects all high-load nets).
    span_scaled = max(max_wire_span_um, max_wire_span_um * (float(design.clock_period_ps) / 450.0))
    if len(design.components) > 300_000:
        max_wire_span_um = min(260.0, max(240.0, span_scaled * 2.0))
    else:
        max_wire_span_um = min(75.0, span_scaled)
    clk_ports = set(design.clock_ports)
    clk_nets = {design.ports[cp].net_name for cp in clk_ports if cp in design.ports}
    assign_nets = _parse_verilog_assign_nets(design)
    dbu_per_um = float(design.units_dbu_per_um)

    # Collect macro & hard blockage boxes
    macro_boxes = list(design.hard_blockages)
    for c in design.components:
        cm = pdk.get_cell(c.master)
        if cm.is_macro:
            macro_boxes.append((c.x, c.y, c.x + cm.width_dbu, c.y + cm.height_dbu))

    # Build pin location & capacitance helpers
    def _pin_xy_cap(inst_tok: str, pin_tok: str) -> Tuple[int, int, float]:
        if inst_tok == "PIN":
            po = design.ports[pin_tok]
            return po.x, po.y, 0.0
        ci = design.comp_by_name[inst_tok]
        co = design.components[ci]
        cm = pdk.get_cell(co.master)
        pinfo = cm.pins.get(pin_tok)
        return (
            co.x + cm.width_dbu // 2,
            co.y + cm.height_dbu // 2,
            pinfo.cap_fF if pinfo else 0.0,
        )

    buf_cm = pdk.get_cell(buf_master)
    buf_in_cap = buf_cm.pins["A"].cap_fF
    buf_max_cap = buf_cm.pins["Y"].max_cap_fF

    new_wires: List[str] = []
    new_buffers: List[Tuple[str, str, str, str]] = []
    pin_net_overrides: Dict[Tuple[str, str], str] = {}

    buf_counter = 0
    net_counter = 0
    used_comp_names = set(design.comp_by_name.keys())
    used_net_names = set(design.net_by_name.keys())

    def _next_buf_name() -> str:
        nonlocal buf_counter
        while True:
            nm = f"ds_buf_{buf_counter}"
            buf_counter += 1
            if nm not in used_comp_names:
                used_comp_names.add(nm)
                return nm

    def _next_net_name() -> str:
        nonlocal net_counter
        while True:
            nm = f"ds_net_{net_counter}"
            net_counter += 1
            if nm not in used_net_names:
                used_net_names.add(nm)
                return nm

    def _add_net(name: str, conns: List[Tuple[str, str]], drv: Tuple[str, str], sks: List[Tuple[str, str]]):
        nidx = len(design.nets)
        design.nets.append(NetConn(idx=nidx, name=name, conns=conns, driver=drv, sinks=sks))
        design.net_by_name[name] = nidx

    def _add_buf_comp(name: str, master: str, x: int, y: int) -> Component:
        cidx = len(design.components)
        c = Component(idx=cidx, name=name, master=master, x=x, y=y, orient="N", fixed=False, is_new_buf=True)
        design.components.append(c)
        design.comp_by_name[name] = cidx
        return c

    orig_nets_snapshot = list(design.nets)
    for net in orig_nets_snapshot:
        if net.name in clk_nets or net.name in assign_nets:
            continue
        if net.driver is None or not net.sinks:
            continue
        drv_inst, drv_pin = net.driver

        # Check driver max possible cap across equiv group
        drv_max_cap = 1e9
        if drv_inst != "PIN":
            dco = design.components[design.comp_by_name[drv_inst]]
            dcm = pdk.get_cell(dco.master)
            if dcm.is_tie:
                continue
            if dcm.equiv_gid >= 0:
                eg = pdk.equiv_groups[dcm.equiv_gid]
                drv_max_cap = max(pdk.get_cell(cn).pins[drv_pin].max_cap_fF for cn in eg.cells)
            else:
                drv_max_cap = dcm.pins[drv_pin].max_cap_fF

        dx, dy, _ = _pin_xy_cap(drv_inst, drv_pin)

        # Separate PIN sinks (keep directly on original net!) vs cell sinks (eligible for buffering)
        pin_sinks = []
        cell_sinks = []
        for sk_inst, sk_pin in net.sinks:
            sx, sy, scap = _pin_xy_cap(sk_inst, sk_pin)
            if sk_inst == "PIN":
                pin_sinks.append((sk_inst, sk_pin, sx, sy, scap))
            else:
                cell_sinks.append((sk_inst, sk_pin, sx, sy, scap))

        if not cell_sinks:
            continue

        all_xs = [dx] + [s[2] for s in cell_sinks] + [s[2] for s in pin_sinks]
        all_ys = [dy] + [s[3] for s in cell_sinks] + [s[3] for s in pin_sinks]
        hpwl_um = ((max(all_xs) - min(all_xs)) + (max(all_ys) - min(all_ys))) / dbu_per_um
        k_fan = len(net.sinks)
        alpha = 1.0 if k_fan <= 3 else (1.0 + 0.08 * math.sqrt(k_fan - 1))
        wire_cap = pdk.wire_c_fF_per_um * alpha * hpwl_um
        sink_cap_sum = sum(s[4] for s in cell_sinks)
        tot_cap = wire_cap + sink_cap_sum

        drv_cap_thresh = min(leaf_cap_limit_fF, 0.72 * drv_max_cap)
        needs_tree = (len(cell_sinks) + len(pin_sinks) > max_fanout) or (tot_cap > drv_cap_thresh) or (hpwl_um > max_wire_span_um)
        if not needs_tree:
            continue

        # Handle long 2-pin / low-fanout wire repeater chain vs spatial fanout tree
        def _build_subtree(
            cur_net: NetConn,
            cur_dx: int,
            cur_dy: int,
            sinks_sub: List[Tuple[str, str, int, int, float]],
            keep_pin_sinks: List,
            depth: int = 0,
        ):
            if depth >= 6 or not sinks_sub:
                return
            # Base check: can cur_net drive sinks_sub directly?
            xs_s = [cur_dx] + [s[2] for s in sinks_sub] + [s[2] for s in keep_pin_sinks]
            ys_s = [cur_dy] + [s[3] for s in sinks_sub] + [s[3] for s in keep_pin_sinks]
            sub_hpwl = ((max(xs_s) - min(xs_s)) + (max(ys_s) - min(ys_s))) / dbu_per_um
            sub_k = len(sinks_sub) + len(keep_pin_sinks)
            sub_alpha = 1.0 if sub_k <= 3 else (1.0 + 0.08 * math.sqrt(sub_k - 1))
            sub_wcap = pdk.wire_c_fF_per_um * sub_alpha * sub_hpwl
            sub_scap = sum(s[4] for s in sinks_sub)
            sub_tot = sub_wcap + sub_scap

            # Effective limit at this level: drv_cap_thresh for root, leaf_cap_limit_fF for internal buffers
            is_root = (cur_net.name == net.name)
            cap_lim = drv_cap_thresh if is_root else min(leaf_cap_limit_fF, 0.75 * buf_max_cap)

            if sub_k <= max_fanout and sub_tot <= cap_lim and sub_hpwl <= max_wire_span_um:
                return  # Nothing more needed on this branch

            sinks_only_hpwl = (
                (max(s[2] for s in sinks_sub) - min(s[2] for s in sinks_sub))
                + (max(s[3] for s in sinks_sub) - min(s[3] for s in sinks_sub))
            ) / dbu_per_um

            # Isolate weak/very-long high-fanout root drivers with a single proximal trunk buffer
            # so weak root flip-flops never drive wide-span global-routed fanout branches directly.
            max_child_clusters = max(1, max_fanout - len(keep_pin_sinks))
            use_root_isolator = (
                is_root
                and sub_k > max_fanout
                and (drv_max_cap < 0.90 * buf_max_cap or sub_hpwl > 1.3 * max_wire_span_um or max_child_clusters < 2)
            )
            use_inline_repeater = use_root_isolator or (len(sinks_sub) == 1) or (max_child_clusters < 2) or (
                len(sinks_sub) <= 3
                and sinks_only_hpwl <= 0.5 * max_wire_span_um
                and sub_tot <= min(leaf_cap_limit_fF, 0.75 * buf_max_cap)
            )
            if use_inline_repeater:
                avg_sx = int(round(sum(s[2] for s in sinks_sub) / len(sinks_sub)))
                avg_sy = int(round(sum(s[3] for s in sinks_sub) / len(sinks_sub)))
                if use_root_isolator or (is_root and sub_hpwl <= max_wire_span_um):
                    # Place root isolation buffer close to weak driver (<= 8um away)
                    span_dbu = abs(avg_sx - cur_dx) + abs(avg_sy - cur_dy)
                    max_step_dbu = int(8.0 * dbu_per_um)
                    scale = min(0.20, max_step_dbu / max(1, span_dbu))
                    cand_x = int(round(cur_dx + scale * (avg_sx - cur_dx)))
                    cand_y = int(round(cur_dy + scale * (avg_sy - cur_dy)))
                else:
                    cand_x = (cur_dx + avg_sx) // 2
                    cand_y = (cur_dy + avg_sy) // 2
                bx, by = _clamp_away_from_macros(cand_x, cand_y, design, macro_boxes)

                nxs = [bx] + [s[2] for s in sinks_sub]
                nys = [by] + [s[3] for s in sinks_sub]
                next_hpwl = ((max(nxs) - min(nxs)) + (max(nys) - min(nys))) / dbu_per_um
                if (not is_root) and next_hpwl >= 0.90 * sub_hpwl:
                    return  # Clamping prevented progress; stop cleanly

                bname = _next_buf_name()
                nname = _next_net_name()
                _add_buf_comp(bname, buf_master, bx, by)
                new_wires.append(nname)
                new_buffers.append((bname, buf_master, cur_net.name, nname))

                new_sinks_list = [(s[0], s[1]) for s in sinks_sub]
                child_net_conns = [(bname, "Y")] + new_sinks_list
                _add_net(nname, child_net_conns, (bname, "Y"), new_sinks_list)
                for s_inst, s_pin, *_ in sinks_sub:
                    pin_net_overrides[(s_inst, s_pin)] = nname

                cur_net.sinks = [(p[0], p[1]) for p in keep_pin_sinks] + [(bname, "A")]
                cur_net.conns = [cur_net.driver] + cur_net.sinks
                child_net = design.nets[design.net_by_name[nname]]
                _build_subtree(child_net, bx, by, sinks_sub, [], depth + 1)
                return

            # Spatial clustering split (len(sinks_sub) >= 2 guaranteed)
            n_by_fan = math.ceil(len(sinks_sub) / max_fanout)
            n_by_cap = math.ceil(sub_tot / max(10.0, leaf_cap_limit_fF * 0.85))
            n_by_span = math.ceil(sinks_only_hpwl / max(5.0, max_wire_span_um * 0.85))
            num_clusters = max(2, min(max_child_clusters, len(sinks_sub), max(n_by_fan, n_by_cap, n_by_span)))
            clusters = _spatial_split(sinks_sub, num_clusters)

            new_root_sinks = [(p[0], p[1]) for p in keep_pin_sinks]
            max_branch_dbu = int(0.75 * max_wire_span_um * dbu_per_um)
            for cl in clusters:
                cx = int(round(sum(s[2] for s in cl) / len(cl)))
                cy = int(round(sum(s[3] for s in cl) / len(cl)))
                # Place buffer toward cluster centroid, bounded by max_branch_dbu from parent so parent wire span stays tight
                vx, vy = cx - cur_dx, cy - cur_dy
                vspan = abs(vx) + abs(vy)
                step_t = min(0.75, max_branch_dbu / max(1, vspan))
                bx = int(round(cur_dx + step_t * vx))
                by = int(round(cur_dy + step_t * vy))
                bx, by = _clamp_away_from_macros(bx, by, design, macro_boxes)

                bname = _next_buf_name()
                nname = _next_net_name()
                _add_buf_comp(bname, buf_master, bx, by)
                new_wires.append(nname)
                new_buffers.append((bname, buf_master, cur_net.name, nname))

                cl_sinks = [(s[0], s[1]) for s in cl]
                child_conns = [(bname, "Y")] + cl_sinks
                _add_net(nname, child_conns, (bname, "Y"), cl_sinks)
                for s_inst, s_pin, *_ in cl:
                    pin_net_overrides[(s_inst, s_pin)] = nname

                new_root_sinks.append((bname, "A"))
                child_net = design.nets[design.net_by_name[nname]]
                _build_subtree(child_net, bx, by, cl, [], depth + 1)

            cur_net.sinks = new_root_sinks
            cur_net.conns = [cur_net.driver] + cur_net.sinks

        _build_subtree(net, dx, dy, cell_sinks, pin_sinks)

    return new_wires, new_buffers, pin_net_overrides
