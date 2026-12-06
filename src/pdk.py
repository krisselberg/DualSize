#!/usr/bin/env python3
"""ASAP7 Liberty + LEF + Equivalence Cell Library Parser with caching.

Normalizes all physical quantities to:
  time: ps
  capacitance: fF
  power (leakage): pW
  internal energy: fJ (1 fF * 1 V^2 = 1 fJ; Liberty ASAP7 power_template values are in fJ/transition? Let's verify vs OpenSTA!)
  distance: um (and dbu = 1000 * um)
"""

from __future__ import annotations

import csv
import glob
import os
import pickle
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np


def _strip_comments(text: str) -> str:
    return re.sub(r"/\*.*?\*/", "", text, flags=re.S)


def _parse_num_list(s: str) -> List[float]:
    return [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)]


def _parse_table_block(block_body: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse index_1, index_2 (optional), values inside a Liberty LUT block."""
    m1 = re.search(r'index_1\s*\(\s*"([^"]+)"\s*\)', block_body)
    m2 = re.search(r'index_2\s*\(\s*"([^"]+)"\s*\)', block_body)
    mv = re.search(r"values\s*\((.*?)\)\s*;?", block_body, flags=re.S)
    if mv is None:
        # scalar
        idx1 = np.array([0.0], dtype=np.float32)
        idx2 = np.array([0.0], dtype=np.float32)
        vals = np.array([[0.0]], dtype=np.float32)
        return idx1, idx2, vals
    idx1 = np.array(_parse_num_list(m1.group(1)), dtype=np.float32) if m1 else np.array([0.0], dtype=np.float32)
    idx2 = np.array(_parse_num_list(m2.group(1)), dtype=np.float32) if m2 else np.array([0.0], dtype=np.float32)
    row_strs = re.findall(r'"([^"]+)"', mv.group(1))
    rows = [_parse_num_list(r) for r in row_strs]
    vals = np.array(rows, dtype=np.float32)
    if vals.ndim == 1:
        vals = vals.reshape(len(idx1), max(1, len(idx2)))
    return idx1, idx2, vals


_BRACE_RE = re.compile(r'[{}"]')


def _find_matching_brace(text: str, open_idx: int) -> int:
    depth = 0
    in_str = False
    for m in _BRACE_RE.finditer(text, open_idx):
        ch = m.group(0)
        if ch == '"':
            in_str = not in_str
        elif not in_str:
            if ch == "{":
                depth += 1
            else:
                depth -= 1
                if depth == 0:
                    return m.start()
    raise ValueError(f"Unmatched brace starting at {open_idx}")


def _iter_named_blocks(text: str, keyword: str):
    """Yield (header_arg, body_str, end_idx) for `keyword (arg) { body }`."""
    pat = re.compile(rf"\b{keyword}\s*\(([^)]*)\)\s*\{{")
    pos = 0
    while True:
        m = pat.search(text, pos)
        if not m:
            break
        open_idx = m.end() - 1
        close_idx = _find_matching_brace(text, open_idx)
        yield m.group(1).strip().strip('"'), text[open_idx + 1 : close_idx], close_idx + 1
        pos = close_idx + 1


@dataclass
class TimingArcData:
    related_pin: str
    timing_type: str
    timing_sense: str
    idx1_slew: np.ndarray  # (7,) ps
    idx2_cap: np.ndarray   # (7,) fF
    cell_rise: np.ndarray  # (7,7) ps
    cell_fall: np.ndarray  # (7,7) ps
    rise_trans: np.ndarray # (7,7) ps
    fall_trans: np.ndarray # (7,7) ps


@dataclass
class SetupArcData:
    related_pin: str
    timing_type: str
    idx1_data_slew: np.ndarray
    idx2_clk_slew: np.ndarray
    rise_constraint: np.ndarray
    fall_constraint: np.ndarray


@dataclass
class InternalPowerData:
    related_pin: Optional[str]
    idx1_slew: np.ndarray
    idx2_cap: np.ndarray
    rise_energy: np.ndarray  # summed over pg_pins, averaged over when
    fall_energy: np.ndarray


@dataclass
class PinData:
    name: str
    direction: str
    cap_fF: float = 0.0
    rise_cap_fF: float = 0.0
    fall_cap_fF: float = 0.0
    max_cap_fF: float = 1e9
    max_trans_ps: float = 320.0
    func_expr: str = ""
    timing_arcs: List[TimingArcData] = field(default_factory=list)
    setup_arcs: List[SetupArcData] = field(default_factory=list)
    internal_powers: List[InternalPowerData] = field(default_factory=list)


@dataclass
class CellMaster:
    name: str
    area_um2: float = 0.0
    width_um: float = 0.0
    height_um: float = 0.0
    width_dbu: int = 0
    height_dbu: int = 0
    site: str = ""
    macro_class: str = "CORE"
    leakage_pW: float = 0.0
    equiv_gid: int = -1
    is_seq: bool = False
    is_macro: bool = False
    is_buf: bool = False
    is_inv: bool = False
    is_tie: bool = False
    is_physical: bool = False
    vt: str = "NONE"  # R, L, SL, NONE
    pins: Dict[str, PinData] = field(default_factory=dict)
    bus_ranges: Dict[str, Tuple[int, int]] = field(default_factory=dict)


@dataclass
class EquivGroup:
    gid: int
    cells: List[str]
    is_buf: bool
    is_inv: bool
    is_seq: bool
    is_macro: bool
    input_pins: List[str]
    output_pins: List[str]


class ASAP7PDK:
    def __init__(
        self,
        cells: Dict[str, CellMaster],
        equiv_groups: List[EquivGroup],
        site_width_dbu: int = 54,
        row_height_dbu: int = 270,
        wire_r_kohm_per_um: float = 3.23151e-2,
        wire_c_fF_per_um: float = 1.73323e-1,
    ):
        self.cells = cells
        self.equiv_groups = equiv_groups
        self.site_width_dbu = site_width_dbu
        self.row_height_dbu = row_height_dbu
        self.wire_r_kohm_per_um = wire_r_kohm_per_um
        self.wire_c_fF_per_um = wire_c_fF_per_um

    def get_cell(self, name: str) -> CellMaster:
        if name not in self.cells:
            raise KeyError(f"Unknown ASAP7 cell master (fail-closed): {name}")
        return self.cells[name]

    @classmethod
    def load_or_build(
        cls,
        platform_dir: str | Path,
        equiv_csv: str | Path,
        cache_path: Optional[str | Path] = None,
        force_rebuild: bool = False,
    ) -> "ASAP7PDK":
        if cache_path and Path(cache_path).exists() and not force_rebuild:
            with open(cache_path, "rb") as f:
                return pickle.load(f)
        pdk = cls.build(platform_dir=platform_dir, equiv_csv=equiv_csv)
        if cache_path:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            with open(cache_path, "wb") as f:
                pickle.dump(pdk, f)
        return pdk

    @classmethod
    def build(cls, platform_dir: str | Path, equiv_csv: str | Path) -> "ASAP7PDK":
        platform_dir = Path(platform_dir)
        equiv_csv = Path(equiv_csv)
        if not platform_dir.exists() or not equiv_csv.exists():
            raise FileNotFoundError(f"Missing PDK paths: {platform_dir}, {equiv_csv}")

        # 1. Load equivalence list
        raw_groups: List[List[str]] = []
        cell_to_gid: Dict[str, int] = {}
        buf_set, inv_set = set(), set()
        with equiv_csv.open("r") as f:
            for gid, line in enumerate(f):
                items = [c.strip() for c in line.strip().split(",") if c.strip()]
                if not items:
                    continue
                raw_groups.append(items)
                for c in items:
                    cell_to_gid[c] = gid
                if "BUFx2_ASAP7_75t_L" in items:
                    buf_set = set(items)
                if "INVx1_ASAP7_75t_L" in items:
                    inv_set = set(items)

        # 2. Parse LEF files
        lef_info: Dict[str, Dict] = {}
        site_w_um, site_h_um = 0.054, 0.27
        for lef_path in sorted(glob.glob(str(platform_dir / "lef" / "*.lef"))):
            txt = Path(lef_path).read_text(errors="ignore")
            m_site = re.search(r"SITE\s+asap7sc7p5t.*?SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", txt, flags=re.S)
            if m_site:
                site_w_um = float(m_site.group(1))
                site_h_um = float(m_site.group(2))
            for m in re.finditer(r"^\s*MACRO\s+(\S+)\s*\n(.*?)^\s*END\s+\1\b", txt, flags=re.M | re.S):
                cname = m.group(1)
                body = m.group(2)
                msize = re.search(r"\bSIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)", body)
                msite = re.search(r"\bSITE\s+(\S+)", body)
                mcls = re.search(r"\bCLASS\s+(\S+)", body)
                w = float(msize.group(1)) if msize else 0.0
                h = float(msize.group(2)) if msize else 0.0
                lef_info[cname] = {
                    "w": w,
                    "h": h,
                    "site": msite.group(1) if msite else "",
                    "class": mcls.group(1) if mcls else "CORE",
                }

        # 3. Parse setRC.tcl
        wire_r = 3.23151e-2
        wire_c = 1.73323e-1
        rc_path = platform_dir / "util" / "setRC.tcl"
        if rc_path.exists():
            rc_txt = rc_path.read_text()
            m_rc = re.search(r"set_wire_rc\s+-signal\s+-resistance\s+([0-9.eE+-]+)\s+-capacitance\s+([0-9.eE+-]+)", rc_txt)
            if m_rc:
                wire_r = float(m_rc.group(1))
                wire_c = float(m_rc.group(2))

        # 4. Parse all Liberty files
        cells: Dict[str, CellMaster] = {}
        for lib_path in sorted(glob.glob(str(platform_dir / "lib" / "*.lib"))):
            txt = _strip_comments(Path(lib_path).read_text(errors="ignore"))
            # Units
            t_mult = 1000.0 if re.search(r'time_unit\s*:\s*"?1ns"?', txt) else 1.0  # to ps
            c_mult = 1000.0 if re.search(r"capacitive_load_unit\s*\(\s*1\s*,\s*pf\s*\)", txt, re.I) else 1.0  # to fF
            p_mult = 1e6 if re.search(r'leakage_power_unit\s*:\s*"?1uW"?', txt) else (
                1e3 if re.search(r'leakage_power_unit\s*:\s*"?1nW"?', txt) else 1.0
            )  # to pW
            m_dmt = re.search(r"default_max_transition\s*:\s*([0-9.eE+-]+)", txt)
            def_max_trans = (float(m_dmt.group(1)) * t_mult) if m_dmt else 320.0

            # Parse library-level bus type definitions: type (NAME) { bit_from : F; bit_to : T; }
            bus_types: Dict[str, Tuple[int, int]] = {}
            for tname, tbody, _ in _iter_named_blocks(txt, "type"):
                m_bf = re.search(r"\bbit_from\s*:\s*(\d+)", tbody)
                m_bt = re.search(r"\bbit_to\s*:\s*(\d+)", tbody)
                if m_bf and m_bt:
                    bus_types[tname] = (int(m_bf.group(1)), int(m_bt.group(1)))

            def _parse_pin_block(pname: str, pbody: str) -> PinData:
                mdir = re.search(r"\bdirection\s*:\s*(\w+)", pbody)
                pdir = mdir.group(1) if mdir else "input"
                mcap = re.search(r"\bcapacitance\s*:\s*([0-9.eE+-]+)", pbody)
                mrcap = re.search(r"\brise_capacitance\s*:\s*([0-9.eE+-]+)", pbody)
                mfcap = re.search(r"\bfall_capacitance\s*:\s*([0-9.eE+-]+)", pbody)
                mmaxc = re.search(r"\bmax_capacitance\s*:\s*([0-9.eE+-]+)", pbody)
                mmaxt = re.search(r"\bmax_transition\s*:\s*([0-9.eE+-]+)", pbody)
                mfn = re.search(r'\bfunction\s*:\s*"([^"]+)"', pbody)
                cap = float(mcap.group(1)) * c_mult if mcap else 0.0
                rcap = float(mrcap.group(1)) * c_mult if mrcap else cap
                fcap = float(mfcap.group(1)) * c_mult if mfcap else cap
                max_cap = float(mmaxc.group(1)) * c_mult if mmaxc else 1e9
                max_trans = float(mmaxt.group(1)) * t_mult if mmaxt else def_max_trans

                pin_obj = PinData(
                    name=pname,
                    direction=pdir,
                    cap_fF=cap,
                    rise_cap_fF=rcap,
                    fall_cap_fF=fcap,
                    max_cap_fF=max_cap,
                    max_trans_ps=max_trans,
                    func_expr=mfn.group(1).strip() if mfn else "",
                )

                # Timing arcs (group by (related_pin, timing_type) -> max envelope over when)
                comb_groups: Dict[Tuple[str, str], List[TimingArcData]] = {}
                setup_groups: Dict[Tuple[str, str], List[SetupArcData]] = {}
                for _, tbody, _ in _iter_named_blocks(pbody, "timing"):
                    mrp = re.search(r'\brelated_pin\s*:\s*"?([^";\s]+)"?', tbody)
                    if not mrp:
                        continue
                    rpin = mrp.group(1)
                    mtt = re.search(r"\btiming_type\s*:\s*(\S+?)\s*;", tbody)
                    ttype = mtt.group(1) if mtt else "combinational"
                    mts = re.search(r"\btiming_sense\s*:\s*(\S+?)\s*;", tbody)
                    tsense = mts.group(1) if mts else "non_unate"

                    if ttype.startswith("setup"):
                        rc_b = list(_iter_named_blocks(tbody, "rise_constraint"))
                        fc_b = list(_iter_named_blocks(tbody, "fall_constraint"))
                        if rc_b or fc_b:
                            i1, i2, rc_v = _parse_table_block(rc_b[0][1]) if rc_b else (np.array([0.0]), np.array([0.0]), np.zeros((1, 1)))
                            _, _, fc_v = _parse_table_block(fc_b[0][1]) if fc_b else (i1, i2, np.zeros_like(rc_v))
                            setup_groups.setdefault((rpin, ttype), []).append(
                                SetupArcData(rpin, ttype, i1 * t_mult, i2 * t_mult, rc_v * t_mult, fc_v * t_mult)
                            )
                    elif ttype in ("combinational", "rising_edge", "falling_edge"):
                        cr_b = list(_iter_named_blocks(tbody, "cell_rise"))
                        cf_b = list(_iter_named_blocks(tbody, "cell_fall"))
                        rt_b = list(_iter_named_blocks(tbody, "rise_transition"))
                        ft_b = list(_iter_named_blocks(tbody, "fall_transition"))
                        if not (cr_b or cf_b):
                            continue
                        ref_b = cr_b[0][1] if cr_b else cf_b[0][1]
                        i1, i2, _ = _parse_table_block(ref_b)
                        target_shape = (len(i1), len(i2))

                        def _fit_2d(tbl_blocks):
                            if not tbl_blocks:
                                return np.zeros(target_shape, dtype=np.float32)
                            _, _, arr = _parse_table_block(tbl_blocks[0][1])
                            if arr.shape == target_shape:
                                return arr
                            if arr.size == target_shape[1]:
                                return np.broadcast_to(arr.reshape(1, target_shape[1]), target_shape).copy()
                            if arr.size == target_shape[0]:
                                return np.broadcast_to(arr.reshape(target_shape[0], 1), target_shape).copy()
                            return np.full(target_shape, float(np.mean(arr)), dtype=np.float32)

                        cr_v = _fit_2d(cr_b)
                        cf_v = _fit_2d(cf_b)
                        rt_v = _fit_2d(rt_b)
                        ft_v = _fit_2d(ft_b)
                        comb_groups.setdefault((rpin, ttype), []).append(
                            TimingArcData(rpin, ttype, tsense, i1 * t_mult, i2 * c_mult, cr_v * t_mult, cf_v * t_mult, rt_v * t_mult, ft_v * t_mult)
                        )

                for (rpin, ttype), lst in comb_groups.items():
                    base = lst[0]
                    if len(lst) > 1:
                        cr = np.maximum.reduce([x.cell_rise for x in lst])
                        cf = np.maximum.reduce([x.cell_fall for x in lst])
                        rt = np.maximum.reduce([x.rise_trans for x in lst])
                        ft = np.maximum.reduce([x.fall_trans for x in lst])
                        senses = {x.timing_sense for x in lst}
                        tsense = lst[0].timing_sense if len(senses) == 1 else "non_unate"
                        base = TimingArcData(rpin, ttype, tsense, base.idx1_slew, base.idx2_cap, cr, cf, rt, ft)
                    pin_obj.timing_arcs.append(base)

                for (rpin, ttype), lst in setup_groups.items():
                    base = lst[0]
                    if len(lst) > 1:
                        rc = np.maximum.reduce([x.rise_constraint for x in lst])
                        fc = np.maximum.reduce([x.fall_constraint for x in lst])
                        base = SetupArcData(rpin, ttype, base.idx1_data_slew, base.idx2_clk_slew, rc, fc)
                    pin_obj.setup_arcs.append(base)

                # Internal power blocks: group by (related_pin, related_pg_pin) -> avg over when, then sum over pg_pin
                ip_by_rpin_pg: Dict[Tuple[Optional[str], str], List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
                for _, ipbody, _ in _iter_named_blocks(pbody, "internal_power"):
                    mrp = re.search(r'\brelated_pin\s*:\s*"?([^";\s]+)"?', ipbody)
                    rpin = mrp.group(1) if mrp else None
                    mpg = re.search(r"\brelated_pg_pin\s*:\s*(\S+?)\s*;", ipbody)
                    pg = mpg.group(1) if mpg else "NONE"
                    rp_b = list(_iter_named_blocks(ipbody, "rise_power"))
                    fp_b = list(_iter_named_blocks(ipbody, "fall_power"))
                    if not (rp_b or fp_b):
                        continue
                    ref_b = rp_b[0][1] if rp_b else fp_b[0][1]
                    i1, i2, _ = _parse_table_block(ref_b)
                    rp_v = _parse_table_block(rp_b[0][1])[2] if rp_b else np.zeros((len(i1), len(i2)), dtype=np.float32)
                    fp_v = _parse_table_block(fp_b[0][1])[2] if fp_b else np.zeros((len(i1), len(i2)), dtype=np.float32)
                    ip_by_rpin_pg.setdefault((rpin, pg), []).append((i1 * t_mult, i2 * c_mult, rp_v, fp_v))

                rpins_seen = sorted({k[0] for k in ip_by_rpin_pg.keys()}, key=lambda x: "" if x is None else x)
                for rpin in rpins_seen:
                    pg_keys = [k for k in ip_by_rpin_pg.keys() if k[0] == rpin]
                    ref_i1, ref_i2 = ip_by_rpin_pg[pg_keys[0]][0][0], ip_by_rpin_pg[pg_keys[0]][0][1]
                    sum_r = np.zeros_like(ip_by_rpin_pg[pg_keys[0]][0][2])
                    sum_f = np.zeros_like(ip_by_rpin_pg[pg_keys[0]][0][3])
                    for k in pg_keys:
                        lst = ip_by_rpin_pg[k]
                        avg_r = np.mean([x[2] for x in lst if x[2].shape == sum_r.shape], axis=0) if any(x[2].shape == sum_r.shape for x in lst) else 0.0
                        avg_f = np.mean([x[3] for x in lst if x[3].shape == sum_f.shape], axis=0) if any(x[3].shape == sum_f.shape for x in lst) else 0.0
                        sum_r = sum_r + avg_r
                        sum_f = sum_f + avg_f
                    pin_obj.internal_powers.append(InternalPowerData(rpin, ref_i1, ref_i2, sum_r.astype(np.float32), sum_f.astype(np.float32)))

                return pin_obj

            for cname, cbody, _ in _iter_named_blocks(txt, "cell"):
                m_area = re.search(r"\barea\s*:\s*([0-9.eE+-]+)", cbody)
                area = float(m_area.group(1)) if m_area else 0.0
                is_seq_cell = (
                    "ff (" in cbody or "ff(" in cbody
                    or "latch (" in cbody or "latch(" in cbody
                    or "memory (" in cbody or "memory(" in cbody
                )

                # Leakage power: prefer unconditional non-zero VDD or average conditional VDD blocks
                uncond_leak = []
                cond_leak = []
                for _, lbody, _ in _iter_named_blocks(cbody, "leakage_power"):
                    mv = re.search(r"\bvalue\s*:\s*([0-9.eE+-]+)", lbody)
                    if not mv:
                        continue
                    val = float(mv.group(1)) * p_mult
                    mpg = re.search(r"\brelated_pg_pin\s*:\s*(\S+?)\s*;", lbody)
                    if mpg and mpg.group(1) == "VSS":
                        continue
                    if "when" in lbody:
                        cond_leak.append(val)
                    else:
                        uncond_leak.append(val)
                if uncond_leak:
                    leak_pW = float(np.mean(uncond_leak))
                elif cond_leak:
                    leak_pW = float(np.mean(cond_leak))
                else:
                    m_cl = re.search(r"\bcell_leakage_power\s*:\s*([0-9.eE+-]+)", cbody)
                    leak_pW = float(m_cl.group(1)) * p_mult if m_cl else 0.0

                li = lef_info.get(cname, {})
                vt = "SL" if cname.endswith("_SL") else ("L" if cname.endswith("_L") else ("R" if cname.endswith("_R") else "NONE"))
                is_macro = (li.get("class", "CORE") == "BLOCK") or cname.startswith("sram_") or cname.startswith("fakeram_")
                cm = CellMaster(
                    name=cname,
                    area_um2=area,
                    width_um=li.get("w", 0.0),
                    height_um=li.get("h", 0.0),
                    width_dbu=int(round(li.get("w", 0.0) * 1000)),
                    height_dbu=int(round(li.get("h", 0.0) * 1000)),
                    site=li.get("site", ""),
                    macro_class=li.get("class", "CORE"),
                    leakage_pW=leak_pW,
                    equiv_gid=cell_to_gid.get(cname, -1),
                    is_seq=is_seq_cell,
                    is_macro=is_macro,
                    is_buf=(cname in buf_set),
                    is_inv=(cname in inv_set),
                    is_tie=("TIEHI" in cname or "TIELO" in cname),
                    vt=vt,
                )

                # Parse scalar pin(...) blocks
                for pname, pbody, _ in _iter_named_blocks(cbody, "pin"):
                    cm.pins[pname] = _parse_pin_block(pname, pbody)

                # Parse bus(...) blocks (SRAM / macro bit-vectors)
                for bname, bbody, _ in _iter_named_blocks(cbody, "bus"):
                    m_bt = re.search(r"\bbus_type\s*:\s*(\S+?)\s*;", bbody)
                    b_range = bus_types.get(m_bt.group(1)) if m_bt else None
                    if b_range is None:
                        continue
                    bf, bt = b_range
                    cm.bus_ranges[bname] = (bf, bt)
                    tmpl_pin = _parse_pin_block(bname, bbody)
                    step = -1 if bf >= bt else 1
                    for bit in range(bf, bt + step, step):
                        bit_name = f"{bname}[{bit}]"
                        cm.pins[bit_name] = replace(tmpl_pin, name=bit_name)

                cells[cname] = cm

        # 4b. Add LEF-only physical cells (TAPCELL, FILLER, etc.) so fail-closed lookup accepts physical cells
        for cname, li in lef_info.items():
            if cname not in cells:
                cells[cname] = CellMaster(
                    name=cname,
                    area_um2=li["w"] * li["h"],
                    width_um=li["w"],
                    height_um=li["h"],
                    width_dbu=int(round(li["w"] * 1000)),
                    height_dbu=int(round(li["h"] * 1000)),
                    site=li["site"],
                    macro_class=li["class"],
                    leakage_pW=0.0,
                    equiv_gid=-1,
                    is_macro=(li["class"] == "BLOCK"),
                    is_physical=True,
                )

        # 5. Build EquivGroup objects and fail-closed pin-compatibility check
        equiv_groups: List[EquivGroup] = []
        for gid, names in enumerate(raw_groups):
            first = cells.get(names[0])
            if first is None:
                raise KeyError(f"Missing cell from Liberty (fail-closed): {names[0]}")
            in_pins = sorted([p.name for p in first.pins.values() if p.direction == "input"])
            out_pins = sorted([p.name for p in first.pins.values() if p.direction == "output"])
            for nm in names[1:]:
                c = cells.get(nm)
                if c is None:
                    raise KeyError(f"Missing cell from Liberty (fail-closed): {nm}")
                c_in = sorted([p.name for p in c.pins.values() if p.direction == "input"])
                c_out = sorted([p.name for p in c.pins.values() if p.direction == "output"])
                if c_in != in_pins or c_out != out_pins:
                    raise ValueError(f"Pin mismatch in equiv group {gid}: {names[0]} ({in_pins},{out_pins}) vs {nm} ({c_in},{c_out})")
            equiv_groups.append(
                EquivGroup(
                    gid=gid,
                    cells=names,
                    is_buf=first.is_buf,
                    is_inv=first.is_inv,
                    is_seq=first.is_seq,
                    is_macro=first.is_macro,
                    input_pins=in_pins,
                    output_pins=out_pins,
                )
            )

        return cls(
            cells=cells,
            equiv_groups=equiv_groups,
            site_width_dbu=int(round(site_w_um * 1000)),
            row_height_dbu=int(round(site_h_um * 1000)),
            wire_r_kohm_per_um=wire_r,
            wire_c_fF_per_um=wire_c,
        )


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from pdk import ASAP7PDK as _ASAP7PDK
    base = Path(__file__).resolve().parent.parent
    pdk = _ASAP7PDK.load_or_build(
        base / "ISPD26-Contest/Platform/ASAP7",
        base / "ISPD26-Contest/equiv_check/asap7_equivalent_cell_list.csv",
        base / "cache/asap7_pdk.pkl",
        force_rebuild=True,
    )
    print(f"Built ASAP7PDK: {len(pdk.cells)} cells, {len(pdk.equiv_groups)} equiv groups, site=({pdk.site_width_dbu},{pdk.row_height_dbu}) dbu")
    for k in ["BUFx2_ASAP7_75t_R", "BUFx2_ASAP7_75t_L", "BUFx2_ASAP7_75t_SL", "DFFHQNx1_ASAP7_75t_R", "AND2x2_ASAP7_75t_R"]:
        c = pdk.get_cell(k)
        print(f"  {k}: w={c.width_dbu}, leak={c.leakage_pW:.1f}pW, pins={list(c.pins.keys())}, is_seq={c.is_seq}")
