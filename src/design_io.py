#!/usr/bin/env python3
"""DEF, Verilog, and SDC parser, writer, and row-site placement legalizer for ISPD26 ASAP7."""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np


_LEGALIZER_LIB = None
_LEGALIZER_LOAD_TRIED = False


def _load_legalizer_lib():
    """Auto-compile and load C++17 `src/legalizer_ext.cpp` via ctypes (falls back cleanly to Python)."""
    global _LEGALIZER_LIB, _LEGALIZER_LOAD_TRIED
    if _LEGALIZER_LOAD_TRIED:
        return _LEGALIZER_LIB
    _LEGALIZER_LOAD_TRIED = True
    src_cpp = Path(__file__).resolve().parent / "legalizer_ext.cpp"
    if not src_cpp.exists():
        return None
    import platform as _plat
    so_path = Path(__file__).resolve().parent / f"liblegalizer_{_plat.system().lower()}_{_plat.machine().lower()}.so"
    need_build = (not so_path.exists()) or (src_cpp.stat().st_mtime > so_path.stat().st_mtime)
    if need_build:
        cxx = shutil.which("g++") or shutil.which("clang++")
        if cxx is None:
            return None
        tmp_so = so_path.with_suffix(f".tmp.{os.getpid()}.so")
        res = subprocess.run(
            [cxx, "-O3", "-std=c++17", "-shared", "-fPIC", str(src_cpp), "-o", str(tmp_so)],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0 or not tmp_so.exists():
            if tmp_so.exists():
                tmp_so.unlink()
            return None
        os.replace(tmp_so, so_path)
    try:
        lib = ctypes.CDLL(str(so_path))
        i64p = ctypes.POINTER(ctypes.c_int64)
        i32p = ctypes.POINTER(ctypes.c_int32)
        i8p = ctypes.POINTER(ctypes.c_int8)
        lib.legalize_c.argtypes = [
            ctypes.c_int32,  # num_rows
            i64p,            # row_y
            i64p,            # row_orig_x
            ctypes.c_int64,  # site_w
            i32p, i64p, i64p,  # free_offsets, free_a, free_b
            i32p, i64p, i64p,  # soft_offsets, soft_a, soft_b
            ctypes.c_int32,  # num_cells
            i64p, i64p, i64p,  # cell_w, cell_tx, cell_ty
            i8p, i8p,          # cell_is_rep, cell_is_new
            i64p, i32p,        # out_x, out_row_idx
        ]
        lib.legalize_c.restype = ctypes.c_int
        _LEGALIZER_LIB = lib
    except Exception:
        _LEGALIZER_LIB = None
    return _LEGALIZER_LIB


def _unescape_v_ident(tok: str) -> str:
    tok = tok.strip()
    if tok.startswith("\\"):
        return tok[1:].strip()
    return tok


def _def_unescape(name: str) -> str:
    return name.replace("\\[", "[").replace("\\]", "]")


def _escape_v_ident(def_name: str) -> str:
    """Convert a DEF component/net name to exact Verilog scalar or bus-bit syntax."""
    m = re.match(r"^(.*[^\\])\[(\d+)\]$", def_name)
    if m:
        base, idx = m.groups()
        if re.match(r"^[A-Za-z_][A-Za-z0-9_$]*$", base):
            return f"{base}[{idx}]"
        return f"\\{_def_unescape(base)} [{idx}]"
    vname = _def_unescape(def_name)
    if re.match(r"^[A-Za-z_][A-Za-z0-9_$]*$", vname):
        return vname
    return f"\\{vname} "


@dataclass
class DefRow:
    name: str
    site: str
    orig_x: int
    orig_y: int
    orient: str
    num_x: int
    step_x: int

    @property
    def x_end(self) -> int:
        return self.orig_x + self.num_x * self.step_x


@dataclass
class Component:
    idx: int
    name: str
    master: str
    x: int
    y: int
    orient: str
    fixed: bool = False
    source: str = ""
    is_new_buf: bool = False


@dataclass
class PortPin:
    name: str
    net_name: str
    direction: str  # INPUT, OUTPUT, INOUT
    x: int
    y: int


@dataclass
class NetConn:
    idx: int
    name: str
    # First entry is driver if found, rest are sinks, or ordered list of (inst_or_PIN, pin_or_port)
    conns: List[Tuple[str, str]]
    driver: Optional[Tuple[str, str]] = None
    sinks: List[Tuple[str, str]] = field(default_factory=list)
    use: str = "SIGNAL"


@dataclass
class DesignData:
    design_name: str
    units_dbu_per_um: int
    diearea: Tuple[int, int, int, int]
    rows: List[DefRow]
    soft_blockages: List[Tuple[int, int, int, int]]
    hard_blockages: List[Tuple[int, int, int, int]]
    components: List[Component]
    comp_by_name: Dict[str, int]
    ports: Dict[str, PortPin]
    nets: List[NetConn]
    net_by_name: Dict[str, int]
    clock_period_ps: float
    clock_ports: List[str]
    input_delays_ps: Dict[str, float]
    output_delays_ps: Dict[str, float]
    # Raw DEF sections for lossless round-trip
    def_prefix: str
    def_middle: str  # Between END COMPONENTS and NETS
    def_suffix: str  # From END DESIGN onward
    # Raw Verilog header/assigns/footer
    v_path: Path
    def_path: Path
    sdc_path: Path
    max_fanout: Optional[int] = None


def parse_sdc(sdc_path: Path) -> Tuple[float, List[str], Dict[str, float], Dict[str, float], Optional[int]]:
    txt = sdc_path.read_text()
    clk_period: Optional[float] = None
    clk_ports: List[str] = []
    for m in re.finditer(r"create_clock\b([^\n;]+)", txt):
        line = m.group(1)
        mp = re.search(r"-period\s+([0-9.eE+-]+)", line)
        if mp:
            p_val = float(mp.group(1))
            if p_val > 0:
                clk_period = p_val if clk_period is None else min(clk_period, p_val)
        mports = re.search(r"\[get_ports\s+\{([^}]+)\}\]", line)
        if mports:
            clk_ports.extend(mports.group(1).split())
    if clk_period is None:
        clk_period = 1000.0
    in_delays: Dict[str, float] = {}
    out_delays: Dict[str, float] = {}
    for m in re.finditer(r"set_input_delay\b[^\n]*?\s([0-9.eE+-]+)\s+[^\n]*\[get_ports\s+\{([^}]+)\}\]", txt):
        d = float(m.group(1))
        for p in m.group(2).split():
            in_delays[p] = max(in_delays.get(p, 0.0), d)
    for m in re.finditer(r"set_output_delay\b[^\n]*?\s([0-9.eE+-]+)\s+[^\n]*\[get_ports\s+\{([^}]+)\}\]", txt):
        d = float(m.group(1))
        for p in m.group(2).split():
            out_delays[p] = max(out_delays.get(p, 0.0), d)
    max_fanout: Optional[int] = None
    for m in re.finditer(r"set_max_fanout\s+([0-9.eE+-]+)", txt):
        fv = int(float(m.group(1)))
        if fv > 0:
            max_fanout = fv if max_fanout is None else min(max_fanout, fv)
    return clk_period, clk_ports, in_delays, out_delays, max_fanout


def load_design(def_path: str | Path, v_path: str | Path, sdc_path: str | Path, pdk) -> DesignData:
    def_path, v_path, sdc_path = Path(def_path), Path(v_path), Path(sdc_path)
    for p in (def_path, v_path, sdc_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing input file (fail-closed): {p}")

    txt = def_path.read_text()
    m_des = re.search(r"^DESIGN\s+(\S+)\s*;", txt, re.M)
    design_name = m_des.group(1) if m_des else "design"
    m_u = re.search(r"^UNITS\s+DISTANCE\s+MICRONS\s+(\d+)\s*;", txt, re.M)
    units = int(m_u.group(1)) if m_u else 1000
    m_die = re.search(r"^DIEAREA\s+\(\s*(-?\d+)\s+(-?\d+)\s*\)\s+\(\s*(-?\d+)\s+(-?\d+)\s*\)\s*;", txt, re.M)
    diearea = tuple(int(m_die.group(i)) for i in range(1, 5)) if m_die else (0, 0, 0, 0)

    rows: List[DefRow] = []
    for m in re.finditer(
        r"^ROW\s+(\S+)\s+(\S+)\s+(-?\d+)\s+(-?\d+)\s+(\S+)\s+DO\s+(\d+)\s+BY\s+\d+\s+STEP\s+(\d+)\s+\d+\s*;",
        txt,
        re.M,
    ):
        rows.append(
            DefRow(
                name=m.group(1),
                site=m.group(2),
                orig_x=int(m.group(3)),
                orig_y=int(m.group(4)),
                orient=m.group(5),
                num_x=int(m.group(6)),
                step_x=int(m.group(7)),
            )
        )

    # Locate COMPONENTS and NETS spans
    m_comp = re.search(r"^COMPONENTS\s+\d+\s*;(.*?)^END COMPONENTS\b", txt, re.M | re.S)
    m_nets = re.search(r"^NETS\s+\d+\s*;(.*?)^END NETS\b", txt, re.M | re.S)
    if m_comp is None or m_nets is None:
        raise ValueError(f"Invalid DEF missing COMPONENTS or NETS: {def_path}")

    def_prefix = txt[: m_comp.start()]
    def_middle = txt[m_comp.end() : m_nets.start()]
    def_suffix = txt[m_nets.end() :]

    # Parse BLOCKAGES in def_middle
    soft_blockages: List[Tuple[int, int, int, int]] = []
    hard_blockages: List[Tuple[int, int, int, int]] = []
    m_blk = re.search(r"^BLOCKAGES\s+\d+\s*;(.*?)^END BLOCKAGES\b", def_middle, re.M | re.S)
    if m_blk:
        for stmt in m_blk.group(1).split(";"):
            stmt = stmt.strip()
            if not stmt or "PLACEMENT" not in stmt:
                continue
            is_soft = "+ SOFT" in stmt
            for rm in re.finditer(r"\(\s*(-?\d+)\s+(-?\d+)\s*\)\s+\(\s*(-?\d+)\s+(-?\d+)\s*\)", stmt):
                rect = (int(rm.group(1)), int(rm.group(2)), int(rm.group(3)), int(rm.group(4)))
                if is_soft:
                    soft_blockages.append(rect)
                else:
                    hard_blockages.append(rect)

    # Parse PINS in def_middle
    ports: Dict[str, PortPin] = {}
    m_pins = re.search(r"^PINS\s+\d+\s*;(.*?)^END PINS\b", def_middle, re.M | re.S)
    if m_pins:
        for stmt in m_pins.group(1).split(";"):
            stmt = stmt.strip()
            if not stmt:
                continue
            mn = re.match(r"-\s+(\S+)\s+\+\s+NET\s+(\S+)\s+\+\s+DIRECTION\s+(\S+)", stmt)
            mp = re.search(r"\+\s+(?:PLACED|FIXED)\s+\(\s*(-?\d+)\s+(-?\d+)\s*\)", stmt)
            if mn:
                pname = mn.group(1)
                ports[pname] = PortPin(
                    name=pname,
                    net_name=mn.group(2),
                    direction=mn.group(3),
                    x=int(mp.group(1)) if mp else 0,
                    y=int(mp.group(2)) if mp else 0,
                )

    # Parse COMPONENTS
    components: List[Component] = []
    comp_by_name: Dict[str, int] = {}
    comp_re = re.compile(
        r"-\s+(\S+)\s+(\S+)(.*?)\+\s+(PLACED|FIXED)\s+\(\s*(-?\d+)\s+(-?\d+)\s*\)\s+(\S+)",
        re.S,
    )
    for stmt in m_comp.group(1).split(";"):
        stmt = stmt.strip()
        if not stmt:
            continue
        mc = comp_re.match(stmt)
        if not mc:
            raise ValueError(f"Unparsed COMPONENT statement: {stmt[:120]}")
        name, master, mid, status, xs, ys, orient = mc.groups()
        msrc = re.search(r"\+\s+SOURCE\s+(\S+)", mid)
        idx = len(components)
        components.append(
            Component(
                idx=idx,
                name=name,
                master=master,
                x=int(xs),
                y=int(ys),
                orient=orient,
                fixed=(status == "FIXED"),
                source=msrc.group(1) if msrc else "",
            )
        )
        comp_by_name[name] = idx

    # Parse NETS
    nets: List[NetConn] = []
    net_by_name: Dict[str, int] = {}
    conn_re = re.compile(r"\(\s*(\S+)\s+(\S+)\s*\)")
    for stmt in m_nets.group(1).split(";"):
        stmt = stmt.strip()
        if not stmt:
            continue
        mn = re.match(r"-\s+(\S+)(.*)", stmt, re.S)
        if not mn:
            continue
        nname = mn.group(1)
        muse = re.search(r"\+\s+USE\s+(\S+)", mn.group(2))
        nuse = muse.group(1) if muse else "SIGNAL"
        body = mn.group(2).split("+")[0]  # before + USE SIGNAL
        conns = conn_re.findall(body)
        driver = None
        sinks: List[Tuple[str, str]] = []
        for inst_tok, pin_tok in conns:
            if inst_tok == "PIN":
                pobj = ports.get(pin_tok)
                if pobj and pobj.direction == "INPUT":
                    if driver is None:
                        driver = ("PIN", pin_tok)
                    else:
                        sinks.append(("PIN", pin_tok))
                else:
                    sinks.append(("PIN", pin_tok))
            else:
                ci = comp_by_name.get(inst_tok)
                if ci is not None:
                    cm = pdk.get_cell(components[ci].master)
                    pinfo = cm.pins.get(pin_tok)
                    if pinfo and pinfo.direction in ("output", "inout"):
                        if driver is None:
                            driver = (inst_tok, pin_tok)
                        else:
                            sinks.append((inst_tok, pin_tok))
                    else:
                        sinks.append((inst_tok, pin_tok))
                else:
                    sinks.append((inst_tok, pin_tok))
        nidx = len(nets)
        nets.append(NetConn(idx=nidx, name=nname, conns=conns, driver=driver, sinks=sinks, use=nuse))
        net_by_name[nname] = nidx

    clk_period, clk_ports, in_delays, out_delays, max_fanout = parse_sdc(sdc_path)

    return DesignData(
        design_name=design_name,
        units_dbu_per_um=units,
        diearea=diearea,
        rows=rows,
        soft_blockages=soft_blockages,
        hard_blockages=hard_blockages,
        components=components,
        comp_by_name=comp_by_name,
        ports=ports,
        nets=nets,
        net_by_name=net_by_name,
        clock_period_ps=clk_period,
        clock_ports=clk_ports,
        input_delays_ps=in_delays,
        output_delays_ps=out_delays,
        def_prefix=def_prefix,
        def_middle=def_middle,
        def_suffix=def_suffix,
        v_path=v_path,
        def_path=def_path,
        sdc_path=sdc_path,
        max_fanout=max_fanout,
    )


def write_def_and_v(
    design: DesignData,
    out_def: str | Path,
    out_v: str | Path,
    new_wires: Optional[List[str]] = None,
    new_buffers: Optional[List[Tuple[str, str, str, str]]] = None,
    pin_net_overrides: Optional[Dict[Tuple[str, str], str]] = None,
):
    """Write updated DEF and Verilog files consistently.

    new_buffers: list of (buf_inst_name, buf_master, in_net_name, out_net_name)
    pin_net_overrides: {(inst_name, pin_name): new_net_name} (and ("PIN", port_name): new_net_name if any)
    """
    out_def, out_v = Path(out_def), Path(out_v)
    out_def.parent.mkdir(parents=True, exist_ok=True)
    out_v.parent.mkdir(parents=True, exist_ok=True)
    new_wires = new_wires or []
    new_buffers = new_buffers or []
    pin_net_overrides = pin_net_overrides or {}

    # 1. Write DEF
    comp_lines = [f"COMPONENTS {len(design.components)} ;"]
    for c in design.components:
        src_part = f" + SOURCE {c.source}" if c.source else ""
        st_part = "FIXED" if c.fixed else "PLACED"
        comp_lines.append(f"    - {c.name} {c.master}{src_part} + {st_part} ( {c.x} {c.y} ) {c.orient} ;")
    comp_lines.append("END COMPONENTS")

    net_lines = [f"NETS {len(design.nets)} ;"]
    for net in design.nets:
        conns_str = " ".join(f"( {a} {b} )" for a, b in net.conns)
        net_lines.append(f"    - {net.name} {conns_str} + USE {net.use} ;")
    net_lines.append("END NETS")

    out_def.write_text(
        design.def_prefix + "\n".join(comp_lines) + design.def_middle + "\n".join(net_lines) + design.def_suffix
    )

    # 2. Write Verilog by updating cell masters, rewiring overridden pins, and adding new wires/buffers
    v_txt = design.v_path.read_text()
    m_end = re.search(r"^\s*endmodule\b", v_txt, re.M)
    if not m_end:
        raise ValueError(f"Missing endmodule in {design.v_path}")

    # Insert new wire declarations right after the last existing `wire ...;` (or `output`/`input`)
    wire_decls = "".join(f" wire {_escape_v_ident(w)};\n" for w in new_wires)
    last_wire = None
    for m in re.finditer(r"^\s*(?:wire|input|output|inout)\b[^;]*;", v_txt[: m_end.start()], re.M):
        last_wire = m
    insert_wire_pos = last_wire.end() if last_wire else m_end.start()

    # Build normalized maps handling DEF \[ \] vs Verilog \...[0] escaping differences
    comp_by_vname = {_def_unescape(c.name): c for c in design.components}
    norm_overrides: Dict[Tuple[str, str], str] = {}
    bus_overrides: Dict[Tuple[str, str], Dict[int, str]] = {}
    bus_pin_re = re.compile(r"^([A-Za-z0-9_]+)\[(\d+)\]$")
    if pin_net_overrides:
        for (iname, pname), nnet in pin_net_overrides.items():
            un = _def_unescape(iname)
            norm_overrides[(un, pname)] = nnet
            mb = bus_pin_re.match(pname)
            if mb:
                bus_overrides.setdefault((un, mb.group(1)), {})[int(mb.group(2))] = nnet

    buf_lines = []
    for binst, bmaster, inet, onet in new_buffers:
        ci = design.comp_by_name.get(binst)
        cur_bm = design.components[ci].master if ci is not None else bmaster
        buf_lines.append(
            f" {cur_bm} {_escape_v_ident(binst)} (.A({_escape_v_ident(inet)}),\n    .Y({_escape_v_ident(onet)}));\n"
        )
    buf_block = "".join(buf_lines)

    inst_pat = re.compile(r"(^[ \t]*)(\S+)[ \t]+((?:\\\S+\s+|[A-Za-z_]\S*))[ \t]*\((.*?)\)\s*;", re.M | re.S)
    port_pat = re.compile(r"\.([A-Za-z0-9_]+)\s*\(\s*([^)]+?)\s*\)")

    def _rewrite_body(segment: str) -> str:
        parts = []
        last_pos = 0
        for m in inst_pat.finditer(segment):
            parts.append(segment[last_pos : m.start()])
            indent, old_master, inst_tok, ports_str = m.groups()
            inst_name = _unescape_v_ident(inst_tok)
            comp = comp_by_vname.get(inst_name)
            new_master = comp.master if comp is not None else old_master

            if norm_overrides or bus_overrides:
                def _sub_pin(pm):
                    pname = pm.group(1)
                    new_n = norm_overrides.get((inst_name, pname))
                    if new_n is not None:
                        return f".{pname}({_escape_v_ident(new_n)})"
                    b_ov = bus_overrides.get((inst_name, pname))
                    if b_ov:
                        val = pm.group(2).strip()
                        if val.startswith("{") and val.endswith("}"):
                            items = []
                            for raw_it in val[1:-1].split(","):
                                it = raw_it.strip()
                                # Verilog escaped identifiers (\foo) MUST end with whitespace before ',' or '}'
                                if it.startswith("\\") and " " not in it:
                                    it = it + " "
                                items.append(it)
                            n_bits = len(items)
                            for bit_idx, nnet in b_ov.items():
                                pos = n_bits - 1 - bit_idx
                                if 0 <= pos < n_bits:
                                    items[pos] = _escape_v_ident(nnet)
                            sep = ",\n    "
                            return f".{pname}({{{sep.join(items)}}})"
                    return pm.group(0)
                ports_str = port_pat.sub(_sub_pin, ports_str)

            parts.append(f"{indent}{new_master} {inst_tok}({ports_str});")
            last_pos = m.end()
        parts.append(segment[last_pos:])
        return "".join(parts)

    m_assign = re.search(r"^\s*assign\b", v_txt[insert_wire_pos : m_end.start()], re.M)
    buf_insert_pos = (insert_wire_pos + m_assign.start()) if m_assign else m_end.start()

    out_parts = [
        v_txt[:insert_wire_pos],
        "\n" + wire_decls if wire_decls else "",
        _rewrite_body(v_txt[insert_wire_pos:buf_insert_pos]),
        buf_block,
        _rewrite_body(v_txt[buf_insert_pos : m_end.start()]),
        v_txt[m_end.start():],
    ]
    out_v.write_text("".join(out_parts))


class PlacementLegalizer:
    """Fast site-accurate row legalizer respecting macros, fixed TAPCELLs, and SOFT blockages."""

    def __init__(self, design: DesignData, pdk):
        self.design = design
        self.pdk = pdk
        self.site_w = pdk.site_width_dbu
        self.row_h = pdk.row_height_dbu

        # Group rows by y coordinate (sorted)
        self.rows_by_y: Dict[int, List[DefRow]] = {}
        for r in design.rows:
            self.rows_by_y.setdefault(r.orig_y, []).append(r)
        for y in self.rows_by_y:
            self.rows_by_y[y].sort(key=lambda r: r.orig_x)
        self.y_vals = sorted(self.rows_by_y.keys())

        # Precompute free sub-row intervals per row_y after subtracting fixed cells & hard blockages
        # Two interval sets: `logic_intervals` (excludes SOFT blockages) and `buf_intervals` (allows SOFT blockages)
        import bisect
        self.fixed_intervals_by_y: Dict[int, List[Tuple[int, int]]] = {y: [] for y in self.y_vals}
        y_vals = self.y_vals
        n_rows = len(y_vals)
        row_h = self.row_h
        for c in design.components:
            cm = pdk.get_cell(c.master)
            if c.fixed or cm.equiv_gid < 0 or cm.is_macro:
                cw, ch = (cm.height_dbu, cm.width_dbu) if c.orient in ("E", "W", "FE", "FW") else (cm.width_dbu, cm.height_dbu)
                # Occupies [c.x, c.x + cw] across rows spanned by [c.y, c.y + ch)
                y0, y1 = c.y, c.y + ch
                idx = bisect.bisect_right(y_vals, y0 - row_h)
                while idx < n_rows and y_vals[idx] < y1:
                    self.fixed_intervals_by_y[y_vals[idx]].append((c.x, c.x + cw))
                    idx += 1

        for x0, y0, x1, y1 in design.hard_blockages:
            idx = bisect.bisect_right(y_vals, y0 - row_h)
            while idx < n_rows and y_vals[idx] < y1:
                self.fixed_intervals_by_y[y_vals[idx]].append((x0, x1))
                idx += 1

        self.soft_intervals_by_y: Dict[int, List[Tuple[int, int]]] = {y: [] for y in self.y_vals}
        for x0, y0, x1, y1 in design.soft_blockages:
            idx = bisect.bisect_right(y_vals, y0 - row_h)
            while idx < n_rows and y_vals[idx] < y1:
                self.soft_intervals_by_y[y_vals[idx]].append((x0, x1))
                idx += 1

    @staticmethod
    def _subtract_intervals(base: List[Tuple[int, int]], cuts: List[Tuple[int, int]], site_w: int) -> List[Tuple[int, int]]:
        if not cuts:
            return list(base)
        cuts = sorted(cuts)
        merged_cuts: List[Tuple[int, int]] = []
        for a, b in cuts:
            if merged_cuts and a <= merged_cuts[-1][1]:
                merged_cuts[-1] = (merged_cuts[-1][0], max(merged_cuts[-1][1], b))
            else:
                merged_cuts.append((a, b))
        out = []
        for s, e in base:
            cur = s
            for ca, cb in merged_cuts:
                if cb <= cur or ca >= e:
                    continue
                if ca > cur:
                    # Snap end down to site boundary
                    end_snap = cur + ((ca - cur) // site_w) * site_w
                    if end_snap > cur:
                        out.append((cur, end_snap))
                # Snap start up to site boundary
                next_s = s + ((cb - s + site_w - 1) // site_w) * site_w
                cur = max(cur, next_s)
            if cur < e:
                end_snap = cur + ((e - cur) // site_w) * site_w
                if end_snap > cur:
                    out.append((cur, end_snap))
        return out

    def check_in_soft_blockage(self, x: int, y: int, w: int, h: int) -> bool:
        for x0, y0, x1, y1 in self.design.soft_blockages:
            if x < x1 and x + w > x0 and y < y1 and y + h > y0:
                return True
        return False

    def legalize(self, target_xy: Optional[Dict[int, Tuple[int, int]]] = None) -> Tuple[int, int, float]:
        """Legalize all movable cells (logic + buffers) onto valid sites without overlap or soft-blockage violation.

        Returns (num_moved, max_disp_dbu, avg_disp_dbu).
        """
        # Build row segments (free intervals) per y
        # Strategy:
        # 1) Construct available sub-segments per row:
        #    - For each row y, `base = [(r.orig_x, r.x_end) for r in rows_by_y[y]]` minus fixed/hard intervals.
        #    - Maintain occupied intervals per row_y (initialized with fixed cells).
        # 2) Sort movable cells by:
        #    - First, cells that stayed in place & don't overlap soft blockage (keep untouched if they fit!)
        #    - Wait: greedy in-place preservation + displacement-minimizing nearest legal slot for displaced/widened/new cells!
        # Let's do a fast, exact two-pass legalization:
        # Pass 1: Place all un-moved, non-violating movable cells if they fit cleanly in their current site without overlap;
        #         collect any colliding, widened, soft-blockage-violating, or newly inserted buffers into `to_place`.
        # Pass 2: Sort `to_place` by width descending (harder-to-fit wide cells first) and place each at the
        #         minimum Manhattan distance legal free interval in nearby rows!

        # Fast C++17 native path (exact same legality guarantees, ~100x faster on 1M+ cells)
        lib = _load_legalizer_lib()
        if lib is not None and len(self.y_vals) > 0:
            movable = []
            orig_pos = {}
            for c in self.design.components:
                cm = self.pdk.get_cell(c.master)
                if c.fixed or cm.equiv_gid < 0 or cm.is_macro:
                    continue
                tx, ty = target_xy[c.idx] if (target_xy and c.idx in target_xy) else (c.x, c.y)
                orig_pos[c.idx] = (c.x, c.y)
                is_rep = (cm.is_buf or cm.is_inv) and (not c.is_new_buf) and (not c.master.startswith("HB"))
                movable.append((c, cm.width_dbu, is_rep, tx, ty))

            num_rows = len(self.y_vals)
            row_y_arr = np.array(self.y_vals, dtype=np.int64)
            row_orient_list = [self.rows_by_y[y][0].orient for y in self.y_vals]
            row_ox_arr = np.array([self.rows_by_y[y][0].orig_x for y in self.y_vals], dtype=np.int64)

            free_offsets = np.zeros(num_rows + 1, dtype=np.int32)
            free_a_list: List[int] = []
            free_b_list: List[int] = []
            soft_offsets = np.zeros(num_rows + 1, dtype=np.int32)
            soft_a_list: List[int] = []
            soft_b_list: List[int] = []

            for r_idx, y in enumerate(self.y_vals):
                base = [(r.orig_x, r.x_end) for r in self.rows_by_y[y]]
                free_b = self._subtract_intervals(base, self.fixed_intervals_by_y[y], self.site_w)
                for a, b in free_b:
                    if b > a:
                        free_a_list.append(a)
                        free_b_list.append(b)
                free_offsets[r_idx + 1] = len(free_a_list)

                for sa, sb in self.soft_intervals_by_y[y]:
                    if sb > sa:
                        soft_a_list.append(sa)
                        soft_b_list.append(sb)
                soft_offsets[r_idx + 1] = len(soft_a_list)

            free_a_arr = np.array(free_a_list if free_a_list else [0], dtype=np.int64)
            free_b_arr = np.array(free_b_list if free_b_list else [0], dtype=np.int64)
            soft_a_arr = np.array(soft_a_list if soft_a_list else [0], dtype=np.int64)
            soft_b_arr = np.array(soft_b_list if soft_b_list else [0], dtype=np.int64)

            num_cells = len(movable)
            cell_w = np.array([it[1] for it in movable], dtype=np.int64)
            cell_tx = np.array([it[3] for it in movable], dtype=np.int64)
            cell_ty = np.array([it[4] for it in movable], dtype=np.int64)
            cell_is_rep = np.array([1 if it[2] else 0 for it in movable], dtype=np.int8)
            cell_is_new = np.array([1 if it[0].is_new_buf else 0 for it in movable], dtype=np.int8)
            out_x = np.zeros(max(1, num_cells), dtype=np.int64)
            out_r = np.zeros(max(1, num_cells), dtype=np.int32)

            i64p = ctypes.POINTER(ctypes.c_int64)
            i32p = ctypes.POINTER(ctypes.c_int32)
            i8p = ctypes.POINTER(ctypes.c_int8)
            rc = lib.legalize_c(
                num_rows,
                row_y_arr.ctypes.data_as(i64p),
                row_ox_arr.ctypes.data_as(i64p),
                ctypes.c_int64(self.site_w),
                free_offsets.ctypes.data_as(i32p),
                free_a_arr.ctypes.data_as(i64p),
                free_b_arr.ctypes.data_as(i64p),
                soft_offsets.ctypes.data_as(i32p),
                soft_a_arr.ctypes.data_as(i64p),
                soft_b_arr.ctypes.data_as(i64p),
                num_cells,
                cell_w.ctypes.data_as(i64p),
                cell_tx.ctypes.data_as(i64p),
                cell_ty.ctypes.data_as(i64p),
                cell_is_rep.ctypes.data_as(i8p),
                cell_is_new.ctypes.data_as(i8p),
                out_x.ctypes.data_as(i64p),
                out_r.ctypes.data_as(i32p),
            )
            if rc != 0:
                failed = movable[rc - 1][0].name if rc > 0 else f"code={rc}"
                raise RuntimeError(f"Native C++ legalizer failed ({failed})")

            num_moved = 0
            tot_disp = 0
            max_disp = 0
            ox_list = out_x.tolist()
            or_list = out_r.tolist()
            for idx_m, (c, _, _, _, _) in enumerate(movable):
                r_idx = or_list[idx_m]
                nx = ox_list[idx_m]
                ny = self.y_vals[r_idx]
                c.x = nx
                c.y = ny
                c.orient = row_orient_list[r_idx]
                if c.is_new_buf:
                    continue
                ox, oy = orig_pos[c.idx]
                d = abs(nx - ox) + abs(ny - oy)
                if d > 0:
                    num_moved += 1
                    tot_disp += d
                    if d > max_disp:
                        max_disp = d
            avg_disp = tot_disp / max(1, len(orig_pos))
            return num_moved, max_disp, avg_disp

        import bisect

        # Compute base free intervals per row_y (with and without soft blockages)
        buf_free: Dict[int, List[List[int]]] = {}
        row_orient: Dict[int, str] = {}
        row_orig_x: Dict[int, int] = {}
        for y in self.y_vals:
            rows_y = self.rows_by_y[y]
            row_orient[y] = rows_y[0].orient
            row_orig_x[y] = rows_y[0].orig_x
            base = [(r.orig_x, r.x_end) for r in rows_y]
            free_b = self._subtract_intervals(base, self.fixed_intervals_by_y[y], self.site_w)
            buf_free[y] = [[a, b] for a, b in free_b if b > a]

        def _snap_x_in_row(x: int, y: int) -> int:
            ox = row_orig_x[y]
            return ox + round((x - ox) / self.site_w) * self.site_w

        def _try_claim_exact(y: int, x: int, w: int) -> bool:
            segs = buf_free.get(y)
            if not segs:
                return False
            for idx, (a, b) in enumerate(segs):
                if a <= x and x + w <= b:
                    segs.pop(idx)
                    if x > a:
                        segs.insert(idx, [a, x])
                        idx += 1
                    if x + w < b:
                        segs.insert(idx, [x + w, b])
                    return True
            return False

        def _is_soft_blocked_interval(y: int, x: int, w: int) -> bool:
            for sx0, sx1 in self.soft_intervals_by_y.get(y, ()):
                if x < sx1 and x + w > sx0:
                    return True
            return False

        movable = []
        orig_pos = {}
        for c in self.design.components:
            cm = self.pdk.get_cell(c.master)
            if c.fixed or cm.equiv_gid < 0 or cm.is_macro:
                continue
            tx, ty = target_xy[c.idx] if (target_xy and c.idx in target_xy) else (c.x, c.y)
            orig_pos[c.idx] = (c.x, c.y)
            # Only keep pre-existing non-HB buffers/inverters eligible for SOFT blockages;
            # keep all logic, HB*, and newly inserted ds_buf_* strictly outside SOFT blockages (`DPL-0012` clean).
            is_rep = (cm.is_buf or cm.is_inv) and (not c.is_new_buf) and (not c.master.startswith("HB"))
            movable.append((c, cm.width_dbu, cm.height_dbu, is_rep, tx, ty))

        base_free: Dict[int, List[List[int]]] = {y: [list(s) for s in segs] for y, segs in buf_free.items()}
        row_placed: Dict[int, List[Tuple[Component, int, bool, int]]] = {y: [] for y in self.y_vals}

        def _place_in_segs(segs_cur: List[List[int]], ry: int, w: int, is_rep: bool, tx: int) -> Optional[int]:
            allowed = (
                segs_cur
                if is_rep or not self.soft_intervals_by_y[ry]
                else self._subtract_intervals([tuple(s) for s in segs_cur], self.soft_intervals_by_y[ry], self.site_w)
            )
            ox = row_orig_x[ry]
            best_x = None
            best_c = None
            for a, b in allowed:
                if b - a < w:
                    continue
                cx = ox + round((tx - ox) / self.site_w) * self.site_w
                if cx < a:
                    cx = a + ((self.site_w - (a - ox) % self.site_w) % self.site_w)
                elif cx + w > b:
                    cx = b - w - ((b - w - ox) % self.site_w)
                if cx < a or cx + w > b:
                    continue
                cost = abs(cx - tx)
                if best_c is None or cost < best_c:
                    best_c = cost
                    best_x = cx
            return best_x

        def _claim_in_segs(segs_cur: List[List[int]], x: int, w: int) -> bool:
            for idx, (a, b) in enumerate(segs_cur):
                if a <= x and x + w <= b:
                    segs_cur.pop(idx)
                    if x > a:
                        segs_cur.insert(idx, [a, x])
                        idx += 1
                    if x + w < b:
                        segs_cur.insert(idx, [x + w, b])
                    return True
            return False

        # Pass 1: claim exact positions for already-legal non-new cells
        to_place = []
        for item in movable:
            c, w, h, is_rep, tx, ty = item
            if c.is_new_buf or ty not in buf_free:
                to_place.append(item)
                continue
            sx = _snap_x_in_row(tx, ty)
            if (not is_rep) and _is_soft_blocked_interval(ty, sx, w):
                to_place.append(item)
                continue
            if _try_claim_exact(ty, sx, w):
                c.x = sx
                c.y = ty
                c.orient = row_orient[ty]
                row_placed[ty].append((c, w, is_rep, tx))
            else:
                to_place.append(item)

        # Pass 2: place remaining cells (logic cells first since they can't enter soft blockages, widest first)
        to_place.sort(key=lambda it: (1 if it[3] else 0, -it[1]))

        y_arr = np.array(self.y_vals, dtype=np.int64)
        for c, w, h, is_rep, tx, ty in to_place:
            best_cost = None
            best_pos = None
            yi0 = int(np.searchsorted(y_arr, ty))
            for delta in range(len(self.y_vals)):
                cand_rows = []
                if yi0 + delta < len(self.y_vals):
                    cand_rows.append(self.y_vals[yi0 + delta])
                if delta > 0 and yi0 - delta >= 0:
                    cand_rows.append(self.y_vals[yi0 - delta])
                if not cand_rows:
                    break
                min_dy = min(abs(ry - ty) for ry in cand_rows)
                if best_cost is not None and min_dy >= best_cost:
                    break
                for ry in cand_rows:
                    dy = abs(ry - ty)
                    if best_cost is not None and dy >= best_cost:
                        continue
                    cx = _place_in_segs(buf_free[ry], ry, w, is_rep, tx)
                    if cx is not None:
                        cost = abs(cx - tx) + dy
                        if best_cost is None or cost < best_cost:
                            best_cost = cost
                            best_pos = (ry, cx)
            if best_pos is not None:
                ry, cx = best_pos
                if not _try_claim_exact(ry, cx, w):
                    raise RuntimeError(f"Internal interval claim error for {c.name} at ({cx},{ry})")
                c.x = cx
                c.y = ry
                c.orient = row_orient[ry]
                row_placed[ry].append((c, w, is_rep, tx))
                continue

            # Fallback: compact a nearby row with enough total free space to defragment gaps for wide cells
            placed_compact = False
            for delta in range(len(self.y_vals)):
                for ry in ([self.y_vals[yi0 + delta]] if yi0 + delta < len(self.y_vals) else []) + (
                    [self.y_vals[yi0 - delta]] if (delta > 0 and yi0 - delta >= 0) else []
                ):
                    avail_sum = sum(b - a for a, b in buf_free[ry])
                    if avail_sum < w:
                        continue
                    # Re-pack existing cells on row `ry`: try preserving order near original x, else tight left-pack
                    existing = sorted(row_placed[ry], key=lambda it: (1 if it[2] else 0, it[0].x))
                    for tight_mode in (False, True):
                        t_segs = [list(s) for s in base_free[ry]]
                        if not tight_mode:
                            cx_try = _place_in_segs(t_segs, ry, w, is_rep, tx)
                        else:
                            allowed_c = t_segs if (is_rep or not self.soft_intervals_by_y[ry]) else self._subtract_intervals([tuple(s) for s in t_segs], self.soft_intervals_by_y[ry], self.site_w)
                            cx_try = next((a + ((self.site_w - (a - row_orig_x[ry]) % self.site_w) % self.site_w) for a, b in allowed_c if b - a >= w), None)
                        if cx_try is None or not _claim_in_segs(t_segs, cx_try, w):
                            continue
                        new_coords = []
                        ok_all = True
                        for ec, ew, e_rep, etx in existing:
                            if not tight_mode:
                                ecx = _place_in_segs(t_segs, ry, ew, e_rep, ec.x)
                            else:
                                allowed_e = t_segs if (e_rep or not self.soft_intervals_by_y[ry]) else self._subtract_intervals([tuple(s) for s in t_segs], self.soft_intervals_by_y[ry], self.site_w)
                                ecx = None
                                for a, b in allowed_e:
                                    if b - a < ew:
                                        continue
                                    ox_r = row_orig_x[ry]
                                    cand_x = a + ((self.site_w - (a - ox_r) % self.site_w) % self.site_w)
                                    if cand_x + ew <= b:
                                        ecx = cand_x
                                        break
                            if ecx is None or not _claim_in_segs(t_segs, ecx, ew):
                                ok_all = False
                                break
                            new_coords.append((ec, ecx))
                        if ok_all:
                            buf_free[ry] = t_segs
                            c.x = cx_try
                            c.y = ry
                            c.orient = row_orient[ry]
                            for ec, ecx in new_coords:
                                ec.x = ecx
                            row_placed[ry].append((c, w, is_rep, tx))
                            placed_compact = True
                            break
                    if placed_compact:
                        break
                if placed_compact:
                    break
            if not placed_compact:
                raise RuntimeError(f"Legalizer failed to find space for {c.name} ({c.master}, w={w})")

        num_moved = 0
        tot_disp = 0
        max_disp = 0
        for c, _, _, _, _, _ in movable:
            if c.is_new_buf:
                continue
            ox, oy = orig_pos[c.idx]
            d = abs(c.x - ox) + abs(c.y - oy)
            if d > 0:
                num_moved += 1
                tot_disp += d
                if d > max_disp:
                    max_disp = d
        avg_disp = tot_disp / max(1, len(orig_pos))
        return num_moved, max_disp, avg_disp
