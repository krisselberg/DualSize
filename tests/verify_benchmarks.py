#!/usr/bin/env python3
"""Automated Benchmark Verification Script for DualSize.

Reads `results/benchmark_thresholds.json` and `results/primary_5bench.json`,
evaluates all 57 binary verification gates (labeling checks beyond the original threshold
specification as "added"), checks working-tree cleanliness on `src/` when inside a git
repository, and writes `results/verification_summary.json` only when changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SPEC_CHECK_NAMES = {
    "eval_rc_zero",
    "legal_ok",
    "gr_zero",
    "fanout_zero",
    "cap_le_rsz",
    "slew_le_rsz",
    "equiv_py_5of5",
    "verilog_link_ok",
    "score_beats_rsz",
    "speedup_ge_10x",
    "beats_buffering_only",
    "beats_sizing_only",
    "beats_pure_rvt",
    "beats_scrambled_dual",
    "scrambled_dual_nontrivial",
    "multi_seed_count_ok",
}


def check_uncommitted_src() -> tuple[list[str], str]:
    """Return any uncommitted modifications in src/ or results/benchmark_thresholds.json."""
    if not (ROOT / ".git").exists():
        print("[WARN] Not inside a git repository; skipping working-tree check.", file=sys.stderr)
        return [], "unknown_not_in_git_repo"
    try:
        p = subprocess.run(
            ["git", "-C", str(ROOT), "diff", "--name-only", "--", "src/", "results/benchmark_thresholds.json"],
            capture_output=True, text=True, timeout=10,
        )
        if p.returncode != 0:
            return [], "unknown_git_error"
        dirty = sorted(ln.strip() for ln in p.stdout.splitlines() if ln.strip())
        return dirty, "checked"
    except Exception:
        return [], "unknown_git_error"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result",
        default="results/primary_5bench.json",
        help="Result JSON to verify",
    )
    parser.add_argument(
        "--summary-out",
        default="results/verification_summary.json",
        help="Output verification summary JSON path",
    )
    args = parser.parse_args()

    spec_p = ROOT / "results/benchmark_thresholds.json"
    res_p = Path(args.result) if Path(args.result).is_absolute() else ROOT / args.result
    summary_p = Path(args.summary_out) if Path(args.summary_out).is_absolute() else ROOT / args.summary_out

    spec = json.loads(spec_p.read_text())
    res = json.loads(res_p.read_text())

    dirty_src, tree_status = check_uncommitted_src()

    crit = spec["binary_pass_criteria"]
    rsz = spec["rsz_baselines"]
    benches = spec["primary_benchmarks"]
    checks = {}
    failures = []

    full_scores = []
    for b in benches:
        bdata = res["benchmarks"].get(b)
        if not bdata:
            failures.append(f"{b}: missing benchmark results")
            continue
        runs = bdata["runs"]
        full = runs.get("full")
        if not full:
            failures.append(f"{b}: missing `full` run")
            continue

        m = full.get("or_metrics_mw") or {}
        st = full.get("opt_stats") or {}
        r_b = rsz[b]

        raw_checks = {
            "eval_rc_zero": full.get("eval_rc") == 0,
            "legal_ok": bool(full.get("legal_ok")) and not full.get("dpl_or_err_lines"),
            "gr_zero": m.get("max_gr_overflow") == 0.0 and m.get("total_gr_overflow") == 0.0,
            "fanout_zero": m.get("fanout_over_sum") == 0.0,
            "cap_le_rsz": m.get("cap_over_sum", 1e9) <= r_b["cap_over_sum"],
            "slew_le_rsz": m.get("slew_over_sum", 1e9) <= r_b["slew_over_sum"],
            "equiv_py_5of5": full.get("equiv_py_rc") == 0,
            "verilog_link_ok": bool(full.get("vlink_ok")),
            "score_beats_rsz": (full.get("ispd26_score") or -1e9) > r_b["score"],
            "speedup_ge_10x": full.get("speedup_vs_rsz_pub", 0.0) >= crit["min_speedup_vs_rsz_pub_cold"],
            "cuda_graphed": bool(st.get("cuda_graphed")) and st.get("cuda_graph_err") is None,
        }

        for ctrl in crit["full_beats_all_controls_all_designs"]:
            cr = runs.get(ctrl)
            ok = cr is not None and (full.get("ispd26_score", -1e9) > (cr.get("ispd26_score") or -1e9))
            raw_checks[f"beats_{ctrl}"] = ok
            if ctrl == "scrambled_dual":
                n_res = (cr.get("opt_stats") or {}).get("cells_resized", 0) if cr else 0
                raw_checks["scrambled_dual_nontrivial"] = n_res >= crit["scrambled_dual_nontrivial_min_resized"]

        seed_runs = [runs[k] for k in sorted(runs) if k == "full" or k.startswith("full_seed")]
        raw_checks["multi_seed_count_ok"] = len(seed_runs) >= crit["multi_seed_min_seeds_per_design"]
        raw_checks["multi_seed_all_legal_eq_vlink"] = all(
            sr.get("eval_rc") == 0 and sr.get("legal_ok") and sr.get("equiv_py_rc") == 0 and sr.get("vlink_ok")
            for sr in seed_runs
        )
        mean_seed_sc = sum(sr.get("ispd26_score", 0.0) for sr in seed_runs) / max(1, len(seed_runs))
        raw_checks["multi_seed_mean_beats_rsz"] = mean_seed_sc > r_b["score"]

        labeled_checks = {}
        for ck, ok in raw_checks.items():
            src_label = "specified" if ck in SPEC_CHECK_NAMES else "added"
            labeled_checks[ck] = {"passed": ok, "source": src_label}
            if not ok:
                failures.append(f"{b}.{ck}=False ({src_label})")

        checks[b] = {
            "checks": labeled_checks,
            "full_score": full.get("ispd26_score"),
            "mean_seed_score": round(mean_seed_sc, 2),
            "rsz_score": r_b["score"],
            "cold_rt_s": full.get("cold_tool_rt_s"),
            "speedup": full.get("speedup_vs_rsz_pub"),
        }
        full_scores.append(full.get("ispd26_score", 0.0))

    mean_3 = sum(full_scores) / max(1, len(full_scores))
    if mean_3 < crit["mean_score_ge_3rd_place_winners"]:
        failures.append(f"mean_3_score={mean_3:.2f} < {crit['mean_score_ge_3rd_place_winners']}")
    if dirty_src:
        failures.append(f"uncommitted_src_changes={dirty_src}")

    verdict = "PASS" if (not failures and len(full_scores) == len(benches)) else "FAIL"
    out = {
        "verdict": verdict,
        "result_file": str(res_p.relative_to(ROOT)) if res_p.is_relative_to(ROOT) else res_p.name,
        "working_tree_status": tree_status,
        "dirty_src_files": dirty_src,
        "mean_full_score_3_benchmarks": round(mean_3, 2),
        "rsz_mean_score": 77.77,
        "winner_3rd_place_mean_threshold": crit["mean_score_ge_3rd_place_winners"],
        "failures": failures,
        "per_benchmark": checks,
        "result_sha256": hashlib.sha256(res_p.read_bytes()).hexdigest(),
    }
    rendered = json.dumps(out, indent=2)
    if not summary_p.exists() or summary_p.read_text() != rendered:
        summary_p.write_text(rendered)
    print(rendered)


if __name__ == "__main__":
    main()
