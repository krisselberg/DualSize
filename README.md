<div align="center">

# DualSize

### GPU-Batched Primal-Dual Gate Sizing, Multi-V<sub>th</sub> Assignment, and Buffering on All Eight Public ISPD 2026 Benchmarks

[![arXiv](https://img.shields.io/badge/arXiv-2612.10129-b31b1b.svg)](https://arxiv.org/abs/2612.10129)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C.svg)](https://pytorch.org/)
[![ISPD 2026](https://img.shields.io/badge/Benchmark-ISPD%202026-16A085.svg)](https://github.com/ABKGroup/ISPD26-Contest)

**111.48 eight-design mean score (statistically tied with 1st-place IRISLab's 111.47; seed 0 alone: 111.46; weighted sum 1016.00 vs. 1019.09) across all 8 public ISPD 2026 benchmarks — 42.4× faster than published IRISLab (`377.4 s` vs. `4.44 hr`) on RTX 4090 nodes, including held-out 1.51M-cell `bsg_chip_v2` (`91.34` in `198.9 s`), with 100% legality, 0 GR overflow, 0 fanout violations, and 5/5 formal LEC.**

</div>

---

![DualSize Overview and Verified Results](paper/fig1_hero.png)

## Overview

**DualSize** formulates post-placement gate sizing and multi-V<sub>th</sub> assignment as a continuous, differentiable primal-dual Lagrangian relaxation executed in topological level batches on a single consumer GPU, paired with SDC-fanout-aware root-isolated spatial buffer insertion and a native C++17 binary-search-seeded outward-scan site legalizer.

Key design elements:
- **Template-Indexed GPU Levelized STA ([`src/gpu_sta.py`](src/gpu_sta.py)):** Indexes the 378 unique ASAP7 combinational arc templates (`28.0 MB` static float32 LUT table across 647 cells and 11 PDK macro types) without materializing per-arc tables, with CUDA-Graph capture up to 300K cells and per-bucket activation checkpointing fitting **1.51M post-buffering instances** inside **22.29 GiB reserved VRAM** on a single 24 GiB RTX 4090.
- **Primal-Dual Soft-Simplex Relaxation ([`src/primal_dual.py`](src/primal_dual.py)):** Optimizes temperature-annealed cell-choice simplices jointly with projected dual ascent on macro-aware guarded capacitance/slew constraints (`pre_opt`-normalized Lagrangian), followed by annealed proximal rounding and vectorized discrete ERC repair / KKT polish.
- **SDC-Aware Buffering & C++17 Legalization ([`src/buffering.py`](src/buffering.py), [`src/legalizer_ext.cpp`](src/legalizer_ext.cpp), [`src/design_io.py`](src/design_io.py)):** Parses multi-clock SDC minimum periods and `set_max_fanout`, isolates weak high-fanout roots with proximal trunk buffers, scales repeater wire spans cleanly for million-gate SoCs, and legalizes 1.51M cells in **`6.29 s`** (respecting `FIXED` macros, hard blockages, and `SOFT` blockages) alongside a lossless Verilog bus-concatenation rewriter for SRAM ports.

---

## Verified Results Across All Eight Public ISPD 2026 Benchmarks

Every result below was produced from frozen execution commit `a6d5c44` (a pre-squash commit; its `src/` tree, git tree `f3f9a72`, is byte-identical to tag `v0.2.0`, verifiable with `git rev-parse v0.2.0:src`; the `git_sha` field in the result JSONs records this execution commit as passed by the runner) inside the official ISPD 2026 Docker image (`udxs/ispd26:v4`) and verified by unmodified OpenROAD `evaluation.tcl`, `netlist_equiv_check.py` (5/5 formal LEC), and strict `read_verilog` + `link_design`. `bsg_chip_v2` was held out from tuning: its design files were never downloaded or run before the freeze; only its published leaderboard rows and `pre_opt` reference metrics were transcribed for scoring and normalization. It shares its netlist family with `bsg_chip` (different clock period and utilization), which was used for tuning.

| Benchmark (Input Insts) | RSZ | HLFC (3rd) | PTSD (2nd) | IRISLab (1st) | **DualSize (v0.2)** | Qual. Only (Ours / IRIS) | DualSize RT (vs. IRIS) | Cap / Slew / Fanout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `aes` (14.6K) | 78.07 | 113.58 | 113.71 | 123.17 | 123.17 ± 0.07 | 122.70 / 125.82 | **2.9 s** (`116×`) | `0.00 / 0.00 / 0` |
| `aes_v2` (15.3K) | 57.51 | 105.49 | 99.02 | **120.48** | 118.05 ± 0.12 | 117.57 / 121.61 | **3.0 s** (`125×`) | `0.00 / 0.00 / 0` |
| `jpeg` (44.2K) | 97.74 | 143.08 | 142.89 | 145.62 | **148.40 ± 0.02** | **147.92** / 147.01 | **6.1 s** (`127×`) | `0.00 / 0.00 / 0` |
| `jpeg_v2` (54.6K) | 91.22 | 129.77 | 132.03 | 138.14 | **143.42 ± 0.04** | **142.93** / 139.38 | **7.7 s** (`97×`) | `0.00 / 0.00 / 0` |
| `ariane` (133.0K) | 89.81 | **96.04** | 95.94 | 94.33 | 96.01 ± 0.28 | 95.52 / 94.83 | **24.6 s** (`64×`) | `0.00 / 1.25 / 0` |
| `ariane_v2` (195.1K) | 75.06 | 82.92 | 81.09 | **88.39** | 88.07 ± 0.05 | 87.58 / 88.36 | **27.8 s** (`45×`) | `0.01 / 0.00 / 0` |
| `bsg_chip` (902.0K) | 70.20 | 78.41 | 80.12 | **88.55** | 83.37 | 82.90 / 89.29 | **106.2 s** (`43×`) | `0.16 / 1456.7 / 0` |
| `bsg_chip_v2` *(held-out, 1.38M)* | 76.60 | 86.36 | 83.27 | **93.06** | 91.34 | 90.92 / 95.24 | **198.9 s** (`32×`) | `18.21 / 513.5 / 0` |
| **5-Design Mean (`aes`–`ariane`)** | 82.87 | 117.59 | 116.72 | 124.35 | **125.81** | 125.33 / **125.73** | **44.4 s** (`86×`) | — |
| **8-Design Mean (All Public)** | 79.53 | 104.46 | 103.51 | 111.47 | 111.48 | 111.01 / **112.69** | **377.4 s** (`42.4×`) | **0 GR ovf / 0 fanout** |
| **8-Design Weighted Sum** | 742.58 | 953.83 | 945.17 | **1019.09** | 1016.00 | — | — | **8/8 Legal + 5/5 LEC** |

> **Verification highlights:** All 8/8 designs achieve `legal_ok = True`, `0` global-routing overflow, `0` fanout violations (cleaner than IRISLab/PTSD/HLFC/RSZ's 3–4 on `ariane_v2`), `5/5` formal LEC (`EQUIVALENT`), and clean `read_verilog + link_design`. On million-gate `bsg_chip` and held-out `bsg_chip_v2`, OpenROAD `evaluation.tcl` completes with `flow_runtime = 1,392 s` / `52.1 GB` peak RSS (`bsg_chip`) and `502 s` on our evaluation host / `20.2 GB` peak RSS (`bsg_chip_v2`).

### Same-Host Runtime & Ablations

- **Controlled Same-Host Runtime (`1× AMD Ryzen 9 9900X + RTX 4090`, [`results/same_host_runtime.json`](results/same_host_runtime.json)):** Across all six sub-million-gate designs (`aes`–`ariane_v2`), fresh-process wall-clock sums to **`79.03 s`** with a PDK pickle (**`18.7×`** faster than same-host OpenROAD RSZ `1,478.0 s`, **`3.8×`** faster than CPU DualSize `302.15 s`; up to **`26.1×`** vs. RSZ and **`5.1×`** vs. CPU on `ariane_v2`) or **`194.20 s`** parsing Liberty from scratch (**`7.6×`** vs. RSZ).
- **Ablations ([`results/primary_5bench.json`](results/primary_5bench.json) & [`results/ablations.json`](results/ablations.json)):** `Buf-Only`, `Size-Only`, `Pure-RVT`, and full DualSize come from `results/primary_5bench.json` (Ryzen 9 9900X), and the other five arms from `results/ablations.json` (Ryzen 5 7600). Detaching timing gradients without a timing-aware checkpoint selector (`timing_detached_no_selector`, 40 verified detached steps resizing 14.5K–120.8K cells per design) drops the five-design mean by **`47.97` points** (`125.79 → 77.82`). Skipping primal-dual (`zero_pd_plus_polish`) drops `14.96` points (`110.83`), while 40-step PD alone (`full_no_polish`, `125.46`) is within `0.04%` (`0.01–1.76 ns`) TNS, `0.00%` dynamic power, `1.6%` leakage, `0.00 pF` cap, and `0.15 ns` slew of full DualSize.

---

## Repository Structure

```text
DualSize/
├── src/
│   ├── pdk.py               # ASAP7 Liberty/LEF/bus() parser & equivalence groups
│   ├── design_io.py         # Multi-clock/fanout SDC & DEF/Verilog I/O + C++17 legalizer wrapper
│   ├── legalizer_ext.cpp    # Native C++17 binary-search-seeded outward-scan site legalizer
│   ├── buffering.py         # SDC-fanout-aware root-isolated spatial buffer trees
│   ├── gpu_sta.py           # Template-indexed levelized GPU STA & power engine
│   ├── primal_dual.py       # Augmented Lagrangian primal-dual optimizer + KKT polish
│   └── eval_utils.py        # Official ISPD 2026 scoring, OpenROAD, LEC & vlink hooks
├── tests/
│   ├── verify_benchmarks.py # Automated 57-gate benchmark verifier (57/57 PASS)
│   ├── run_5bench_sweep.py  # Primary 5-design multi-seed + 4-control sweep
│   ├── run_large_socs.py    # ariane_v2, bsg_chip, and held-out bsg_chip_v2 suite
│   ├── run_same_host_runtime.py # Controlled same-host RSZ / CPU / GPU runtime benchmark
│   ├── run_ablations.py     # Five-arm ablation suite
│   └── run_on_vast.py       # Ephemeral 1x RTX 4090 Vast.ai runner with auto-destroy trap
├── scripts/
│   ├── make_tables.py       # Reproduces all LaTeX tables directly from results/*.json
│   └── make_figs.py         # Reproduces Figures 1–3 directly from results/*.json
├── results/                 # 7 verified v0.2.0 benchmark, runtime, ablation & gate JSONs
└── paper/                   # LaTeX manuscript, bibliography, figures & compiled PDF
```

---

## Quickstart & Reproduction

### 1. Verify Automated Benchmark Gates Locally (No GPU Required)

```bash
git clone https://github.com/krisselberg/DualSize.git
cd DualSize
python3 tests/verify_benchmarks.py
```

Expected output: `"verdict": "PASS"` (`57/57` gates passing, `mean_full_score_3_benchmarks: 129.94`, `failures: []`).

### 2. Reproduce Tables, Figures, and Manuscript PDF

```bash
python3 scripts/make_tables.py
python3 scripts/make_figs.py
cd paper && pdflatex manuscript.tex && bibtex manuscript && pdflatex manuscript.tex && pdflatex manuscript.tex
```

### 3. Run End-to-End GPU Optimization Inside Official ISPD 2026 Docker

```bash
docker run --gpus all -it -v $(pwd):/opt/dualsize udxs/ispd26:v4 bash
pip install torch numpy
python3 /opt/dualsize/tests/run_5bench_sweep.py
python3 /opt/dualsize/tests/run_large_socs.py --designs ariane_v2,bsg_chip,bsg_chip_v2
```

---

## Limitations

- **Quality-only and no-runtime score vs. IRISLab:** Excluding the contest tool-runtime term, 1st-place IRISLab retains a quality-only lead (`112.69` vs. `111.01` 8-design mean; `125.73` vs. `125.33` 5-design mean) and 8-design weighted total (`1019.09` vs. `1016.00`, a `0.3%` gap), while DualSize runs **`42.4×`** faster overall. The contest score also contains an evaluation `flow_runtime` term measured on our hosts, worth `+0.19` points per design relative to IRISLab; removing both runtime terms gives `110.81` vs. `112.68` (eight designs) and `125.08` vs. `125.82` (five).
- **Hardware comparisons & Liberty parsing:** Same-host runtime benchmarks compare against OpenROAD RSZ and CPU DualSize on `1× Ryzen 9 9900X + RTX 4090`; speedups vs. IRISLab, PTSD, and HLFC compare against published contest-machine runtimes (`1× A100 40 GB + 16-core 64 GB host`, utilization unpublished). On the six sub-million-gate designs, OpenROAD RSZ itself runs `1.83×` faster on our node than its published contest-machine runtime (`1,478 s` vs. `2,704 s`), so cross-hardware speedups include roughly that factor. Parsing raw Liberty from scratch adds about `19 s` per fresh process (slower than PTSD `19.4 s` on the smallest block `aes`, while remaining `7.6×` faster than same-host RSZ across the six-design suite).
- **Million-gate residual ERC & hidden testcases:** On macro-dense million-gate SoCs, `bsg_chip` retains `0.16 pF` cap / `1,456.7 ns` slew and held-out `bsg_chip_v2` retains `18.21 pF` cap / `513.5 ns` slew (`10×` cleaner cap and `92×` cleaner slew than IRISLab, vs. `0.02–0.08 pF` for PTSD/HLFC). The four private contest hidden benchmarks (`ariane_h1/h2`, `bsg_chip_h1/h2`) are not publicly available and remain untested.
- **Known issues (`src/` frozen for v0.2.0):**
  - The legalizer raises an error if a cell's target `y` lies above the top row.
  - The SDC parser silently assumes `1000 ps` if `-period` is not a literal number, and optimizes all paths against the fastest clock.

---

## Citation

```bibtex
@misc{selberg2026dualsize,
  title         = {DualSize: GPU-Batched Primal-Dual Gate Sizing and Buffering Across All Eight Public ISPD 2026 Benchmarks},
  author        = {Kristoffer Selberg},
  year          = {2026},
  eprint        = {2612.10129},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AR},
  url           = {https://arxiv.org/abs/2612.10129}
}
```

## License

Released under the [MIT License](LICENSE). ISPD 2026 benchmarks and evaluation scripts are obtained from [ABKGroup/ISPD26-Contest](https://github.com/ABKGroup/ISPD26-Contest).
