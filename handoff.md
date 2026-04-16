# GPU Handoff Note

## Purpose

This workspace contains a paper-faithful reproduction of generalized ballistic simulated bifurcation (GbSB) layered on top of the upstream `simulated-bifurcation-algorithm` package, plus a local experiment harness for exact checks, reduced sweeps, and larger edge-of-chaos scans. This note is the transfer document for moving the current state to another machine, especially a CUDA-capable GPU machine.

## Current Repo State

- The workspace root `/Users/pojenwang/Code/qci/GBSB` is now a git repo.
- The upstream baseline is still a nested git checkout at:
  `vendor/simulated-bifurcation-algorithm/.git`
- Upstream baseline commit:
  `dcff6d6b43b714bc512c19ab846f61d495dfea8f`
- The root repo has not been cleaned or committed yet; it currently includes source, benchmarks, artifacts, slides, and transient build/cache files.

## Recommended Git Snapshot for the GPU Machine

Use a single top-level git repo for the handoff snapshot. Keep the vendor code in-tree, but remove the nested vendor `.git` in the transfer copy before making the first top-level commit.

### Recommended workflow

```bash
# on the target machine, after copying or cloning the workspace snapshot
cd GBSB

# the root should be the only git repo in the handoff snapshot
rm -rf vendor/simulated-bifurcation-algorithm/.git

# initialize or reinitialize the top-level repo if needed
git init
git status
```

### Suggested exclusions before the first commit

- `.venv/`
- `__pycache__/`
- `.pytest_cache/`
- LaTeX intermediates such as `*.aux`, `*.log`, `*.nav`, `*.snm`, `*.toc`, `*.fls`, `*.fdb_latexmk`
- macOS files such as `.DS_Store`

Artifacts can be kept if you want the current result set in the handoff snapshot.

## Environment Setup

The root project uses `uv` and an editable local dependency pointing at the vendor checkout.

### Root dependency wiring

From `pyproject.toml`:

```toml
[tool.uv.sources]
simulated-bifurcation = { path = "vendor/simulated-bifurcation-algorithm", editable = true }
```

### Basic setup

```bash
cd GBSB
uv venv
source .venv/bin/activate
uv sync
```

### Important GPU note about PyTorch

The upstream package only declares:

```text
torch>=2.2.0
```

So a plain `uv sync` may install a CPU build. On a GPU machine, verify CUDA immediately:

```bash
python - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
PY
```

If CUDA is not available, reinstall PyTorch using the official wheel/index for that machine's CUDA runtime, then rerun `uv sync`. Example pattern:

```bash
uv pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu124
uv sync
```

Replace `cu124` with the correct CUDA wheel channel for the target machine.

## What We Changed From Upstream

Relative to the default `simulated-bifurcation-algorithm` baseline, we changed three things in the vendor package and added a separate local reproduction harness.

### Upstream package changes

- Added a new paper-faithful solver module:
  `vendor/simulated-bifurcation-algorithm/src/simulated_bifurcation/paper_solver.py`
- Exported the new paper solver API from:
  `vendor/simulated-bifurcation-algorithm/src/simulated_bifurcation/__init__.py`
- Re-exported the paper solver symbols from:
  `vendor/simulated-bifurcation-algorithm/src/simulated_bifurcation/optimizer/__init__.py`

### New paper solver API

The new module exports:

- `PaperSBResult`
- `coupling_scale_from_matrix`
- `appendix_time_step`
- `paper_bsb`
- `paper_dsb`
- `paper_gbsb`

### What `paper_solver.py` implements

- Paper-faithful bSB, dSB, and GbSB dynamics
- Symplectic-Euler update
- Inelastic wall handling at `|x_i| > 1`
- Per-spin nonlinear pressure schedule for GbSB
- Optional `device=...` and `dtype=...`
- Optional direct initialization for position / momentum / pressure

### Local root-level additions

- Root `pyproject.toml` and `uv.lock`
- Local package: `src/gbsb_repro/`
- Tests: `tests/`
- Benchmark docs and loaders: `benchmarks/README.md`, `benchmarks/gset/G6`, `benchmarks/generated/dense700_seed1.pt`
- Mechanism note: `GBSB.md`
- Project overview: `README.md`

## Experiment Entry Points

### Verification

```bash
uv run pytest
```

### Small exact checks

```bash
uv run python -m gbsb_repro.run_small_examples
```

### Reduced 20-spin sweep

```bash
uv run python -m gbsb_repro.run_scaled_sweep
```

### Upstream dSB baseline comparison

```bash
uv run python -m gbsb_repro.run_baseline_comparison
```

### Larger edge-of-chaos scans

```bash
uv run python -m gbsb_repro.run_edge_of_chaos_scan --instance dense700
uv run python -m gbsb_repro.run_edge_of_chaos_scan --instance G6
uv run python -m gbsb_repro.run_edge_of_chaos_scan
```

## Benchmarks and Inputs

### Included

- `benchmarks/gset/G6`
  - Stanford G-set graph
  - converted to Ising couplings with `J = -W`
- `benchmarks/generated/dense700_seed1.pt`
  - frozen synthetic dense `700 x 700` instance with `J_ij in {±1}`

### Optional for future work

- `benchmarks/k2000/k2000.pt`
- `benchmarks/k2000/k2000.csv`
- `benchmarks/k2000/k2000.csv.gz`

Candidate public sources already documented in the code:

- `https://qubosolver.cs.hiroshima-u.ac.jp/files/k2000.csv.gz`
- `https://qubosolver.cs.hiroshima-u.ac.jp/files/k2000.utm.gz`

## GPU Caveat

The paper solver itself is GPU-capable because `paper_bsb`, `paper_dsb`, and `paper_gbsb` already accept:

- `device`
- `dtype`

However, the current experiment wrappers in `src/gbsb_repro/experiments.py` do **not** expose device or dtype arguments through the CLI entry points. They default to CPU by omission because every `paper_*` call is currently made without `device=...`.

## Minimal GPU Enablement Checklist

Patch `src/gbsb_repro/experiments.py` on the target machine if you want the existing experiment scripts to run on CUDA.

### Required changes

- Pass `device="cuda"` into every `paper_bsb`, `paper_dsb`, and `paper_gbsb` call.
- Move any temporary tensors created in the harness onto the same device:
  - `torch.zeros(...)`
  - `torch.rand(...)`
  - `x1`, `x2`, `zeros`
  - any `torch.tensor(...)` used for comparisons or seeds in runtime paths
- In the upstream dSB baseline path, move `J` to CUDA before:
  `BaselineIsing(J).minimize(...)`
- Keep `dtype=torch.float64` first for fidelity.
- Only switch to `float32` after validating agreement on:
  - small exact tests
  - `run_scaled_sweep`
  - one reduced `G6` scan

### Places that currently need attention

- `run_small_examples()`
- `run_scaled_sweep()`
- `run_baseline_comparison()`
- `_run_gbsb_batch()`
- `_run_dsb_batch()`
- `_batched_delta_scan()`

## Expected Outputs

### Small checks

- `artifacts/small_examples.json`

### Reduced sweep

- `artifacts/scaled_sweep.json`
- `artifacts/scaled_sweep.png`
- `artifacts/chaos_scan.png`

### Baseline comparison

- `artifacts/baseline_comparison.json`

### Larger scans

For each instance, the scan writes:

- `artifacts/edge_of_chaos_<instance>_progress.json`
- `artifacts/edge_of_chaos_<instance>_ps_heatmap.json`
- `artifacts/edge_of_chaos_<instance>_ps_heatmap.png`
- `artifacts/edge_of_chaos_<instance>_delta_heatmap.json`
- `artifacts/edge_of_chaos_<instance>_delta_heatmap.png`
- `artifacts/edge_of_chaos_<instance>_overlay.json`
- `artifacts/edge_of_chaos_<instance>_overlay.png`
- `artifacts/edge_of_chaos_<instance>_summary.json`

## Current Results Snapshot

### G6

- Instance: `G6`
- Published target cut: `2178`
- Best local band at fixed `M=1000`: `A = 0.20`
- Peak success probability: `0.853515625`
- Qualitatively consistent with the paper's preferred region near `A ≈ 0.22`

### dense700

- Instance: synthetic dense `700 x 700`, seed `1`
- Fixed `M=3000` best local band: `A = 0.6` to `0.7`
- Peak success probability: `0.041015625`
- This is weaker than the dSB reference on the same synthetic instance
- Important caveat: the target energy is a calibration best value, not a proven optimum

## Diff Summary

### Upstream export diff: `src/simulated_bifurcation/__init__.py`

```diff
diff --git a/src/simulated_bifurcation/__init__.py b/src/simulated_bifurcation/__init__.py
index d959835..be4a2ea 100644
--- a/src/simulated_bifurcation/__init__.py
+++ b/src/simulated_bifurcation/__init__.py
@@ -178,6 +178,14 @@ Create a QUBO instance and minimize it using a GPU to run the SB algorithm
 from . import models
 from .core import Ising, QuadraticPolynomial
 from .optimizer import ConvergenceWarning, get_env, reset_env, set_env
+from .paper_solver import (
+    PaperSBResult,
+    appendix_time_step,
+    coupling_scale_from_matrix,
+    paper_bsb,
+    paper_dsb,
+    paper_gbsb,
+)
 from .simulated_bifurcation import build_model, maximize, minimize
 
 reset_env()
```

### Upstream export diff: `src/simulated_bifurcation/optimizer/__init__.py`

```diff
diff --git a/src/simulated_bifurcation/optimizer/__init__.py b/src/simulated_bifurcation/optimizer/__init__.py
index d3e4be9..7e72e60 100644
--- a/src/simulated_bifurcation/optimizer/__init__.py
+++ b/src/simulated_bifurcation/optimizer/__init__.py
@@ -15,6 +15,7 @@ models:
 """
 
 from .environment import get_env, reset_env, set_env
+from ..paper_solver import PaperSBResult, paper_bsb, paper_dsb, paper_gbsb
 from .simulated_bifurcation_engine import SimulatedBifurcationEngine
 from .simulated_bifurcation_optimizer import (
     ConvergenceWarning,
```

### New upstream file

- `vendor/simulated-bifurcation-algorithm/src/simulated_bifurcation/paper_solver.py`
  - new file, not a patch against upstream
  - contains the paper-faithful solver implementation

### Local harness files to carry over

- `src/gbsb_repro/__init__.py`
- `src/gbsb_repro/exact.py`
- `src/gbsb_repro/experiments.py`
- `src/gbsb_repro/instances.py`
- `src/gbsb_repro/metrics.py`
- `src/gbsb_repro/run_small_examples.py`
- `src/gbsb_repro/run_scaled_sweep.py`
- `src/gbsb_repro/run_baseline_comparison.py`
- `src/gbsb_repro/run_edge_of_chaos_scan.py`
- `tests/test_exact_examples.py`
- `tests/test_instances.py`
- `tests/test_metrics.py`
- `tests/test_paper_solver.py`
- `tests/test_edge_of_chaos.py`

