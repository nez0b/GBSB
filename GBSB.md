# GBSB Mechanism

The paper names the method **GbSB** for "generalized ballistic simulated bifurcation". This repository uses the filename `GBSB.md` because that was the requested deliverable, but the code and notes use the paper's term `GbSB` where precision matters.

## Core Idea

The starting point is ballistic simulated bifurcation (bSB), which evolves continuous oscillator positions `x_i` and momenta `y_i` and reads out Ising spins as `s_i = sgn(x_i)`. In the paper, the update is the symplectic-Euler pair

`y_i(t_{m+1}) = y_i(t_m) - [p_i(t_{m+1}) x_i(t_m) - c \sum_j J_{ij} a_j(t_m)] Δt`

`x_i(t_{m+1}) = x_i(t_m) + y_i(t_{m+1}) Δt`

with inelastic walls at `x_i = ±1`, meaning any overshoot is clipped to `±1` and the corresponding momentum is reset to zero.

For paper bSB, `a_j(t_m) = x_j(t_m)`. For paper dSB, only the interaction term changes and becomes `a_j(t_m) = sgn(x_j(t_m))`. That is the exact distinction implemented in `paper_bsb` versus `paper_dsb`.

## What GbSB Adds

Standard bSB uses a single bifurcation parameter `p(t)` that is annealed from `1` to `0`. GbSB replaces that with a separate `p_i(t)` for each oscillator and updates it by

`p_i(t_{m+1}) = p_i(t_m) - [1 - A x_i(t_m)^2] p_i(t_m) / (M - m)`

where `A` is the nonlinear-control strength.

This matters because the walls create a failure mode: once an oscillator reaches `±1` too early, it can stick there and freeze part of the search into a poor local minimum. The nonlinear factor `1 - A x_i^2` slows the decrease of `p_i` for oscillators already near a wall, so those coordinates stay dynamically active for longer. In the paper's interpretation, this delays premature sticking and materially improves the chance of reaching the optimal spin configuration.

At `A = 0`, the per-spin schedule collapses back to the conventional bSB schedule, which is why the implementation checks `paper_gbsb(..., A=0.0)` against `paper_bsb`.

## Parameterization Used Here

The local implementation follows the paper and appendix directly:

- `x_i(0)` is sampled uniformly in `[-0.1, 0.1]`
- `y_i(0) = 0`
- `p_i(0) = 1`
- `c = 1 / λ_max(J)`
- `Δt = 1.25` for dense random `±1` Ising instances
- The appendix helper for general graphs is also implemented as `appendix_time_step`

The paper also studies chaos through the final-time trajectory distance

`δ(t_M) = sqrt[(1 / 4N) \sum_i (x_i^(1)(t_M) - x_i^(2)(t_M))^2]`

using two nearly identical initial conditions. Large `δ(t_M)` indicates separation of trajectories and therefore chaotic behavior.

## Code Mapping

The paper-faithful solver is implemented in `vendor/simulated-bifurcation-algorithm/src/simulated_bifurcation/paper_solver.py`.

- `paper_bsb` implements the paper's ballistic update
- `paper_dsb` implements the paper's discrete interaction replacement `x -> sgn(x)`
- `paper_gbsb` implements the ballistic update plus the nonlinear `p_i` control
- `coupling_scale_from_matrix` computes `c = 1 / λ_max(J)`
- `appendix_time_step` implements the appendix `Δt` heuristic

The upstream cloned repository remains installed and runnable as the software dSB baseline. That baseline is not equation-identical to the 2025 paper, so the local comparison reports it separately from the paper-faithful `paper_dsb`.

## Local Reduced Reproduction

This environment is CPU-only for practical purposes, so the reproduction target here is not the paper's FPGA timing claim. The local checks focus on correctness and small-scale behavior:

- `artifacts/small_examples.json`
  - exact brute-force optima for three toy Ising / Max-Cut instances
  - all three paper solvers reach the optimum on the selected settings
- `artifacts/scaled_sweep.json`
  - a dense random 20-spin Ising instance with seed `31`
  - exact optimum computed by enumeration
  - GbSB improves sharply over `A=0` on this instance
  - example: at `M=200`, `A=0` gives success probability `0.6836`, `paper dSB` gives `0.7813`, and `A=0.6` gives `0.9766`
- `artifacts/baseline_comparison.json`
  - on the same instance at `M=200`, the upstream dSB baseline gives `0.7852`
  - paper-faithful `paper_gbsb` with `A=0.6` gives `0.9648`

## What Did Not Fully Reproduce

The paper's most striking scientific claim is that performance peaks near the edge of chaos. On the reduced 20-spin instance used here, the success-vs-`A` effect is visible, but the chaos proxy is less clean than in the paper's large-instance figures:

- `δ(t_M)` stays near zero for `A = 0.0, 0.3, 0.6`
- it becomes nonzero around `A = 1.0`
- very large `A` values become strongly chaotic and also perform badly

So the local result supports the practical tuning story, "moderate nonlinear control helps and too much hurts", but it does not cleanly reproduce the paper's edge-of-chaos boundary at this small exact scale. That limitation is expected: the paper's headline effect was demonstrated on much larger 700 to 2000 variable instances and on dedicated FPGA hardware.
