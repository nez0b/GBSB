# GBSB Reproduction

This workspace reproduces the generalized ballistic simulated bifurcation method from `refs/arXiv-2508.17655v5/` on exact small examples, a reduced dense random Ising sweep, and larger edge-of-chaos scans on `dense700` and `G6`.

## Commands

```bash
uv run pytest
uv run python -m gbsb_repro.run_small_examples
uv run python -m gbsb_repro.run_scaled_sweep
uv run python -m gbsb_repro.run_baseline_comparison
uv run python -m gbsb_repro.run_edge_of_chaos_scan --instance dense700
uv run python -m gbsb_repro.run_edge_of_chaos_scan --instance G6
uv run python -m gbsb_repro.run_edge_of_chaos_scan
```

Generated outputs are written to `artifacts/`.

Larger scans also write incremental checkpoints to `artifacts/edge_of_chaos_<instance>_progress.json` so long CPU runs can be monitored before the final plots and summaries are complete.

Benchmark inputs live under `benchmarks/`:

- `benchmarks/gset/G6` is included.
- `benchmarks/generated/` stores the persisted synthetic `dense700` instance.
- `benchmarks/k2000/` is optional and accepts `k2000.pt`, `k2000.csv`, or `k2000.csv.gz`.
