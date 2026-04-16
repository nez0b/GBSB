from __future__ import annotations

from pathlib import Path

import torch

import gbsb_repro.experiments as experiments
from gbsb_repro.instances import BenchmarkInstance


def test_run_edge_of_chaos_scan_smoke(tmp_path: Path, monkeypatch) -> None:
    J = torch.tensor(
        [
            [0.0, 1.0, -1.0, 0.0],
            [1.0, 0.0, 1.0, -1.0],
            [-1.0, 1.0, 0.0, 1.0],
            [0.0, -1.0, 1.0, 0.0],
        ],
        dtype=torch.float64,
    )
    instance = BenchmarkInstance(
        name="dense700",
        J=J,
        description="Tiny smoke-test instance using the dense700 config path.",
        objective_kind="energy",
    )
    config = experiments.EdgeOfChaosConfig(
        instance_name="dense700",
        coarse_steps=[20, 40],
        coarse_As=[0.0, 0.2],
        fine_steps=30,
        fine_As=[0.0, 0.1, 0.2],
        success_reps_coarse=16,
        success_reps_fine=16,
        delta_pairs=8,
        agents_per_batch=8,
        reference_steps=30,
        reference_As=[0.0, 0.2],
        reference_reps=16,
    )

    monkeypatch.setattr(experiments, "ARTIFACTS_DIR", tmp_path)
    monkeypatch.setitem(experiments.EDGE_OF_CHAOS_CONFIGS, "dense700", config)
    monkeypatch.setattr(experiments, "_load_instance_for_scan", lambda instance_name: instance)

    summary = experiments.run_edge_of_chaos_scan("dense700")

    assert summary["instance"]["n_spins"] == 4
    assert "best_band" in summary
    assert (tmp_path / "edge_of_chaos_dense700_progress.json").exists()
    assert (tmp_path / "edge_of_chaos_dense700_summary.json").exists()
    assert (tmp_path / "edge_of_chaos_dense700_ps_heatmap.png").exists()
