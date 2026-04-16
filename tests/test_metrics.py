from __future__ import annotations

import torch

from gbsb_repro.metrics import batched_chaos_distances, cut_value_from_ising


def test_cut_value_from_ising_supports_batched_spins() -> None:
    J = -torch.tensor(
        [
            [0.0, 1.0],
            [1.0, 0.0],
        ],
        dtype=torch.float64,
    )
    spins = torch.tensor(
        [
            [1.0, 1.0],
            [-1.0, 1.0],
        ],
        dtype=torch.float64,
    )
    values = cut_value_from_ising(J, spins)
    assert torch.allclose(values, torch.tensor([1.0, 0.0], dtype=torch.float64))


def test_batched_chaos_distances_matches_manual_formula() -> None:
    position_a = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    position_b = torch.tensor([[0.0, 0.0], [0.0, -1.0]], dtype=torch.float64)
    expected = torch.tensor(
        [
            ((1.0**2 + 0.0**2) / 8.0) ** 0.5,
            ((0.0**2 + 2.0**2) / 8.0) ** 0.5,
        ],
        dtype=torch.float64,
    )
    assert torch.allclose(batched_chaos_distances(position_a, position_b), expected)
