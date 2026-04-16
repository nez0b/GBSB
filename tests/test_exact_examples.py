from __future__ import annotations

import torch

from gbsb_repro.exact import exact_ground_state
from gbsb_repro.instances import small_examples
from simulated_bifurcation import coupling_scale_from_matrix, paper_gbsb


def test_exact_solver_finds_known_ferromagnet_ground_state() -> None:
    ferromagnet = small_examples()[0]
    optimum = exact_ground_state(ferromagnet.J)
    assert optimum.energy == -6.0
    assert torch.all(torch.abs(optimum.spins) == 1.0)


def test_small_example_gbsb_hits_optimum() -> None:
    frustrated = small_examples()[1]
    optimum = exact_ground_state(frustrated.J)
    result = paper_gbsb(
        frustrated.J,
        steps=250,
        A=0.2,
        agents=64,
        time_step=1.0,
        coupling_scale=coupling_scale_from_matrix(frustrated.J),
        seed=1234,
    )
    assert torch.min(result.energies).item() <= optimum.energy + 1e-9
