from __future__ import annotations

import torch

from simulated_bifurcation import coupling_scale_from_matrix, paper_bsb, paper_dsb, paper_gbsb


def test_gbsb_with_zero_control_matches_bsb() -> None:
    J = torch.tensor(
        [
            [0.0, 1.0, -1.0],
            [1.0, 0.0, 0.5],
            [-1.0, 0.5, 0.0],
        ],
        dtype=torch.float64,
    )
    x0 = torch.tensor(
        [
            [0.05, -0.04],
            [0.02, 0.03],
            [-0.01, 0.06],
        ],
        dtype=torch.float64,
    )
    y0 = torch.zeros_like(x0)
    p0 = torch.ones_like(x0)
    common = {
        "steps": 12,
        "agents": 2,
        "time_step": 0.8,
        "coupling_scale": coupling_scale_from_matrix(J),
        "initial_position": x0,
        "initial_momentum": y0,
        "initial_pressure": p0,
    }
    bsb = paper_bsb(J, **common)
    gbsb = paper_gbsb(J, A=0.0, **common)
    assert torch.allclose(bsb.positions, gbsb.positions)
    assert torch.allclose(bsb.momenta, gbsb.momenta)
    assert torch.allclose(bsb.pressures, gbsb.pressures)


def test_dsb_uses_discrete_interaction_term() -> None:
    J = torch.tensor(
        [
            [0.0, 1.0],
            [1.0, 0.0],
        ],
        dtype=torch.float64,
    )
    x0 = torch.tensor([[0.2], [-0.4]], dtype=torch.float64)
    y0 = torch.zeros_like(x0)
    c = coupling_scale_from_matrix(J)
    bsb = paper_bsb(
        J,
        steps=1,
        agents=1,
        time_step=0.5,
        coupling_scale=c,
        initial_position=x0,
        initial_momentum=y0,
    )
    dsb = paper_dsb(
        J,
        steps=1,
        agents=1,
        time_step=0.5,
        coupling_scale=c,
        initial_position=x0,
        initial_momentum=y0,
    )
    assert not torch.allclose(bsb.positions, dsb.positions)


def test_walls_clamp_positions_and_zero_momentum() -> None:
    J = torch.zeros((1, 1), dtype=torch.float64)
    result = paper_bsb(
        J,
        steps=1,
        agents=1,
        time_step=1.0,
        coupling_scale=0.0,
        initial_position=torch.tensor([[0.9]], dtype=torch.float64),
        initial_momentum=torch.tensor([[0.5]], dtype=torch.float64),
    )
    assert torch.equal(result.positions, torch.tensor([[1.0]], dtype=torch.float64))
    assert torch.equal(result.momenta, torch.tensor([[0.0]], dtype=torch.float64))
