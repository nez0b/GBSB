from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(slots=True)
class ExactIsingResult:
    spins: torch.Tensor
    energy: float


def exact_ground_state(J: torch.Tensor, *, chunk_size: int = 65536) -> ExactIsingResult:
    matrix = torch.as_tensor(J, dtype=torch.float64, device="cpu")
    n_spins = matrix.shape[0]
    if n_spins > 24:
        raise ValueError("Exact enumeration is capped at 24 spins for this local harness.")

    best_energy = float("inf")
    best_spins: torch.Tensor | None = None
    total_states = 1 << n_spins
    bit_positions = torch.arange(n_spins, dtype=torch.int64)

    for start in range(0, total_states, chunk_size):
        stop = min(start + chunk_size, total_states)
        states = torch.arange(start, stop, dtype=torch.int64).unsqueeze(1)
        bits = ((states >> bit_positions) & 1).to(torch.float64)
        spins = bits * 2.0 - 1.0
        energies = -0.5 * torch.sum(spins * (spins @ matrix), dim=1)
        local_index = int(torch.argmin(energies).item())
        local_energy = float(energies[local_index].item())
        if local_energy < best_energy:
            best_energy = local_energy
            best_spins = spins[local_index].clone()

    assert best_spins is not None
    return ExactIsingResult(spins=best_spins, energy=best_energy)
