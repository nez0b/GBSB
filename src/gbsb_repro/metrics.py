from __future__ import annotations

import math
from typing import Any

import torch


def ising_energy(J: torch.Tensor, spins: torch.Tensor) -> torch.Tensor:
    matrix = torch.as_tensor(J, dtype=spins.dtype, device=spins.device)
    if spins.ndim == 1:
        return -0.5 * spins @ (matrix @ spins)
    return -0.5 * torch.sum(spins * (matrix @ spins), dim=0)


def cut_value_from_ising(J: torch.Tensor, spins: torch.Tensor) -> torch.Tensor:
    weights = -torch.as_tensor(J, dtype=spins.dtype, device=spins.device)
    if spins.ndim == 1:
        outer = spins.unsqueeze(-1) * spins.unsqueeze(-2)
        return 0.25 * torch.sum(weights * (1.0 - outer), dim=(-2, -1))
    outer = spins.unsqueeze(1) * spins.unsqueeze(0)
    return 0.25 * torch.sum(weights.unsqueeze(-1) * (1.0 - outer), dim=(0, 1))


def success_probability(energies: torch.Tensor, optimum_energy: float) -> float:
    optimum = torch.tensor(optimum_energy, dtype=energies.dtype, device=energies.device)
    successes = torch.isclose(energies, optimum, atol=1e-9, rtol=1e-7)
    return float(successes.to(torch.float64).mean().item())


def time_to_solution(single_run_seconds: float, success_prob: float, *, target: float = 0.99) -> float:
    if success_prob <= 0.0:
        return math.inf
    if success_prob >= target:
        return single_run_seconds
    return single_run_seconds * math.log(1.0 - target) / math.log(1.0 - success_prob)


def chaos_distance(position_a: torch.Tensor, position_b: torch.Tensor) -> float:
    n_spins = position_a.shape[0]
    delta = torch.sqrt(torch.sum((position_a - position_b) ** 2) / (4.0 * n_spins))
    return float(delta.item())


def batched_chaos_distances(position_a: torch.Tensor, position_b: torch.Tensor) -> torch.Tensor:
    n_spins = position_a.shape[0]
    return torch.sqrt(torch.sum((position_a - position_b) ** 2, dim=0) / (4.0 * n_spins))


def to_serializable(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: to_serializable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_serializable(item) for item in value]
    if isinstance(value, tuple):
        return [to_serializable(item) for item in value]
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, float):
        if math.isinf(value):
            return "inf"
        return value
    return value
