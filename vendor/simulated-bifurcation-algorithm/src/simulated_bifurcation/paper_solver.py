from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import torch


PaperMode = Literal["ballistic", "discrete"]


def _sample_spins(position: torch.Tensor) -> torch.Tensor:
    return torch.where(position >= 0.0, 1.0, -1.0).to(position.dtype)


def _prepare_matrix(
    J: torch.Tensor | list[list[float]],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    matrix = torch.as_tensor(J, dtype=dtype, device=device)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Expected J to be a square matrix.")
    matrix = (matrix + matrix.t()) / 2.0
    matrix.fill_diagonal_(0.0)
    return matrix


def coupling_scale_from_matrix(J: torch.Tensor | list[list[float]]) -> float:
    matrix = torch.as_tensor(J, dtype=torch.float64)
    eigenvalues = torch.linalg.eigvalsh(matrix)
    lambda_max = float(eigenvalues[-1].item())
    if lambda_max <= 0.0:
        raise ValueError("Expected J to have a positive largest eigenvalue.")
    return 1.0 / lambda_max


def appendix_time_step(
    J: torch.Tensor | list[list[float]],
    *,
    dt_scale: float = 1.25,
) -> float:
    matrix = torch.as_tensor(J, dtype=torch.float64)
    eigenvalues = torch.linalg.eigvalsh(matrix)
    lambda_max = float(eigenvalues[-1].item())
    lambda_min = float(eigenvalues[0].item())
    if lambda_max <= 0.0:
        raise ValueError("Expected J to have a positive largest eigenvalue.")
    return dt_scale * (2.0 / (1.0 - lambda_min / lambda_max)) ** 0.5


def ising_energy(J: torch.Tensor, spins: torch.Tensor) -> torch.Tensor:
    matrix = J if isinstance(J, torch.Tensor) else torch.as_tensor(J)
    if spins.ndim == 1:
        return -0.5 * spins @ (matrix @ spins)
    return -0.5 * torch.sum(spins * (matrix @ spins), dim=0)


@dataclass(slots=True)
class PaperSBResult:
    mode: PaperMode
    steps: int
    time_step: float
    coupling_scale: float
    nonlinear_control: float
    positions: torch.Tensor
    momenta: torch.Tensor
    pressures: torch.Tensor
    spins: torch.Tensor
    energies: torch.Tensor
    position_trace: Optional[torch.Tensor] = None
    momentum_trace: Optional[torch.Tensor] = None
    pressure_trace: Optional[torch.Tensor] = None

    def best_agent_index(self) -> int:
        return int(torch.argmin(self.energies).item())

    def best_spins(self) -> torch.Tensor:
        return self.spins[:, self.best_agent_index()]

    def best_energy(self) -> float:
        return float(self.energies[self.best_agent_index()].item())


def run_paper_sb(
    J: torch.Tensor | list[list[float]],
    *,
    mode: PaperMode,
    steps: int,
    agents: int = 1,
    time_step: float = 1.25,
    coupling_scale: Optional[float] = None,
    A: float = 0.0,
    seed: Optional[int] = None,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
    track_trajectory: bool = False,
    initial_position: Optional[torch.Tensor] = None,
    initial_momentum: Optional[torch.Tensor] = None,
    initial_pressure: Optional[torch.Tensor] = None,
) -> PaperSBResult:
    if steps <= 0:
        raise ValueError("steps must be positive.")
    if agents <= 0:
        raise ValueError("agents must be positive.")
    if mode not in ("ballistic", "discrete"):
        raise ValueError(f"Unknown paper SB mode: {mode}.")

    target_device = torch.device(device)
    matrix = _prepare_matrix(J, dtype=dtype, device=target_device)
    n_spins = matrix.shape[0]
    c = coupling_scale if coupling_scale is not None else coupling_scale_from_matrix(matrix)

    if seed is not None:
        torch.manual_seed(seed)

    if initial_position is None:
        position = (torch.rand((n_spins, agents), dtype=dtype, device=target_device) - 0.5) * 0.2
    else:
        position = torch.as_tensor(initial_position, dtype=dtype, device=target_device).clone()
        if position.shape != (n_spins, agents):
            raise ValueError(
                f"Expected initial_position shape {(n_spins, agents)}, got {tuple(position.shape)}."
            )

    if initial_momentum is None:
        momentum = torch.zeros((n_spins, agents), dtype=dtype, device=target_device)
    else:
        momentum = torch.as_tensor(initial_momentum, dtype=dtype, device=target_device).clone()
        if momentum.shape != (n_spins, agents):
            raise ValueError(
                f"Expected initial_momentum shape {(n_spins, agents)}, got {tuple(momentum.shape)}."
            )

    if initial_pressure is None:
        pressure = torch.ones((n_spins, agents), dtype=dtype, device=target_device)
    else:
        pressure = torch.as_tensor(initial_pressure, dtype=dtype, device=target_device).clone()
        if pressure.shape != (n_spins, agents):
            raise ValueError(
                f"Expected initial_pressure shape {(n_spins, agents)}, got {tuple(initial_pressure.shape)}."
            )

    position_trace = [] if track_trajectory else None
    momentum_trace = [] if track_trajectory else None
    pressure_trace = [] if track_trajectory else None

    for step in range(steps):
        if track_trajectory:
            position_trace.append(position.clone())
            momentum_trace.append(momentum.clone())
            pressure_trace.append(pressure.clone())

        remaining_steps = steps - step
        pressure = pressure - (1.0 - A * position.square()) * pressure / remaining_steps

        if mode == "ballistic":
            activation = position
        else:
            activation = _sample_spins(position)

        interaction = matrix @ activation
        momentum = momentum - pressure * position * time_step + c * interaction * time_step
        position = position + momentum * time_step

        wall_mask = position.abs() > 1.0
        if wall_mask.any():
            momentum = torch.where(wall_mask, torch.zeros_like(momentum), momentum)
            position = torch.where(wall_mask, _sample_spins(position), position)

    if track_trajectory:
        position_trace.append(position.clone())
        momentum_trace.append(momentum.clone())
        pressure_trace.append(pressure.clone())

    spins = _sample_spins(position)
    energies = ising_energy(matrix, spins)
    return PaperSBResult(
        mode=mode,
        steps=steps,
        time_step=time_step,
        coupling_scale=float(c),
        nonlinear_control=float(A),
        positions=position,
        momenta=momentum,
        pressures=pressure,
        spins=spins,
        energies=energies,
        position_trace=torch.stack(position_trace) if track_trajectory else None,
        momentum_trace=torch.stack(momentum_trace) if track_trajectory else None,
        pressure_trace=torch.stack(pressure_trace) if track_trajectory else None,
    )


def paper_bsb(
    J: torch.Tensor | list[list[float]],
    *,
    steps: int,
    agents: int = 1,
    time_step: float = 1.25,
    coupling_scale: Optional[float] = None,
    seed: Optional[int] = None,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
    track_trajectory: bool = False,
    initial_position: Optional[torch.Tensor] = None,
    initial_momentum: Optional[torch.Tensor] = None,
    initial_pressure: Optional[torch.Tensor] = None,
) -> PaperSBResult:
    return run_paper_sb(
        J,
        mode="ballistic",
        steps=steps,
        agents=agents,
        time_step=time_step,
        coupling_scale=coupling_scale,
        A=0.0,
        seed=seed,
        dtype=dtype,
        device=device,
        track_trajectory=track_trajectory,
        initial_position=initial_position,
        initial_momentum=initial_momentum,
        initial_pressure=initial_pressure,
    )


def paper_dsb(
    J: torch.Tensor | list[list[float]],
    *,
    steps: int,
    agents: int = 1,
    time_step: float = 1.25,
    coupling_scale: Optional[float] = None,
    seed: Optional[int] = None,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
    track_trajectory: bool = False,
    initial_position: Optional[torch.Tensor] = None,
    initial_momentum: Optional[torch.Tensor] = None,
    initial_pressure: Optional[torch.Tensor] = None,
) -> PaperSBResult:
    return run_paper_sb(
        J,
        mode="discrete",
        steps=steps,
        agents=agents,
        time_step=time_step,
        coupling_scale=coupling_scale,
        A=0.0,
        seed=seed,
        dtype=dtype,
        device=device,
        track_trajectory=track_trajectory,
        initial_position=initial_position,
        initial_momentum=initial_momentum,
        initial_pressure=initial_pressure,
    )


def paper_gbsb(
    J: torch.Tensor | list[list[float]],
    *,
    steps: int,
    A: float,
    agents: int = 1,
    time_step: float = 1.25,
    coupling_scale: Optional[float] = None,
    seed: Optional[int] = None,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
    track_trajectory: bool = False,
    initial_position: Optional[torch.Tensor] = None,
    initial_momentum: Optional[torch.Tensor] = None,
    initial_pressure: Optional[torch.Tensor] = None,
) -> PaperSBResult:
    return run_paper_sb(
        J,
        mode="ballistic",
        steps=steps,
        agents=agents,
        time_step=time_step,
        coupling_scale=coupling_scale,
        A=A,
        seed=seed,
        dtype=dtype,
        device=device,
        track_trajectory=track_trajectory,
        initial_position=initial_position,
        initial_momentum=initial_momentum,
        initial_pressure=initial_pressure,
    )
