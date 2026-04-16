from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Literal

import matplotlib.pyplot as plt
import torch
from simulated_bifurcation import (
    appendix_time_step,
    coupling_scale_from_matrix,
    paper_bsb,
    paper_dsb,
    paper_gbsb,
)
from simulated_bifurcation.core import Ising as BaselineIsing
from simulated_bifurcation.optimizer import reset_env, set_env

from . import ARTIFACTS_DIR
from .exact import exact_ground_state
from .instances import (
    BenchmarkInstance,
    load_dense700,
    load_named_benchmark,
    load_gset_instance,
    make_dense_random_ising,
    small_examples,
)
from .metrics import (
    batched_chaos_distances,
    chaos_distance,
    cut_value_from_ising,
    success_probability,
    time_to_solution,
    to_serializable,
)


@dataclass(slots=True)
class EdgeOfChaosConfig:
    instance_name: str
    coarse_steps: list[int]
    coarse_As: list[float]
    fine_steps: int
    fine_As: list[float]
    success_reps_coarse: int
    success_reps_fine: int
    delta_pairs: int
    agents_per_batch: int = 256
    reference_steps: int | None = None
    reference_As: list[float] | None = None
    reference_reps: int = 1024


EDGE_OF_CHAOS_CONFIGS: dict[str, EdgeOfChaosConfig] = {
    "dense700": EdgeOfChaosConfig(
        instance_name="dense700",
        coarse_steps=[1000, 2000, 3000, 4000, 5000],
        coarse_As=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2],
        fine_steps=3000,
        fine_As=[round(value * 0.05, 2) for value in range(0, 25)],
        success_reps_coarse=256,
        success_reps_fine=512,
        delta_pairs=100,
        agents_per_batch=256,
        reference_steps=3000,
        reference_As=[0.0, 0.2, 0.3, 0.4, 0.6],
        reference_reps=1024,
    ),
    "G6": EdgeOfChaosConfig(
        instance_name="G6",
        coarse_steps=[400, 700, 1000, 1300, 1600],
        coarse_As=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        fine_steps=1000,
        fine_As=[round(value * 0.02, 2) for value in range(0, 21)],
        success_reps_coarse=256,
        success_reps_fine=512,
        delta_pairs=100,
        agents_per_batch=256,
    ),
}


def ensure_artifacts_dir() -> Path:
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    return ARTIFACTS_DIR


def write_json(filename: str, payload: dict) -> Path:
    output = ensure_artifacts_dir() / filename
    output.write_text(json.dumps(to_serializable(payload), indent=2) + "\n", encoding="utf-8")
    return output


def _log_progress(message: str) -> None:
    print(message, flush=True)


def run_small_examples() -> dict:
    results = {"examples": []}
    configs = {
        "ferromagnet-4": {"steps": 400, "time_step": 1.25, "A": 0.25},
        "frustrated-triangle": {"steps": 250, "time_step": 0.5, "A": 0.2},
        "maxcut-5": {"steps": 400, "time_step": appendix_time_step(small_examples()[2].J), "A": 0.25},
    }
    for index, example in enumerate(small_examples(), start=1):
        optimum = exact_ground_state(example.J)
        config = configs[example.name]
        common = {
            "steps": config["steps"],
            "agents": 64,
            "time_step": config["time_step"],
            "coupling_scale": coupling_scale_from_matrix(example.J),
            "seed": 1000 + index,
        }
        bsb = paper_bsb(example.J, **common)
        dsb = paper_dsb(example.J, **common)
        gbsb = paper_gbsb(example.J, A=config["A"], **common)
        results["examples"].append(
            {
                "name": example.name,
                "description": example.description,
                "optimum_energy": optimum.energy,
                "paper_bsb_best_energy": bsb.best_energy(),
                "paper_dsb_best_energy": dsb.best_energy(),
                "paper_gbsb_best_energy": gbsb.best_energy(),
                "paper_bsb_success_prob": success_probability(bsb.energies, optimum.energy),
                "paper_dsb_success_prob": success_probability(dsb.energies, optimum.energy),
                "paper_gbsb_success_prob": success_probability(gbsb.energies, optimum.energy),
                "optimum_spins": optimum.spins,
            }
        )
    write_json("small_examples.json", results)
    return results


def run_scaled_sweep() -> dict:
    J = make_dense_random_ising(20, seed=31)
    optimum = exact_ground_state(J)
    As = [0.0, 0.3, 0.6, 1.0, 1.5, 2.0]
    Ms = [100, 200, 400, 800, 1600]
    coupling_scale = coupling_scale_from_matrix(J)
    payload: dict = {
        "instance": {
            "n_spins": 20,
            "seed": 31,
            "optimum_energy": optimum.energy,
        },
        "rows": [],
        "paper_dsb_rows": [],
        "chaos_scan": [],
    }

    heatmap = torch.zeros((len(As), len(Ms)), dtype=torch.float64)
    for a_index, A in enumerate(As):
        for m_index, steps in enumerate(Ms):
            start = time.perf_counter()
            result = paper_gbsb(
                J,
                steps=steps,
                agents=256,
                A=A,
                time_step=1.25,
                coupling_scale=coupling_scale,
                seed=steps * 10 + a_index,
            )
            elapsed = time.perf_counter() - start
            success = success_probability(result.energies, optimum.energy)
            heatmap[a_index, m_index] = success
            payload["rows"].append(
                {
                    "A": A,
                    "steps": steps,
                    "success_probability": success,
                    "best_energy": result.best_energy(),
                    "time_to_solution_seconds": time_to_solution(elapsed, success),
                }
            )

    for steps in Ms:
        result = paper_dsb(
            J,
            steps=steps,
            agents=256,
            time_step=1.25,
            coupling_scale=coupling_scale,
            seed=31,
        )
        payload["paper_dsb_rows"].append(
            {
                "steps": steps,
                "success_probability": success_probability(result.energies, optimum.energy),
                "best_energy": result.best_energy(),
            }
        )

    for A in As:
        torch.manual_seed(1)
        x1 = torch.where(torch.rand((20, 1)) > 0.5, 0.1, -0.1).to(torch.float64)
        x2 = x1 + torch.where(torch.rand((20, 1)) > 0.5, 2.0e-6, -2.0e-6).to(torch.float64)
        traj_1 = paper_gbsb(
            J,
            steps=800,
            A=A,
            agents=1,
            time_step=1.25,
            coupling_scale=coupling_scale,
            initial_position=x1,
            initial_momentum=torch.zeros_like(x1),
            track_trajectory=False,
        )
        traj_2 = paper_gbsb(
            J,
            steps=800,
            A=A,
            agents=1,
            time_step=1.25,
            coupling_scale=coupling_scale,
            initial_position=x2,
            initial_momentum=torch.zeros_like(x2),
            track_trajectory=False,
        )
        payload["chaos_scan"].append(
            {
                "A": A,
                "delta_tM": chaos_distance(traj_1.positions[:, 0], traj_2.positions[:, 0]),
            }
        )

    artifacts = ensure_artifacts_dir()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for a_index, A in enumerate(As):
        ax.plot(Ms, heatmap[a_index].tolist(), marker="o", label=f"A={A:.1f}")
    ax.plot(
        Ms,
        [row["success_probability"] for row in payload["paper_dsb_rows"]],
        color="black",
        linestyle="--",
        linewidth=1.2,
        marker="s",
        label="paper dSB",
    )
    ax.set_xlabel("Steps M")
    ax.set_ylabel("Success probability")
    ax.set_title("Scaled GbSB sweep on a dense 20-spin Ising instance")
    ax.set_ylim(0.0, 1.05)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(artifacts / "scaled_sweep.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(
        [row["A"] for row in payload["chaos_scan"]],
        [row["delta_tM"] for row in payload["chaos_scan"]],
        marker="o",
    )
    ax.axhline(2 ** -0.5, color="black", linestyle=":", linewidth=1)
    ax.set_xlabel("A")
    ax.set_ylabel(r"$\delta(t_M)$")
    ax.set_title("Chaos-distance scan at fixed M=800")
    fig.tight_layout()
    fig.savefig(artifacts / "chaos_scan.png", dpi=160)
    plt.close(fig)

    write_json("scaled_sweep.json", payload)
    return payload


def run_baseline_comparison() -> dict:
    J = make_dense_random_ising(20, seed=31)
    optimum = exact_ground_state(J)
    coupling_scale = coupling_scale_from_matrix(J)
    steps = 200
    paper = paper_gbsb(
        J,
        steps=steps,
        agents=256,
        A=0.6,
        time_step=1.25,
        coupling_scale=coupling_scale,
        seed=7001,
    )
    paper_bsb_result = paper_gbsb(
        J,
        steps=steps,
        agents=256,
        A=0.0,
        time_step=1.25,
        coupling_scale=coupling_scale,
        seed=7001,
    )

    torch.manual_seed(7001)
    set_env(time_step=1.25, pressure_slope=float(1.0 / (1.25 * steps)))
    try:
        baseline_spins = BaselineIsing(J).minimize(
            agents=256,
            max_steps=steps,
            mode="discrete",
            heated=False,
            verbose=False,
            early_stopping=False,
        )
    finally:
        reset_env()

    baseline_spins = baseline_spins.to(dtype=torch.float64)
    baseline_matrix = torch.as_tensor(J, dtype=torch.float64)
    baseline_energies = -0.5 * torch.sum(baseline_spins * (baseline_matrix @ baseline_spins), dim=0)
    payload = {
        "instance": {
            "n_spins": 20,
            "seed": 31,
            "optimum_energy": optimum.energy,
        },
        "paper_bsb": {
            "success_probability": success_probability(paper_bsb_result.energies, optimum.energy),
            "best_energy": paper_bsb_result.best_energy(),
        },
        "paper_dsb": {
            "success_probability": success_probability(
                paper_dsb(
                    J,
                    steps=steps,
                    agents=256,
                    time_step=1.25,
                    coupling_scale=coupling_scale,
                    seed=7001,
                ).energies,
                optimum.energy,
            ),
        },
        "paper_gbsb": {
            "A": 0.6,
            "success_probability": success_probability(paper.energies, optimum.energy),
            "best_energy": paper.best_energy(),
        },
        "upstream_dsb_baseline": {
            "success_probability": success_probability(baseline_energies, optimum.energy),
            "best_energy": float(torch.min(baseline_energies).item()),
        },
    }
    write_json("baseline_comparison.json", payload)
    return payload


def _time_step_for_instance(instance: BenchmarkInstance) -> float:
    if instance.name == "dense700":
        return 1.25
    if instance.objective_kind == "cut":
        return appendix_time_step(instance.J, dt_scale=1.25)
    return 1.25


def _objective_values(instance: BenchmarkInstance, spins: torch.Tensor, energies: torch.Tensor) -> torch.Tensor:
    if instance.objective_kind == "cut":
        return cut_value_from_ising(instance.J, spins)
    return energies


def _success_rate_from_values(
    instance: BenchmarkInstance,
    values: torch.Tensor,
    objective_target: float,
) -> float:
    target = torch.tensor(objective_target, dtype=values.dtype, device=values.device)
    if instance.objective_kind == "cut":
        hits = torch.isclose(values, target, atol=1e-9, rtol=1e-7)
        return float(hits.to(torch.float64).mean().item())
    return success_probability(values, objective_target)


def _run_gbsb_batch(
    instance: BenchmarkInstance,
    *,
    steps: int,
    A: float,
    agents: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    result = paper_gbsb(
        instance.J,
        steps=steps,
        agents=agents,
        A=A,
        time_step=_time_step_for_instance(instance),
        coupling_scale=coupling_scale_from_matrix(instance.J),
        seed=seed,
    )
    return result.spins, result.energies


def _run_dsb_batch(
    instance: BenchmarkInstance,
    *,
    steps: int,
    agents: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    result = paper_dsb(
        instance.J,
        steps=steps,
        agents=agents,
        time_step=_time_step_for_instance(instance),
        coupling_scale=coupling_scale_from_matrix(instance.J),
        seed=seed,
    )
    return result.spins, result.energies


def _batched_success_scan(
    instance: BenchmarkInstance,
    *,
    solver: Literal["gbsb", "dsb"],
    steps: int,
    total_reps: int,
    agents_per_batch: int,
    objective_target: float,
    A: float | None = None,
    base_seed: int = 0,
) -> dict:
    batch_count = (total_reps + agents_per_batch - 1) // agents_per_batch
    total_hits = 0
    total_seen = 0
    best_value = None
    total_elapsed = 0.0

    for batch_index in range(batch_count):
        batch_agents = min(agents_per_batch, total_reps - total_seen)
        start = time.perf_counter()
        if solver == "gbsb":
            spins, energies = _run_gbsb_batch(
                instance,
                steps=steps,
                A=float(A if A is not None else 0.0),
                agents=batch_agents,
                seed=base_seed + batch_index,
            )
        else:
            spins, energies = _run_dsb_batch(
                instance,
                steps=steps,
                agents=batch_agents,
                seed=base_seed + batch_index,
            )
        total_elapsed += time.perf_counter() - start
        values = _objective_values(instance, spins, energies)
        target = torch.tensor(objective_target, dtype=values.dtype, device=values.device)
        if instance.objective_kind == "cut":
            hits = torch.isclose(values, target, atol=1e-9, rtol=1e-7)
            batch_best = float(torch.max(values).item())
        else:
            hits = torch.isclose(values, target, atol=1e-9, rtol=1e-7)
            batch_best = float(torch.min(values).item())
        total_hits += int(hits.sum().item())
        total_seen += batch_agents
        if best_value is None:
            best_value = batch_best
        elif instance.objective_kind == "cut":
            best_value = max(best_value, batch_best)
        else:
            best_value = min(best_value, batch_best)

    success_prob = total_hits / total_seen
    return {
        "success_probability": success_prob,
        "best_value": best_value,
        "time_to_solution_seconds": time_to_solution(total_elapsed, success_prob),
        "single_scan_seconds": total_elapsed,
        "repetitions": total_seen,
    }


def _batched_delta_scan(
    instance: BenchmarkInstance,
    *,
    steps: int,
    A: float,
    pairs: int,
    agents_per_batch: int,
    base_seed: int = 0,
) -> dict:
    n_spins = instance.J.shape[0]
    coupling_scale = coupling_scale_from_matrix(instance.J)
    delta_values = []
    batch_count = (pairs + agents_per_batch - 1) // agents_per_batch
    for batch_index in range(batch_count):
        batch_pairs = min(agents_per_batch, pairs - batch_index * agents_per_batch)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(base_seed + batch_index)
        signs = torch.where(
            torch.rand((n_spins, batch_pairs), generator=generator, dtype=torch.float64) > 0.5,
            0.1,
            -0.1,
        )
        epsilon = torch.where(
            torch.rand((n_spins, batch_pairs), generator=generator, dtype=torch.float64) > 0.5,
            2.0e-6,
            -2.0e-6,
        )
        zeros = torch.zeros_like(signs)
        trajectory_1 = paper_gbsb(
            instance.J,
            steps=steps,
            A=A,
            agents=batch_pairs,
            time_step=_time_step_for_instance(instance),
            coupling_scale=coupling_scale,
            initial_position=signs,
            initial_momentum=zeros,
        )
        trajectory_2 = paper_gbsb(
            instance.J,
            steps=steps,
            A=A,
            agents=batch_pairs,
            time_step=_time_step_for_instance(instance),
            coupling_scale=coupling_scale,
            initial_position=signs + epsilon,
            initial_momentum=zeros,
        )
        delta_values.append(batched_chaos_distances(trajectory_1.positions, trajectory_2.positions))

    all_deltas = torch.cat(delta_values)
    return {
        "delta_tM_mean": float(all_deltas.mean().item()),
        "delta_tM_std": float(all_deltas.std(unbiased=False).item()),
        "pairs": int(all_deltas.numel()),
    }


def _reference_best_value(
    instance: BenchmarkInstance,
    config: EdgeOfChaosConfig,
) -> dict:
    if instance.objective_target is not None:
        return {"objective_target": instance.objective_target, "calibration": "published"}
    if config.reference_steps is None or not config.reference_As:
        raise ValueError(f"Missing reference calibration settings for {instance.name}.")

    best_value = None
    calibration_rows = []
    dsb_row = _batched_success_scan(
        instance,
        solver="dsb",
        steps=config.reference_steps,
        total_reps=config.reference_reps,
        agents_per_batch=config.agents_per_batch,
        objective_target=float("inf") if instance.objective_kind == "cut" else float("-inf"),
        base_seed=7000,
    )
    calibration_rows.append(
        {
            "solver": "paper_dsb",
            "steps": config.reference_steps,
            "best_value": dsb_row["best_value"],
        }
    )
    best_value = dsb_row["best_value"]
    for index, A in enumerate(config.reference_As):
        row = _batched_success_scan(
            instance,
            solver="gbsb",
            steps=config.reference_steps,
            A=A,
            total_reps=config.reference_reps,
            agents_per_batch=config.agents_per_batch,
            objective_target=float("inf") if instance.objective_kind == "cut" else float("-inf"),
            base_seed=8000 + 100 * index,
        )
        calibration_rows.append(
            {
                "solver": "paper_gbsb",
                "steps": config.reference_steps,
                "A": A,
                "best_value": row["best_value"],
            }
        )
        if instance.objective_kind == "cut":
            best_value = max(best_value, row["best_value"])
        else:
            best_value = min(best_value, row["best_value"])
    return {"objective_target": best_value, "calibration": calibration_rows}


def _best_band(fine_rows: list[dict]) -> dict:
    max_ps = max(row["success_probability"] for row in fine_rows)
    chaos_ceiling = 2 ** -0.5
    candidates = [
        row
        for row in fine_rows
        if row["success_probability"] >= 0.9 * max_ps and 1.0e-6 < row["delta_tM"] < chaos_ceiling
    ]
    if not candidates:
        return {"band_found": False}
    return {
        "band_found": True,
        "A_min": min(row["A"] for row in candidates),
        "A_max": max(row["A"] for row in candidates),
        "max_success_probability": max_ps,
    }


def _plot_heatmap(
    values: torch.Tensor,
    *,
    xs: list[int],
    ys: list[float],
    xlabel: str,
    ylabel: str,
    title: str,
    output: Path,
    cmap: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.8))
    image = ax.imshow(values.detach().cpu().numpy(), origin="lower", aspect="auto", cmap=cmap)
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels(xs)
    ax.set_yticks(range(len(ys)))
    ax.set_yticklabels([f"{value:.2f}" for value in ys])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def _plot_overlay(
    *,
    fine_rows: list[dict],
    dsb_reference: dict,
    title: str,
    output: Path,
    band: dict,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.8))
    xs = [row["A"] for row in fine_rows]
    ps_values = [row["success_probability"] for row in fine_rows]
    delta_values = [row["delta_tM"] for row in fine_rows]
    ax.plot(xs, ps_values, color="tab:blue", marker="o", label="GbSB $P_S$")
    ax.axhline(dsb_reference["success_probability"], color="tab:blue", linestyle="--", label="dSB $P_S$")
    ax.set_xlabel("A")
    ax.set_ylabel("Success probability", color="tab:blue")
    ax.tick_params(axis="y", labelcolor="tab:blue")
    ax.set_ylim(0.0, 1.05)

    ax2 = ax.twinx()
    ax2.plot(xs, delta_values, color="tab:red", marker="s", label=r"$\delta(t_M)$")
    ax2.axhline(2 ** -0.5, color="tab:red", linestyle=":", label=r"$1/\sqrt{2}$")
    ax2.set_ylabel(r"$\delta(t_M)$", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    if band.get("band_found"):
        ax.axvspan(band["A_min"], band["A_max"], color="gold", alpha=0.18)

    lines = ax.get_lines() + ax2.get_lines()
    labels = [line.get_label() for line in lines]
    ax.legend(lines, labels, loc="upper center", ncol=2, fontsize=8)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def _load_instance_for_scan(instance_name: str) -> BenchmarkInstance:
    if instance_name == "dense700":
        return load_dense700()
    if instance_name == "G6":
        return load_gset_instance("G6")
    return load_named_benchmark(instance_name)


def run_edge_of_chaos_scan(instance_name: str) -> dict:
    if instance_name not in EDGE_OF_CHAOS_CONFIGS:
        raise ValueError(f"Unsupported edge-of-chaos config: {instance_name}.")

    config = EDGE_OF_CHAOS_CONFIGS[instance_name]
    instance = _load_instance_for_scan(instance_name)
    _log_progress(f"[{instance.name}] loading reference target")
    reference = _reference_best_value(instance, config)
    objective_target = float(reference["objective_target"])
    stem = f"edge_of_chaos_{instance.name.lower()}"
    write_json(
        f"{stem}_progress.json",
        {
            "stage": "reference",
            "instance": instance.name,
            "objective_target": objective_target,
            "reference": reference,
        },
    )

    coarse_ps = torch.zeros((len(config.coarse_As), len(config.coarse_steps)), dtype=torch.float64)
    coarse_delta = torch.zeros_like(coarse_ps)
    coarse_rows = []

    for a_index, A in enumerate(config.coarse_As):
        _log_progress(f"[{instance.name}] coarse grid A={A:.2f}")
        for m_index, steps in enumerate(config.coarse_steps):
            ps_row = _batched_success_scan(
                instance,
                solver="gbsb",
                steps=steps,
                A=A,
                total_reps=config.success_reps_coarse,
                agents_per_batch=config.agents_per_batch,
                objective_target=objective_target,
                base_seed=100000 + a_index * 1000 + steps,
            )
            delta_row = _batched_delta_scan(
                instance,
                steps=steps,
                A=A,
                pairs=config.delta_pairs,
                agents_per_batch=config.agents_per_batch,
                base_seed=200000 + a_index * 1000 + steps,
            )
            coarse_ps[a_index, m_index] = ps_row["success_probability"]
            coarse_delta[a_index, m_index] = delta_row["delta_tM_mean"]
            coarse_rows.append(
                {
                    "A": A,
                    "steps": steps,
                    "success_probability": ps_row["success_probability"],
                    "best_value": ps_row["best_value"],
                    "delta_tM": delta_row["delta_tM_mean"],
                    "delta_tM_std": delta_row["delta_tM_std"],
                    "time_to_solution_seconds": ps_row["time_to_solution_seconds"],
                }
            )
        write_json(
            f"{stem}_progress.json",
            {
                "stage": "coarse",
                "instance": instance.name,
                "completed_A": A,
                "coarse_rows": coarse_rows,
            },
        )

    dsb_rows = []
    _log_progress(f"[{instance.name}] dSB reference sweep")
    for steps in config.coarse_steps:
        row = _batched_success_scan(
            instance,
            solver="dsb",
            steps=steps,
            total_reps=config.success_reps_coarse,
            agents_per_batch=config.agents_per_batch,
            objective_target=objective_target,
            base_seed=300000 + steps,
        )
        dsb_rows.append(
            {
                "steps": steps,
                "success_probability": row["success_probability"],
                "best_value": row["best_value"],
                "time_to_solution_seconds": row["time_to_solution_seconds"],
            }
        )
    write_json(
        f"{stem}_progress.json",
        {
            "stage": "dsb_reference",
            "instance": instance.name,
            "coarse_rows": coarse_rows,
            "paper_dsb_rows": dsb_rows,
        },
    )

    fine_rows = []
    for index, A in enumerate(config.fine_As):
        _log_progress(f"[{instance.name}] fine scan A={A:.2f}")
        ps_row = _batched_success_scan(
            instance,
            solver="gbsb",
            steps=config.fine_steps,
            A=A,
            total_reps=config.success_reps_fine,
            agents_per_batch=config.agents_per_batch,
            objective_target=objective_target,
            base_seed=400000 + index,
        )
        delta_row = _batched_delta_scan(
            instance,
            steps=config.fine_steps,
            A=A,
            pairs=config.delta_pairs,
            agents_per_batch=config.agents_per_batch,
            base_seed=500000 + index,
        )
        fine_rows.append(
            {
                "A": A,
                "steps": config.fine_steps,
                "success_probability": ps_row["success_probability"],
                "best_value": ps_row["best_value"],
                "delta_tM": delta_row["delta_tM_mean"],
                "delta_tM_std": delta_row["delta_tM_std"],
                "time_to_solution_seconds": ps_row["time_to_solution_seconds"],
            }
        )
        write_json(
            f"{stem}_progress.json",
            {
                "stage": "fine",
                "instance": instance.name,
                "last_A": A,
                "coarse_rows": coarse_rows,
                "paper_dsb_rows": dsb_rows,
                "fine_rows": fine_rows,
            },
        )

    band = _best_band(fine_rows)
    summary = {
        "instance": {
            "name": instance.name,
            "n_spins": int(instance.J.shape[0]),
            "objective_kind": instance.objective_kind,
            "objective_target": objective_target,
            "description": instance.description,
            "time_step": _time_step_for_instance(instance),
        },
        "config": to_serializable(asdict(config)),
        "reference": reference,
        "coarse_rows": coarse_rows,
        "paper_dsb_rows": dsb_rows,
        "fine_rows": fine_rows,
        "best_band": band,
    }

    artifacts = ensure_artifacts_dir()
    _log_progress(f"[{instance.name}] writing plots and summaries")
    _plot_heatmap(
        coarse_ps,
        xs=config.coarse_steps,
        ys=config.coarse_As,
        xlabel="Steps M",
        ylabel="A",
        title=f"{instance.name} GbSB success probability",
        output=artifacts / f"{stem}_ps_heatmap.png",
        cmap="viridis",
    )
    _plot_heatmap(
        coarse_delta,
        xs=config.coarse_steps,
        ys=config.coarse_As,
        xlabel="Steps M",
        ylabel="A",
        title=f"{instance.name} chaos distance",
        output=artifacts / f"{stem}_delta_heatmap.png",
        cmap="magma",
    )
    dsb_reference = max(dsb_rows, key=lambda row: row["success_probability"])
    _plot_overlay(
        fine_rows=fine_rows,
        dsb_reference=dsb_reference,
        title=f"{instance.name} fixed-M overlay at M={config.fine_steps}",
        output=artifacts / f"{stem}_overlay.png",
        band=band,
    )

    write_json(f"{stem}_ps_heatmap.json", {"rows": coarse_rows, "paper_dsb_rows": dsb_rows})
    write_json(f"{stem}_delta_heatmap.json", {"rows": coarse_rows})
    write_json(f"{stem}_overlay.json", {"fine_rows": fine_rows, "paper_dsb_reference": dsb_reference, "best_band": band})
    write_json(f"{stem}_summary.json", summary)
    _log_progress(f"[{instance.name}] completed")
    return summary


def run_local_large_graph_suite() -> dict:
    return {
        "dense700": run_edge_of_chaos_scan("dense700"),
        "G6": run_edge_of_chaos_scan("G6"),
    }
