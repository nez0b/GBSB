from __future__ import annotations

from dataclasses import dataclass
import gzip
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from . import BENCHMARKS_DIR

@dataclass(slots=True)
class ExampleInstance:
    name: str
    J: torch.Tensor
    description: str


@dataclass(slots=True)
class BenchmarkInstance:
    name: str
    J: torch.Tensor
    description: str
    objective_kind: Literal["energy", "cut"]
    objective_target: float | None = None


GSET_BEST_KNOWN_CUTS = {
    "G6": 2178.0,
}


def make_dense_random_ising(n_spins: int, *, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    upper = torch.randint(0, 2, (n_spins, n_spins), generator=generator, dtype=torch.int64)
    upper = upper.triu(diagonal=1)
    matrix = upper + upper.t()
    matrix = matrix.to(torch.float64) * 2.0 - 1.0
    matrix.fill_diagonal_(0.0)
    return matrix


def load_dense700(
    *,
    seed: int = 1,
    root: Path | None = None,
    persist: bool = True,
) -> BenchmarkInstance:
    base_dir = BENCHMARKS_DIR / "generated" if root is None else Path(root)
    matrix_path = base_dir / f"dense700_seed{seed}.pt"
    if matrix_path.exists():
        matrix = torch.load(matrix_path, map_location="cpu")
    else:
        matrix = make_dense_random_ising(700, seed=seed)
        if persist:
            matrix_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(matrix, matrix_path)
    return BenchmarkInstance(
        name="dense700",
        J=matrix.to(torch.float64),
        description=f"Generated 700-spin dense Ising instance with J_ij in {{±1}} and seed {seed}.",
        objective_kind="energy",
    )


def load_gset_instance(
    name: str = "G6",
    *,
    root: Path | None = None,
) -> BenchmarkInstance:
    base_dir = BENCHMARKS_DIR / "gset" if root is None else Path(root)
    graph_path = base_dir / name
    if not graph_path.exists():
        raise FileNotFoundError(
            f"Missing G-set file at {graph_path}. "
            f"Download it from https://web.stanford.edu/~yyye/yyye/Gset/{name}."
        )

    lines = graph_path.read_text(encoding="utf-8").strip().splitlines()
    header = lines[0].split()
    if len(header) != 2:
        raise ValueError(f"Malformed G-set header in {graph_path}.")
    n_vertices = int(header[0])
    matrix = torch.zeros((n_vertices, n_vertices), dtype=torch.float64)
    for line in lines[1:]:
        i_str, j_str, weight_str = line.split()
        i = int(i_str) - 1
        j = int(j_str) - 1
        weight = float(weight_str)
        matrix[i, j] = -weight
        matrix[j, i] = -weight

    return BenchmarkInstance(
        name=name,
        J=matrix,
        description=f"{name} from the Stanford G-set MAX-CUT benchmark.",
        objective_kind="cut",
        objective_target=GSET_BEST_KNOWN_CUTS.get(name),
    )


def load_k2000_instance(path: Path | None = None) -> BenchmarkInstance:
    if path is None:
        candidates = [
            BENCHMARKS_DIR / "k2000" / "k2000.pt",
            BENCHMARKS_DIR / "k2000" / "k2000.csv",
            BENCHMARKS_DIR / "k2000" / "k2000.csv.gz",
        ]
    else:
        candidates = [Path(path)]

    for candidate in candidates:
        if not candidate.exists():
            continue
        if candidate.suffix == ".pt":
            matrix = torch.load(candidate, map_location="cpu").to(torch.float64)
        elif candidate.suffix == ".csv":
            matrix = torch.from_numpy(np.loadtxt(candidate, delimiter=",")).to(torch.float64)
        elif candidate.suffix == ".gz" and candidate.name.endswith(".csv.gz"):
            with gzip.open(candidate, "rt", encoding="utf-8") as handle:
                matrix = torch.from_numpy(np.loadtxt(handle, delimiter=",")).to(torch.float64)
        else:
            raise ValueError(
                f"Unsupported K2000 format at {candidate}. "
                "Use .pt, .csv, or .csv.gz for a dense Ising matrix."
            )
        return BenchmarkInstance(
            name="K2000",
            J=matrix,
            description="Local K2000 matrix for future edge-of-chaos scans.",
            objective_kind="cut",
            objective_target=33337.0,
        )

    raise FileNotFoundError(
        "No local K2000 matrix found. Expected one of "
        "`benchmarks/k2000/k2000.pt`, `benchmarks/k2000/k2000.csv`, or `benchmarks/k2000/k2000.csv.gz`. "
        "Candidate public sources include https://qubosolver.cs.hiroshima-u.ac.jp/files/k2000.csv.gz "
        "and https://qubosolver.cs.hiroshima-u.ac.jp/files/k2000.utm.gz."
    )


def load_named_benchmark(name: str) -> BenchmarkInstance:
    normalized = name.lower()
    if normalized == "dense700":
        return load_dense700()
    if normalized == "g6":
        return load_gset_instance("G6")
    if normalized == "k2000":
        return load_k2000_instance()
    raise ValueError(f"Unknown benchmark instance: {name}.")


def small_examples() -> list[ExampleInstance]:
    ferromagnet = torch.tensor(
        [
            [0.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 0.0],
        ],
        dtype=torch.float64,
    )
    frustrated_triangle = torch.tensor(
        [
            [0.0, 1.0, -1.0],
            [1.0, 0.0, 1.0],
            [-1.0, 1.0, 0.0],
        ],
        dtype=torch.float64,
    )
    small_maxcut = -torch.tensor(
        [
            [0.0, 2.0, 1.0, 0.0, 1.0],
            [2.0, 0.0, 1.0, 2.0, 0.0],
            [1.0, 1.0, 0.0, 1.0, 2.0],
            [0.0, 2.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 2.0, 1.0, 0.0],
        ],
        dtype=torch.float64,
    )
    return [
        ExampleInstance(
            name="ferromagnet-4",
            J=ferromagnet,
            description="Dense ferromagnetic Ising instance with two obvious ground states.",
        ),
        ExampleInstance(
            name="frustrated-triangle",
            J=frustrated_triangle,
            description="Three-spin frustrated instance with competing couplings.",
        ),
        ExampleInstance(
            name="maxcut-5",
            J=small_maxcut,
            description="Five-node weighted Max-Cut expressed as an Ising minimization.",
        ),
    ]
