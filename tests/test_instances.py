from __future__ import annotations

import gzip
from pathlib import Path

import torch

from gbsb_repro.instances import load_dense700, load_gset_instance, load_k2000_instance


def test_load_dense700_is_reproducible(tmp_path: Path) -> None:
    first = load_dense700(seed=7, root=tmp_path)
    second = load_dense700(seed=7, root=tmp_path)
    assert first.J.shape == (700, 700)
    assert torch.equal(first.J, second.J)
    assert torch.equal(first.J, first.J.t())
    assert torch.allclose(torch.diagonal(first.J), torch.zeros(700, dtype=torch.float64))


def test_load_gset_instance_parses_edge_list(tmp_path: Path) -> None:
    graph_path = tmp_path / "G6"
    graph_path.write_text("3 2\n1 2 1\n2 3 -1\n", encoding="utf-8")
    instance = load_gset_instance("G6", root=tmp_path)
    expected = torch.tensor(
        [
            [0.0, -1.0, 0.0],
            [-1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=torch.float64,
    )
    assert torch.equal(instance.J, expected)
    assert instance.objective_target == 2178.0


def test_load_k2000_missing_file_raises_clear_error(tmp_path: Path) -> None:
    missing = tmp_path / "missing.csv"
    try:
        load_k2000_instance(missing)
    except FileNotFoundError as exc:
        assert "No local K2000 matrix found" in str(exc)
    else:
        raise AssertionError("Expected a FileNotFoundError for missing K2000 input.")


def test_load_k2000_csv_gz(tmp_path: Path) -> None:
    matrix_path = tmp_path / "k2000.csv.gz"
    with gzip.open(matrix_path, "wt", encoding="utf-8") as handle:
        handle.write("0,1\n1,0\n")
    instance = load_k2000_instance(matrix_path)
    expected = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)
    assert torch.equal(instance.J, expected)
