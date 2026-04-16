from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = ROOT / "artifacts"
BENCHMARKS_DIR = ROOT / "benchmarks"


def main() -> None:
    print("Use `uv run python -m gbsb_repro.run_small_examples` or the other run modules.")
