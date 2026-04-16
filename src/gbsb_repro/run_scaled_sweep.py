from __future__ import annotations

from pprint import pprint

from .experiments import run_scaled_sweep


if __name__ == "__main__":
    pprint(run_scaled_sweep())
