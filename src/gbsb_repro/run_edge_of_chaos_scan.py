from __future__ import annotations

import argparse
from pprint import pprint

from .experiments import run_edge_of_chaos_scan, run_local_large_graph_suite


def main() -> None:
    parser = argparse.ArgumentParser(description="Run larger-graph edge-of-chaos scans.")
    parser.add_argument(
        "--instance",
        action="append",
        choices=["dense700", "G6"],
        help="Run only the selected instance. Repeat to run multiple instances.",
    )
    args = parser.parse_args()

    if not args.instance:
        pprint(run_local_large_graph_suite())
        return

    payload = {instance: run_edge_of_chaos_scan(instance) for instance in args.instance}
    pprint(payload)


if __name__ == "__main__":
    main()
