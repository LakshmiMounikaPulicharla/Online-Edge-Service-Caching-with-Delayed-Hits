"""
main.py  — Quick single-run entry point.

Runs Online-DRL and LL-RC on dataset2 with default parameters
and prints a side-by-side comparison.

For full experiments use:   python experiments.py --all
For one experiment use:     python experiments.py --exp 3
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from loader    import load_dataset, make_Mi_fn, make_li_fn
from simulator import run_simulation

DATA = os.path.join(HERE, "..", "data")


def main():
    dataset = os.path.join(DATA, "dataset2.csv")
    print(f"Loading dataset: {dataset}")
    requests = load_dataset(dataset)
    print(f"  {len(requests)} requests, "
          f"{len(set(r.service_id for r in requests))} unique services\n")

    # Default parameters matching Table II in the paper
    C            = 5
    cpu_limit    = 5.0
    ram_limit    = 1.0
    disk_limit   = 1.0
    uplink_mbps  = 80.0
    downlink_mbps = 240.0
    req_size     = 1000.0
    disk_unit    = "kb"
    theta        = 1.0

    Mi_fn = make_Mi_fn(downlink_mbps, disk_unit)
    li_fn = make_li_fn(uplink_mbps, req_size)

    print("Running Online-DRL ...")
    drl = run_simulation(requests, "drl", C, cpu_limit, ram_limit, disk_limit,
                         Mi_fn, li_fn, theta=theta)

    print("Running LL-RC ...")
    llrc = run_simulation(requests, "llrc", C, cpu_limit, ram_limit, disk_limit,
                          Mi_fn, li_fn)

    # Print comparison
    print(f"\n{'Metric':<22} {'Online-DRL':>15} {'LL-RC':>15}")
    print("─" * 54)
    for key in ("total_latency", "total_cost", "hits", "delayed_hits", "misses"):
        print(f"{key:<22} {drl[key]:>15.4f} {llrc[key]:>15.4f}")

    if llrc["total_latency"] > 0:
        lat_pct = (drl["total_latency"] - llrc["total_latency"]) / llrc["total_latency"] * 100
        print(f"\nDRL latency is {lat_pct:+.2f}% vs LL-RC")
    if llrc["total_cost"] > 0:
        cost_pct = (drl["total_cost"] - llrc["total_cost"]) / llrc["total_cost"] * 100
        print(f"DRL cost is {cost_pct:+.2f}% vs LL-RC")

    print("\nDone. Run  python experiments.py --all  for all 16 experiments.")


if __name__ == "__main__":
    main()
