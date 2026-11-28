"""
experiments.py  —  All 16 experiments from the paper.

Experiments 1-8  : Google dataset (dataset2 by default)
Experiments 9-14 : SHARCNet dataset (sharcnet_1000.csv for 9/10/11/12/13; sharcnet_full for 14)
Experiments 15-16: Synthetic dataset (varying rho and xi)

Run a specific experiment:
    python experiments.py --exp 1
Run all:
    python experiments.py --all
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ── Path setup ────────────────────────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from loader    import load_dataset, make_Mi_fn, make_li_fn, compute_opt_t
from simulator import run_simulation

DATA  = os.path.join(HERE, "..", "data")
FIGS  = os.path.join(HERE, "..", "results", "figures")
LOGS  = os.path.join(HERE, "..", "results", "logs")
os.makedirs(FIGS, exist_ok=True)
os.makedirs(LOGS, exist_ok=True)


# ─────────────────────────────────────────────────────────────────
# Plotting helpers
# ─────────────────────────────────────────────────────────────────

COLORS = {"drl": "#2196F3", "llrc": "#FF9800", "opt": "#4CAF50", "opt_t": "#9C27B0"}
HATCH  = {"drl": "", "llrc": "///", "opt": "xx", "opt_t": ".."}

def _bar_group(ax, x_vals, results_dict, metric, x_labels, ylabel, title,
               broken_y=False, break_ratio=0.6):
    """
    Draw a grouped bar chart.
    results_dict: {label: [values per x_val]}
    broken_y: if True, use a broken y-axis (lower + upper panel).
    """
    n_groups = len(x_vals)
    n_bars   = len(results_dict)
    width    = 0.8 / n_bars
    offsets  = np.linspace(-(n_bars - 1) / 2, (n_bars - 1) / 2, n_bars) * width

    all_vals = [v for vals in results_dict.values() for v in vals]
    max_val  = max(all_vals) if all_vals else 1
    min_val  = min(v for v in all_vals if v > 0) if any(v > 0 for v in all_vals) else 0

    for offset, (label, vals) in zip(offsets, results_dict.items()):
        xs = np.arange(n_groups) + offset
        ax.bar(xs, vals, width=width * 0.9, label=label,
               color=COLORS.get(label, "gray"),
               hatch=HATCH.get(label, ""),
               edgecolor="white", linewidth=0.5, alpha=0.85)

    ax.set_xticks(np.arange(n_groups))
    ax.set_xticklabels([str(v) for v in x_labels], fontsize=8)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=9, pad=4)
    ax.legend(fontsize=7, ncol=min(n_bars, 4))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(
        lambda v, _: f"{v:.2e}" if abs(v) >= 1e4 else f"{v:.1f}"))


def _save_fig(fig, name):
    path = os.path.join(FIGS, name + ".png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


def _log(name, data):
    path = os.path.join(LOGS, name + ".csv")
    pd.DataFrame(data).to_csv(path, index=False)
    print(f"  Logged {path}")


# ─────────────────────────────────────────────────────────────────
# Default parameters (Table II)
# ─────────────────────────────────────────────────────────────────

DEFAULT = dict(
    C           = 5,
    cpu_limit   = 5.0,
    ram_limit   = 1.0,
    disk_limit  = 1.0,
    uplink_mbps = 80.0,
    downlink_mbps = 240.0,
    req_size    = 1000.0,   # Kbits — gives li values comparable in magnitude to Mi
    theta       = 1.0,
    disk_unit   = "kb",     # "kb" for Google, "mb" for SHARCNet
)


def _run_both(requests, C, cpu_lim, ram_lim, disk_lim, uplink, downlink,
              req_size, theta, disk_unit):
    Mi_fn = make_Mi_fn(downlink, disk_unit)
    li_fn = make_li_fn(uplink, req_size)
    drl  = run_simulation(requests, "drl",  C, cpu_lim, ram_lim, disk_lim,
                          Mi_fn, li_fn, theta=theta)
    llrc = run_simulation(requests, "llrc", C, cpu_lim, ram_lim, disk_lim,
                          Mi_fn, li_fn)
    return drl, llrc


def _opt_t(C, n_unique, li):
    """OPTt theoretical latency (Eq 17): (k + 2*n)*l"""
    return compute_opt_t(C, n_unique, li)


# ─────────────────────────────────────────────────────────────────
# Google Dataset Experiments (1-8)
# ─────────────────────────────────────────────────────────────────

def exp1():
    """Experiment 1 — vary cache size C, fixed small T (Google dataset2)."""
    print("\n[Exp 1] Vary C — Google dataset2")
    reqs   = load_dataset(os.path.join(DATA, "dataset2.csv"))
    reqs   = reqs[:2000]   # smaller time horizon as in paper
    C_vals = [1, 3, 5, 7, 9]
    p = DEFAULT.copy()

    costs_drl, costs_llrc = [], []
    lats_drl,  lats_llrc  = [], []
    hits_drl,  hits_llrc  = [], []
    dh_drl                = []
    opt_ts                = []

    n_unique = len(set(r.service_id for r in reqs))
    li       = make_li_fn(p["uplink_mbps"], p["req_size"])(reqs[0])

    for C in C_vals:
        drl, llrc = _run_both(reqs, C, p["cpu_limit"], p["ram_limit"],
                              p["disk_limit"], p["uplink_mbps"],
                              p["downlink_mbps"], p["req_size"],
                              p["theta"], p["disk_unit"])
        costs_drl.append(drl["total_cost"])
        costs_llrc.append(llrc["total_cost"])
        lats_drl.append(drl["total_latency"])
        lats_llrc.append(llrc["total_latency"])
        hits_drl.append(drl["hits"])
        hits_llrc.append(llrc["hits"])
        dh_drl.append(drl["delayed_hits"])
        opt_ts.append(_opt_t(C, n_unique, li))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("Exp 1: Online-DRL vs LL-RC — varying cache size C", fontsize=10)

    _bar_group(axes[0], C_vals, {"drl": costs_drl, "llrc": costs_llrc},
               "total_cost", C_vals, "Cost (μs)", "(a) Cost vs C")
    _bar_group(axes[1], C_vals,
               {"drl": lats_drl, "llrc": lats_llrc, "opt_t": opt_ts},
               "total_latency", C_vals, "Latency (μs)", "(b) Latency vs C")
    _bar_group(axes[2], C_vals,
               {"drl (H)": hits_drl, "llrc (H)": hits_llrc,
                "drl (DH)": dh_drl},
               "hits", C_vals, "Count", "(c) Hits & Delayed Hits vs C")

    axes[2].legend(fontsize=7)
    plt.tight_layout()
    _save_fig(fig, "exp1_vary_C")
    _log("exp1", {"C": C_vals, "cost_drl": costs_drl, "cost_llrc": costs_llrc,
                  "lat_drl": lats_drl, "lat_llrc": lats_llrc, "opt_t": opt_ts})


def exp2():
    """Experiment 2 — vary time horizon T (concatenated Google datasets 0+1+2)."""
    print("\n[Exp 2] Vary T — Google dataset")
    d0 = load_dataset(os.path.join(DATA, "dataset0.csv"))
    d1 = load_dataset(os.path.join(DATA, "dataset1.csv"))
    d2 = load_dataset(os.path.join(DATA, "dataset2.csv"))
    all_reqs = sorted(d0 + d1 + d2, key=lambda r: r.time)

    # Reassign timestamps to be strictly increasing across files
    for i, r in enumerate(all_reqs):
        r.time = float(i + 1)

    T_cuts = [25000, 50000, 75000, len(all_reqs)]
    T_labels = ["DS1", "DS2", "DS3", "DS4"]
    p = DEFAULT.copy()
    p["C"] = 50

    costs_drl, costs_llrc = [], []
    lats_drl,  lats_llrc  = [], []
    hits_drl,  hits_llrc  = [], []
    dh_drl                = []
    opt_ts                = []

    li = make_li_fn(p["uplink_mbps"], p["req_size"])(all_reqs[0])

    for cut, label in zip(T_cuts, T_labels):
        reqs = all_reqs[:cut]
        n_u  = len(set(r.service_id for r in reqs))
        drl, llrc = _run_both(reqs, p["C"], p["cpu_limit"], p["ram_limit"],
                              p["disk_limit"], p["uplink_mbps"],
                              p["downlink_mbps"], p["req_size"],
                              p["theta"], p["disk_unit"])
        costs_drl.append(drl["total_cost"])
        costs_llrc.append(llrc["total_cost"])
        lats_drl.append(drl["total_latency"])
        lats_llrc.append(llrc["total_latency"])
        hits_drl.append(drl["hits"])
        hits_llrc.append(llrc["hits"])
        dh_drl.append(drl["delayed_hits"])
        opt_ts.append(_opt_t(p["C"], n_u, li))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("Exp 2: Online-DRL vs LL-RC — varying time horizon T, C=50", fontsize=10)

    _bar_group(axes[0], T_labels, {"drl": costs_drl, "llrc": costs_llrc},
               "total_cost", T_labels, "Cost (μs)", "(a) Cost vs T")
    _bar_group(axes[1], T_labels,
               {"drl": lats_drl, "llrc": lats_llrc, "opt_t": opt_ts},
               "total_latency", T_labels, "Latency (μs)", "(b) Latency vs T")
    _bar_group(axes[2], T_labels,
               {"drl (H)": hits_drl, "llrc (H)": hits_llrc, "drl (DH)": dh_drl},
               "hits", T_labels, "Count", "(c) Hits & Delayed Hits vs T")

    plt.tight_layout()
    _save_fig(fig, "exp2_vary_T")
    _log("exp2", {"T": T_labels, "cost_drl": costs_drl, "cost_llrc": costs_llrc,
                  "lat_drl": lats_drl, "lat_llrc": lats_llrc, "opt_t": opt_ts})


def exp3():
    """Experiment 3 — vary uplink bandwidth U."""
    print("\n[Exp 3] Vary uplink U — Google dataset2")
    reqs   = load_dataset(os.path.join(DATA, "dataset2.csv"))
    U_vals = [40, 80, 120, 160]
    p = DEFAULT.copy()

    costs_drl, costs_llrc = [], []
    lats_drl,  lats_llrc  = [], []
    hits_drl,  hits_llrc  = [], []
    dh_drl                = []
    opt_ts                = []

    n_unique = len(set(r.service_id for r in reqs))

    for U in U_vals:
        li = make_li_fn(U, p["req_size"])(reqs[0])
        drl, llrc = _run_both(reqs, p["C"], p["cpu_limit"], p["ram_limit"],
                              p["disk_limit"], U,
                              p["downlink_mbps"], p["req_size"],
                              p["theta"], p["disk_unit"])
        costs_drl.append(drl["total_cost"])
        costs_llrc.append(llrc["total_cost"])
        lats_drl.append(drl["total_latency"])
        lats_llrc.append(llrc["total_latency"])
        hits_drl.append(drl["hits"])
        hits_llrc.append(llrc["hits"])
        dh_drl.append(drl["delayed_hits"])
        opt_ts.append(_opt_t(p["C"], n_unique, li))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("Exp 3: Online-DRL vs LL-RC — varying uplink bandwidth U", fontsize=10)

    _bar_group(axes[0], U_vals, {"drl": costs_drl, "llrc": costs_llrc},
               "total_cost", U_vals, "Cost (μs)", "(a) Cost vs U (Mbps)")
    _bar_group(axes[1], U_vals,
               {"drl": lats_drl, "llrc": lats_llrc, "opt_t": opt_ts},
               "total_latency", U_vals, "Latency (μs)", "(b) Latency vs U (Mbps)")
    _bar_group(axes[2], U_vals,
               {"drl (H)": hits_drl, "llrc (H)": hits_llrc, "drl (DH)": dh_drl},
               "hits", U_vals, "Count", "(c) Hits & DH vs U (Mbps)")

    plt.tight_layout()
    _save_fig(fig, "exp3_vary_U")
    _log("exp3", {"U_Mbps": U_vals, "cost_drl": costs_drl, "cost_llrc": costs_llrc,
                  "lat_drl": lats_drl, "lat_llrc": lats_llrc})


def exp4():
    """Experiment 4 — vary downlink bandwidth D."""
    print("\n[Exp 4] Vary downlink D — Google dataset2")
    reqs   = load_dataset(os.path.join(DATA, "dataset2.csv"))
    D_vals = [200, 240, 280, 320]
    p = DEFAULT.copy()
    n_unique = len(set(r.service_id for r in reqs))

    costs_drl, costs_llrc = [], []
    lats_drl,  lats_llrc  = [], []
    hits_drl,  hits_llrc  = [], []
    dh_drl                = []
    opt_ts                = []

    for D in D_vals:
        li = make_li_fn(p["uplink_mbps"], p["req_size"])(reqs[0])
        drl, llrc = _run_both(reqs, p["C"], p["cpu_limit"], p["ram_limit"],
                              p["disk_limit"], p["uplink_mbps"],
                              D, p["req_size"], p["theta"], p["disk_unit"])
        costs_drl.append(drl["total_cost"])
        costs_llrc.append(llrc["total_cost"])
        lats_drl.append(drl["total_latency"])
        lats_llrc.append(llrc["total_latency"])
        hits_drl.append(drl["hits"])
        hits_llrc.append(llrc["hits"])
        dh_drl.append(drl["delayed_hits"])
        opt_ts.append(_opt_t(p["C"], n_unique, li))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("Exp 4: Online-DRL vs LL-RC — varying downlink bandwidth D", fontsize=10)

    _bar_group(axes[0], D_vals, {"drl": costs_drl, "llrc": costs_llrc},
               "total_cost", D_vals, "Cost (μs)", "(a) Cost vs D (Mbps)")
    _bar_group(axes[1], D_vals,
               {"drl": lats_drl, "llrc": lats_llrc, "opt_t": opt_ts},
               "total_latency", D_vals, "Latency (μs)", "(b) Latency vs D (Mbps)")
    _bar_group(axes[2], D_vals,
               {"drl (H)": hits_drl, "llrc (H)": hits_llrc, "drl (DH)": dh_drl},
               "hits", D_vals, "Count", "(c) Hits & DH vs D (Mbps)")

    plt.tight_layout()
    _save_fig(fig, "exp4_vary_D")
    _log("exp4", {"D_Mbps": D_vals, "cost_drl": costs_drl, "cost_llrc": costs_llrc,
                  "lat_drl": lats_drl, "lat_llrc": lats_llrc})


def exp5():
    """Experiment 5 — vary request size."""
    print("\n[Exp 5] Vary request size — Google dataset2")
    reqs       = load_dataset(os.path.join(DATA, "dataset2.csv"))
    size_vals  = [500, 750, 1000, 1250]   # Kbits — paper varies request size (Fig 5)
    p = DEFAULT.copy()
    n_unique   = len(set(r.service_id for r in reqs))

    costs_drl, costs_llrc = [], []
    lats_drl,  lats_llrc  = [], []
    hits_drl,  hits_llrc  = [], []
    dh_drl                = []
    opt_ts                = []

    for rs in size_vals:
        li = make_li_fn(p["uplink_mbps"], rs)(reqs[0])
        drl, llrc = _run_both(reqs, p["C"], p["cpu_limit"], p["ram_limit"],
                              p["disk_limit"], p["uplink_mbps"],
                              p["downlink_mbps"], rs, p["theta"], p["disk_unit"])
        costs_drl.append(drl["total_cost"])
        costs_llrc.append(llrc["total_cost"])
        lats_drl.append(drl["total_latency"])
        lats_llrc.append(llrc["total_latency"])
        hits_drl.append(drl["hits"])
        hits_llrc.append(llrc["hits"])
        dh_drl.append(drl["delayed_hits"])
        opt_ts.append(_opt_t(p["C"], n_unique, li))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("Exp 5: Online-DRL vs LL-RC — varying request size", fontsize=10)

    _bar_group(axes[0], size_vals, {"drl": costs_drl, "llrc": costs_llrc},
               "total_cost", size_vals, "Cost (μs)", "(a) Cost vs request size")
    _bar_group(axes[1], size_vals,
               {"drl": lats_drl, "llrc": lats_llrc, "opt_t": opt_ts},
               "total_latency", size_vals, "Latency (μs)", "(b) Latency vs request size")
    _bar_group(axes[2], size_vals,
               {"drl (H)": hits_drl, "llrc (H)": hits_llrc, "drl (DH)": dh_drl},
               "hits", size_vals, "Count", "(c) Hits & DH vs request size")

    plt.tight_layout()
    _save_fig(fig, "exp5_vary_req_size")
    _log("exp5", {"req_size": size_vals, "lat_drl": lats_drl, "lat_llrc": lats_llrc})


def exp6():
    """Experiment 6 — vary max resource limits (C set large)."""
    print("\n[Exp 6] Vary max resource limits — Google dataset2")
    reqs      = load_dataset(os.path.join(DATA, "dataset2.csv"))
    x_vals    = [0.05, 0.10, 0.15, 0.20]
    p = DEFAULT.copy()
    p["C"] = 50000   # effectively unlimited count

    # Compute per-column medians and max from the dataset
    df = pd.read_csv(os.path.join(DATA, "dataset2.csv"))
    med_cpu  = df["cpu"].median();  max_cpu  = df["cpu"].max()
    med_ram  = df["ram"].median();  max_ram  = df["ram"].max()
    med_disk = df["disk"].median(); max_disk = df["disk"].max()

    costs_drl, costs_llrc = [], []
    lats_drl,  lats_llrc  = [], []
    hits_drl,  hits_llrc  = [], []
    dh_drl                = []

    for x in x_vals:
        cpu_lim  = max(x * med_cpu,  max_cpu)
        ram_lim  = max(x * med_ram,  max_ram)
        disk_lim = max(x * med_disk, max_disk)
        drl, llrc = _run_both(reqs, p["C"], cpu_lim, ram_lim, disk_lim,
                              p["uplink_mbps"], p["downlink_mbps"],
                              p["req_size"], p["theta"], p["disk_unit"])
        costs_drl.append(drl["total_cost"])
        costs_llrc.append(llrc["total_cost"])
        lats_drl.append(drl["total_latency"])
        lats_llrc.append(llrc["total_latency"])
        hits_drl.append(drl["hits"])
        hits_llrc.append(llrc["hits"])
        dh_drl.append(drl["delayed_hits"])

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("Exp 6: Online-DRL vs LL-RC — varying max resource limits", fontsize=10)

    _bar_group(axes[0], x_vals, {"drl": costs_drl, "llrc": costs_llrc},
               "total_cost", x_vals, "Cost (μs)", "(a) Cost vs max limit")
    _bar_group(axes[1], x_vals, {"drl": lats_drl, "llrc": lats_llrc},
               "total_latency", x_vals, "Latency (μs)", "(b) Latency vs max limit")
    _bar_group(axes[2], x_vals,
               {"drl (H)": hits_drl, "llrc (H)": hits_llrc, "drl (DH)": dh_drl},
               "hits", x_vals, "Count", "(c) Hits & DH vs max limit")

    plt.tight_layout()
    _save_fig(fig, "exp6_vary_resource_limits")
    _log("exp6", {"maxlimit_x": x_vals, "lat_drl": lats_drl, "lat_llrc": lats_llrc})


def exp7():
    """Experiment 7 — vary theta (Online-DRL only)."""
    print("\n[Exp 7] Vary θ — Google dataset2, C=10")
    reqs       = load_dataset(os.path.join(DATA, "dataset2.csv"))
    theta_vals = [-5, 0, 5, 10, 15, 20, 25]
    p = DEFAULT.copy()
    p["C"] = 10

    costs_drl = []
    lats_drl  = []
    hits_drl  = []
    dh_drl    = []

    Mi_fn = make_Mi_fn(p["downlink_mbps"], p["disk_unit"])
    li_fn = make_li_fn(p["uplink_mbps"],   p["req_size"])

    for theta in theta_vals:
        # Negative theta treated as 0 in the comparison (clamped)
        t = max(0.0, float(theta))
        res = run_simulation(reqs, "drl", p["C"],
                             p["cpu_limit"], p["ram_limit"], p["disk_limit"],
                             Mi_fn, li_fn, theta=t)
        costs_drl.append(res["total_cost"])
        lats_drl.append(res["total_latency"])
        hits_drl.append(res["hits"])
        dh_drl.append(res["delayed_hits"])

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("Exp 7: Online-DRL — varying θ (cost-latency tradeoff), C=10", fontsize=10)

    axes[0].plot(theta_vals, costs_drl, "o-", color=COLORS["drl"])
    axes[0].set_xlabel("θ"); axes[0].set_ylabel("Cost (μs)"); axes[0].set_title("(a) Cost vs θ")

    axes[1].plot(theta_vals, lats_drl,  "o-", color=COLORS["drl"])
    axes[1].set_xlabel("θ"); axes[1].set_ylabel("Latency (μs)"); axes[1].set_title("(b) Latency vs θ")

    axes[2].plot(theta_vals, hits_drl, "o-", label="Hits",   color=COLORS["drl"])
    axes[2].plot(theta_vals, dh_drl,   "s--", label="DH",  color=COLORS["opt"])
    axes[2].set_xlabel("θ"); axes[2].set_ylabel("Count"); axes[2].set_title("(c) Hits & DH vs θ")
    axes[2].legend(fontsize=7)

    plt.tight_layout()
    _save_fig(fig, "exp7_vary_theta")
    _log("exp7", {"theta": theta_vals, "cost_drl": costs_drl, "lat_drl": lats_drl,
                  "hits": hits_drl, "delayed_hits": dh_drl})


def exp8():
    """Experiment 8 — delayed hits vs uplink and downlink speeds."""
    print("\n[Exp 8] Delayed hits vs U and D — Google dataset2")
    reqs   = load_dataset(os.path.join(DATA, "dataset2.csv"))
    U_vals = [40, 80, 120, 160]
    D_vals = [200, 240, 280, 320]
    p = DEFAULT.copy()
    D_fixed = 320
    U_fixed = 240

    dh_vs_U = []
    for U in U_vals:
        res = run_simulation(reqs, "drl", p["C"],
                             p["cpu_limit"], p["ram_limit"], p["disk_limit"],
                             make_Mi_fn(D_fixed, p["disk_unit"]),
                             make_li_fn(U, p["req_size"]))
        dh_vs_U.append(res["delayed_hits"])

    dh_vs_D = []
    for D in D_vals:
        res = run_simulation(reqs, "drl", p["C"],
                             p["cpu_limit"], p["ram_limit"], p["disk_limit"],
                             make_Mi_fn(D, p["disk_unit"]),
                             make_li_fn(U_fixed, p["req_size"]))
        dh_vs_D.append(res["delayed_hits"])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle("Exp 8: Delayed Hits vs U and D", fontsize=10)

    axes[0].bar(range(len(U_vals)), dh_vs_U, color=COLORS["drl"], alpha=0.8)
    axes[0].set_xticks(range(len(U_vals)));  axes[0].set_xticklabels([str(u) for u in U_vals])
    axes[0].set_xlabel("U (Mbps)"); axes[0].set_ylabel("Delayed Hits")
    axes[0].set_title(f"(a) DH vs U (D={D_fixed} Mbps)")

    axes[1].bar(range(len(D_vals)), dh_vs_D, color=COLORS["llrc"], alpha=0.8)
    axes[1].set_xticks(range(len(D_vals))); axes[1].set_xticklabels([str(d) for d in D_vals])
    axes[1].set_xlabel("D (Mbps)"); axes[1].set_ylabel("Delayed Hits")
    axes[1].set_title(f"(b) DH vs D (U={U_fixed} Mbps)")

    plt.tight_layout()
    _save_fig(fig, "exp8_delayed_hits_U_D")
    _log("exp8", {"U_Mbps": U_vals, "dh_vs_U": dh_vs_U,
                  "D_Mbps": D_vals, "dh_vs_D": dh_vs_D})


# ─────────────────────────────────────────────────────────────────
# SHARCNet Experiments (9-14)
# ─────────────────────────────────────────────────────────────────

# For SHARCNet: disk in MB, so use disk_unit="mb" and larger bandwidths
SN_P = dict(
    C           = 5,
    cpu_limit   = 5000.0,
    ram_limit   = 50000.0,
    disk_limit  = 60000.0,
    uplink_mbps = 327680.0,
    downlink_mbps = 2097152.0,
    req_size    = 1000.0,   # Kbits
    theta       = 1.0,
    disk_unit   = "mb",
)


def _run_both_sn(requests, C, uplink=None, downlink=None, **overrides):
    p = SN_P.copy()
    p.update(overrides)
    if uplink  is not None: p["uplink_mbps"]   = uplink
    if downlink is not None: p["downlink_mbps"] = downlink
    return _run_both(requests, C, p["cpu_limit"], p["ram_limit"],
                     p["disk_limit"], p["uplink_mbps"], p["downlink_mbps"],
                     p["req_size"], p["theta"], p["disk_unit"])


def exp9():
    """Experiment 9 — vary C, SHARCNet 1000 rows."""
    print("\n[Exp 9] Vary C — SHARCNet 1000 rows")
    reqs   = load_dataset(os.path.join(DATA, "sharcnet_1000.csv"))
    C_vals = [1, 5, 10, 15, 20, 25]
    p = SN_P.copy()

    costs_drl, costs_llrc = [], []
    lats_drl,  lats_llrc  = [], []
    hits_drl,  hits_llrc  = [], []
    dh_drl                = []
    opt_ts                = []

    n_unique = len(set(r.service_id for r in reqs))
    li_val   = make_li_fn(p["uplink_mbps"], p["req_size"])(reqs[0])

    for C in C_vals:
        drl, llrc = _run_both_sn(reqs, C)
        costs_drl.append(drl["total_cost"])
        costs_llrc.append(llrc["total_cost"])
        lats_drl.append(drl["total_latency"])
        lats_llrc.append(llrc["total_latency"])
        hits_drl.append(drl["hits"])
        hits_llrc.append(llrc["hits"])
        dh_drl.append(drl["delayed_hits"])
        opt_ts.append(_opt_t(C, n_unique, li_val))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("Exp 9: Online-DRL vs LL-RC — vary C, SHARCNet (1000 rows)", fontsize=10)

    _bar_group(axes[0], C_vals, {"drl": costs_drl, "llrc": costs_llrc},
               "total_cost", C_vals, "Cost (s)", "(a) Cost vs C")
    _bar_group(axes[1], C_vals,
               {"drl": lats_drl, "llrc": lats_llrc, "opt_t": opt_ts},
               "total_latency", C_vals, "Latency (s)", "(b) Latency vs C")
    _bar_group(axes[2], C_vals,
               {"drl (H)": hits_drl, "llrc (H)": hits_llrc, "drl (DH)": dh_drl},
               "hits", C_vals, "Count", "(c) Hits & DH vs C")

    plt.tight_layout()
    _save_fig(fig, "exp9_sn_vary_C")
    _log("exp9", {"C": C_vals, "cost_drl": costs_drl, "cost_llrc": costs_llrc,
                  "lat_drl": lats_drl, "lat_llrc": lats_llrc, "opt_t": opt_ts})


def exp10():
    """Experiment 10 — vary uplink speed, SHARCNet 1000 rows."""
    print("\n[Exp 10] Vary uplink U — SHARCNet 1000 rows")
    reqs   = load_dataset(os.path.join(DATA, "sharcnet_1000.csv"))
    U_vals = [245760, 327680, 409600, 491520, 573440, 655360]
    p = SN_P.copy(); p["C"] = 5
    n_u = len(set(r.service_id for r in reqs))

    costs_drl, costs_llrc = [], []
    lats_drl,  lats_llrc  = [], []
    hits_drl,  hits_llrc  = [], []
    dh_drl                = []
    opt_ts                = []

    for U in U_vals:
        li_val = make_li_fn(U, p["req_size"])(reqs[0])
        drl, llrc = _run_both_sn(reqs, p["C"], uplink=U)
        costs_drl.append(drl["total_cost"])
        costs_llrc.append(llrc["total_cost"])
        lats_drl.append(drl["total_latency"])
        lats_llrc.append(llrc["total_latency"])
        hits_drl.append(drl["hits"])
        hits_llrc.append(llrc["hits"])
        dh_drl.append(drl["delayed_hits"])
        opt_ts.append(_opt_t(p["C"], n_u, li_val))

    xlabels = [f"{u//1000}k" for u in U_vals]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("Exp 10: Online-DRL vs LL-RC — vary uplink U, SHARCNet", fontsize=10)

    _bar_group(axes[0], xlabels, {"drl": costs_drl, "llrc": costs_llrc},
               "total_cost", xlabels, "Cost (s)", "(a) Cost vs U (Mbps)")
    _bar_group(axes[1], xlabels,
               {"drl": lats_drl, "llrc": lats_llrc, "opt_t": opt_ts},
               "total_latency", xlabels, "Latency (s)", "(b) Latency vs U (Mbps)")
    _bar_group(axes[2], xlabels,
               {"drl (H)": hits_drl, "llrc (H)": hits_llrc, "drl (DH)": dh_drl},
               "hits", xlabels, "Count", "(c) Hits & DH vs U")

    plt.tight_layout()
    _save_fig(fig, "exp10_sn_vary_U")
    _log("exp10", {"U_Mbps": U_vals, "lat_drl": lats_drl, "lat_llrc": lats_llrc})


def exp11():
    """Experiment 11 — vary downlink speed, SHARCNet 1000 rows."""
    print("\n[Exp 11] Vary downlink D — SHARCNet 1000 rows")
    reqs   = load_dataset(os.path.join(DATA, "sharcnet_1000.csv"))
    D_vals_mb = [2048000, 2130000, 2211840, 2293760, 2375680, 2457600]
    p = SN_P.copy(); p["C"] = 5
    n_u = len(set(r.service_id for r in reqs))
    li_val = make_li_fn(p["uplink_mbps"], p["req_size"])(reqs[0])

    costs_drl, costs_llrc = [], []
    lats_drl,  lats_llrc  = [], []
    hits_drl,  hits_llrc  = [], []
    dh_drl                = []
    opt_ts                = []

    for D in D_vals_mb:
        drl, llrc = _run_both_sn(reqs, p["C"], downlink=D)
        costs_drl.append(drl["total_cost"])
        costs_llrc.append(llrc["total_cost"])
        lats_drl.append(drl["total_latency"])
        lats_llrc.append(llrc["total_latency"])
        hits_drl.append(drl["hits"])
        hits_llrc.append(llrc["hits"])
        dh_drl.append(drl["delayed_hits"])
        opt_ts.append(_opt_t(p["C"], n_u, li_val))

    xlabels = [f"{d/1e6:.1f}M" for d in D_vals_mb]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("Exp 11: Online-DRL vs LL-RC — vary downlink D, SHARCNet", fontsize=10)

    _bar_group(axes[0], xlabels, {"drl": costs_drl, "llrc": costs_llrc},
               "total_cost", xlabels, "Cost (s)", "(a) Cost vs D (Mbps)")
    _bar_group(axes[1], xlabels,
               {"drl": lats_drl, "llrc": lats_llrc, "opt_t": opt_ts},
               "total_latency", xlabels, "Latency (s)", "(b) Latency vs D (Mbps)")
    _bar_group(axes[2], xlabels,
               {"drl (H)": hits_drl, "llrc (H)": hits_llrc, "drl (DH)": dh_drl},
               "hits", xlabels, "Count", "(c) Hits & DH vs D")

    plt.tight_layout()
    _save_fig(fig, "exp11_sn_vary_D")
    _log("exp11", {"D_Mbps": D_vals_mb, "lat_drl": lats_drl, "lat_llrc": lats_llrc})


def exp12():
    """Experiment 12 — vary request size, SHARCNet 1000 rows."""
    print("\n[Exp 12] Vary request size — SHARCNet 1000 rows")
    reqs      = load_dataset(os.path.join(DATA, "sharcnet_1000.csv"))
    size_vals = [500, 750, 1000, 1250, 1500, 2000]   # Kbits
    p = SN_P.copy(); p["C"] = 5
    n_u   = len(set(r.service_id for r in reqs))

    costs_drl, costs_llrc = [], []
    lats_drl,  lats_llrc  = [], []
    hits_drl,  hits_llrc  = [], []
    dh_drl                = []
    opt_ts                = []

    for rs in size_vals:
        li_val = make_li_fn(p["uplink_mbps"], rs)(reqs[0])
        Mi_fn  = make_Mi_fn(p["downlink_mbps"], p["disk_unit"])
        li_fn  = make_li_fn(p["uplink_mbps"], rs)
        drl  = run_simulation(reqs, "drl",  p["C"],
                              p["cpu_limit"], p["ram_limit"], p["disk_limit"],
                              Mi_fn, li_fn)
        llrc = run_simulation(reqs, "llrc", p["C"],
                              p["cpu_limit"], p["ram_limit"], p["disk_limit"],
                              Mi_fn, li_fn)
        costs_drl.append(drl["total_cost"])
        costs_llrc.append(llrc["total_cost"])
        lats_drl.append(drl["total_latency"])
        lats_llrc.append(llrc["total_latency"])
        hits_drl.append(drl["hits"])
        hits_llrc.append(llrc["hits"])
        dh_drl.append(drl["delayed_hits"])
        opt_ts.append(_opt_t(p["C"], n_u, li_val))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("Exp 12: Online-DRL vs LL-RC — vary request size, SHARCNet", fontsize=10)

    _bar_group(axes[0], size_vals, {"drl": costs_drl, "llrc": costs_llrc},
               "total_cost", size_vals, "Cost (s)", "(a) Cost vs req size")
    _bar_group(axes[1], size_vals,
               {"drl": lats_drl, "llrc": lats_llrc, "opt_t": opt_ts},
               "total_latency", size_vals, "Latency (s)", "(b) Latency vs req size")
    _bar_group(axes[2], size_vals,
               {"drl (H)": hits_drl, "llrc (H)": hits_llrc, "drl (DH)": dh_drl},
               "hits", size_vals, "Count", "(c) Hits & DH vs req size")

    plt.tight_layout()
    _save_fig(fig, "exp12_sn_vary_req_size")
    _log("exp12", {"req_size": size_vals, "lat_drl": lats_drl, "lat_llrc": lats_llrc})


def exp13():
    """Experiment 13 — vary max resource limits, SHARCNet 1000 rows."""
    print("\n[Exp 13] Vary resource limits — SHARCNet 1000 rows")
    reqs    = load_dataset(os.path.join(DATA, "sharcnet_1000.csv"))
    x_vals  = [0.04, 0.06, 0.08, 0.10]
    p = SN_P.copy(); p["C"] = 1100

    df = pd.read_csv(os.path.join(DATA, "sharcnet_1000.csv"))
    max_cpu  = df["cpu"].max()
    max_ram  = df["ram"].max()
    max_disk = df["disk"].max()

    costs_drl, costs_llrc = [], []
    lats_drl,  lats_llrc  = [], []
    hits_drl,  hits_llrc  = [], []
    dh_drl                = []

    for x in x_vals:
        cpu_lim  = x * max_cpu
        ram_lim  = x * max_ram
        disk_lim = x * max_disk
        drl, llrc = _run_both(reqs, p["C"], cpu_lim, ram_lim, disk_lim,
                              p["uplink_mbps"], p["downlink_mbps"],
                              p["req_size"], p["theta"], p["disk_unit"])
        costs_drl.append(drl["total_cost"])
        costs_llrc.append(llrc["total_cost"])
        lats_drl.append(drl["total_latency"])
        lats_llrc.append(llrc["total_latency"])
        hits_drl.append(drl["hits"])
        hits_llrc.append(llrc["hits"])
        dh_drl.append(drl["delayed_hits"])

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("Exp 13: Online-DRL vs LL-RC — vary resource limits, SHARCNet", fontsize=10)

    _bar_group(axes[0], x_vals, {"drl": costs_drl, "llrc": costs_llrc},
               "total_cost", x_vals, "Cost (s)", "(a) Cost vs max limit")
    _bar_group(axes[1], x_vals, {"drl": lats_drl, "llrc": lats_llrc},
               "total_latency", x_vals, "Latency (s)", "(b) Latency vs max limit")
    _bar_group(axes[2], x_vals,
               {"drl (H)": hits_drl, "llrc (H)": hits_llrc, "drl (DH)": dh_drl},
               "hits", x_vals, "Count", "(c) Hits & DH vs max limit")

    plt.tight_layout()
    _save_fig(fig, "exp13_sn_vary_resource_limits")
    _log("exp13", {"maxlimit_x": x_vals, "lat_drl": lats_drl, "lat_llrc": lats_llrc})


def exp14():
    """Experiment 14 — vary theta, SHARCNet full dataset (41347 rows)."""
    print("\n[Exp 14] Vary θ — SHARCNet full (41347 rows), C=10")
    reqs       = load_dataset(os.path.join(DATA, "sharcnet_full.csv"))
    theta_vals = [-5, 0, 5, 10, 15, 20, 25]
    p = SN_P.copy(); p["C"] = 10

    Mi_fn = make_Mi_fn(p["downlink_mbps"], p["disk_unit"])
    li_fn = make_li_fn(p["uplink_mbps"],   p["req_size"])

    costs_drl, lats_drl, hits_drl, dh_drl = [], [], [], []

    for theta in theta_vals:
        t = max(0.0, float(theta))
        res = run_simulation(reqs, "drl", p["C"],
                             p["cpu_limit"], p["ram_limit"], p["disk_limit"],
                             Mi_fn, li_fn, theta=t)
        costs_drl.append(res["total_cost"])
        lats_drl.append(res["total_latency"])
        hits_drl.append(res["hits"])
        dh_drl.append(res["delayed_hits"])

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("Exp 14: Online-DRL — vary θ, SHARCNet full, C=10", fontsize=10)

    axes[0].plot(theta_vals, costs_drl, "o-", color=COLORS["drl"])
    axes[0].set_xlabel("θ"); axes[0].set_ylabel("Cost (s)"); axes[0].set_title("(a) Cost vs θ")

    axes[1].plot(theta_vals, lats_drl,  "o-", color=COLORS["drl"])
    axes[1].set_xlabel("θ"); axes[1].set_ylabel("Latency (s)"); axes[1].set_title("(b) Latency vs θ")

    axes[2].plot(theta_vals, hits_drl, "o-", label="Hits",  color=COLORS["drl"])
    axes[2].plot(theta_vals, dh_drl,  "s--", label="DH", color=COLORS["opt"])
    axes[2].set_xlabel("θ"); axes[2].set_ylabel("Count"); axes[2].set_title("(c) Hits & DH vs θ")
    axes[2].legend(fontsize=7)

    plt.tight_layout()
    _save_fig(fig, "exp14_sn_vary_theta")
    _log("exp14", {"theta": theta_vals, "cost_drl": costs_drl,
                   "lat_drl": lats_drl, "hits": hits_drl, "delayed_hits": dh_drl})


# ─────────────────────────────────────────────────────────────────
# Synthetic Experiments (15-16)
# ─────────────────────────────────────────────────────────────────

def exp15():
    """Experiment 15 — vary C and rho (Zipf skew) on synthetic datasets."""
    print("\n[Exp 15] Vary C and ρ — synthetic dataset")
    rho_vals = [1.2, 1.4, 1.6]
    C_vals   = list(range(1, 10))
    p = DEFAULT.copy()

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig.suptitle("Exp 15: Online-DRL — vary C and ρ, synthetic dataset", fontsize=10)

    markers = ["o-", "s--", "^:"]
    colors  = ["#2196F3", "#FF9800", "#4CAF50"]

    for rho, mk, col in zip(rho_vals, markers, colors):
        tag  = f"rho{str(rho).replace('.','p')}_xi3M"
        path = os.path.join(DATA, f"synthetic_{tag}.csv")
        if not os.path.exists(path):
            print(f"  Skipping rho={rho} (file not found: {path})")
            continue
        reqs = load_dataset(path)

        costs, lats, hits, dhs = [], [], [], []
        for C in C_vals:
            res = run_simulation(reqs, "drl", C,
                                 p["cpu_limit"], p["ram_limit"], p["disk_limit"],
                                 make_Mi_fn(p["downlink_mbps"], p["disk_unit"]),
                                 make_li_fn(p["uplink_mbps"], p["req_size"]))
            costs.append(res["total_cost"])
            lats.append(res["total_latency"])
            hits.append(res["hits"])
            dhs.append(res["delayed_hits"])

        axes[0].plot(C_vals, costs, mk, color=col, label=f"ρ={rho}")
        axes[1].plot(C_vals, lats,  mk, color=col, label=f"ρ={rho}")
        axes[2].plot(C_vals, hits,  mk, color=col, label=f"ρ={rho}")
        axes[3].plot(C_vals, dhs,   mk, color=col, label=f"ρ={rho}")

    for ax, title, ylabel in zip(
        axes,
        ["(a) Cost vs C", "(b) Latency vs C", "(c) Hits vs C", "(d) Delayed Hits vs C"],
        ["Cost (μs)", "Latency (μs)", "Hits", "Delayed Hits"]
    ):
        ax.set_xlabel("C"); ax.set_ylabel(ylabel); ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7)

    plt.tight_layout()
    _save_fig(fig, "exp15_synthetic_vary_rho")
    _log("exp15", {"C": C_vals})


def exp16():
    """Experiment 16 — vary C and xi (Poisson rate) on synthetic datasets."""
    print("\n[Exp 16] Vary C and ξ — synthetic dataset")
    xi_vals = [3e6, 4e6, 5e6]
    C_vals  = list(range(1, 10))
    p = DEFAULT.copy()

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig.suptitle("Exp 16: Online-DRL — vary C and ξ, synthetic dataset", fontsize=10)

    markers = ["o-", "s--", "^:"]
    colors  = ["#2196F3", "#FF9800", "#4CAF50"]

    for xi, mk, col in zip(xi_vals, markers, colors):
        tag  = f"rho1p6_xi{int(xi/1e6)}M"
        path = os.path.join(DATA, f"synthetic_{tag}.csv")
        if not os.path.exists(path):
            print(f"  Skipping xi={xi} (file not found: {path})")
            continue
        reqs = load_dataset(path)

        costs, lats, hits, dhs = [], [], [], []
        for C in C_vals:
            res = run_simulation(reqs, "drl", C,
                                 p["cpu_limit"], p["ram_limit"], p["disk_limit"],
                                 make_Mi_fn(p["downlink_mbps"], p["disk_unit"]),
                                 make_li_fn(p["uplink_mbps"], p["req_size"]))
            costs.append(res["total_cost"])
            lats.append(res["total_latency"])
            hits.append(res["hits"])
            dhs.append(res["delayed_hits"])

        axes[0].plot(C_vals, costs, mk, color=col, label=f"ξ={int(xi/1e6)}M")
        axes[1].plot(C_vals, lats,  mk, color=col, label=f"ξ={int(xi/1e6)}M")
        axes[2].plot(C_vals, hits,  mk, color=col, label=f"ξ={int(xi/1e6)}M")
        axes[3].plot(C_vals, dhs,   mk, color=col, label=f"ξ={int(xi/1e6)}M")

    for ax, title, ylabel in zip(
        axes,
        ["(a) Cost vs C", "(b) Latency vs C", "(c) Hits vs C", "(d) Delayed Hits vs C"],
        ["Cost (μs)", "Latency (μs)", "Hits", "Delayed Hits"]
    ):
        ax.set_xlabel("C"); ax.set_ylabel(ylabel); ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7)

    plt.tight_layout()
    _save_fig(fig, "exp16_synthetic_vary_xi")
    _log("exp16", {"C": C_vals})


# ─────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────

EXP_MAP = {
    1: exp1,  2: exp2,  3: exp3,  4: exp4,
    5: exp5,  6: exp6,  7: exp7,  8: exp8,
    9: exp9,  10: exp10, 11: exp11, 12: exp12,
    13: exp13, 14: exp14, 15: exp15, 16: exp16,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run DRL paper experiments")
    parser.add_argument("--exp",  type=int, help="Run a single experiment (1-16)")
    parser.add_argument("--all",  action="store_true", help="Run all 16 experiments")
    args = parser.parse_args()

    if args.all:
        for n, fn in EXP_MAP.items():
            print(f"\n{'='*55}")
            fn()
    elif args.exp:
        if args.exp not in EXP_MAP:
            print(f"Unknown experiment {args.exp}. Choose 1-16.")
            sys.exit(1)
        EXP_MAP[args.exp]()
    else:
        # Default: run Exp 1 as a quick demo
        print("No experiment specified. Running Exp 1 as demo.")
        print("Usage:  python experiments.py --exp N   (N = 1..16)")
        print("        python experiments.py --all")
        exp1()
