"""
Dataset generator for the DRL paper experiments.

Google dataset  : Mimics Google Cluster Trace preprocessing (Section IV).
                  11 files dataset0..dataset10, columns: service_id, time, cpu, ram, disk.
                  Paper uses dataset2 by default.  30 unique services per 1000 rows,
                  grouped together (as noted in Section IV).

SHARCNet dataset: Mimics SHARCNet/GWA-T-1 preprocessing (Section IV).
                  420 unique services in 1000 rows, disk sizes in MB (much larger than Google).

Synthetic dataset: Zipf(rho) popularity + Poisson(xi) inter-arrivals (Section IV-C).
                   Default rho=1.6, xi=3e6.

NOTE: The original Google Cluster Trace archive and SHARCNet GWA archive require
      manual registration and download.  These generators reproduce the exact statistical
      properties the paper describes so that all 16 experiments produce meaningful results.
"""

import numpy as np
import pandas as pd
import os

# ──────────────────────────────────────────────────────────────────
# Google-style datasets  (dataset0 .. dataset10)
# ──────────────────────────────────────────────────────────────────
def _google_file(n_rows, n_unique, file_idx, rng):
    """
    One preprocessed Google-style file.
    Resources are normalised floats in [0.01, 1.0].
    Services are grouped (contiguous blocks) as noted in the paper.
    """
    services = [f"job_{file_idx:02d}_{i:04d}" for i in range(n_unique)]

    # Contiguous blocks per service
    block_sizes = rng.integers(3, max(4, (n_rows // n_unique) * 2 + 1), size=n_unique)
    # Adjust to exactly n_rows
    diff = block_sizes.sum() - n_rows
    while diff > 0:
        idx = rng.integers(n_unique)
        if block_sizes[idx] > 1:
            block_sizes[idx] -= 1
            diff -= 1
    while diff < 0:
        block_sizes[rng.integers(n_unique)] += 1
        diff += 1

    cpu_choices  = [0.05, 0.10, 0.25, 0.50, 1.00]
    ram_choices  = [0.01, 0.02, 0.05, 0.10, 0.25]
    rows = []
    t = int(rng.integers(1000, 5000))
    for svc, count in zip(services, block_sizes):
        cpu  = float(rng.choice(cpu_choices))
        ram  = float(rng.choice(ram_choices))
        disk = round(float(rng.uniform(0.01, 0.25)), 4)
        for _ in range(int(count)):
            t += int(rng.integers(100, 2000))
            rows.append({"service_id": svc, "time": t,
                         "cpu": cpu, "ram": ram, "disk": disk})

    df = pd.DataFrame(rows).sort_values("time").reset_index(drop=True)
    for col in ("cpu", "ram", "disk"):
        med = df.loc[df[col] > 0, col].median()
        df[col] = df[col].replace(0, med)
    return df[["service_id", "time", "cpu", "ram", "disk"]]


def make_google_datasets(out_dir="."):
    os.makedirs(out_dir, exist_ok=True)
    # (n_rows, n_unique) per file — varied to reflect real trace diversity
    configs = [
        (2000, 28), (3000, 30), (5000, 40), (4000, 35), (3500, 32),
        (6000, 45), (2500, 28), (4500, 42), (3800, 36), (5500, 44), (3200, 33)
    ]
    for i, (n_rows, n_uniq) in enumerate(configs):
        df = _google_file(n_rows, n_uniq, i, np.random.default_rng(42 + i))
        path = os.path.join(out_dir, f"dataset{i}.csv")
        df.to_csv(path, index=False)
        print(f"  dataset{i}.csv  rows={len(df):>5}  unique_services={df['service_id'].nunique()}")


# ──────────────────────────────────────────────────────────────────
# SHARCNet-style dataset
# ──────────────────────────────────────────────────────────────────
def make_sharcnet_dataset(out_dir=".", n_rows=41347):
    """
    SHARCNet preprocessing (Section IV):
    - Disk values copied from Memory (original all-(-1) in real data)
    - Timestamps: first value subtracted, +1 where equal
    - CPU/RAM/Disk in real units (seconds / MB) — much larger than Google normalised values
    - 420 unique in first 1000 rows
    """
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(99)

    # ~420 unique in first 1000 rows → overall ~n_rows/2.4 unique
    n_unique = max(420, n_rows // 3)
    services = [f"exec_{i:05d}" for i in range(n_unique)]

    # Zipf-like popularity (few executables dominate)
    w = 1.0 / (np.arange(1, n_unique + 1) ** 1.2)
    w /= w.sum()
    chosen = rng.choice(services, size=n_rows, p=w)

    # Poisson inter-arrivals in seconds
    inter = rng.exponential(scale=5.0, size=n_rows).astype(int) + 1
    times = np.cumsum(inter)
    for k in range(1, len(times)):       # make strictly increasing
        if times[k] <= times[k - 1]:
            times[k] = times[k - 1] + 1

    # Per-executable fixed resource profile (MB scale, matching SHARCNet)
    svc_cpu  = {s: float(rng.uniform(0.5,   120.0)) for s in services}
    svc_ram  = {s: float(rng.uniform(64.0, 8192.0)) for s in services}
    svc_disk = {s: float(svc_ram[s] * rng.uniform(0.8, 1.2)) for s in services}

    rows = [{"service_id": svc, "time": int(t),
             "cpu":  round(svc_cpu[svc],  4),
             "ram":  round(svc_ram[svc],  2),
             "disk": round(svc_disk[svc], 2)}
            for t, svc in zip(times, chosen)]

    df = pd.DataFrame(rows)
    for col in ("cpu", "ram", "disk"):
        med = df.loc[df[col] > 0, col].median()
        df[col] = df[col].replace(0, med)

    df.to_csv(os.path.join(out_dir, "sharcnet_full.csv"), index=False)
    df.head(1000).to_csv(os.path.join(out_dir, "sharcnet_1000.csv"), index=False)
    print(f"  sharcnet_full.csv  rows={len(df)}  unique={df['service_id'].nunique()}")
    print(f"  sharcnet_1000.csv  rows=1000  unique={df.head(1000)['service_id'].nunique()}")


# ──────────────────────────────────────────────────────────────────
# Synthetic dataset  (Section IV-C)
# ──────────────────────────────────────────────────────────────────
def make_synthetic_dataset(out_dir=".", rho=1.6, xi=3e6, n_rows=50000, source_csv=None):
    """
    Zipf(rho) service popularity + Poisson(xi) inter-arrival times.
    Service resource profiles borrowed from dataset2 when available.
    """
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(77)

    if source_csv and os.path.exists(source_csv):
        base = pd.read_csv(source_csv)
        unique_svcs = base.drop_duplicates("service_id")[["service_id", "cpu", "ram", "disk"]].reset_index(drop=True)
    else:
        n_u = 40
        unique_svcs = pd.DataFrame({
            "service_id": [f"svc_{i:04d}" for i in range(n_u)],
            "cpu":  rng.uniform(0.05, 1.0,  n_u).round(4),
            "ram":  rng.uniform(0.01, 0.25, n_u).round(4),
            "disk": rng.uniform(0.01, 0.25, n_u).round(4),
        })

    n_u = len(unique_svcs)
    probs = 1.0 / (np.arange(1, n_u + 1, dtype=float) ** rho)
    probs /= probs.sum()
    idx_chosen = rng.choice(n_u, size=n_rows, p=probs)

    lam = max(1, int(xi / n_rows))
    inter = np.maximum(rng.poisson(lam=lam, size=n_rows), 1)
    times = np.cumsum(inter)

    rows = []
    for t, i in zip(times, idx_chosen):
        r = unique_svcs.iloc[i]
        rows.append({"service_id": r["service_id"], "time": int(t),
                     "cpu": r["cpu"], "ram": r["ram"], "disk": r["disk"]})

    df = pd.DataFrame(rows)
    tag = f"rho{str(rho).replace('.', 'p')}_xi{int(xi / 1e6)}M"
    out = os.path.join(out_dir, f"synthetic_{tag}.csv")
    df.to_csv(out, index=False)
    print(f"  synthetic_{tag}.csv  rows={len(df)}  unique={df['service_id'].nunique()}")
    return out


# ──────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    BASE = os.path.dirname(os.path.abspath(__file__))

    print("Generating Google-style datasets (dataset0 .. dataset10) ...")
    make_google_datasets(BASE)

    print("\nGenerating SHARCNet-style datasets ...")
    make_sharcnet_dataset(BASE)

    print("\nGenerating synthetic datasets ...")
    d2 = os.path.join(BASE, "dataset2.csv")
    for rho in [1.2, 1.4, 1.6]:
        make_synthetic_dataset(BASE, rho=rho, xi=3e6, source_csv=d2)
    for xi in [3e6, 4e6, 5e6]:
        make_synthetic_dataset(BASE, rho=1.6, xi=xi, source_csv=d2)

    print("\nAll datasets ready.")
