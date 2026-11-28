"""
Loader — reads CSV datasets and converts raw resource values to
         bandwidth-dependent Mi (download cost) and li (forwarding latency).

From the paper:
  Mi  = disk_size / downlink_bandwidth        (time to download service i)
  li  = request_size / uplink_bandwidth       (time to forward one request)

Default bandwidth values match Table II in the paper:
  uplink   U = 80  Mbps
  downlink D = 240 Mbps

For Google datasets, disk is normalised [0,1].
  We scale it by 100 000 KB so that Mi values are in a meaningful range
  that allows the delayed-hit and download-trigger conditions to fire
  realistically (matching the magnitude of timestamps in the dataset).

For SHARCNet, disk is already in MB → converted to KB (* 1024).
"""

import pandas as pd
from models.request import Request


# ── Unit helpers ──────────────────────────────────────────────────
MBPS_TO_KBPS = 1000.0      # 1 Mbps = 1000 Kbps

def mbps_to_kbps(mbps: float) -> float:
    return mbps * MBPS_TO_KBPS


def load_dataset(path: str) -> list:
    """Load a CSV and return a list of Request objects, sorted by time."""
    df = pd.read_csv(path).dropna()
    reqs = [
        Request(row["time"], row["service_id"],
                row["cpu"], row["ram"], row["disk"])
        for _, row in df.iterrows()
    ]
    reqs.sort(key=lambda r: r.time)
    return reqs


def make_Mi_fn(downlink_mbps: float = 240.0, disk_unit: str = "kb"):
    """
    Returns a callable  Mi_fn(svc) -> float  (download cost).

    disk_unit: "kb" for Google normalised files, "mb" for SHARCNet.

    Scaling for Google (disk_unit="kb"):
      disk values are normalised [0,1].  Multiplying by 100 000 KB gives
      a realistic service size range (up to ~100 MB equivalent) so that
      Mi values are large enough relative to li for the download-trigger
      condition (Ti >= Mi  or  Li >= Mi) and delayed-hit logic to behave
      as described in the paper.
    """
    dl_kbps = mbps_to_kbps(downlink_mbps)

    def Mi_fn(svc):
        if disk_unit == "mb":
            disk_kb = svc.disk * 1024.0
        else:
            # Google normalised [0,1] → scaled to KB range
            disk_kb = max(svc.disk * 100000.0, 1.0)
        return (disk_kb / dl_kbps) * 10000   # × 10000 keeps units consistent
                                              # with microsecond-scale timestamps

    return Mi_fn


def make_li_fn(uplink_mbps: float = 80.0, request_size_kbits: float = 1000.0):
    """
    Returns a callable  li_fn(req) -> float  (forwarding latency).

    request_size_kbits: size of one service request in Kbits.
      Default 1000 Kbits = 1 Mbit, giving li values in the same order of
      magnitude as Mi so that the delayed-hit comparison is meaningful.
      Experiment 5 varies this; pass different values from the experiment loop.
    """
    ul_kbps = mbps_to_kbps(uplink_mbps)

    def li_fn(req):
        return (request_size_kbits / ul_kbps) * 10000  # × 10000 keeps units consistent

    return li_fn


def compute_opt_t(k: int, n: int, li: float) -> float:
    """
    Theoretical optimal latency OPTt = (k + 2n) * l  — Equation (17) in the paper.
    k = cache size C,  n ≈ number of unique services,  li = per-request forwarding latency.
    """
    return (k + 2 * n) * li
