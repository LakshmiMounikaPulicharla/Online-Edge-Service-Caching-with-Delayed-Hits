"""
Simulator — creates a fresh Cache + Metrics, runs one algorithm,
            returns the Metrics summary dict.

Each experiment calls run_simulation() with different parameters.
"""

from models.cache   import Cache
from models.metrics import Metrics
from models.service import ServiceState
from algorithms.drl     import run_drl
from algorithms.llrc    import run_llrc


def run_simulation(requests, algorithm, C,
                   cpu_limit, ram_limit, disk_limit,
                   Mi_fn, li_fn,
                   theta=1.0):
    """
    Parameters
    ----------
    requests  : list[Request]
    algorithm : "drl" | "llrc"
    C         : int    max number of services in cache
    cpu_limit, ram_limit, disk_limit : float  resource caps
    Mi_fn     : callable(svc)  -> float  download cost
    li_fn     : callable(req)  -> float  forwarding latency
    theta     : float  DRL download threshold (ignored for llrc)

    Returns
    -------
    dict with keys: total_latency, total_cost, hits, delayed_hits, misses
    """
    cache          = Cache(C, cpu_limit, ram_limit, disk_limit)
    service_states = {}
    metrics        = Metrics()

    if algorithm == "drl":
        run_drl(requests, cache, service_states, metrics, Mi_fn, li_fn, theta=theta)
    elif algorithm == "llrc":
        run_llrc(requests, cache, service_states, metrics, Mi_fn, li_fn)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    return metrics.summary()
