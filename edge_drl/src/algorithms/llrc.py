"""
LL-RC  — simple baseline that downloads every cache miss immediately
         (unless a download for that service is already in progress).

Used as the comparison baseline in all experiments (Figures 1–16).
"""

from algorithms.landlord_rr import landlord_rr


def run_llrc(requests, cache, service_states, metrics, Mi_fn, li_fn):
    """
    Parameters
    ----------
    requests       : list[Request]  — sorted by time
    cache          : Cache
    service_states : dict {service_id -> ServiceState}
    metrics        : Metrics
    Mi_fn          : callable(svc) -> float   download cost for a service
    li_fn          : callable(req) -> float   forwarding latency for a request

    LL-RC behaviour:
      - Cache hit  → latency 0, reset credit.
      - Cache miss → forward to cloud (latency = li), immediately download
                     and cache the service (cost = Mi).
    """
    for req in requests:
        sid = req.service_id

        if sid not in service_states:
            from models.service import ServiceState
            service_states[sid] = ServiceState(sid, req.cpu, req.ram, req.disk)

        svc = service_states[sid]
        Mi  = Mi_fn(svc)
        li  = li_fn(req)

        if cache.contains(sid):
            landlord_rr(cache, svc, Mi, service_states)
            metrics.record_hit()
            metrics.add_latency(0.0)
        else:
            # Miss: forward + download immediately
            metrics.add_latency(li)
            metrics.add_cost(Mi)
            metrics.record_miss()
            landlord_rr(cache, svc, Mi, service_states)
