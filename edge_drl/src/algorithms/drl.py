"""
Online-DRL  —  Algorithm 1 from the paper.

Handles:
  - Cache hits  (latency = 0)
  - Delayed hits (buffered; latency = remaining download time)
  - Request forwarding  (latency = li)
  - Conditional download triggering  (Ti >= theta*Mi OR Li >= theta*Mi)
  - Download completion detection
  - Landlord-RR eviction when caching a downloaded service

The theta parameter (default 1.0) trades off cost vs latency:
  theta = 0  → download on every miss (same as LL-RC)
  theta > 1  → fewer downloads, lower cost, higher latency
"""

from algorithms.landlord_rr import landlord_rr


def _get_penalty(svc, t):
    """
    Algorithm 1, procedure GetPenalty (lines 28-31).
    Ti = elapsed time since first miss.
    Li = cumulative forwarding latency (accumulated by the caller).
    """
    Ti = (t - svc.missi) * 10000 if svc.missi >= 0 else 0.0
    return Ti, svc.Li * 10000


def run_drl(requests, cache, service_states, metrics, Mi_fn, li_fn, theta=1.0):
    """
    Parameters
    ----------
    requests       : list[Request]  — sorted by time
    cache          : Cache
    service_states : dict {service_id -> ServiceState}
    metrics        : Metrics
    Mi_fn          : callable(svc) -> float  download cost
    li_fn          : callable(req) -> float  forwarding latency
    theta          : float  download threshold parameter (default 1.0)
    """

    # pending: set of service_ids currently being downloaded
    pending: set = set()

    for req in requests:
        t   = req.time
        sid = req.service_id

        # ── Ensure ServiceState exists ────────────────────────────
        if sid not in service_states:
            from models.service import ServiceState
            service_states[sid] = ServiceState(sid, req.cpu, req.ram, req.disk)

        svc = service_states[sid]
        Mi  = Mi_fn(svc)
        li  = li_fn(req)

        # ── Step 1: Check if any pending downloads have completed ─
        # (Algorithm 1, lines 4-8)
        completed = [s for s in list(pending)
                     if service_states[s].download_end is not None
                     and t >= service_states[s].download_end]
        for csid in completed:
            cs = service_states[csid]
            cs.downloading = False
            # Cache the service (Algorithm 1, line 6: LandLord-RR)
            landlord_rr(cache, cs, Mi_fn(cs), service_states)
            cs.missi = -1
            cs.Ti    = 0.0
            cs.Li    = 0.0
            pending.discard(csid)

        # ── Step 2: Handle the current request ────────────────────
        if cache.contains(sid):
            # ── HIT (Algorithm 1, line 27) ─────────────────────
            landlord_rr(cache, svc, Mi, service_states)
            metrics.record_hit()
            metrics.add_latency(0.0)

        elif sid in pending:
            # ── DOWNLOAD IN PROGRESS: delayed hit or forward ───
            remaining = svc.download_end - t
            if remaining > 0 and remaining < li:
                # Delayed hit: buffer request (Algorithm 1, lines 22-23)
                metrics.record_delayed_hit()
                metrics.add_latency(remaining)
            else:
                # Forward to cloud (Algorithm 1, lines 24-25)
                svc.Li += li
                metrics.record_miss()
                metrics.add_latency(li)

        else:
            # ── MISS: decide whether to download ──────────────
            # Initialise missi on very first miss or after eviction
            # (Algorithm 1, line 12)
            if svc.missi < 0:
                svc.missi = t

            Ti, Li = _get_penalty(svc, t)
            svc.Ti = Ti

            download_condition = (Ti >= theta * Mi) or (Li >= theta * Mi)

            if download_condition:
                # Initiate download (Algorithm 1, lines 15-16)
                svc.downloading   = True
                svc.download_start = t
                svc.download_end   = t + Mi
                metrics.add_cost(Mi)
                pending.add(sid)
                # Forward this request while download proceeds
                svc.Li += li
                metrics.record_miss()
                metrics.add_latency(li)
            else:
                # Just forward, no download yet
                svc.Li += li
                metrics.record_miss()
                metrics.add_latency(li)
