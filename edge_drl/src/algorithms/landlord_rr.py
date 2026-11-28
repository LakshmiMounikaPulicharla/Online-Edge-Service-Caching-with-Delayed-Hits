"""
Algorithm 2 — Landlord with Resource Checks (LandLord-RR)

Exact implementation of Algorithm 2 from the paper.

Key steps:
  1. If g is already cached → reset its credit to cost (line 25).
  2. If adding g would exceed resource limits → run credit-decrease loop,
     sort eligible-for-eviction items by (cpu+ram+disk) ascending,
     evict greedily until resources are freed.
  3. If item count would exceed C → decrease credits, evict one zero-credit item.
  4. Cache g with credit = cost.
"""


def _decrease_credit(cache) -> list:
    """
    Algorithm 2, procedure DecreaseCredit (lines 26-29).
    Reduce each cached item's credit by Delta * size[f], where
      Delta = min_f( credit[f] / size[f] )
    Return the list of service_ids whose credit reaches 0.
    """
    if not cache.services:
        return []

    # Delta = min(credit / disk_size) — paper uses size[f] = disk
    delta = min(
        cache.credits[sid] / max(cache.services[sid].disk, 1e-9)
        for sid in cache.services
    )

    for sid, svc in list(cache.services.items()):
        size = max(svc.disk, 1e-9)
        cache.credits[sid] = max(0.0, cache.credits[sid] - delta * size)

    return [sid for sid, c in cache.credits.items() if c <= 0.0]


def landlord_rr(cache, service, cost, service_states: dict = None):
    """
    Cache service g with the given cost (= Mi).
    service_states: the global dict {service_id -> ServiceState} so we can
                    call reset_miss() on evicted services.

    Returns list of evicted service_ids (for logging).
    """
    evicted = []

    # ── g is already in cache (cache hit) → reset credit ──────────
    if cache.contains(service.service_id):
        cache.reset_credit(service.service_id, cost)
        return evicted

    # ── Need to make room for g ────────────────────────────────────

    # Phase 1: free resource space (CPU / RAM / Disk)
    while cache.exceeds_resources(service):
        eligible = _decrease_credit(cache)

        if not eligible:
            # Safety: force one more decrease pass
            eligible = _decrease_credit(cache)

        if not eligible:
            break   # Nothing can be evicted; bail out safely

        # Algorithm 2, lines 8-10:
        # Subtract unmet resource needs from each eligible item's scores,
        # then sort ascending by total (cpu+ram+disk).
        unmet_cpu  = max(0.0, service.cpu  - (cache.cpu_limit  - cache.current_cpu()))
        unmet_ram  = max(0.0, service.ram  - (cache.ram_limit  - cache.current_ram()))
        unmet_disk = max(0.0, service.disk - (cache.disk_limit - cache.current_disk()))

        def sort_key(sid):
            svc = cache.services[sid]
            adj_cpu  = max(0.0, svc.cpu  - unmet_cpu)
            adj_ram  = max(0.0, svc.ram  - unmet_ram)
            adj_disk = max(0.0, svc.disk - unmet_disk)
            return adj_cpu + adj_ram + adj_disk

        eligible.sort(key=sort_key)

        for sid in eligible:
            cache.remove(sid)
            evicted.append(sid)
            if service_states and sid in service_states:
                service_states[sid].reset_miss()
            if not cache.exceeds_resources(service):
                break

    # Phase 2: free count space
    while cache.is_full():
        eligible = _decrease_credit(cache)
        if not eligible:
            _decrease_credit(cache)
            eligible = [sid for sid, c in cache.credits.items() if c <= 0.0]
        if eligible:
            sid = eligible[0]
            cache.remove(sid)
            evicted.append(sid)
            if service_states and sid in service_states:
                service_states[sid].reset_miss()
        else:
            break   # Safety exit

    # ── Cache g ────────────────────────────────────────────────────
    cache.add(service, cost)
    return evicted
