class Cache:
    """
    Edge cache with hard limits on:
      - number of simultaneous services  (max_services = C)
      - total CPU, RAM, disk usage

    Also stores the Landlord credit for each cached service.
    """

    def __init__(self, max_services, cpu_limit, ram_limit, disk_limit):
        self.max_services = max_services   # C in the paper
        self.cpu_limit    = float(cpu_limit)
        self.ram_limit    = float(ram_limit)
        self.disk_limit   = float(disk_limit)

        self.services: dict = {}   # service_id -> ServiceState
        self.credits:  dict = {}   # service_id -> float

    # ── Queries ────────────────────────────────────────────────────
    def contains(self, service_id) -> bool:
        return service_id in self.services

    def is_full(self) -> bool:
        return len(self.services) >= self.max_services

    def current_cpu(self)  -> float:
        return sum(s.cpu  for s in self.services.values())

    def current_ram(self)  -> float:
        return sum(s.ram  for s in self.services.values())

    def current_disk(self) -> float:
        return sum(s.disk for s in self.services.values())

    def exceeds_resources(self, svc) -> bool:
        """Would adding svc exceed any resource limit?"""
        return (
            self.current_cpu()  + svc.cpu  > self.cpu_limit  or
            self.current_ram()  + svc.ram  > self.ram_limit  or
            self.current_disk() + svc.disk > self.disk_limit
        )

    # ── Mutations ──────────────────────────────────────────────────
    def add(self, svc, credit: float):
        """Add a service that has already passed resource checks."""
        self.services[svc.service_id] = svc
        self.credits[svc.service_id]  = credit

    def remove(self, service_id):
        """Evict a service; caller is responsible for resetting ServiceState."""
        self.services.pop(service_id, None)
        self.credits.pop(service_id,  None)

    def reset_credit(self, service_id, credit: float):
        if service_id in self.credits:
            self.credits[service_id] = credit

    def __len__(self):
        return len(self.services)

    def __repr__(self):
        return (f"Cache(size={len(self.services)}/{self.max_services}, "
                f"cpu={self.current_cpu():.2f}/{self.cpu_limit}, "
                f"ram={self.current_ram():.2f}/{self.ram_limit}, "
                f"disk={self.current_disk():.2f}/{self.disk_limit})")
