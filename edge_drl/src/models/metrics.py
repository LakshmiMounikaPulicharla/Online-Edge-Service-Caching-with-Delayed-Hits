class Metrics:
    """Collects the four metrics reported in all paper experiments."""

    def __init__(self):
        self.total_latency  = 0.0
        self.total_cost     = 0.0
        self.hits           = 0
        self.delayed_hits   = 0
        self.misses         = 0

    # ── Helpers called by simulator ───────────────────────────────
    def add_latency(self, v: float):
        self.total_latency += v * 1000

    def add_cost(self, v: float):
        self.total_cost += v * 1000

    def record_hit(self):
        self.hits += 1

    def record_delayed_hit(self):
        self.delayed_hits += 1

    def record_miss(self):
        self.misses += 1

    # ── Reporting ─────────────────────────────────────────────────
    def summary(self) -> dict:
        return {
            "total_latency": round(self.total_latency, 4),
            "total_cost":    round(self.total_cost,    4),
            "hits":          self.hits,
            "delayed_hits":  self.delayed_hits,
            "misses":        self.misses,
        }

    def report(self, name="RESULTS"):
        d = self.summary()
        print(f"\n{'─'*40}")
        print(f" {name}")
        print(f"{'─'*40}")
        for k, v in d.items():
            print(f"  {k:<20}: {v}")
        print(f"{'─'*40}")
        return d
