class Request:
    """One service request arriving at the edge node."""

    def __init__(self, time, service_id, cpu, ram, disk):
        self.time       = float(time)
        self.service_id = str(service_id)
        self.cpu        = float(cpu)
        self.ram        = float(ram)
        self.disk       = float(disk)

    def __repr__(self):
        return (f"Request(t={self.time}, svc={self.service_id}, "
                f"cpu={self.cpu}, ram={self.ram}, disk={self.disk})")
