class ServiceState:
    """
    Tracks per-service state used by Online-DRL (Algorithm 1).

    missi        : timestamp of first miss (or first miss after eviction); -1 = unseen
    Ti           : elapsed time since missi
    Li           : cumulative forwarding latency since missi
    downloading  : True while a download is in progress
    download_end : wall-clock time at which download completes (= start + Mi)
    """

    def __init__(self, service_id, cpu, ram, disk):
        self.service_id    = service_id
        self.cpu           = float(cpu)
        self.ram           = float(ram)
        self.disk          = float(disk)

        # DRL tracking variables
        self.missi         = -1
        self.Ti            = 0.0
        self.Li            = 0.0

        # Download state
        self.downloading   = False
        self.download_start = None
        self.download_end   = None

    def reset_miss(self):
        """Called when a service is evicted from cache."""
        self.missi       = -1
        self.Ti          = 0.0
        self.Li          = 0.0
        self.downloading = False
        self.download_start = None
        self.download_end   = None

    def __repr__(self):
        return (f"ServiceState(id={self.service_id}, "
                f"downloading={self.downloading}, missi={self.missi})")
