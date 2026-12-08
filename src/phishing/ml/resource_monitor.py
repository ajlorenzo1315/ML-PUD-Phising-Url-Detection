import os
import threading
import time

import psutil


class ResourceMonitor:
    def __init__(self, interval=0.5):
        self.interval = interval

        self.process = psutil.Process(os.getpid())

        self.stop_event = threading.Event()

        self.worker = None
        self.samples = []

        self.start_time = None
        self.end_time = None

    def sample(self):
        processes = [
            self.process,
            *self.process.children(recursive=True),
        ]

        ram = 0

        for process in processes:
            try:
                ram += process.memory_info().rss

            except (
                psutil.NoSuchProcess,
                psutil.AccessDenied,
            ):
                continue

        return {
            "time": time.perf_counter(),
            "rss_mb": ram / 1024**2,
            "system_cpu_percent": (psutil.cpu_percent()),
        }

    def monitor(self):
        while not self.stop_event.is_set():
            self.samples.append(self.sample())

            self.stop_event.wait(self.interval)

    def __enter__(self):
        self.start_time = time.perf_counter()

        self.worker = threading.Thread(
            target=self.monitor,
            daemon=True,
        )

        self.worker.start()

        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop_event.set()

        self.worker.join()

        self.samples.append(self.sample())

        self.end_time = time.perf_counter()

    def summary(self):
        if not self.samples:
            return {}

        ram = [sample["rss_mb"] for sample in self.samples]

        cpu = [sample["system_cpu_percent"] for sample in self.samples]

        return {
            "duration_seconds": (self.end_time - self.start_time),
            "peak_rss_mb": max(ram),
            "average_rss_mb": (sum(ram) / len(ram)),
            "initial_rss_mb": ram[0],
            "rss_increase_mb": (max(ram) - ram[0]),
            "average_system_cpu_percent": (sum(cpu) / len(cpu)),
            "monitor_samples": len(ram),
        }
