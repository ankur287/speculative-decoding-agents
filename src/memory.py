"""Background sampler for the peak resident memory of the server process.

Note for the article: on Apple Silicon, Metal buffers live in unified memory and
mmapped weights count toward RSS only once touched, so RSS is an approximation
of the server's footprint. It is still comparable across configurations.
"""
from __future__ import annotations

import threading


class PeakRSSSampler:
    def __init__(self, pid: int, interval_s: float = 0.05):
        import psutil

        self._psutil = psutil
        self._proc = psutil.Process(pid)
        self.interval_s = interval_s
        self._peak = 0
        self._overall = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="rss-sampler", daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.sample()

    def sample(self) -> None:
        try:
            rss = self._proc.memory_info().rss
        except self._psutil.Error:
            return
        with self._lock:
            self._peak = max(self._peak, rss)
            self._overall = max(self._overall, rss)

    def start(self) -> "PeakRSSSampler":
        self.sample()
        self._thread.start()
        return self

    def reset(self) -> int:
        """Return the peak since the previous reset and start a new window."""
        self.sample()
        with self._lock:
            peak, self._peak = self._peak, 0
        return peak

    def overall_peak(self) -> int:
        with self._lock:
            return self._overall

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2)
