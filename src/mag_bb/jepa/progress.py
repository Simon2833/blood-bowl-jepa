"""Proste logi postępu z timestampem (flush od razu)."""
from __future__ import annotations

import time
from datetime import datetime


def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


class Heartbeat:
    """Wypisuje wiadomość co `interval_sec` sekund (albo na żądanie przez `ping`)."""

    def __init__(self, interval_sec: float = 30.0):
        self.interval_sec = interval_sec
        self._last = time.monotonic()

    def maybe_log(self, msg: str) -> None:
        now = time.monotonic()
        if now - self._last >= self.interval_sec:
            log(msg)
            self._last = now

    def ping(self, msg: str) -> None:
        log(msg)
        self._last = time.monotonic()
