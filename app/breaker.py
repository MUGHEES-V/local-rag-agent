"""A circuit breaker.

Closed: calls go through. After `failure_threshold` failures in a row it opens:
calls fail at once, without touching the backend. After `reset_s` seconds one
trial call is let through (half-open). If it works the breaker closes; if it
fails the breaker opens again for another `reset_s`.
"""
from __future__ import annotations

import threading
import time
from typing import Callable

from .errors import CircuitOpen


class CircuitBreaker:
    def __init__(self, failure_threshold: int = 5, reset_s: float = 60, clock: Callable[[], float] = time.monotonic):
        self.failure_threshold = failure_threshold
        self.reset_s = reset_s
        self._clock = clock
        self._failures = 0
        self._opened_at: float | None = None
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        with self._lock:
            return self._state()

    def _state(self) -> str:
        if self._opened_at is None:
            return "closed"
        if self._clock() - self._opened_at >= self.reset_s:
            return "half-open"
        return "open"

    def call(self, fn: Callable, *args, **kwargs):
        with self._lock:
            if self._state() == "open":
                wait = self.reset_s - (self._clock() - self._opened_at)
                raise CircuitOpen(f"circuit open, next try in {wait:.0f} s")
        try:
            result = fn(*args, **kwargs)
        except Exception:
            with self._lock:
                self._failures += 1
                if self._opened_at is not None or self._failures >= self.failure_threshold:
                    self._opened_at = self._clock()  # open, or re-open after a failed trial
            raise
        with self._lock:
            self._failures = 0
            self._opened_at = None
        return result
