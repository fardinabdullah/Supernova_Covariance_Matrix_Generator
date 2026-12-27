"""Wall-clock timing of pipeline stages."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Dict, Iterator


def format_seconds(s: float) -> str:
    """0.42 s · 12.3 s · 2 min 05 s"""
    if s < 1:
        return f"{s:.2f} s"
    if s < 60:
        return f"{s:.1f} s"
    m, sec = divmod(int(round(s)), 60)
    return f"{m} min {sec:02d} s"


class StageTimer:
    """Accumulates the duration of named stages, in call order."""

    def __init__(self) -> None:
        self.stages: Dict[str, float] = {}
        self._t0 = time.perf_counter()

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        t = time.perf_counter()
        try:
            yield
        finally:
            self.stages[name] = self.stages.get(name, 0.0) + time.perf_counter() - t

    def add(self, name: str, seconds: float) -> None:
        self.stages[name] = self.stages.get(name, 0.0) + seconds

    @property
    def total(self) -> float:
        return float(sum(self.stages.values()))

    def summary(self) -> str:
        parts = " · ".join(f"{k} {format_seconds(v)}" for k, v in self.stages.items() if v >= 0.005)
        return f"{format_seconds(self.total)} ({parts})" if parts else format_seconds(self.total)
