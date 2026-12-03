"""Lightweight pass timing and GPU resource telemetry without hot-path sync stalls."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any


@dataclass(frozen=True)
class PassTiming:
    """Execution telemetry for a single RenderGraph pass."""

    name: str
    cpu_ms: float
    culled: bool = False
    dispatches: int = 0
    draw_calls: int = 0
    gpu_ms: float | None = None
    notes: dict[str, Any] = field(default_factory=dict)


@dataclass
class FrameStats:
    """Aggregated telemetry for a single rendered frame."""

    frame_index: int
    total_cpu_ms: float = 0.0
    passes_executed: int = 0
    passes_culled: int = 0
    peak_pool_bytes: int = 0
    passes: list[PassTiming] = field(default_factory=list)


class GpuTelemetry:
    """Collects per-frame pass timings and resource memory stats without sync readbacks."""

    def __init__(self, history_limit: int = 64) -> None:
        self._history_limit = max(1, int(history_limit))
        self._frame_index = 0
        self._frame_start = 0.0
        self._current: FrameStats | None = None
        self._history: list[FrameStats] = []

    def begin_frame(self) -> FrameStats:
        """Start timing a new frame."""
        self._frame_index += 1
        self._frame_start = perf_counter()
        self._current = FrameStats(frame_index=self._frame_index)
        return self._current

    def record_pass(
        self,
        name: str,
        cpu_ms: float,
        *,
        culled: bool = False,
        dispatches: int = 0,
        draw_calls: int = 0,
        gpu_ms: float | None = None,
        notes: dict[str, Any] | None = None,
    ) -> PassTiming:
        """Record timing for one pass in the active frame."""
        entry = PassTiming(
            name=name,
            cpu_ms=float(cpu_ms),
            culled=bool(culled),
            dispatches=int(dispatches),
            draw_calls=int(draw_calls),
            gpu_ms=gpu_ms,
            notes=dict(notes or {}),
        )
        if self._current is not None:
            self._current.passes.append(entry)
            if culled:
                self._current.passes_culled += 1
            else:
                self._current.passes_executed += 1
        return entry

    def end_frame(self, peak_pool_bytes: int = 0) -> FrameStats:
        """Finalize frame metrics and append to rolling history."""
        elapsed_ms = (perf_counter() - self._frame_start) * 1000.0
        stats = self._current or FrameStats(frame_index=self._frame_index)
        stats.total_cpu_ms = elapsed_ms
        stats.peak_pool_bytes = int(peak_pool_bytes)
        self._history.append(stats)
        if len(self._history) > self._history_limit:
            self._history.pop(0)
        self._current = None
        return stats

    @property
    def last_frame(self) -> FrameStats | None:
        return self._history[-1] if self._history else None

    @property
    def history(self) -> tuple[FrameStats, ...]:
        return tuple(self._history)

    def average_cpu_ms(self) -> float:
        """Return rolling mean CPU frame dispatch time in milliseconds."""
        if not self._history:
            return 0.0
        return sum(f.total_cpu_ms for f in self._history) / len(self._history)

    def clear(self) -> None:
        """Reset recorded telemetry history."""
        self._history.clear()
        self._current = None
        self._frame_index = 0
