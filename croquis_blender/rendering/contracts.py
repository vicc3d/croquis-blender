"""Small, concrete data contracts for a Croquis render session."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SceneSnapshot:
    """Owned geometry/material arrays detached from Blender RNA.

    ``revision`` is supplied by the capture owner and must change whenever
    any captured data changes. These first contracts preserve the existing
    world-space representation; indexed local meshes and per-instance
    transforms are a later cache migration, not implied by this type.
    """

    triangles: np.ndarray
    hard_edges: np.ndarray = field(default_factory=lambda: np.zeros((0, 2, 3)))
    soft_edges: np.ndarray = field(default_factory=lambda: np.zeros((0, 2, 3)))
    soft_normals: np.ndarray = field(default_factory=lambda: np.zeros((0, 2, 3)))
    marker_colour: np.ndarray | None = None
    tone: np.ndarray | None = None
    revision: int = 0

    def __post_init__(self) -> None:
        for name, dtype in (("triangles", np.float64), ("hard_edges", np.float64),
                            ("soft_edges", np.float64), ("soft_normals", np.float64)):
            arr = np.array(getattr(self, name), dtype=dtype, order="C", copy=True)
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)
        for name in ("marker_colour", "tone"):
            arr = getattr(self, name)
            if arr is not None:
                arr = np.array(arr, order="C", copy=True)
                arr.setflags(write=False)
                object.__setattr__(self, name, arr)


@dataclass(frozen=True)
class RenderRequest:
    """One drawing request; ``purpose`` distinguishes viewport and final."""

    width: int
    transparent: bool = False
    purpose: str = "diagnostic"
    generation: int = 0
    settings: Any = None

    def __post_init__(self) -> None:
        if self.width < 1:
            raise ValueError("width must be positive")
        if self.purpose not in {"viewport", "final", "diagnostic", "export"}:
            raise ValueError(f"unknown render purpose: {self.purpose}")


@dataclass
class RenderFrame:
    """Renderer output and honest pass/timing provenance."""

    generation: int
    layers: Any | None = None
    texture: Any | None = None
    passes: dict[str, str] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def is_gpu_resident(self) -> bool:
        return self.texture is not None
