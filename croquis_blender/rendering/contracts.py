"""Small, concrete data contracts for a Croquis render session."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SnapshotMeshInstance:
    """One placement of a deduplicated local mesh in world triangle order."""

    asset_index: int
    matrix: np.ndarray
    triangle_offset: int
    triangle_count: int

    def __post_init__(self) -> None:
        matrix = np.array(self.matrix, dtype=np.float64, order="C", copy=True).reshape(4, 4)
        matrix.setflags(write=False)
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "asset_index", int(self.asset_index))
        object.__setattr__(self, "triangle_offset", int(self.triangle_offset))
        object.__setattr__(self, "triangle_count", int(self.triangle_count))
        if self.asset_index < 0 or self.triangle_offset < 0 or self.triangle_count < 0:
            raise ValueError("mesh instance indices and counts must be non-negative")


@dataclass(frozen=True)
class SceneSnapshot:
    """Owned geometry/material arrays detached from Blender RNA.

    ``revision`` is supplied by the capture owner and must change whenever
    any captured data changes. ``triangles`` and edge arrays retain the
    established world-space contract for CPU consumers. Local mesh assets and
    instance records provide a deduplicated representation for GPU consumers.
    """

    triangles: np.ndarray
    hard_edges: np.ndarray = field(default_factory=lambda: np.zeros((0, 2, 3)))
    soft_edges: np.ndarray = field(default_factory=lambda: np.zeros((0, 2, 3)))
    soft_normals: np.ndarray = field(default_factory=lambda: np.zeros((0, 2, 3)))
    marker_colour: np.ndarray | None = None
    tone: np.ndarray | None = None
    revision: int | bytes = 0
    local_assets: tuple[Any, ...] = ()
    instances: tuple[SnapshotMeshInstance, ...] = ()
    local_geometry_complete: bool = False
    _take_ownership: bool = field(default=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        take_ownership = self._take_ownership
        for name, dtype in (("triangles", np.float64), ("hard_edges", np.float64),
                            ("soft_edges", np.float64), ("soft_normals", np.float64)):
            source = np.asarray(getattr(self, name))
            if take_ownership and (source.dtype != dtype or not source.flags.c_contiguous):
                raise ValueError(f"owned {name} buffer must be contiguous float64")
            arr = np.array(source, dtype=dtype, order="C", copy=not take_ownership)
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)
        for name in ("marker_colour", "tone"):
            arr = getattr(self, name)
            if arr is not None:
                if take_ownership and not arr.flags.c_contiguous:
                    raise ValueError(f"owned {name} buffer must be C-contiguous")
                arr = np.array(arr, order="C", copy=not take_ownership)
                arr.setflags(write=False)
                object.__setattr__(self, name, arr)
        object.__setattr__(self, "local_assets", tuple(self.local_assets))
        asset_keys = set()
        for asset in self.local_assets:
            if not all(hasattr(asset, name) for name in ("key", "vertices", "triangles")):
                raise TypeError("local assets must expose key, vertices, and triangles")
            try:
                if asset.key in asset_keys:
                    raise ValueError("local assets must be deduplicated by key")
                asset_keys.add(asset.key)
            except TypeError as exc:
                raise TypeError("local asset keys must be hashable") from exc
            for name in ("vertices", "triangles"):
                array = getattr(asset, name)
                if (not isinstance(array, np.ndarray)
                        or not array.flags.c_contiguous
                        or array.flags.writeable):
                    raise ValueError(
                        f"local asset {name} must be a contiguous, immutable NumPy array")
        instances = tuple(self.instances)
        for instance in instances:
            if not isinstance(instance, SnapshotMeshInstance):
                raise TypeError("instances must contain SnapshotMeshInstance values")
            if instance.asset_index >= len(self.local_assets):
                raise ValueError("mesh instance refers to a missing local asset")
            if instance.triangle_offset + instance.triangle_count > len(self.triangles):
                raise ValueError("mesh instance triangle range exceeds world geometry")
            asset = self.local_assets[instance.asset_index]
            if instance.triangle_count != len(asset.triangles):
                raise ValueError("mesh instance triangle count differs from its asset")
        object.__setattr__(self, "instances", instances)
        object.__setattr__(self, "local_geometry_complete", bool(self.local_geometry_complete))
        if self.local_geometry_complete:
            cursor = 0
            for instance in instances:
                if instance.triangle_offset != cursor:
                    raise ValueError(
                        "complete local geometry ranges must cover world geometry in order")
                cursor += instance.triangle_count
            if cursor != len(self.triangles):
                raise ValueError(
                    "complete local geometry ranges must cover all world triangles")

    @classmethod
    def from_owned_arrays(cls, *, triangles, hard_edges, soft_edges, soft_normals,
                          marker_colour=None, tone=None, revision=0, local_assets=(),
                          instances=(), local_geometry_complete=False):
        """Freeze capture-owned contiguous buffers without making another copy.

        The capture owner transfers these arrays to the snapshot and must not
        mutate them afterwards. Public construction retains defensive copies.
        """
        values = {
            "triangles": triangles, "hard_edges": hard_edges,
            "soft_edges": soft_edges, "soft_normals": soft_normals,
            "marker_colour": marker_colour, "tone": tone, "revision": revision,
            "local_assets": local_assets, "instances": instances,
            "local_geometry_complete": local_geometry_complete,
            "_take_ownership": True,
        }
        for name in ("triangles", "hard_edges", "soft_edges", "soft_normals",
                     "marker_colour", "tone"):
            array = values[name]
            if array is None:
                continue
            array = np.asarray(array)
            if not array.flags.c_contiguous:
                raise ValueError(f"owned {name} buffer must be C-contiguous")
            array.setflags(write=False)
            values[name] = array
        return cls(**values)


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
