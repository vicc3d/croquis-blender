"""Bottom-Level Asset Storage (BLAS): caches static mesh topology and edge SSBOs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from ..rhi.resource_pool import BufferDesc, PooledBuffer, ResourcePool

HARD_ANGLE_DEG = 30.0
FLAT_ANGLE_DEG = 0.5

EDGE_FLAG_BOUNDARY = 1
EDGE_FLAG_HARD = 2
EDGE_FLAG_FLAT = 4


@dataclass
class BlasEntry:
    """Cached static mesh topology and optional resident GPU SSBOs."""

    mesh_key: str
    version: int
    vertex_count: int
    triangle_count: int
    edge_count: int
    vertices: np.ndarray        # (V, 3) float32
    triangles: np.ndarray       # (T, 3) uint32
    edges: np.ndarray           # (E,) structured EDGE_RECORD_DTYPE
    aabb_min: tuple[float, float, float]
    aabb_max: tuple[float, float, float]
    vertex_buffer: PooledBuffer | None = None
    index_buffer: PooledBuffer | None = None
    edge_buffer: PooledBuffer | None = None


class BlasPool:
    """Deduplicates and caches static BLAS geometry across instances and camera frames."""

    def __init__(self, resource_pool: ResourcePool | None = None) -> None:
        self._pool = resource_pool or ResourcePool()
        self._entries: dict[str, BlasEntry] = {}
        self._hits = 0
        self._misses = 0

    def get_or_build(
        self,
        mesh_key: str,
        version: int,
        vertices: np.ndarray,
        triangles: np.ndarray,
        *,
        upload_to_gpu: bool = False,
        use_native: bool | None = None,
        hard_angle_deg: float = HARD_ANGLE_DEG,
        flat_angle_deg: float = FLAT_ANGLE_DEG,
    ) -> BlasEntry:
        """Return cached BLAS for `(mesh_key, version)` or extract/upload on cache miss."""
        cached = self._entries.get(mesh_key)
        if cached is not None and cached.version == version:
            self._hits += 1
            if upload_to_gpu and cached.vertex_buffer is None:
                self._upload_entry(cached)
            return cached

        if cached is not None:
            self._release_entry_buffers(cached)

        self._misses += 1
        from ...native import loader as native_loader

        verts_f32 = np.ascontiguousarray(vertices, dtype=np.float32).reshape(-1, 3)
        tris_u32 = np.ascontiguousarray(triangles, dtype=np.uint32).reshape(-1, 3)
        topo = native_loader.extract_mesh_topology(
            verts_f32,
            tris_u32,
            hard_angle_deg=hard_angle_deg,
            flat_angle_deg=flat_angle_deg,
            use_native=use_native,
        )
        entry = BlasEntry(
            mesh_key=mesh_key,
            version=version,
            vertex_count=len(verts_f32),
            triangle_count=len(tris_u32),
            edge_count=len(topo["edges"]),
            vertices=verts_f32,
            triangles=tris_u32,
            edges=topo["edges"],
            aabb_min=tuple(float(x) for x in topo["aabb_min"]),
            aabb_max=tuple(float(x) for x in topo["aabb_max"]),
        )
        if upload_to_gpu:
            self._upload_entry(entry)
        self._entries[mesh_key] = entry
        return entry

    def get(self, mesh_key: str) -> BlasEntry | None:
        return self._entries.get(mesh_key)

    def ensure_uploaded(self, entry: BlasEntry) -> None:
        """Upload static vertex, triangle, and edge SSBOs to GPU if not already resident."""
        if entry.vertex_buffer is None:
            self._upload_entry(entry)

    def replace_edges(self, entry: BlasEntry, edges: np.ndarray) -> None:
        """Replace an entry's edge records (e.g., seam/sharp flags) and refresh GPU SSBO if resident."""
        new_edges = np.ascontiguousarray(edges)
        entry.edges = new_edges
        entry.edge_count = int(len(new_edges))
        if entry.edge_buffer is not None:
            self._pool.release_buffer(entry.edge_buffer)
            edges_bytes = max(48, new_edges.nbytes)
            entry.edge_buffer = self._pool.acquire_buffer(
                BufferDesc(edges_bytes, usage="storage", exact_size=True, label=f"{entry.mesh_key}:edges"),
                initial_data=new_edges.view(np.uint32) if entry.edge_count else None,
                persistent=True,
            )

    def _upload_entry(self, entry: BlasEntry) -> None:
        verts_bytes = max(16, entry.vertices.nbytes)
        tris_bytes = max(16, entry.triangles.nbytes)
        edges_bytes = max(48, entry.edges.nbytes)

        v_raw = np.pad(entry.vertices, ((0, 0), (0, 1)), constant_values=1.0).astype(np.float32)
        entry.vertex_buffer = self._pool.acquire_buffer(
            BufferDesc(max(16, v_raw.nbytes), usage="storage", exact_size=True, label=f"{entry.mesh_key}:verts"),
            initial_data=v_raw.reshape(-1),
            persistent=True,
        )
        entry.index_buffer = self._pool.acquire_buffer(
            BufferDesc(tris_bytes, usage="storage", exact_size=True, label=f"{entry.mesh_key}:tris"),
            initial_data=entry.triangles.reshape(-1) if entry.triangle_count else None,
            persistent=True,
        )
        entry.edge_buffer = self._pool.acquire_buffer(
            BufferDesc(edges_bytes, usage="storage", exact_size=True, label=f"{entry.mesh_key}:edges"),
            initial_data=entry.edges.view(np.uint32) if entry.edge_count else None,
            persistent=True,
        )

    def _release_entry_buffers(self, entry: BlasEntry) -> None:
        for attr in ("vertex_buffer", "index_buffer", "edge_buffer"):
            buf = getattr(entry, attr)
            if buf is not None:
                self._pool.release_buffer(buf)
                setattr(entry, attr, None)

    def invalidate(self, mesh_key: str) -> None:
        entry = self._entries.pop(mesh_key, None)
        if entry is not None:
            self._release_entry_buffers(entry)

    def stats(self) -> dict[str, Any]:
        return {
            "entries": len(self._entries),
            "hits": self._hits,
            "misses": self._misses,
            "pool": self._pool.stats(),
        }

    def clear(self) -> None:
        for entry in self._entries.values():
            self._release_entry_buffers(entry)
        self._entries.clear()
        self._hits = 0
        self._misses = 0
