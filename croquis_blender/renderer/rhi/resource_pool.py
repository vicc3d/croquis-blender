"""Pooled GPU texture and storage buffer management with deterministic cleanup."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

_FORMAT_BYTES_PER_PIXEL = {
    "R8": 1,
    "R16F": 2,
    "R32F": 4,
    "R32I": 4,
    "R32UI": 4,
    "RG16F": 4,
    "RG32F": 8,
    "RG32UI": 8,
    "RGBA8": 4,
    "SRGB8_A8": 4,
    "RGBA16F": 8,
    "RGBA32F": 16,
    "RGBA32UI": 16,
    "DEPTH_COMPONENT32F": 4,
    "DEPTH24_STENCIL8": 4,
}


def bytes_per_pixel(fmt: str) -> int:
    """Return estimated bytes per texel for a Blender GPU texture format."""
    return _FORMAT_BYTES_PER_PIXEL.get(fmt.upper(), 4)


@dataclass(frozen=True)
class TextureDesc:
    """Descriptor for pooled 2D GPU textures."""

    width: int
    height: int
    format: str = "RGBA16F"
    mip_levels: int = 1
    label: str = ""

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Texture dimensions must be positive, got {(self.width, self.height)}")
        if self.mip_levels <= 0:
            raise ValueError(f"mip_levels must be positive, got {self.mip_levels}")

    def pool_key(self) -> tuple[int, int, str, int]:
        """Hashable structural key used for aliasing across compatible transient passes."""
        return (self.width, self.height, self.format, self.mip_levels)

    def estimated_bytes(self) -> int:
        base = self.width * self.height * bytes_per_pixel(self.format)
        if self.mip_levels == 1:
            return base
        total = 0
        w, h = self.width, self.height
        bpp = bytes_per_pixel(self.format)
        for _ in range(self.mip_levels):
            total += max(1, w) * max(1, h) * bpp
            w = max(1, w // 2)
            h = max(1, h // 2)
        return total


@dataclass(frozen=True)
class BufferDesc:
    """Descriptor for pooled GPU storage or uniform buffers."""

    size_bytes: int
    usage: str = "storage"
    element_stride: int = 4
    exact_size: bool = False
    label: str = ""

    def __post_init__(self) -> None:
        if self.size_bytes <= 0:
            raise ValueError(f"Buffer size_bytes must be positive, got {self.size_bytes}")

    def aligned_size(self) -> int:
        """Align size upward to reduce pool fragmentation while preserving exact sizing option."""
        size = int(self.size_bytes)
        if self.exact_size:
            return max(16, (size + 15) & ~15)
        # Round up to 256B under 4KB, or next power-of-two above 4KB.
        if size <= 4096:
            return max(256, (size + 255) & ~255)
        power = 1 << (size - 1).bit_length()
        return power

    def pool_key(self) -> tuple[int, str]:
        return (self.aligned_size(), self.usage)


@dataclass
class PooledTexture:
    """Wrapper tracking ownership and physical lifetime of an allocated texture."""

    desc: TextureDesc
    handle: Any
    byte_size: int
    persistent: bool = False
    in_use: bool = True


@dataclass
class PooledBuffer:
    """Wrapper tracking ownership and physical lifetime of an allocated GPU buffer."""

    desc: BufferDesc
    handle: Any
    allocated_bytes: int
    persistent: bool = False
    in_use: bool = True


class _HeadlessHandle:
    """Lightweight CPU stub used when Blender's `gpu` module is unavailable."""

    def __init__(self, kind: str, desc: Any) -> None:
        self.kind = kind
        self.desc = desc
        self.cleared_count = 0
        self.updated_count = 0

    def clear_to_zero(self) -> None:
        self.cleared_count += 1

    def update(self, _data: Any) -> None:
        self.updated_count += 1


def _default_texture_factory(desc: TextureDesc) -> Any:
    try:
        import gpu  # type: ignore
    except ImportError:
        return _HeadlessHandle("texture", desc)
    return gpu.types.GPUTexture((desc.width, desc.height), format=desc.format)


def _default_buffer_factory(allocated_bytes: int, desc: BufferDesc, initial_data: Any) -> Any:
    try:
        import gpu  # type: ignore
    except ImportError:
        return _HeadlessHandle("buffer", (allocated_bytes, desc.usage))

    if initial_data is not None:
        return gpu.types.GPUStorageBuf(initial_data)
    import numpy as np

    return gpu.types.GPUStorageBuf(np.zeros(max(1, (int(allocated_bytes) + 3) // 4), dtype=np.uint32))


class ResourcePool:
    """Manages reusable persistent and transient GPU textures and storage buffers."""

    def __init__(
        self,
        texture_factory: Callable[[TextureDesc], Any] | None = None,
        buffer_factory: Callable[[int, BufferDesc, Any], Any] | None = None,
    ) -> None:
        self._texture_factory = texture_factory or _default_texture_factory
        self._buffer_factory = buffer_factory or _default_buffer_factory
        self._free_textures: dict[tuple[int, int, str, int], list[PooledTexture]] = {}
        self._active_textures: list[PooledTexture] = []
        self._free_buffers: dict[tuple[int, str], list[PooledBuffer]] = {}
        self._active_buffers: list[PooledBuffer] = []
        self._hits = 0
        self._misses = 0
        self._allocations = 0

    def acquire_texture(self, desc: TextureDesc, *, persistent: bool = False) -> PooledTexture:
        """Acquire a matching pooled texture or allocate a new one."""
        key = desc.pool_key()
        bucket = self._free_textures.get(key)
        if bucket and not persistent:
            entry = bucket.pop()
            entry.desc = desc
            entry.in_use = True
            entry.persistent = persistent
            self._active_textures.append(entry)
            self._hits += 1
            return entry

        handle = self._texture_factory(desc)
        entry = PooledTexture(
            desc=desc,
            handle=handle,
            byte_size=desc.estimated_bytes(),
            persistent=persistent,
            in_use=True,
        )
        self._active_textures.append(entry)
        self._misses += 1
        self._allocations += 1
        return entry

    def release_texture(self, tex: PooledTexture) -> None:
        """Return a texture to its size/format bucket for reuse."""
        if not tex.in_use:
            return
        tex.in_use = False
        if tex in self._active_textures:
            self._active_textures.remove(tex)
        self._free_textures.setdefault(tex.desc.pool_key(), []).append(tex)

    def acquire_buffer(
        self,
        desc: BufferDesc,
        *,
        initial_data: Any = None,
        persistent: bool = False,
    ) -> PooledBuffer:
        """Acquire a pooled buffer matching aligned size and usage."""
        key = desc.pool_key()
        bucket = self._free_buffers.get(key)
        if bucket and not persistent and initial_data is None:
            entry = bucket.pop()
            entry.desc = desc
            entry.in_use = True
            entry.persistent = persistent
            self._active_buffers.append(entry)
            self._hits += 1
            return entry

        allocated = key[0]
        handle = self._buffer_factory(allocated, desc, initial_data)
        entry = PooledBuffer(
            desc=desc,
            handle=handle,
            allocated_bytes=allocated,
            persistent=persistent,
            in_use=True,
        )
        self._active_buffers.append(entry)
        self._misses += 1
        self._allocations += 1
        return entry

    def release_buffer(self, buf: PooledBuffer) -> None:
        """Return a storage/uniform buffer to the free pool."""
        if not buf.in_use:
            return
        buf.in_use = False
        if buf in self._active_buffers:
            self._active_buffers.remove(buf)
        self._free_buffers.setdefault(buf.desc.pool_key(), []).append(buf)

    def release_all_transients(self) -> None:
        """Return all non-persistent active resources to the free buckets."""
        for tex in [t for t in self._active_textures if not t.persistent]:
            self.release_texture(tex)
        for buf in [b for b in self._active_buffers if not b.persistent]:
            self.release_buffer(buf)

    def total_bytes(self) -> int:
        """Return total estimated bytes held across active and pooled allocations."""
        tex_bytes = sum(t.byte_size for t in self._active_textures)
        tex_bytes += sum(t.byte_size for b in self._free_textures.values() for t in b)
        buf_bytes = sum(b.allocated_bytes for b in self._active_buffers)
        buf_bytes += sum(b.allocated_bytes for lst in self._free_buffers.values() for b in lst)
        return tex_bytes + buf_bytes

    def stats(self) -> dict[str, int]:
        """Return pool utilization and reuse metrics."""
        return {
            "active_textures": len(self._active_textures),
            "pooled_textures": sum(len(v) for v in self._free_textures.values()),
            "active_buffers": len(self._active_buffers),
            "pooled_buffers": sum(len(v) for v in self._free_buffers.values()),
            "total_bytes": self.total_bytes(),
            "hits": self._hits,
            "misses": self._misses,
            "allocations": self._allocations,
        }

    def clear(self) -> None:
        """Drop every reference to GPU objects for safe Vulkan/OpenGL teardown."""
        for tex in self._active_textures:
            tex.handle = None
            tex.in_use = False
        for bucket in self._free_textures.values():
            for tex in bucket:
                tex.handle = None
        for buf in self._active_buffers:
            buf.handle = None
            buf.in_use = False
        for bucket in self._free_buffers.values():
            for buf in bucket:
                buf.handle = None
        self._active_textures.clear()
        self._free_textures.clear()
        self._active_buffers.clear()
        self._free_buffers.clear()
