"""Top-Level Acceleration Structure (TLAS): instance transforms, culling, and SSBO pack."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from ..rhi.resource_pool import BufferDesc, PooledBuffer, ResourcePool
from .blas_pool import BlasEntry, BlasPool


@dataclass
class TlasInstance:
    """Single dynamic scene instance referencing a static BLAS entry."""

    mesh_key: str
    model_matrix: np.ndarray  # (4, 4) float32 row-major
    object_id: int
    material_id: int = 0
    instance_flags: int = 0
    fade_start: float = 0.0
    fade_end: float = 0.0


@dataclass
class TlasPackResult:
    """Result of frustum culling and GPU TLAS instance packing."""

    total_instances: int
    visible_count: int
    culled_count: int
    packed_gpu: np.ndarray  # (visible_count,) structured TLAS_GPU_DTYPE
    gpu_buffer: PooledBuffer | None = None


def extract_frustum_planes(view_proj_row_major: np.ndarray) -> np.ndarray:
    """Extract 6 normalized inward frustum planes `(6, 4)` from a clip matrix `Clip = M * p`."""
    m = np.asarray(view_proj_row_major, dtype=np.float64).reshape(4, 4)
    # Gribb/Hartmann clip planes for OpenGL [-1, 1]^3 NDC:
    # left   : r3 + r0 >= 0
    # right  : r3 - r0 >= 0
    # bottom : r3 + r1 >= 0
    # top    : r3 - r1 >= 0
    # near   : r3 + r2 >= 0
    # far    : r3 - r2 >= 0
    planes = np.stack([
        m[3] + m[0],
        m[3] - m[0],
        m[3] + m[1],
        m[3] - m[1],
        m[3] + m[2],
        m[3] - m[2],
    ], axis=0)
    norms = np.linalg.norm(planes[:, :3], axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    planes = planes / safe
    return np.ascontiguousarray(planes, dtype=np.float32)


class TlasScene:
    """Maintains dynamic frame instances and packs visible instances for GPU passes."""

    def __init__(self, blas_pool: BlasPool, resource_pool: ResourcePool | None = None) -> None:
        self.blas_pool = blas_pool
        self._pool = resource_pool or ResourcePool()
        self._instances: list[TlasInstance] = []
        self._gpu_buffer: PooledBuffer | None = None

    def clear_instances(self) -> None:
        self._instances.clear()

    def add_instance(self, instance: TlasInstance) -> None:
        self._instances.append(instance)

    def set_instances(self, instances: list[TlasInstance]) -> None:
        self._instances = list(instances)

    @property
    def instances(self) -> tuple[TlasInstance, ...]:
        return tuple(self._instances)

    def cull_and_pack(
        self,
        frustum_planes: np.ndarray | None = None,
        camera_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        *,
        upload_to_gpu: bool = False,
        use_native: bool | None = None,
    ) -> TlasPackResult:
        """Cull instances against view frustum and pack visible std430 TLAS structs."""
        from ...native import loader as native_loader

        total = len(self._instances)
        if total == 0:
            empty_out = np.zeros((0,), dtype=native_loader.TLAS_GPU_DTYPE)
            return TlasPackResult(0, 0, 0, empty_out, None)

        if frustum_planes is None:
            # Always-inside planes: nx=0, ny=0, nz=0, d=1 -> 0 + 1 >= 0
            planes = np.zeros((6, 4), dtype=np.float32)
            planes[:, 3] = 1.0
        else:
            planes = np.ascontiguousarray(frustum_planes, dtype=np.float32).reshape(6, 4)

        inputs = np.zeros((total,), dtype=native_loader.TLAS_INPUT_DTYPE)
        blas_index_map: dict[str, int] = {}
        for idx, inst in enumerate(self._instances):
            blas: BlasEntry | None = self.blas_pool.get(inst.mesh_key)
            if blas is None:
                raise KeyError(f"Missing BLAS entry for mesh_key={inst.mesh_key!r}")
            bidx = blas_index_map.setdefault(inst.mesh_key, len(blas_index_map))
            inputs[idx]["model"] = np.asarray(inst.model_matrix, dtype=np.float32).reshape(16)
            inputs[idx]["local_min"] = blas.aabb_min
            inputs[idx]["local_max"] = blas.aabb_max
            inputs[idx]["object_id"] = int(inst.object_id)
            inputs[idx]["material_id"] = int(inst.material_id)
            inputs[idx]["blas_index"] = int(bidx)
            inputs[idx]["instance_flags"] = int(inst.instance_flags)
            inputs[idx]["fade_start"] = float(inst.fade_start)
            inputs[idx]["fade_end"] = float(inst.fade_end)

        packed_gpu = native_loader.cull_and_pack_tlas(
            inputs,
            planes,
            camera_pos=camera_pos,
            use_native=use_native,
        )
        visible_count = int(len(packed_gpu))
        gpu_buf = None
        if upload_to_gpu:
            byte_len = max(112, packed_gpu.nbytes)
            if self._gpu_buffer is not None and self._gpu_buffer.allocated_bytes >= byte_len:
                if visible_count > 0:
                    self._gpu_buffer.handle.update(packed_gpu.view(np.uint32))
                gpu_buf = self._gpu_buffer
            else:
                if self._gpu_buffer is not None:
                    self._pool.release_buffer(self._gpu_buffer)
                self._gpu_buffer = self._pool.acquire_buffer(
                    BufferDesc(byte_len, usage="storage", exact_size=False, label="tlas_visible"),
                    initial_data=packed_gpu.view(np.uint32) if visible_count > 0 else None,
                    persistent=True,
                )
                gpu_buf = self._gpu_buffer

        return TlasPackResult(
            total_instances=total,
            visible_count=visible_count,
            culled_count=total - visible_count,
            packed_gpu=packed_gpu,
            gpu_buffer=gpu_buf,
        )

    def clear(self) -> None:
        self._instances.clear()
        if self._gpu_buffer is not None:
            self._pool.release_buffer(self._gpu_buffer)
            self._gpu_buffer = None
