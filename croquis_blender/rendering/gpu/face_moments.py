"""Compact per-plane screen-space moments for resident triangle IDs."""
from __future__ import annotations

import gc
import time

import numpy as np

from .context import ensure_context


def _shader(gpu):
    info = gpu.types.GPUShaderCreateInfo()
    info.local_group_size(8, 8, 1)
    info.sampler(0, "UINT_2D", "triangle_id_tex")
    info.storage_buf(0, "int", "face_planes[]", qualifiers={"READ"})
    info.storage_buf(1, "uint", "moment_words[]", qualifiers={"READ", "WRITE"})
    info.push_constant("IVEC2", "image_size")
    info.push_constant("INT", "face_count")
    info.push_constant("INT", "plane_count")
    info.compute_source(r"""
        void add_u64(uint slot, uint value) {
            uint before = atomicAdd(moment_words[slot], value);
            if (before + value < before) atomicAdd(moment_words[slot + 1u], 1u);
        }
        void main() {
            ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
            if (pixel.x >= image_size.x || pixel.y >= image_size.y) return;
            uint encoded = texelFetch(triangle_id_tex, pixel, 0).r;
            if (encoded == 0u) return;
            int triangle = int(encoded - 1u);
            if (triangle < 0 || triangle >= face_count) return;
            int plane = face_planes[triangle];
            if (plane < 0 || plane >= plane_count) return;
            uint x = uint(pixel.x);
            uint y = uint(image_size.y - 1 - pixel.y);
            uint slot = uint(plane) * 12u;
            add_u64(slot, 1u);
            add_u64(slot + 2u, x);
            add_u64(slot + 4u, y);
            add_u64(slot + 6u, x * x);
            add_u64(slot + 8u, y * y);
            add_u64(slot + 10u, x * y);
        }
    """)
    return gpu.shader.create_from_info(info)


class GpuFaceMomentsPass:
    """Reduce resident face IDs to exact integer moments per stroke plane.

    Each plane returns count, sums of x/y, sums of x²/y² and xy. The GPU keeps
    only 64-bit integer accumulators (two 32-bit atomic words) and transfers
    this compact table back; pixel IDs and maps stay resident.
    """

    def __init__(self):
        self._shader = None
        self._plane_storage = None
        self._plane_initial = None
        self._plane_snapshot = None
        self._plane_capacity = 0
        self._moment_storage = None
        self._moment_initial = None
        self._moment_capacity = 0
        self.last_metrics = {}

    def close(self):
        self._plane_storage = self._plane_initial = self._plane_snapshot = None
        self._plane_capacity = 0
        self._moment_storage = self._moment_initial = None
        self._moment_capacity = 0
        self._shader = None
        self.last_metrics = {}
        gc.collect()

    def render(self, triangle_id_texture, face_planes, plane_count):
        import gpu

        started = time.perf_counter()
        ensure_context()
        if triangle_id_texture is None:
            raise ValueError("resident triangle IDs are required for face moments")
        width, height = int(triangle_id_texture.width), int(triangle_id_texture.height)
        planes = np.ascontiguousarray(face_planes, dtype=np.int32).reshape(-1)
        plane_count = int(plane_count)
        if plane_count < 1:
            raise ValueError("face moments require at least one plane slot")
        if len(planes) >= 2**24:
            raise ValueError("face IDs in the R32UI attachment require fewer than 2**24 faces")
        if not len(planes):
            self.last_metrics = {
                "backend": str(gpu.platform.backend_type_get()).lower(),
                "dispatches": 0, "planes": plane_count, "face_count": 0,
                "sample_pixels": 0, "upload_bytes": 0, "readback_bytes": 0,
                "pixel_id_upload_bytes": 0, "cpu_fallback": False,
                "total_ms": (time.perf_counter() - started) * 1000.0,
            }
            return np.zeros((plane_count, 6), dtype=np.uint64)

        plane_capacity = max(1, 1 << (len(planes) - 1).bit_length())
        plane_upload_bytes = 0
        if self._plane_storage is None or plane_capacity > self._plane_capacity:
            padded = np.zeros(plane_capacity, dtype=np.int32)
            padded[:len(planes)] = planes
            self._plane_initial = gpu.types.Buffer("INT", [plane_capacity], padded)
            self._plane_storage = gpu.types.GPUStorageBuf(self._plane_initial)
            self._plane_capacity = plane_capacity
            self._plane_snapshot = planes.copy()
            plane_upload_bytes = int(padded.nbytes)
        elif (self._plane_snapshot.shape != planes.shape
              or not np.array_equal(self._plane_snapshot, planes)):
            padded = np.zeros(self._plane_capacity, dtype=np.int32)
            padded[:len(planes)] = planes
            self._plane_initial = gpu.types.Buffer("INT", [self._plane_capacity], padded)
            self._plane_storage.update(self._plane_initial)
            self._plane_snapshot = planes.copy()
            plane_upload_bytes = int(padded.nbytes)

        required_words = plane_count * 12
        moment_init_bytes = 0
        if self._moment_storage is None or required_words > self._moment_capacity:
            self._moment_capacity = max(12, 1 << (required_words - 1).bit_length())
            self._moment_initial = gpu.types.Buffer(
                "UINT", [self._moment_capacity], np.zeros(self._moment_capacity, dtype=np.uint32))
            self._moment_storage = gpu.types.GPUStorageBuf(self._moment_initial)
            moment_init_bytes = int(self._moment_capacity * np.dtype(np.uint32).itemsize)
        self._moment_storage.clear_to_zero()
        if self._shader is None:
            self._shader = _shader(gpu)

        shader = self._shader
        shader.bind()
        shader.uniform_sampler("triangle_id_tex", triangle_id_texture)
        shader.storage_block("face_planes", self._plane_storage)
        shader.storage_block("moment_words", self._moment_storage)
        shader.uniform_int("image_size", (width, height))
        shader.uniform_int("face_count", len(planes))
        shader.uniform_int("plane_count", plane_count)
        gpu.compute.dispatch(shader, (width + 7) // 8, (height + 7) // 8, 1)
        raw = self._moment_storage.read()
        words = np.frombuffer(raw, dtype=np.uint32, count=required_words)
        pairs = words.reshape(plane_count, 6, 2).astype(np.uint64)
        moments = pairs[:, :, 0] | (pairs[:, :, 1] << np.uint64(32))
        readback_bytes = int(required_words * np.dtype(np.uint32).itemsize)
        self.last_metrics = {
            "backend": str(gpu.platform.backend_type_get()).lower(),
            "dispatches": 1, "planes": plane_count, "face_count": len(planes),
            "sample_pixels": width * height,
            "upload_bytes": plane_upload_bytes + moment_init_bytes,
            "face_plane_table_upload_bytes": plane_upload_bytes,
            "moment_buffer_initialization_bytes": moment_init_bytes,
            "readback_bytes": readback_bytes,
            "pixel_id_upload_bytes": 0,
            "cpu_fallback": False,
            "cpu_reference_pixel_scan": False,
            "total_ms": (time.perf_counter() - started) * 1000.0,
        }
        return moments
