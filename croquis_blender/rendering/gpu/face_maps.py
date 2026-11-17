"""Resident per-pixel face maps derived from the native depth/ID attachment."""
from __future__ import annotations

import gc
import time

import numpy as np

from .context import ensure_context


def _shader(gpu):
    info = gpu.types.GPUShaderCreateInfo()
    info.local_group_size(8, 8, 1)
    info.sampler(0, "UINT_2D", "triangle_id_tex")
    info.sampler(1, "FLOAT_2D", "shadow_flags_tex")
    info.storage_buf(0, "float", "face_values[]", qualifiers={"READ"})
    info.storage_buf(1, "float", "face_planes[]", qualifiers={"READ"})
    info.storage_buf(2, "float", "face_colours[]", qualifiers={"READ"})
    info.storage_buf(3, "float", "face_tones[]", qualifiers={"READ"})
    info.image(0, "RGBA32F", "FLOAT_2D", "maps_out", qualifiers={"WRITE"})
    info.push_constant("IVEC2", "image_size")
    info.push_constant("INT", "face_count")
    info.push_constant("INT", "has_shadow_flags")
    info.push_constant("INT", "ground_plane_id")
    info.compute_source("""
        void main() {
            ivec2 p = ivec2(gl_GlobalInvocationID.xy);
            if (p.x >= image_size.x || p.y >= image_size.y) return;
            uint encoded_triangle = texelFetch(triangle_id_tex, p, 0).r;
            int triangle = int(encoded_triangle) - 1;
            vec4 result = vec4(-1.0, -1.0, -1.0, -1.0);
            if (triangle >= 0 && triangle < face_count) {
                result.x = face_values[triangle];
                result.y = face_planes[triangle];
                result.z = face_colours[triangle];
                result.w = face_tones[triangle];
            }
            if (has_shadow_flags != 0) {
                float shadow_flag = texelFetch(shadow_flags_tex, p, 0).r;
                if (shadow_flag > 0.5) result.x = 3.0;
                if (shadow_flag > 1.5) result.y = float(ground_plane_id);
            }
            imageStore(maps_out, p, result);
        }
    """)
    return gpu.shader.create_from_info(info)


class GpuFaceMapPass:
    """Map triangle IDs to marker values and plane IDs without CPU map transfer.

    ``face_values`` and ``face_planes`` are small per-triangle tables; the
    full-resolution maps are written into one resident RGBA32F texture. Its
    channels hold value, plane, colour and tone. The table inputs are per face;
    resident shadow flags can update value/ground-plane channels before paint.
    Hatch overlays remain outside this resident-map slice.
    """

    def __init__(self):
        self._shader = None
        self._maps = None
        self._empty_shadow_flags = None
        self._size = None
        self._table_buffers = []
        self._table_uploads = []
        self._table_snapshots = []
        self._table_capacity = 0
        self.last_metrics = {}

    def close(self):
        self._table_buffers.clear()
        self._table_uploads.clear()
        self._table_snapshots.clear()
        self._table_capacity = 0
        self._maps = None
        self._empty_shadow_flags = None
        self._size = None
        self._shader = None
        gc.collect()

    def render(self, triangle_id_texture, face_values, face_planes,
               face_colours=None, face_tones=None, shadow_flags=None,
               ground_plane_id=-1):
        import gpu

        started = time.perf_counter()
        ensure_context()
        if triangle_id_texture is None:
            raise ValueError("integer triangle ID attachment is required")
        width, height = int(triangle_id_texture.width), int(triangle_id_texture.height)
        values = np.ascontiguousarray(face_values, dtype=np.float32).reshape(-1)
        planes = np.ascontiguousarray(face_planes, dtype=np.float32).reshape(-1)
        colours = np.full(len(values), -1.0, dtype=np.float32) if face_colours is None else np.ascontiguousarray(face_colours, dtype=np.float32).reshape(-1)
        tones = np.full(len(values), -1.0, dtype=np.float32) if face_tones is None else np.ascontiguousarray(face_tones, dtype=np.float32).reshape(-1)
        if not len(values) or len(values) != len(planes):
            raise ValueError("face value and plane tables must have equal non-zero lengths")
        if len(colours) != len(values) or len(tones) != len(values):
            raise ValueError("optional face colour and tone tables must match the face count")
        if width < 1 or height < 1:
            raise ValueError("depth attachment must have non-zero dimensions")
        if shadow_flags is not None:
            if (int(shadow_flags.width), int(shadow_flags.height)) != (width, height):
                raise ValueError("resident shadow flags must match the depth attachment dimensions")
            if int(ground_plane_id) < 0:
                raise ValueError("resident ground shadows require a non-negative plane ID")
        if len(values) >= 2**24:
            raise ValueError("face IDs in the depth attachment require fewer than 2**24 faces")

        output_texture_recreated = self._size != (width, height)
        if output_texture_recreated:
            self._maps = gpu.types.GPUTexture((width, height), format="RGBA32F")
            self._size = (width, height)
        if self._shader is None:
            self._shader = _shader(gpu)

        count = len(values)
        allocate_tables = count > self._table_capacity or len(self._table_buffers) != 4
        allocations = 0
        reuses = 0
        updates = 0
        upload_bytes = 0
        if allocate_tables:
            capacity = max(1, 1 << (count - 1).bit_length())
            buffers = []
            uploads = []
            snapshots = []
            for table in (values, planes, colours, tones):
                padded = np.full(capacity, -1.0, dtype=np.float32)
                padded[:count] = table
                initial = gpu.types.Buffer("FLOAT", [capacity], padded)
                buffers.append(gpu.types.GPUStorageBuf(initial))
                uploads.append(initial)
                snapshots.append(np.array(table, copy=True, order="C"))
            # Replace the full set together so every binding has one capacity.
            self._table_buffers = buffers
            self._table_uploads = uploads
            self._table_snapshots = snapshots
            self._table_capacity = capacity
            allocations = 4
            updates = 4
            upload_bytes = 4 * capacity * np.dtype(np.float32).itemsize
        else:
            tables = (values, planes, colours, tones)
            for index, (storage, table, snapshot) in enumerate(zip(
                    self._table_buffers, tables, self._table_snapshots)):
                if table.shape == snapshot.shape and np.array_equal(table, snapshot):
                    continue
                padded = np.full(self._table_capacity, -1.0, dtype=np.float32)
                padded[:count] = table
                initial = gpu.types.Buffer("FLOAT", [self._table_capacity], padded)
                storage.update(initial)
                self._table_uploads[index] = initial
                self._table_snapshots[index] = np.array(table, copy=True, order="C")
                updates += 1
                upload_bytes += self._table_capacity * np.dtype(np.float32).itemsize
            reuses = 4

        value_buffer, plane_buffer, colour_buffer, tone_buffer = self._table_buffers
        shader = self._shader
        shader.bind()
        shader.uniform_sampler("triangle_id_tex", triangle_id_texture)
        if self._empty_shadow_flags is None:
            self._empty_shadow_flags = gpu.types.GPUTexture((1, 1), format="R32F")
        shader.uniform_sampler("shadow_flags_tex",
                               shadow_flags if shadow_flags is not None
                               else self._empty_shadow_flags)
        shader.storage_block("face_values", value_buffer)
        shader.storage_block("face_planes", plane_buffer)
        shader.storage_block("face_colours", colour_buffer)
        shader.storage_block("face_tones", tone_buffer)
        shader.image("maps_out", self._maps)
        shader.uniform_int("image_size", (width, height))
        shader.uniform_int("face_count", len(values))
        shader.uniform_int("has_shadow_flags", 1 if shadow_flags is not None else 0)
        shader.uniform_int("ground_plane_id", int(ground_plane_id))
        gpu.compute.dispatch(shader, (width + 7) // 8, (height + 7) // 8, 1)
        self.last_metrics = {
            "backend": str(gpu.platform.backend_type_get()).lower(),
            "passes": {"depth_id_to_face_maps": "gpu_compute"},
            "face_table_data_bytes": int(values.nbytes + planes.nbytes + colours.nbytes + tones.nbytes),
            "face_table_upload_bytes": int(upload_bytes),
            "face_table_allocations": allocations,
            "face_table_reuses": reuses,
            "face_table_updates": updates,
            "face_table_updated_bytes": int(upload_bytes),
            "face_table_unchanged_slots": int(4 - updates) if not allocate_tables else 0,
            "face_table_capacity": int(self._table_capacity),
            "output_texture_recreated": bool(output_texture_recreated),
            "map_upload_bytes": 0,
            "map_readback_bytes": 0,
            "shadow_flags_composited": bool(shadow_flags is not None),
            "shadow_flag_readback_bytes": 0,
            "resident_map_bytes": int(width * height * 16),
            "face_count": int(len(values)),
            "resolution": (width, height),
            "total_ms": (time.perf_counter() - started) * 1000.0,
        }
        return self._maps
