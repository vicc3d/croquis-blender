"""Reduce resident IDs to a subject box and shade the unfinished edge."""
from __future__ import annotations

import time

import numpy as np

from ...core import compose, marker
from .context import ensure_context

_MAX_BOUNDS_BYTES = 256 * 1024


def _subject_shader(gpu):
    info = gpu.types.GPUShaderCreateInfo()
    info.local_group_size(16, 16, 1)
    info.sampler(0, "UINT_2D", "face_ids")
    info.storage_buf(0, "int", "face_classes[]", qualifiers={"READ"})
    info.storage_buf(1, "uint", "bounds[]", qualifiers={"READ", "WRITE"})
    info.push_constant("IVEC2", "image_size")
    info.push_constant("INT", "face_count")
    info.push_constant("INT", "shard_count")
    info.compute_source(r"""
        void main() {
            ivec2 p = ivec2(gl_GlobalInvocationID.xy);
            if (any(greaterThanEqual(p, image_size))) return;
            uint id = texelFetch(face_ids, ivec2(p.x, image_size.y - 1 - p.y), 0).r;
            if (id == 0u || id > uint(face_count)) return;
            int shard = int(gl_LocalInvocationIndex) % shard_count;
            int slot = (face_classes[id - 1u] * shard_count + shard) * 5;
            atomicAdd(bounds[slot], 1u);
            atomicMax(bounds[slot + 1], ~uint(p.x));
            atomicMax(bounds[slot + 2], ~uint(p.y));
            atomicMax(bounds[slot + 3], uint(p.x));
            atomicMax(bounds[slot + 4], uint(p.y));
        }
    """)
    return gpu.shader.create_from_info(info)


def _fade_shader(gpu):
    info = gpu.types.GPUShaderCreateInfo()
    info.local_group_size(8, 8, 1)
    info.storage_buf(0, "uint", "noise_words[]", qualifiers={"READ"})
    info.storage_buf(1, "uint", "ellipse_words[]", qualifiers={"READ"})
    info.image(0, "R32F", "FLOAT_2D", "fade_out", qualifiers={"WRITE"})
    info.push_constant("IVEC2", "image_size")
    info.push_constant("IVEC2", "grid_size")
    info.compute_source(r"""
        double noise(int i) {
            return packDouble2x32(uvec2(noise_words[2 * i], noise_words[2 * i + 1]));
        }
        double ellipse(int i) {
            return packDouble2x32(uvec2(ellipse_words[2 * i], ellipse_words[2 * i + 1]));
        }
        void main() {
            ivec2 p = ivec2(gl_GlobalInvocationID.xy);
            if (any(greaterThanEqual(p, image_size))) return;
            double rx = ellipse(2);
            if (rx == 0.0lf) {
                imageStore(fade_out, p, vec4(1.0));
                return;
            }
            int grid_end = grid_size.x * grid_size.y;
            int xslot = grid_end + 2 * p.x;
            int yslot = grid_end + 2 * (image_size.x + p.y);
            int i = int(noise(yslot)) * grid_size.x + int(noise(xslot));
            double fx = noise(xslot + 1);
            double fy = noise(yslot + 1);
            precise double wander = noise(i) * (1.0lf - fx) * (1.0lf - fy)
                                   + noise(i + 1) * fx * (1.0lf - fy)
                                   + noise(i + grid_size.x) * (1.0lf - fx) * fy
                                   + noise(i + grid_size.x + 1) * fx * fy;
            precise double dx = (double(p.x) - ellipse(0)) / rx;
            precise double dy = (double(p.y) - ellipse(1)) / ellipse(3);
            precise double d = sqrt(dx * dx + dy * dy);
            precise double f = (1.1lf - d) / 0.45lf + (wander - 0.5lf) * 0.7lf;
            imageStore(fade_out, p, vec4(float(clamp(f, 0.0lf, 1.0lf))));
        }
    """)
    return gpu.shader.create_from_info(info)


def _subject_box(words):
    """Keep NumPy's first height on ties and ignore a dominant ground class."""
    counts = words[:, 0]
    total = int(counts.sum())
    if not total:
        return None
    selected = counts > 0
    if len(counts) > 1:
        ground = 1 + int(np.argmax(counts[1:]))
        if 0.35 * total <= counts[ground] < total:
            selected[ground] = False
    used = words[selected]
    x_min, y_min = (~used[:, 1:3].max(axis=0)).tolist()
    x_max, y_max = used[:, 3:5].max(axis=0).tolist()
    return compose.subject_box_from_bounds(x_min, y_min, x_max, y_max)


class GpuFadePass:
    """Session-owned R32F fade texture in CPU row order for the paint shaders."""

    def __init__(self):
        self.close()

    def close(self):
        self._subject_shader = self._fade_shader = None
        self._shader_error = None
        self._face_table = self._bounds = self._noise_table = self._texture = None
        self._geometry_key = self._noise_key = self._view_key = None
        self._class_count = self._bounds_words = 0
        self._grid_size = None
        self.last_metrics = {}

    def render(self, ids, tris, normals, scale, geometry_key=None, view_key=None):
        import gpu

        started = time.perf_counter()
        self.last_metrics = {}
        if ids is None:
            return None
        if self._shader_error is not None:
            self.last_metrics = {"fallback_reason": self._shader_error}
            return None
        if view_key is not None and view_key == self._view_key:
            self.last_metrics = {"resident": True, "cache_hit": True,
                                 "upload_bytes": 0, "readback_bytes": 0}
            return self._texture
        self._view_key = None
        width, height = ids.width, ids.height
        upload_bytes = 0
        try:
            ensure_context()
            if self._subject_shader is None:
                self._subject_shader = _subject_shader(gpu)
            if self._fade_shader is None:
                self._fade_shader = _fade_shader(gpu)
        except Exception as exc:
            # Blender's Python shader compiler can raise a plain Exception.
            self._shader_error = str(exc)
            self.last_metrics = {"fallback_reason": self._shader_error}
            return None
        try:
            if self._face_table is None or geometry_key is None or self._geometry_key != geometry_key:
                flat = np.abs(normals[:, 2]) > 0.97
                heights = np.round(tris[flat, 0, 2] * 50.0).astype(np.int64)
                keys, ranks = np.unique(heights, return_inverse=True)
                classes = np.zeros(len(tris), dtype=np.int32)
                classes[flat] = ranks + 1
                self._face_table = gpu.types.GPUStorageBuf(classes)
                self._class_count = len(keys) + 1
                self._geometry_key = geometry_key
                upload_bytes += classes.nbytes

            # Spread common classes across lanes without an unbounded table.
            shards = min(32, _MAX_BOUNDS_BYTES // (self._class_count * 20))
            if not shards:
                raise ValueError("subject bounds table exceeds the readback budget")
            words = self._class_count * shards * 5
            if self._bounds_words != words:
                initial = np.zeros(words, dtype=np.uint32)
                self._bounds = gpu.types.GPUStorageBuf(initial)
                self._bounds_words = words
                upload_bytes += initial.nbytes
            else:
                self._bounds.clear_to_zero()
            shader = self._subject_shader
            shader.bind()
            shader.uniform_sampler("face_ids", ids)
            shader.storage_block("face_classes", self._face_table)
            shader.storage_block("bounds", self._bounds)
            shader.uniform_int("image_size", (width, height))
            shader.uniform_int("face_count", len(tris))
            shader.uniform_int("shard_count", shards)
            gpu.compute.dispatch(shader, (width + 15) // 16, (height + 15) // 16, 1)
            raw = self._bounds.read()
            entries = np.frombuffer(raw, dtype=np.uint32, count=words)
            entries = entries.reshape(self._class_count, shards, 5)
            bounds = entries.max(axis=1)
            bounds[:, 0] = entries[:, :, 0].sum(axis=1)
            box = _subject_box(bounds)

            noise_key = (width, height, scale)
            if noise_key != self._noise_key:
                grid, (y0, fy), (x0, fx) = marker.noise_grid((height, width), 90.0 * scale, 61)
                data = np.concatenate((grid.ravel(), np.column_stack((x0, fx)).ravel(),
                                       np.column_stack((y0, fy)).ravel()))
                self._noise_table = gpu.types.GPUStorageBuf(data.view(np.uint32))
                self._grid_size = (grid.shape[1], grid.shape[0])
                self._noise_key = noise_key
                upload_bytes += data.nbytes
            ellipse = np.asarray(compose.fade_ellipse(box, scale) if box is not None else (0,) * 4,
                                 dtype=np.float64)
            geometry = gpu.types.GPUStorageBuf(ellipse.view(np.uint32))
            upload_bytes += ellipse.nbytes
            if self._texture is None or (self._texture.width, self._texture.height) != (width, height):
                self._texture = gpu.types.GPUTexture((width, height), format="R32F")
            shader = self._fade_shader
            shader.bind()
            shader.storage_block("noise_words", self._noise_table)
            shader.storage_block("ellipse_words", geometry)
            shader.image("fade_out", self._texture)
            shader.uniform_int("image_size", (width, height))
            shader.uniform_int("grid_size", self._grid_size)
            gpu.compute.dispatch(shader, (width + 7) // 8, (height + 7) // 8, 1)
        except (RuntimeError, ValueError, TypeError, MemoryError) as exc:
            self.last_metrics = {"fallback_reason": str(exc)}
            return None
        self._view_key = view_key
        self.last_metrics = {"resident": True, "cache_hit": False, "subject_box": box,
                             "upload_bytes": upload_bytes, "readback_bytes": words * 4,
                             "total_ms": (time.perf_counter() - started) * 1000}
        return self._texture
