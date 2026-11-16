"""Compute visibility decisions for the legacy sampled-edge contract."""
from __future__ import annotations

import gc
import time

import numpy as np

from .context import ensure_context


def _create_shader(gpu):
    info = gpu.types.GPUShaderCreateInfo()
    info.local_group_size(64)
    info.storage_buf(0, "vec4", "samples[]", qualifiers={"READ"})
    info.storage_buf(1, "float", "depth[]", qualifiers={"READ"})
    info.image(0, 'R32F', 'FLOAT_2D', 'visible_img', qualifiers={'WRITE'})
    info.push_constant("INT", "sample_count")
    info.push_constant("IVEC2", "image_size")
    info.push_constant("BOOL", "perspective")
    info.push_constant('INT', 'output_width')
    info.compute_source("""
        void store_visible(uint i, float flag) {
            imageStore(visible_img, ivec2(i % uint(output_width), i / uint(output_width)), vec4(flag));
        }
        void main() {
            uint i = gl_GlobalInvocationID.x;
            if (i >= uint(sample_count)) return;
            vec4 s = samples[i];
            if (s.w < 0.5 || (perspective && s.z <= 0.0)) {
                store_visible(i, 0.0);
                return;
            }
            ivec2 p = ivec2(floor(s.xy));
            bool outside = false;
            float far_q = 3.402823466e+38;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    ivec2 q = p + ivec2(dx, dy);
                    if (q.x < 0 || q.y < 0 || q.x >= image_size.x || q.y >= image_size.y) {
                        outside = true;
                    } else {
                        far_q = min(far_q, depth[q.y * image_size.x + q.x]);
                    }
                }
            }
            bool shown = outside || s.z + (0.004 * abs(s.z) + 1e-12) >= far_q;
            store_visible(i, shown ? 1.0 : 0.0);
        }
    """)
    return gpu.shader.create_from_info(info)


def _create_run_shader(gpu):
    """Evaluate edge visibility and compact its multi-sample runs in one pass."""
    info = gpu.types.GPUShaderCreateInfo()
    info.local_group_size(64)
    info.storage_buf(0, "vec4", "samples[]", qualifiers={"READ"})
    info.storage_buf(1, "float", "depth[]", qualifiers={"READ"})
    # edge ids and the exact CPU on-screen bit share samples.w; signed values
    # retain visibility while keeping every supported 4M-sample id exact.
    info.image(0, "R32F", "FLOAT_2D", "run_img", qualifiers={"WRITE"})
    info.push_constant("INT", "sample_count")
    info.push_constant("IVEC2", "image_size")
    info.push_constant("BOOL", "perspective")
    info.push_constant("INT", "output_width")
    info.compute_source("""
        int edge_id(uint i) {
            return int(samples[i].w) - 1;
        }

        bool on_screen(uint i) {
            vec4 s = samples[i];
            ivec2 p = ivec2(floor(s.xy));
            return p.x >= 0 && p.y >= 0 && p.x < image_size.x && p.y < image_size.y
                   && (!perspective || s.z > 0.0);
        }

        bool raw_visible(uint i) {
            vec4 s = samples[i];
            if (!on_screen(i)) return false;
            ivec2 p = ivec2(floor(s.xy));
            bool outside = false;
            float far_q = 3.402823466e+38;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    ivec2 q = p + ivec2(dx, dy);
                    if (q.x < 0 || q.y < 0 || q.x >= image_size.x || q.y >= image_size.y) {
                        outside = true;
                    } else {
                        far_q = min(far_q, depth[q.y * image_size.x + q.x]);
                    }
                }
            }
            return outside || s.z + (0.004 * abs(s.z) + 1e-12) >= far_q;
        }

        bool raw_at(uint i, int delta) {
            int j = int(i) + delta;
            return j >= 0 && j < sample_count && raw_visible(uint(j));
        }

        bool shown(uint i) {
            if (raw_visible(i)) return true;
            if (!on_screen(i)) return false;
            int id = edge_id(i);
            bool p1 = i > 0 && edge_id(i - 1) == id;
            bool n1 = i + 1 < uint(sample_count) && edge_id(i + 1) == id;
            bool p2 = i > 1 && edge_id(i - 2) == id;
            bool n2 = i + 2 < uint(sample_count) && edge_id(i + 2) == id;
            bool single = p1 && n1 && on_screen(i - 1) && on_screen(i + 1)
                          && raw_at(i, -1) && raw_at(i, 1);
            bool two_right = p1 && n1 && n2 && on_screen(i - 1)
                             && on_screen(i + 1) && on_screen(i + 2)
                             && raw_at(i, -1) && !raw_at(i, 1) && raw_at(i, 2);
            bool two_left = p2 && p1 && n1 && on_screen(i - 2)
                            && on_screen(i - 1) && on_screen(i + 1)
                            && raw_at(i, -2) && !raw_at(i, -1) && raw_at(i, 1);
            return single || two_right || two_left;
        }

        void main() {
            uint i = gl_GlobalInvocationID.x;
            if (i >= uint(sample_count)) return;
            int id = edge_id(i);
            bool shown_here = shown(i);
            bool previous_same = i > 0 && edge_id(i - 1) == id;
            bool next_same = i + 1 < uint(sample_count) && edge_id(i + 1) == id;
            bool previous_shown = previous_same && shown(i - 1);
            bool next_shown = next_same && shown(i + 1);
            bool begins = shown_here && (!previous_shown || !previous_same) && next_same && next_shown;
            bool ends = shown_here && (!next_shown || !next_same) && previous_same && previous_shown;
            float record = 0.0;
            if (begins) record = float(i + 1);
            else if (ends) record = -float(i + 1);
            imageStore(run_img, ivec2(i % uint(output_width), i / uint(output_width)), vec4(record));
        }
    """)
    return gpu.shader.create_from_info(info)


class GpuVisibilityPass:
    """Evaluate visibility and stable visible-run boundaries on the GPU."""

    def __init__(self):
        self._shader = None
        self._output = None
        self._output_size = None
        self._run_shader = None
        self._run_output = None
        self._run_output_size = None
        self.run_dispatches = 0
        self.run_upload_bytes = 0
        self.run_readback_bytes = 0
        self.run_fallbacks = 0
        self.run_last_ms = 0.0
        self.dispatches = 0
        self.upload_bytes = 0
        self.readback_bytes = 0

    def close(self):
        self._shader = None
        self._output = None
        self._output_size = None
        self._run_shader = None
        self._run_output = None
        self._run_output_size = None

    def __call__(self, sx, sy, sq, on, zbuf, width, height, perspective):
        import gpu

        started = time.perf_counter()
        ensure_context()
        n = len(sx)
        if not n:
            return np.zeros(0, dtype=bool)
        samples = np.empty((n, 4), dtype=np.float32)
        samples[:, 0] = sx
        samples[:, 1] = sy
        samples[:, 2] = sq
        samples[:, 3] = on
        depth = np.asarray(zbuf, dtype=np.float32, order="C").reshape(-1)
        samples_buffer = samples
        depth_buffer = np.ascontiguousarray(depth)
        sample_storage = gpu.types.GPUStorageBuf(samples_buffer)
        depth_storage = gpu.types.GPUStorageBuf(depth_buffer)
        output_size = (min(4096, n), (n + min(4096, n) - 1) // min(4096, n))
        if self._output_size != output_size:
            self._output = gpu.types.GPUTexture(output_size, format='R32F')
            self._output_size = output_size
        shader = self._shader
        if shader is None:
            shader = self._shader = _create_shader(gpu)
        try:
            shader.bind()
            shader.storage_block("samples", sample_storage)
            shader.storage_block("depth", depth_storage)
            shader.image('visible_img', self._output)
            shader.uniform_int('output_width', output_size[0])
            shader.uniform_int("sample_count", n)
            shader.uniform_int("image_size", (int(width), int(height)))
            shader.uniform_int("perspective", int(bool(perspective)))
            max_invocations = 64 * 65535
            for start in range(0, n, max_invocations):
                groups = min((n - start + 63) // 64, 65535)
                # Dispatch base offsets are applied through a sliced output
                # in future capacity splitting; a single sampled batch is
                # bounded by visibility._BATCH (4,000,000), below this limit.
                if start:
                    raise RuntimeError("Visibility dispatch exceeded the validated single batch limit")
                gpu.compute.dispatch(shader, groups, 1, 1)
                self.dispatches += 1
            raw = self._output.read()
            flags = np.frombuffer(raw, dtype=np.float32, count=n).copy().astype(bool)
        finally:
            self.upload_bytes += int(samples.nbytes + depth.nbytes)
            self.readback_bytes += output_size[0] * output_size[1] * 4
            del depth_storage, sample_storage
            del depth_buffer, samples_buffer, shader
            gc.collect()
        self.last_ms = (time.perf_counter() - started) * 1000.0
        return flags

    def visible_runs(self, sx, sy, sq, edge_ids, zbuf, width, height,
                     perspective):
        """Compute visibility, close small gaps, and return ordered run endpoints.

        The texture holds one signed sample index per input sample. Positive
        records mark run starts and negative records mark ends, preserving the
        existing output order without atomics or a full visibility readback.
        """
        import gpu

        n = len(sx)
        if not n:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        samples = np.empty((n, 4), dtype=np.float32)
        samples[:, 0] = sx
        samples[:, 1] = sy
        samples[:, 2] = sq
        ids = np.ascontiguousarray(edge_ids, dtype=np.int32)
        samples[:, 3] = ids + 1
        depth = np.ascontiguousarray(zbuf, dtype=np.float32).reshape(-1)
        if ids.shape != (n,):
            self.run_fallbacks += 1
            return None
        started = time.perf_counter()
        try:
            ensure_context()
            output_size = (min(4096, n), (n + min(4096, n) - 1) // min(4096, n))
            if self._run_output_size != output_size:
                self._run_output = gpu.types.GPUTexture(output_size, format="R32F")
                self._run_output_size = output_size
            if self._run_shader is None:
                self._run_shader = _create_run_shader(gpu)
            samples_storage = gpu.types.GPUStorageBuf(samples)
            depth_storage = gpu.types.GPUStorageBuf(depth)
            shader = self._run_shader
            shader.bind()
            shader.storage_block("samples", samples_storage)
            shader.storage_block("depth", depth_storage)
            shader.image("run_img", self._run_output)
            shader.uniform_int("sample_count", n)
            shader.uniform_int("image_size", (int(width), int(height)))
            shader.uniform_int("perspective", int(bool(perspective)))
            shader.uniform_int("output_width", output_size[0])
            groups = min((n + 63) // 64, 65535)
            if (n + 63) // 64 > 65535:
                raise RuntimeError("Run dispatch exceeded the validated single batch limit")
            gpu.compute.dispatch(shader, groups, 1, 1)
            self.run_dispatches += 1
            self.dispatches += 1
            raw = self._run_output.read()
            records = np.frombuffer(raw, dtype=np.float32, count=n)
            starts = np.flatnonzero(records > 0.0)
            ends = np.flatnonzero(records < 0.0)
            if len(starts) != len(ends):
                raise RuntimeError("GPU run boundary counts disagree")
            self.run_upload_bytes += int(samples.nbytes + depth.nbytes)
            self.run_readback_bytes += output_size[0] * output_size[1] * 4
            self.upload_bytes += int(samples.nbytes + depth.nbytes)
            self.readback_bytes += output_size[0] * output_size[1] * 4
            self.run_last_ms = (time.perf_counter() - started) * 1000.0
            return starts, ends
        except Exception:
            self.run_fallbacks += 1
            return None
        finally:
            for name in ("depth_storage", "samples_storage", "shader"):
                if name in locals():
                    del locals()[name]
            gc.collect()
