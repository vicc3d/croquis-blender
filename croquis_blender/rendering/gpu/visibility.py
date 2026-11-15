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


class GpuVisibilityPass:
    """Evaluate sampled edge visibility on GPU; run coalescing stays shared CPU."""

    def __init__(self):
        self._shader = None
        self._output = None
        self._output_size = None
        self.dispatches = 0
        self.upload_bytes = 0
        self.readback_bytes = 0

    def close(self):
        self._shader = None
        self._output = None
        self._output_size = None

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
