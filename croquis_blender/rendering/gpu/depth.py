"""GPU raster depth/triangle-ID pass for the Blender 5.3 GPU API.

This is a deliberately small first pass. It materializes its two attachments
on the CPU because the existing visibility and shade code consumes NumPy
maps. The transfer is measured and reported; no CPU reference result is used
as a substitute for this pass.
"""
from __future__ import annotations

import time

import numpy as np

from .context import ensure_context

from ...core import visibility as vis


def _create_shader(gpu):
    info = gpu.types.GPUShaderCreateInfo()
    info.vertex_in(0, "VEC4", "clip_position")
    info.vertex_in(1, "FLOAT", "face_id")
    info.vertex_in(2, "VEC4", "q_plane_input")
    info.vertex_in(3, "FLOAT", "q_y_origin_input")
    interface = gpu.types.GPUStageInterfaceInfo("croquis_depth_iface")
    interface.flat("FLOAT", "triangle_id")
    interface.flat("VEC4", "q_plane")
    interface.flat("FLOAT", "q_y_origin")
    info.vertex_out(interface)
    info.push_constant("FLOAT", "z_scale")
    info.fragment_out(0, "VEC2", "out_depth_id")
    info.vertex_source("""
        void main() {
            gl_Position = clip_position;
            // Apply one global linear remap of z/w. It preserves the near
            // plane and depth ordering while moving the far plane beyond all
            // input vertices, matching the CPU reference's near-only clip.
            gl_Position.z = z_scale * (clip_position.z + clip_position.w)
                            - clip_position.w;
            triangle_id = face_id;
            q_plane = q_plane_input;
            q_y_origin = q_y_origin_input;
        }
    """)
    info.fragment_source("""
        void main() {
            float q = q_plane.z
                    + q_plane.x * (gl_FragCoord.x - q_plane.w)
                    + q_plane.y * (gl_FragCoord.y - q_y_origin);
            out_depth_id = vec2(q, triangle_id + 1.0);
        }
    """)
    return gpu.shader.create_from_info(info)


class GpuDepthPass:
    """Context-owned depth pass. Keep one instance per RenderEngine session."""

    def __init__(self):
        self._shader = None
        self.texture = None
        self._projector = None
        self._projector_checked = False
        self._projector_error = None

    def close(self):
        """Drop this context's shader reference; safe to call repeatedly."""
        self._shader = None
        self.texture = None
        if self._projector is not None:
            self._projector.close()
            self._projector = None

    def render(self, triangles, mvp, width, height, perspective, geometry_key=None,
               local_instances=None):
        import gpu
        ensure_context()
        # A CPU fallback or empty input must not expose the last native map to
        # a shadow pass as though it belonged to this render.
        self.texture = None
        if len(triangles) and not self._projector_checked:
            self._projector_checked = True
            try:
                from .project import GpuProjector
                self._projector = GpuProjector()
            except RuntimeError as exc:
                self._projector_error = str(exc)
        if len(triangles) and self._projector is not None:
            try:
                zbuf, index, metrics, self.texture = self._projector.render(
                    triangles, mvp, width, height, perspective, geometry_key,
                    local_instances=local_instances)
                return zbuf, index, metrics
            except ValueError as exc:
                self._projector_error = str(exc)
        result = self._render_cpu_projected(triangles, mvp, width, height, perspective)
        result[2]['projection'] = 'cpu_reference_preparation'
        result[2]['fp64_unavailable_reason'] = self._projector_error
        return result

    def _render_cpu_projected(self, triangles, mvp, width: int, height: int, perspective: bool):
        """Rasterize triangles to Croquis ``(q, face_index)`` maps on GPU.

        ``mvp`` uses the row-major convention of ``visibility.clip_matrix``.
        Results have top-left origin, nearer pixels have larger ``q``, and
        background IDs are ``-1``. Timing includes uploads, raster and readback.
        """
        import gpu

        started = time.perf_counter()
        ensure_context()
        tris = np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 3)
        width, height = max(1, int(width)), max(1, int(height))
        zbuf = np.full((height, width), -np.inf, dtype=np.float64)
        index = np.full((height, width), -1, dtype=np.int64)
        if not len(tris):
            return zbuf, index, {"total_ms": (time.perf_counter() - started) * 1000,
                                 "upload_bytes": 0, "readback_bytes": 0}

        clip = vis.to_clip(tris.reshape(-1, 3), np.asarray(mvp, dtype=np.float64))
        clip, source_tri = vis._clip_triangles(clip.reshape(-1, 3, 4))
        if not len(clip):
            return zbuf, index, {"total_ms": (time.perf_counter() - started) * 1000,
                                 "upload_bytes": 0, "readback_bytes": 0,
                                 "triangles": int(len(tris)), "clipped_triangles": 0,
                                 "backend": str(gpu.platform.backend_type_get()).lower(),
                                 "cpu_fallback": False,
                                 "passes": {"depth": "gpu_raster", "triangle_id": "gpu_raster"}}
        # Derive an affine q plane in double precision and evaluate it at the
        # exact pixel center in the fragment shader. Rasterizer interpolation
        # uses fixed-point screen coordinates, which otherwise differs from
        # the CPU reference by a few 1e-5 around q=0 on near/far crossings.
        cw = clip[:, :, 3]
        safe_w = np.where(np.abs(cw) > 1e-12, cw, 1.0)
        screen_x = (clip[:, :, 0] / safe_w * 0.5 + 0.5) * width
        screen_y = (clip[:, :, 1] / safe_w * 0.5 + 0.5) * height
        q_vertex = (1.0 / safe_w if perspective else -clip[:, :, 2] / safe_w)
        x0, x1, x2 = screen_x.T
        y0, y1, y2 = screen_y.T
        q0, q1, q2 = q_vertex.T
        dx1, dy1 = x1 - x0, y1 - y0
        dx2, dy2 = x2 - x0, y2 - y0
        area = dx1 * dy2 - dx2 * dy1
        live = np.abs(area) > 1e-18
        slope_x = np.zeros(len(clip), dtype=np.float64)
        slope_y = np.zeros(len(clip), dtype=np.float64)
        slope_x[live] = ((q1 - q0) * dy2 - (q2 - q0) * dy1)[live] / area[live]
        slope_y[live] = (dx1 * (q2 - q0) - dx2 * (q1 - q0))[live] / area[live]
        q_reference = q_vertex.mean(axis=1)
        x_reference = screen_x.mean(axis=1)
        y_reference = screen_y.mean(axis=1)
        q_planes = np.column_stack((slope_x, slope_y, q_reference, x_reference)).astype(np.float32)
        q_origins_y = y_reference.astype(np.float32)
        clip = np.asarray(clip, dtype=np.float32)
        positive_w = clip[:, :, 3] > 1e-8
        ratios = np.zeros(clip.shape[:2], dtype=np.float32)
        ratios[positive_w] = ((clip[:, :, 2] + clip[:, :, 3])[positive_w]
                              / clip[:, :, 3][positive_w])
        max_ratio = float(ratios.max(initial=0.0))
        z_scale = min(1.0, 2.0 / (max_ratio * (1.0 + 1e-6))) if max_ratio > 2.0 else 1.0
        count = len(clip) * 3
        fmt = gpu.types.GPUVertFormat()
        fmt.attr_add(id="clip_position", comp_type="F32", len=4, fetch_mode="FLOAT")
        fmt.attr_add(id="face_id", comp_type="F32", len=1, fetch_mode="FLOAT")
        fmt.attr_add(id="q_plane_input", comp_type="F32", len=4, fetch_mode="FLOAT")
        fmt.attr_add(id="q_y_origin_input", comp_type="F32", len=1, fetch_mode="FLOAT")
        vertices = gpu.types.GPUVertBuf(format=fmt, len=count)
        vertices.attr_fill("clip_position", clip.reshape(count, 4))
        ids = np.repeat(source_tri.astype(np.float32), 3)
        vertices.attr_fill("face_id", ids.reshape(count, 1))
        vertices.attr_fill("q_plane_input", np.repeat(q_planes, 3, axis=0))
        vertices.attr_fill("q_y_origin_input", np.repeat(q_origins_y, 3).reshape(count, 1))
        batch = gpu.types.GPUBatch(type="TRIS", buf=vertices)

        color = gpu.types.GPUTexture((width, height), format="RG32F")
        depth = gpu.types.GPUTexture((width, height), format="DEPTH_COMPONENT32F")
        framebuffer = gpu.types.GPUFrameBuffer(depth_slot=depth, color_slots=[color])
        if self._shader is None:
            self._shader = _create_shader(gpu)
        shader = self._shader
        shader.uniform_float("z_scale", z_scale)
        old_viewport = gpu.state.viewport_get()
        old_depth_test = gpu.state.depth_test_get()
        old_depth_mask = gpu.state.depth_mask_get()
        old_blend = gpu.state.blend_get()
        try:
            with framebuffer.bind():
                gpu.state.viewport_set(0, 0, width, height)
                gpu.state.depth_test_set("LESS")
                gpu.state.depth_mask_set(True)
                gpu.state.blend_set("NONE")
                framebuffer.clear(color=(0.0, 0.0, 0.0, 0.0), depth=1.0)
                batch.draw(shader)
                pixels = np.asarray(
                    framebuffer.read_color(0, 0, width, height, 2, 0, "FLOAT"),
                    dtype=np.float32).reshape(height, width, 2)[::-1]
        finally:
            gpu.state.viewport_set(*old_viewport)
            gpu.state.depth_test_set(old_depth_test)
            gpu.state.depth_mask_set(old_depth_mask)
            gpu.state.blend_set(old_blend)
        q = pixels[:, :, 0].astype(np.float64)
        self.texture = color
        written = pixels[:, :, 1] > 0.5
        zbuf[written] = q[written]
        index[written] = np.rint(pixels[:, :, 1][written]).astype(np.int64) - 1
        return zbuf, index, {
            "total_ms": (time.perf_counter() - started) * 1000.0,
            "upload_bytes": int(clip.nbytes + ids.nbytes
                                 + q_planes.nbytes * 3 + q_origins_y.nbytes * 3),
            "readback_bytes": int(pixels.nbytes),
            "triangles": int(len(tris)),
            "clipped_triangles": int(len(clip)),
            "backend": str(gpu.platform.backend_type_get()).lower(),
            "cpu_fallback": False,
            "passes": {"depth": "gpu_raster", "triangle_id": "gpu_raster"},
            "perspective": bool(perspective),
        }


def raster_depth(triangles, mvp, width: int, height: int, perspective: bool):
    """One-shot helper for diagnostics; sessions should reuse GpuDepthPass."""
    return GpuDepthPass().render(triangles, mvp, width, height, perspective)
