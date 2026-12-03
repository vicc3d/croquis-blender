"""GPU raster depth/triangle-ID pass for the Blender 5.3 GPU API.

The hybrid renderer can retain the depth attachment for GPU visibility while
materializing IDs for the remaining CPU consumers.
"""
from __future__ import annotations

import time

import numpy as np

from .context import ensure_context
from .material_ids import GpuMaterialIdPass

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
        self.id_texture = None
        self._projector = None
        self._projector_checked = False
        self._projector_error = None
        self._material_ids = GpuMaterialIdPass()
        self.last_id_upload_bytes = 0
        self._id_upload_shader = None
        self._id_upload_initial = None
        self._id_upload_buffer = None
        self._sparse_id_upload_shader = None
        self._sparse_id_upload_initials = ()
        self._sparse_id_upload_buffers = ()
        self.last_id_repair_metrics = {}

    def close(self):
        """Drop this context's shader reference; safe to call repeatedly."""
        self._shader = None
        self.texture = None
        self.id_texture = None
        self.last_id_upload_bytes = 0
        self._id_upload_initial = self._id_upload_buffer = None
        self._id_upload_shader = None
        self._sparse_id_upload_shader = None
        self._sparse_id_upload_initials = self._sparse_id_upload_buffers = ()
        self.last_id_repair_metrics = {}
        self._material_ids.close()
        if self._projector is not None:
            self._projector.close()
            self._projector = None

    def render(self, triangles, mvp, width, height, perspective, geometry_key=None,
               local_instances=None, readback=True, readback_depth=True):
        import gpu
        ensure_context()
        # A CPU fallback or empty input must not expose the last native map to
        # a shadow pass as though it belonged to this render.
        self.texture = None
        self.id_texture = None
        self.last_id_upload_bytes = 0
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
                    local_instances=local_instances, readback=readback,
                    readback_depth=readback_depth)
                self.id_texture = self._projector.id_texture
                return zbuf, index, metrics
            except ValueError as exc:
                self._projector_error = str(exc)
        result = self._render_cpu_projected(triangles, mvp, width, height, perspective)
        result[2]['projection'] = 'cpu_reference_preparation'
        result[2]['fp64_unavailable_reason'] = self._projector_error
        return result

    def read_depth(self, index, metrics):
        """Materialize the current camera depth when resident visibility fails."""
        started = time.perf_counter()
        raw = self.texture.read()
        pixels = np.frombuffer(raw, dtype=np.float32).reshape(index.shape)[::-1]
        depth = np.where(index >= 0, pixels, -np.inf).astype(np.float64)
        metrics['depth_readback_bytes'] += pixels.nbytes
        metrics['readback_bytes'] += pixels.nbytes
        metrics['depth_fallback_readback'] = True
        metrics['total_ms'] += (time.perf_counter() - started) * 1000
        return depth

    @property
    def last_exact_id_metrics(self):
        return self._material_ids.last_metrics

    def rasterize_exact_ids(self, triangles, matrix, width, height, perspective):
        """Select the resident exact IDs after a successful dispatch."""
        if self.id_texture is None:
            self._material_ids.last_metrics = {"fallback_reason": "native camera ID texture unavailable"}
            return False
        if not self._material_ids.rasterize(triangles, matrix, width, height, perspective):
            return False
        self.id_texture = self._material_ids.texture
        return True

    def read_ids(self, metrics):
        """Materialize the selected native or exact camera IDs on demand."""
        texture = self.id_texture
        if texture is None:
            raise RuntimeError("camera ID attachment is unavailable")
        started = time.perf_counter()
        raw = texture.read()
        pixels = np.frombuffer(raw, dtype=np.uint32).reshape(texture.height, texture.width)
        index = pixels[::-1].astype(np.int64)
        index -= 1
        if texture is self._material_ids.texture:
            metrics['triangle_id_repair_readback_bytes'] = pixels.nbytes
        else:
            metrics['native_id_readback_bytes'] = pixels.nbytes
            metrics['readback_bytes'] = metrics.get('readback_bytes', 0) + pixels.nbytes
        metrics['id_readback_ms'] = metrics.get('id_readback_ms', 0.0) + (time.perf_counter() - started) * 1000
        return index

    def resolve_exact_ids(self, triangles, matrix, width, height, perspective):
        """Rasterize and read the exact IDs for callers that need the array."""
        if not self.rasterize_exact_ids(triangles, matrix, width, height, perspective):
            return None
        readback_metrics = {}
        index = self.read_ids(readback_metrics)
        self._material_ids.last_metrics['readback_bytes'] = readback_metrics['triangle_id_repair_readback_bytes']
        return index

    def upload_reference_ids(self, index):
        """Replace the native ID texture with the exact CPU reference IDs.

        The hybrid renderer uses this only after detecting material ambiguity.
        Consumers then share one authoritative GPU texture even though CPU
        reference resolution remains necessary for those views.
        """
        import gpu

        if self.texture is None:
            return False
        indices = np.asarray(index, dtype=np.int64)
        height, width = indices.shape
        if (int(self.texture.width), int(self.texture.height)) != (width, height):
            raise ValueError("reference ID dimensions do not match the native depth texture")
        encoded = np.ascontiguousarray(
            np.flipud(np.where(indices >= 0, indices + 1, 0)).astype(np.uint32))
        self._id_upload_initial = gpu.types.Buffer(
            "UINT", [encoded.size], encoded.reshape(-1))
        self._id_upload_buffer = gpu.types.GPUStorageBuf(self._id_upload_initial)
        if (self.id_texture is None
                or (int(self.id_texture.width), int(self.id_texture.height))
                    != (width, height)):
            self.id_texture = gpu.types.GPUTexture((width, height), format="R32UI")
        if self._id_upload_shader is None:
            info = gpu.types.GPUShaderCreateInfo()
            info.local_group_size(8, 8, 1)
            info.storage_buf(0, "uint", "encoded_ids[]", qualifiers={"READ"})
            info.image(0, "R32UI", "UINT_2D", "ids_out", qualifiers={"WRITE"})
            info.push_constant("IVEC2", "image_size")
            info.compute_source("""
                void main() {
                    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
                    if (p.x >= image_size.x || p.y >= image_size.y) return;
                    uint i = uint(p.y * image_size.x + p.x);
                    imageStore(ids_out, p, uvec4(encoded_ids[i], 0u, 0u, 0u));
                }
            """)
            self._id_upload_shader = gpu.shader.create_from_info(info)
        shader = self._id_upload_shader
        shader.bind()
        shader.storage_block("encoded_ids", self._id_upload_buffer)
        shader.image("ids_out", self.id_texture)
        shader.uniform_int("image_size", (width, height))
        gpu.compute.dispatch(shader, (width + 7) // 8, (height + 7) // 8, 1)
        if self._projector is not None:
            self._projector.discard_cached_id_texture(self.id_texture)
        self.last_id_upload_bytes = int(encoded.nbytes)
        self.last_id_repair_metrics = {
            "strategy": "full_reference_upload",
            "changed_pixels": int(indices.size),
            "candidate_pixels": int(indices.size),
            "upload_bytes": self.last_id_upload_bytes,
            "full_upload_bytes": self.last_id_upload_bytes,
            "fallback_reason": None,
        }
        return True

    def upload_reference_id_candidates(self, reference_index, current_index,
                                       candidate_faces):
        """Repair candidate-ID pixels in the resident R32UI attachment.

        Only changed pixels whose old or CPU-resolved ID belongs to a
        conservative candidate face group are patched. If a mismatch falls
        outside that set, IDs are unclassifiable, or sparse coordinates cost
        as much as the full image, use the established full-image repair.
        """
        import gpu

        self.last_id_upload_bytes = 0
        self.last_id_repair_metrics = {}
        if self.texture is None or self.id_texture is None:
            return False
        reference = np.asarray(reference_index, dtype=np.int64)
        current = np.asarray(current_index, dtype=np.int64)
        candidates = np.asarray(candidate_faces, dtype=bool).reshape(-1)
        if reference.ndim != 2 or current.shape != reference.shape:
            raise ValueError("reference and current triangle IDs must be equal 2D images")
        height, width = reference.shape
        if (int(self.id_texture.width), int(self.id_texture.height)) != (width, height):
            raise ValueError("candidate ID repair dimensions do not match the native ID texture")
        full_upload_bytes = int(reference.size * np.dtype(np.uint32).itemsize)
        invalid = ((reference >= len(candidates)) | (current >= len(candidates))
                   | (reference < -1) | (current < -1))
        mismatch = reference != current

        def full_upload(reason):
            if not self.upload_reference_ids(reference):
                return False
            self.last_id_repair_metrics = {
                "strategy": "full_reference_upload",
                "changed_pixels": int(mismatch.sum()),
                "candidate_pixels": int(mismatch.sum()),
                "upload_bytes": int(self.last_id_upload_bytes),
                "full_upload_bytes": full_upload_bytes,
                "fallback_reason": reason,
            }
            return True

        if invalid.any():
            return full_upload("triangle_id_outside_candidate_table")

        reference_candidate = np.zeros(reference.shape, dtype=bool)
        current_candidate = np.zeros(current.shape, dtype=bool)
        ref_live = reference >= 0
        current_live = current >= 0
        reference_candidate[ref_live] = candidates[reference[ref_live]]
        current_candidate[current_live] = candidates[current[current_live]]
        candidate_pixels = mismatch & (reference_candidate | current_candidate)
        uncovered = mismatch & ~candidate_pixels
        if uncovered.any():
            return full_upload("reference_mismatch_outside_candidate_faces")

        cpu_linear = np.flatnonzero(candidate_pixels)
        sparse_upload_bytes = int(cpu_linear.size * 2 * np.dtype(np.uint32).itemsize)
        if not len(cpu_linear):
            self.last_id_repair_metrics = {
                "strategy": "no_id_changes",
                "changed_pixels": 0, "candidate_pixels": 0,
                "upload_bytes": 0, "full_upload_bytes": full_upload_bytes,
                "fallback_reason": None,
            }
            return True
        if sparse_upload_bytes >= full_upload_bytes:
            return full_upload("sparse_patch_not_smaller_than_full_upload")

        rows, cols = np.divmod(cpu_linear, width)
        texture_linear = np.ascontiguousarray(
            (height - 1 - rows) * width + cols, dtype=np.uint32)
        encoded = np.ascontiguousarray(
            np.where(reference.reshape(-1)[cpu_linear] >= 0,
                     reference.reshape(-1)[cpu_linear] + 1, 0), dtype=np.uint32)
        pixel_initial = gpu.types.Buffer("UINT", [len(texture_linear)], texture_linear)
        id_initial = gpu.types.Buffer("UINT", [len(encoded)], encoded)
        pixel_buffer = gpu.types.GPUStorageBuf(pixel_initial)
        id_buffer = gpu.types.GPUStorageBuf(id_initial)
        if self._sparse_id_upload_shader is None:
            info = gpu.types.GPUShaderCreateInfo()
            info.local_group_size(64)
            info.storage_buf(0, "uint", "pixel_indices[]", qualifiers={"READ"})
            info.storage_buf(1, "uint", "encoded_ids[]", qualifiers={"READ"})
            info.image(0, "R32UI", "UINT_2D", "ids_out", qualifiers={"WRITE"})
            info.push_constant("INT", "count")
            info.push_constant("INT", "first_pixel")
            info.push_constant("INT", "image_width")
            info.compute_source("""
                void main() {
                    uint i = uint(first_pixel) + gl_GlobalInvocationID.x;
                    if (i >= uint(count)) return;
                    uint linear = pixel_indices[i];
                    ivec2 pixel = ivec2(int(linear % uint(image_width)),
                                        int(linear / uint(image_width)));
                    imageStore(ids_out, pixel, uvec4(encoded_ids[i], 0u, 0u, 0u));
                }
            """)
            self._sparse_id_upload_shader = gpu.shader.create_from_info(info)
        shader = self._sparse_id_upload_shader
        shader.bind()
        shader.storage_block("pixel_indices", pixel_buffer)
        shader.storage_block("encoded_ids", id_buffer)
        shader.image("ids_out", self.id_texture)
        shader.uniform_int("count", len(texture_linear))
        shader.uniform_int("image_width", width)
        max_invocations = 64 * 65535
        for first in range(0, len(texture_linear), max_invocations):
            groups = min(65535, (len(texture_linear) - first + 63) // 64)
            shader.uniform_int("first_pixel", first)
            gpu.compute.dispatch(shader, groups, 1, 1)
        if self._projector is not None:
            self._projector.discard_cached_id_texture(self.id_texture)
        self._sparse_id_upload_initials = (pixel_initial, id_initial)
        self._sparse_id_upload_buffers = (pixel_buffer, id_buffer)
        self.last_id_upload_bytes = sparse_upload_bytes
        self.last_id_repair_metrics = {
            "strategy": "sparse_candidate_pixels",
            "changed_pixels": int(mismatch.sum()),
            "candidate_pixels": int(cpu_linear.size),
            "upload_bytes": sparse_upload_bytes,
            "full_upload_bytes": full_upload_bytes,
            "fallback_reason": None,
        }
        return True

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
            "native_id_readback_bytes": pixels.nbytes // 2,
            "depth_readback_bytes": pixels.nbytes // 2,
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
