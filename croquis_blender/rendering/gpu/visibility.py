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
    """Evaluate edge visibility and append only visible-run endpoints."""
    info = gpu.types.GPUShaderCreateInfo()
    info.local_group_size(64)
    info.storage_buf(0, "vec4", "samples[]", qualifiers={"READ"})
    info.storage_buf(1, "float", "depth[]", qualifiers={"READ"})
    info.storage_buf(2, "uint", "endpoint_count[]", qualifiers={"READ", "WRITE"})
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
            if (!begins && !ends) return;
            // The append order is intentionally unspecified. Each record
            // carries its source sample index, so the small compact result is
            // sorted on the CPU before endpoints are paired.
            uint slot = atomicAdd(endpoint_count[0], 1u);
            int signed_index = begins ? int(i + 1u) : -int(i + 1u);
            imageStore(run_img,
                       ivec2(slot % uint(output_width), slot / uint(output_width)),
                       vec4(float(signed_index)));
        }
    """)
    return gpu.shader.create_from_info(info)


def _create_edge_run_shader(gpu):
    """Generate samples and compact visible runs directly from edge records."""
    info = gpu.types.GPUShaderCreateInfo()
    info.local_group_size(64)
    info.storage_buf(0, "vec4", "edge_endpoints[]", qualifiers={"READ"})
    info.storage_buf(1, "int", "edge_counts[]", qualifiers={"READ"})
    info.storage_buf(2, "int", "sample_ends[]", qualifiers={"READ"})
    info.storage_buf(3, "uint", "endpoint_count[]", qualifiers={"READ", "WRITE"})
    info.sampler(0, "FLOAT_2D", "depth_img")
    info.sampler(1, "UINT_2D", "depth_ids_img")
    info.image(0, "R32F", "FLOAT_2D", "run_img", qualifiers={"WRITE"})
    info.push_constant("INT", "sample_count")
    info.push_constant("INT", "edge_count")
    info.push_constant("IVEC2", "image_size")
    info.push_constant("BOOL", "perspective")
    info.push_constant("INT", "output_width")
    info.compute_source(r"""
        dvec3 edge_point(int edge, bool end_point) {
            int first = edge * 6 + (end_point ? 3 : 0);
            precise dvec3 value = dvec3(edge_endpoints[first].xyz)
                                + dvec3(edge_endpoints[first + 1].xyz);
            value = value + dvec3(edge_endpoints[first + 2].xyz);
            return value;
        }

        int edge_for_sample(int sample_index) {
            int low = 0;
            int high = edge_count;
            while (low < high) {
                int middle = low + (high - low) / 2;
                if (sample_ends[middle] <= sample_index) low = middle + 1;
                else high = middle;
            }
            return low;
        }

        vec4 sample_at(int sample_index, out int edge) {
            edge = edge_for_sample(sample_index);
            int first = edge == 0 ? 0 : sample_ends[edge - 1];
            int count = edge_counts[edge];
            double t = double(sample_index - first) / double(count - 1);
            dvec3 a = edge_point(edge, false);
            dvec3 b = edge_point(edge, true);
            precise dvec3 delta = b - a;
            precise dvec3 scaled = t * delta;
            precise dvec3 value = a + scaled;
            return vec4(vec3(value), float(edge + 1));
        }

        bool on_screen(int sample_index) {
            int edge;
            vec4 s = sample_at(sample_index, edge);
            ivec2 p = ivec2(floor(s.xy));
            return p.x >= 0 && p.y >= 0 && p.x < image_size.x && p.y < image_size.y
                   && (!perspective || s.z > 0.0);
        }

        bool raw_visible(int sample_index) {
            int edge;
            vec4 s = sample_at(sample_index, edge);
            if (!on_screen(sample_index)) return false;
            ivec2 p = ivec2(floor(s.xy));
            bool outside = false;
            float far_q = 3.402823466e+38;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    ivec2 q = p + ivec2(dx, dy);
                    if (q.x < 0 || q.y < 0 || q.x >= image_size.x || q.y >= image_size.y) {
                        outside = true;
                    } else {
                        ivec2 texel = ivec2(q.x, image_size.y - 1 - q.y);
                        uint id = texelFetch(depth_ids_img, texel, 0).r;
                        float value = id == 0u ? -3.402823466e+38
                                              : texelFetch(depth_img, texel, 0).r;
                        far_q = min(far_q, value);
                    }
                }
            }
            return outside || s.z + (0.004 * abs(s.z) + 1e-12) >= far_q;
        }

        bool raw_at(int sample_index, int delta) {
            int j = sample_index + delta;
            return j >= 0 && j < sample_count && raw_visible(j);
        }

        bool shown(int sample_index) {
            if (raw_visible(sample_index)) return true;
            if (!on_screen(sample_index)) return false;
            int id = edge_for_sample(sample_index);
            bool p1 = sample_index > 0 && edge_for_sample(sample_index - 1) == id;
            bool n1 = sample_index + 1 < sample_count
                      && edge_for_sample(sample_index + 1) == id;
            bool p2 = sample_index > 1 && edge_for_sample(sample_index - 2) == id;
            bool n2 = sample_index + 2 < sample_count
                      && edge_for_sample(sample_index + 2) == id;
            bool single = p1 && n1 && on_screen(sample_index - 1)
                          && on_screen(sample_index + 1)
                          && raw_at(sample_index, -1) && raw_at(sample_index, 1);
            bool two_right = p1 && n1 && n2 && on_screen(sample_index - 1)
                             && on_screen(sample_index + 1) && on_screen(sample_index + 2)
                             && raw_at(sample_index, -1) && !raw_at(sample_index, 1)
                             && raw_at(sample_index, 2);
            bool two_left = p2 && p1 && n1 && on_screen(sample_index - 2)
                            && on_screen(sample_index - 1) && on_screen(sample_index + 1)
                            && raw_at(sample_index, -2) && !raw_at(sample_index, -1)
                            && raw_at(sample_index, 1);
            return single || two_right || two_left;
        }

        void main() {
            int i = int(gl_GlobalInvocationID.x);
            if (i >= sample_count) return;
            int edge = edge_for_sample(i);
            bool shown_here = shown(i);
            bool previous_same = i > 0 && edge_for_sample(i - 1) == edge;
            bool next_same = i + 1 < sample_count && edge_for_sample(i + 1) == edge;
            bool previous_shown = previous_same && shown(i - 1);
            bool next_shown = next_same && shown(i + 1);
            bool begins = shown_here && (!previous_shown || !previous_same)
                          && next_same && next_shown;
            bool ends = shown_here && (!next_shown || !next_same)
                        && previous_same && previous_shown;
            if (!begins && !ends) return;
            uint slot = atomicAdd(endpoint_count[0], 1u);
            int signed_index = begins ? i + 1 : -(i + 1);
            imageStore(run_img,
                       ivec2(int(slot % uint(output_width)), int(slot / uint(output_width))),
                       vec4(float(signed_index)));
        }
    """)
    return gpu.shader.create_from_info(info)


def _create_outline_shader(gpu):
    info = gpu.types.GPUShaderCreateInfo()
    info.local_group_size(64)
    info.storage_buf(0, "ivec4", "probes[]", qualifiers={"READ"})
    info.storage_buf(1, "uint", "depth_limits[]", qualifiers={"READ"})
    info.sampler(0, "FLOAT_2D", "depth_img")
    info.sampler(1, "UINT_2D", "depth_ids_img")
    info.image(0, "R32UI", "UINT_2D", "outline_img", qualifiers={"WRITE"})
    info.push_constant("INT", "segment_count")
    info.push_constant("INT", "image_height")
    info.push_constant("INT", "output_width")
    info.compute_source(r"""
        uint ordered_float(uint bits) {
            if ((bits & 0x7fffffffu) == 0u) bits = 0u;
            return (bits & 0x80000000u) != 0u ? ~bits : bits ^ 0x80000000u;
        }
        bool behind(ivec2 pixel, uint limit) {
            ivec2 texel = ivec2(pixel.x, image_height - 1 - pixel.y);
            if (texelFetch(depth_ids_img, texel, 0).r == 0u) return true;
            uint depth = floatBitsToUint(texelFetch(depth_img, texel, 0).r);
            return (depth & 0x7fffffffu) >= 0x7f800000u
                   || ordered_float(depth) < limit;
        }
        void main() {
            int i = int(gl_GlobalInvocationID.x);
            if (i >= segment_count) return;
            ivec4 p = probes[i];
            uint limit = ordered_float(depth_limits[i]);
            bool outline = behind(p.xy, limit) || behind(p.zw, limit);
            imageStore(outline_img, ivec2(i % output_width, i / output_width),
                       uvec4(outline ? 1u : 0u));
        }
    """)
    return gpu.shader.create_from_info(info)


def _create_first_hit_shader(gpu):
    info = gpu.types.GPUShaderCreateInfo()
    info.local_group_size(64, 1, 1)
    info.sampler(0, "UINT_2D", "face_ids")
    info.storage_buf(0, "ivec2", "points[]", qualifiers={"READ"})
    info.storage_buf(1, "int", "offsets[]", qualifiers={"READ"})
    info.storage_buf(2, "int", "first_hits[]", qualifiers={"WRITE"})
    info.push_constant("IVEC2", "image_size")
    info.push_constant("INT", "ray_count")
    info.compute_source(r"""
        void main() {
            int ray = int(gl_GlobalInvocationID.x);
            if (ray >= ray_count) return;
            int start = offsets[ray];
            int hit = -1;
            for (int i = start; i < offsets[ray + 1]; ++i) {
                ivec2 p = points[i];
                if (any(lessThan(p, ivec2(0))) || any(greaterThanEqual(p, image_size))) continue;
                ivec2 texel = ivec2(p.x, image_size.y - 1 - p.y);
                if (texelFetch(face_ids, texel, 0).r != 0u) {
                    hit = i - start;
                    break;
                }
            }
            first_hits[ray] = hit;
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
        self._edge_run_shader = None
        self._outline_shader = None
        self._outline_output = None
        self.last_outline_metrics = {}
        self._first_hit_shader = None
        self.last_construction_metrics = {}
        self._run_count_buffer = None
        self._run_count_initial = None
        self.depth_texture = None
        self.depth_id_texture = None
        self.run_dispatches = 0
        self.run_edge_dispatches = 0
        self.run_upload_bytes = 0
        self.run_edge_upload_bytes = 0
        self.run_depth_upload_bytes = 0
        self.run_full_sample_upload_bytes = 0
        self.run_readback_bytes = 0
        self.run_uncompacted_readback_bytes = 0
        self.run_compact_records = 0
        self.run_sample_count = 0
        self.run_fallbacks = 0
        self.run_last_ms = 0.0
        self.run_total_ms = 0.0
        self.last_run_error = None
        self.last_edge_error = None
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
        self._edge_run_shader = None
        self._outline_shader = self._outline_output = None
        self.last_outline_metrics = {}
        self._first_hit_shader = None
        self.last_construction_metrics = {}
        self._run_count_buffer = None
        self._run_count_initial = None
        self.depth_texture = None
        self.depth_id_texture = None
        gc.collect()

    def first_occupied_samples(self, ids, points, offsets):
        """Return the first occupied point along each ordered probe ray."""
        import gpu

        started = time.perf_counter()
        ray_count = len(offsets) - 1
        groups = (ray_count + 63) // 64
        if ids is None:
            self.last_construction_metrics = {"fallback_reason": "resident_camera_ids_unavailable"}
            return None
        if ray_count <= 0 or len(points) == 0:
            self.last_construction_metrics = {
                "resident": True, "rays": ray_count, "samples": len(points),
                "upload_bytes": 0, "readback_bytes": 0, "total_ms": 0.0,
            }
            return np.full(ray_count, -1, dtype=np.int32)
        if (points.ndim != 2 or points.shape[1] != 2 or points.dtype != np.int32
                or offsets.ndim != 1 or offsets.dtype != np.int32
                or offsets[0] != 0 or offsets[-1] != len(points)
                or np.any(offsets[1:] < offsets[:-1])):
            self.last_construction_metrics = {"fallback_reason": "invalid_construction_probe_table"}
            return None
        if groups > gpu.capabilities.max_work_group_count_get(0):
            self.last_construction_metrics = {"fallback_reason": "ray_count_exceeds_dispatch_limit"}
            return None
        try:
            ensure_context()
            if self._first_hit_shader is None:
                self._first_hit_shader = _create_first_hit_shader(gpu)
            points_buffer = gpu.types.GPUStorageBuf(points)
            offsets_buffer = gpu.types.GPUStorageBuf(offsets)
            initial_hits = np.zeros((ray_count + 3) // 4 * 4, dtype=np.int32)
            hits_buffer = gpu.types.GPUStorageBuf(initial_hits)
            shader = self._first_hit_shader
            shader.bind()
            shader.uniform_sampler("face_ids", ids)
            shader.storage_block("points", points_buffer)
            shader.storage_block("offsets", offsets_buffer)
            shader.storage_block("first_hits", hits_buffer)
            shader.uniform_int("image_size", (ids.width, ids.height))
            shader.uniform_int("ray_count", ray_count)
            gpu.compute.dispatch(shader, groups, 1, 1)
            hits = np.frombuffer(hits_buffer.read(), dtype=np.int32, count=ray_count).copy()
        except Exception as exc:
            # Blender's shader compiler can raise a plain Exception.
            self.last_construction_metrics = {"fallback_reason": str(exc)}
            return None
        upload_bytes = points.nbytes + offsets.nbytes + initial_hits.nbytes
        self.dispatches += 1
        self.upload_bytes += upload_bytes
        self.readback_bytes += initial_hits.nbytes
        self.last_construction_metrics = {
            "resident": True, "rays": ray_count, "samples": len(points),
            "upload_bytes": upload_bytes, "readback_bytes": initial_hits.nbytes,
            "total_ms": (time.perf_counter() - started) * 1000,
        }
        return hits

    def classify_outlines(self, left_x, left_y, right_x, right_y, limit, width, height):
        """Evaluate the two legacy side probes against the resident camera raster."""
        import gpu

        started = time.perf_counter()
        count = len(limit)
        if not count:
            return np.zeros(0, dtype=bool)
        if self.depth_texture is None or self.depth_id_texture is None:
            return None
        if ((self.depth_texture.width, self.depth_texture.height) != (width, height)
                or (self.depth_id_texture.width, self.depth_id_texture.height) != (width, height)):
            self.last_outline_metrics = {"fallback": "resident_depth_texture_dimensions_mismatch"}
            return None
        if not np.isfinite(limit).all():
            self.last_outline_metrics = {"fallback": "nonfinite_depth_limit"}
            return None
        # For a float32 texel q, q < the float64 limit iff q < the first
        # float32 value at or above the limit. Preserve the strict threshold.
        with np.errstate(over="ignore", under="ignore"):
            depth_limits = limit.astype(np.float32)
            rounded_down = depth_limits < limit
            depth_limits[rounded_down] = np.nextafter(depth_limits[rounded_down], np.float32(np.inf))
        probes = np.column_stack((left_x, left_y, right_x, right_y)).astype(np.int32)
        groups = (count + 63) // 64
        output_width = min(groups * 64, 4096)
        rows = (count + output_width - 1) // output_width
        probes_buffer = limits_buffer = None
        try:
            ensure_context()
            if groups > gpu.capabilities.max_work_group_count_get(0):
                self.last_outline_metrics = {"fallback": "segment_count_exceeds_dispatch_limit"}
                return None
            if self._outline_shader is None:
                self._outline_shader = _create_outline_shader(gpu)
            if (self._outline_output is None or self._outline_output.width != output_width
                    or self._outline_output.height < rows):
                self._outline_output = gpu.types.GPUTexture((output_width, rows), format="R32UI")
            probes_buffer = gpu.types.GPUStorageBuf(probes)
            limits_buffer = gpu.types.GPUStorageBuf(depth_limits.view(np.uint32))
            shader = self._outline_shader
            shader.bind()
            shader.storage_block("probes", probes_buffer)
            shader.storage_block("depth_limits", limits_buffer)
            shader.uniform_sampler("depth_img", self.depth_texture)
            shader.uniform_sampler("depth_ids_img", self.depth_id_texture)
            shader.image("outline_img", self._outline_output)
            shader.uniform_int("segment_count", count)
            shader.uniform_int("image_height", height)
            shader.uniform_int("output_width", output_width)
            gpu.compute.dispatch(shader, groups, 1, 1)
            raw = self._outline_output.read()
            flags = np.frombuffer(raw, dtype=np.uint32, count=count).astype(bool)
        except (RuntimeError, ValueError, TypeError) as exc:
            self.last_outline_metrics = {"fallback": str(exc)}
            return None
        finally:
            probes_buffer = limits_buffer = None
        upload_bytes = probes.nbytes + depth_limits.nbytes
        readback_bytes = output_width * self._outline_output.height * 4
        self.dispatches += 1
        self.upload_bytes += upload_bytes
        self.readback_bytes += readback_bytes
        self.last_outline_metrics = {
            "segments": count, "upload_bytes": upload_bytes, "readback_bytes": readback_bytes,
            "total_ms": (time.perf_counter() - started) * 1000,
        }
        return flags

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
        self.last_ms = (time.perf_counter() - started) * 1000.0
        return flags

    def visible_runs(self, sx, sy, sq, edge_ids, zbuf, width, height,
                     perspective):
        """Compute visibility, close small gaps, and return ordered run endpoints.

        The texture holds only signed run-boundary sample indices. A GPU
        counter reserves output slots; the compact records are sorted on the
        CPU to preserve the reference ordering before pairing endpoints.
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
        self.last_run_error = None
        try:
            ensure_context()
            output_width = min(4096, n)
            output_size = (output_width, (n + output_width - 1) // output_width)
            if self._run_output_size != output_size:
                self._run_output = gpu.types.GPUTexture(output_size, format="R32F")
                self._run_output_size = output_size
            if self._run_shader is None:
                self._run_shader = _create_run_shader(gpu)
            if self._run_count_buffer is None:
                self._run_count_initial = gpu.types.Buffer(
                    "UINT", [1], np.zeros(1, dtype=np.uint32))
                self._run_count_buffer = gpu.types.GPUStorageBuf(
                    self._run_count_initial)
            self._run_count_buffer.clear_to_zero()
            samples_storage = gpu.types.GPUStorageBuf(samples)
            depth_storage = gpu.types.GPUStorageBuf(depth)
            shader = self._run_shader
            shader.bind()
            shader.storage_block("samples", samples_storage)
            shader.storage_block("depth", depth_storage)
            shader.storage_block("endpoint_count", self._run_count_buffer)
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
            count_data = self._run_count_buffer.read()
            record_count = int(np.frombuffer(
                count_data, dtype=np.uint32, count=1)[0])
            if record_count > n:
                raise RuntimeError("GPU run endpoint count exceeds input samples")
            records = np.zeros(0, dtype=np.float32)
            output_readback_bytes = 0
            if record_count:
                rows = (record_count + output_width - 1) // output_width
                read_width = (record_count if rows == 1 else output_width)
                framebuffer = gpu.types.GPUFrameBuffer(
                    color_slots=[self._run_output])
                try:
                    with framebuffer.bind():
                        raw = framebuffer.read_color(
                            0, 0, read_width, rows, 1, 0, "FLOAT")
                    records = np.frombuffer(raw, dtype=np.float32, count=record_count).copy()
                finally:
                    framebuffer = None
                output_readback_bytes = int(read_width * rows * 4)
            events = np.rint(records).astype(np.int64, copy=False)
            starts = np.sort(events[events > 0] - 1)
            ends = np.sort(-events[events < 0] - 1)
            if len(starts) * 2 != record_count or len(starts) != len(ends):
                raise RuntimeError("GPU run boundary counts disagree")
            self.run_upload_bytes += int(samples.nbytes + depth.nbytes)
            count_readback_bytes = np.dtype(np.uint32).itemsize
            self.run_readback_bytes += count_readback_bytes + output_readback_bytes
            self.run_uncompacted_readback_bytes += int(
                output_size[0] * output_size[1] * 4)
            self.run_compact_records += int(record_count)
            self.run_sample_count += int(n)
            self.upload_bytes += int(samples.nbytes + depth.nbytes)
            self.readback_bytes += count_readback_bytes + output_readback_bytes
            self.run_last_ms = (time.perf_counter() - started) * 1000.0
            self.run_total_ms += self.run_last_ms
            return starts, ends
        except Exception as exc:
            self.last_run_error = repr(exc)
            self.run_fallbacks += 1
            return None
        finally:
            for name in ("depth_storage", "samples_storage", "shader"):
                if name in locals():
                    del locals()[name]

    def visible_runs_from_edges(self, ax, ay, aq, bx, by, bq, sample_counts,
                                zbuf, width, height, perspective):
        """Generate edge samples on GPU and return compact visible endpoints.

        ``ax``…``bq`` are the already clipped per-edge endpoints. The GPU
        interpolates the sample stream, checks the resident depth/ID textures,
        closes the legacy one/two-sample gaps, and emits only run boundaries.
        The CPU receives the compact boundary indices, never per-sample data.
        """
        import gpu

        counts64 = np.asarray(sample_counts, dtype=np.int64).reshape(-1)
        self.last_edge_error = None
        edge_count = len(counts64)
        if not edge_count:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        if self.depth_texture is None or self.depth_id_texture is None:
            # The edge-generated route is only applicable after the renderer
            # has produced resident depth and ID textures. Before that point,
            # callers can still use the exact legacy sample route; this is a
            # capability miss, not a failed GPU dispatch.
            return None
        if any(np.asarray(value).shape != (edge_count,)
               for value in (ax, ay, aq, bx, by, bq)):
            self.last_edge_error = "edge_endpoint_shape_mismatch"
            self.run_fallbacks += 1
            return None
        if np.any(counts64 < 2):
            self.last_edge_error = "edge_sample_count_below_two"
            self.run_fallbacks += 1
            return None
        ends64 = np.cumsum(counts64, dtype=np.int64)
        sample_count = int(ends64[-1])
        if sample_count > 64 * 65535 or sample_count >= 2**31:
            self.last_edge_error = "edge_sample_count_exceeds_single_dispatch_limit"
            self.run_fallbacks += 1
            return None
        width, height = int(width), int(height)
        if ((int(self.depth_texture.width), int(self.depth_texture.height)) != (width, height)
                or (int(self.depth_id_texture.width), int(self.depth_id_texture.height))
                    != (width, height)):
            self.last_edge_error = "resident_depth_texture_dimensions_mismatch"
            self.run_fallbacks += 1
            return None

        starts = np.column_stack((ax, ay, aq)).astype(np.float64, copy=False)
        ends = np.column_stack((bx, by, bq)).astype(np.float64, copy=False)

        def split3(values):
            high = values.astype(np.float32)
            remainder = values - high.astype(np.float64)
            middle = remainder.astype(np.float32)
            low = (remainder - middle.astype(np.float64)).astype(np.float32)
            return high, middle, low

        endpoint_data = np.zeros((edge_count, 6, 4), dtype=np.float32)
        for first, values in ((0, starts), (3, ends)):
            high, middle, low = split3(values)
            endpoint_data[:, first, :3] = high
            endpoint_data[:, first + 1, :3] = middle
            endpoint_data[:, first + 2, :3] = low
        endpoint_data = np.ascontiguousarray(endpoint_data.reshape(-1, 4))
        counts = np.ascontiguousarray(counts64, dtype=np.int32)
        sample_ends = np.ascontiguousarray(ends64, dtype=np.int32)
        descriptor_bytes = int(endpoint_data.nbytes + counts.nbytes + sample_ends.nbytes)
        started = time.perf_counter()
        self.last_run_error = None
        endpoint_storage = counts_storage = ends_storage = shader = None
        framebuffer = None
        try:
            ensure_context()
            output_width = min(4096, sample_count)
            output_size = (output_width,
                           (sample_count + output_width - 1) // output_width)
            if self._run_output_size != output_size:
                self._run_output = gpu.types.GPUTexture(output_size, format="R32F")
                self._run_output_size = output_size
            if self._edge_run_shader is None:
                self._edge_run_shader = _create_edge_run_shader(gpu)
            if self._run_count_buffer is None:
                self._run_count_initial = gpu.types.Buffer(
                    "UINT", [1], np.zeros(1, dtype=np.uint32))
                self._run_count_buffer = gpu.types.GPUStorageBuf(self._run_count_initial)
            self._run_count_buffer.clear_to_zero()
            endpoint_storage = gpu.types.GPUStorageBuf(endpoint_data)
            counts_storage = gpu.types.GPUStorageBuf(counts)
            ends_storage = gpu.types.GPUStorageBuf(sample_ends)
            shader = self._edge_run_shader
            shader.bind()
            shader.storage_block("edge_endpoints", endpoint_storage)
            shader.storage_block("edge_counts", counts_storage)
            shader.storage_block("sample_ends", ends_storage)
            shader.storage_block("endpoint_count", self._run_count_buffer)
            shader.uniform_sampler("depth_img", self.depth_texture)
            shader.uniform_sampler("depth_ids_img", self.depth_id_texture)
            shader.image("run_img", self._run_output)
            shader.uniform_int("sample_count", sample_count)
            shader.uniform_int("edge_count", edge_count)
            shader.uniform_int("image_size", (width, height))
            shader.uniform_int("perspective", int(bool(perspective)))
            shader.uniform_int("output_width", output_width)
            gpu.compute.dispatch(shader, (sample_count + 63) // 64, 1, 1)
            self.run_dispatches += 1
            self.run_edge_dispatches += 1
            self.dispatches += 1
            count_data = self._run_count_buffer.read()
            record_count = int(np.frombuffer(count_data, dtype=np.uint32, count=1)[0])
            if record_count > sample_count:
                raise RuntimeError("GPU run endpoint count exceeds the input sample count")
            records = np.zeros(0, dtype=np.float32)
            output_readback_bytes = 0
            if record_count:
                rows = (record_count + output_width - 1) // output_width
                read_width = record_count if rows == 1 else output_width
                framebuffer = gpu.types.GPUFrameBuffer(color_slots=[self._run_output])
                try:
                    with framebuffer.bind():
                        raw = framebuffer.read_color(
                            0, 0, read_width, rows, 1, 0, "FLOAT")
                    records = np.frombuffer(raw, dtype=np.float32, count=record_count).copy()
                finally:
                    framebuffer = None
                output_readback_bytes = int(read_width * rows * 4)
            events = np.rint(records).astype(np.int64, copy=False)
            run_starts = np.sort(events[events > 0] - 1)
            run_ends = np.sort(-events[events < 0] - 1)
            if len(run_starts) * 2 != record_count or len(run_starts) != len(run_ends):
                raise RuntimeError("GPU run boundary counts disagree")
            count_readback_bytes = np.dtype(np.uint32).itemsize
            compact_readback = count_readback_bytes + output_readback_bytes
            full_sample_upload = int(sample_count * 4 * 4 + width * height * 4)
            self.run_upload_bytes += descriptor_bytes
            self.run_edge_upload_bytes += descriptor_bytes
            self.run_full_sample_upload_bytes += full_sample_upload
            self.run_readback_bytes += compact_readback
            self.run_uncompacted_readback_bytes += int(sample_count * 4)
            self.run_compact_records += int(record_count)
            self.run_sample_count += sample_count
            self.upload_bytes += descriptor_bytes
            self.readback_bytes += compact_readback
            self.run_last_ms = (time.perf_counter() - started) * 1000.0
            self.run_total_ms += self.run_last_ms
            return run_starts, run_ends
        except Exception as exc:
            self.last_edge_error = repr(exc)
            self.run_fallbacks += 1
            return None
        finally:
            framebuffer = None
            endpoint_storage = counts_storage = ends_storage = shader = None
