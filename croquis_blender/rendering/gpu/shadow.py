"""GPU comparison of projected shadow samples with a Croquis shadow map."""
from __future__ import annotations

import gc

import numpy as np

from .context import ensure_context


def _shader(gpu):
    info = gpu.types.GPUShaderCreateInfo()
    info.local_group_size(64)
    info.storage_buf(0, "int", "x_values[]", qualifiers={"READ"})
    info.storage_buf(1, "int", "y_values[]", qualifiers={"READ"})
    info.storage_buf(2, "float", "q_values[]", qualifiers={"READ"})
    info.storage_buf(3, "float", "shadow_depth[]", qualifiers={"READ"})
    info.storage_buf(4, "uint", "flags[]", qualifiers={"WRITE"})
    info.push_constant("INT", "count")
    info.push_constant("INT", "map_width")
    info.push_constant("INT", "map_height")
    info.compute_source("""
        void main() {
            uint i = gl_GlobalInvocationID.x;
            if (i >= uint(count)) return;
            int x = x_values[i];
            int y = y_values[i];
            bool blocked = false;
            if (x >= 0 && x < map_width && y >= 0 && y < map_height) {
                float depth = shadow_depth[y * map_width + x];
                blocked = depth > q_values[i] + 1e-6;
            }
            flags[i] = blocked ? 1u : 0u;
        }
    """)
    return gpu.shader.create_from_info(info)


def _storage(gpu, data, kind):
    arr = np.ascontiguousarray(data)
    initial = gpu.types.Buffer(kind, [len(arr)], arr)
    return initial, gpu.types.GPUStorageBuf(initial)


class GpuShadowCompare:
    """Run Croquis's per-pixel light-depth comparison on GPU.

    World-point reconstruction remains shared CPU code for now. This pass
    uploads projected texel coordinates, compares against the real GPU-built
    shadow map values and returns just the visibility bits consumed by the
    existing coverage settling rule.
    """

    def __init__(self):
        self._shader = None
        self._map_key = None
        self._map_buffer = None
        self._map_initial = None
        self.last_metrics = {"dispatches": 0, "upload_bytes": 0,
                             "readback_bytes": 0, "gpu": True}

    def begin_frame(self):
        self.last_metrics = {"dispatches": 0, "upload_bytes": 0,
                             "readback_bytes": 0, "gpu": True}
        self._map_key = None
        self._map_buffer = self._map_initial = None

    def close(self):
        self._map_buffer = self._map_initial = None
        self._shader = None
        self._map_key = None
        gc.collect()

    def __call__(self, x, y, q, shadow_depth):
        import gpu

        ensure_context()
        x = np.asarray(x, dtype=np.int32).reshape(-1)
        y = np.asarray(y, dtype=np.int32).reshape(-1)
        q = np.asarray(q, dtype=np.float32).reshape(-1)
        if not (len(x) == len(y) == len(q)):
            raise ValueError("shadow sample coordinate arrays must have equal lengths")
        blocked = np.zeros(len(x), dtype=bool)
        mw, mh = int(shadow_depth.shape[1]), int(shadow_depth.shape[0])
        inside = (x >= 0) & (x < mw) & (y >= 0) & (y < mh)
        take = np.flatnonzero(inside)
        if not len(take):
            return blocked
        if self._shader is None:
            self._shader = _shader(gpu)
        key = (id(shadow_depth), tuple(shadow_depth.shape))
        if key != self._map_key:
            self._map_initial, self._map_buffer = _storage(
                gpu, np.asarray(shadow_depth, dtype=np.float32).reshape(-1), "FLOAT")
            self._map_key = key
        xx = np.ascontiguousarray(x[take])
        yy = np.ascontiguousarray(y[take])
        qq = np.ascontiguousarray(q[take])
        flags = np.zeros(len(take), dtype=np.uint32)
        xi, xb = _storage(gpu, xx, "INT")
        yi, yb = _storage(gpu, yy, "INT")
        qi, qb = _storage(gpu, qq, "FLOAT")
        fi, fb = _storage(gpu, flags, "INT")
        shader = self._shader
        shader.storage_block("x_values", xb)
        shader.storage_block("y_values", yb)
        shader.storage_block("q_values", qb)
        shader.storage_block("shadow_depth", self._map_buffer)
        shader.storage_block("flags", fb)
        shader.uniform_int("count", len(take))
        shader.uniform_int("map_width", mw)
        shader.uniform_int("map_height", mh)
        gpu.compute.dispatch(shader, (len(take) + 63) // 64, 1, 1)
        raw = fb.read()
        result = np.frombuffer(raw, dtype=np.uint32, count=len(take)) != 0
        blocked[take] = result
        self.last_metrics["dispatches"] += 1
        self.last_metrics["upload_bytes"] += int(xx.nbytes + yy.nbytes + qq.nbytes)
        if self.last_metrics["dispatches"] == 1:
            self.last_metrics["upload_bytes"] += int(shadow_depth.size * 4)
        self.last_metrics["readback_bytes"] += int(len(take) * 4)
        del xi, yi, qi, fi, xb, yb, qb, fb
        return blocked


_COVER_SOURCE = r"""
vec4 transform_point(int offset, vec4 p) {
    return offset == 0 ? projections.inverse_view * p : projections.light_view * p;
}
vec3 unproject_point(vec2 ndc, float z) {
    if (affine_rays) {
        int offset = z < -0.5 ? 0 : (z > 0.5 ? 6 : 3);
        vec3 origin = projections.ray_planes[offset].xyz;
        vec3 step_x = projections.ray_planes[offset+1].xyz;
        vec3 step_y = projections.ray_planes[offset+2].xyz;
        return origin + step_x * ndc.x + step_y * ndc.y;
    }
    vec4 p = transform_point(0, vec4(ndc, z, 1.0));
    return p.xyz / p.w;
}
bool blocked(vec3 p) {
    vec4 c = projections.light_view * vec4(p, 1.0);
    // Match NumPy's truncation towards zero in core.shadow._blocked.
    ivec2 xy = ivec2((c.x * 0.5 + 0.5) * float(map_size.x),
                     (0.5 - c.y * 0.5) * float(map_size.y));
    if (xy.x < 0 || xy.y < 0 || xy.x >= map_size.x || xy.y >= map_size.y) return false;
    if (map_native) xy.y = map_size.y - 1 - xy.y;
    vec4 sample_depth = texelFetch(shadow_img, xy, 0);
    // The integer attachment is authoritative for native-map occupancy.
    // Empty texels are -infinity in the NumPy reference, never occluders.
    if (map_native && texelFetch(shadow_ids_img, xy, 0).r == 0u) return false;
    return sample_depth.r > -c.z + 1e-6;
}
int triangle_at(ivec2 pixel, int linear_index) {
    if (!view_ids_native) return indices[linear_index];
    ivec2 texture_pixel = ivec2(pixel.x, image_size.y - 1 - pixel.y);
    uint encoded = texelFetch(view_triangle_ids_tex, texture_pixel, 0).r;
    return encoded == 0u ? -1 : int(encoded - 1u);
}
void main() {
    ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
    if (pixel.x >= image_size.x || pixel.y >= image_size.y) return;
    int i = pixel.y * image_size.x + pixel.x;
    int triangle = triangle_at(pixel, i);
    vec4 plane = triangle >= 0 ? planes[triangle] : vec4(0.0);
    float facing = dot(plane.xyz, light);
    vec3 normal = facing < 0.0 ? -plane.xyz : plane.xyz;
    vec3 bias = normal * (2.0 * texel) + light * texel;
    float cover = 0.0;
    for (int sample_id = 0; sample_id < 4; ++sample_id) {
        vec2 at = vec2((sample_id & 1) == 0 ? 0.25 : 0.75,
                       sample_id < 2 ? 0.25 : 0.75);
        vec2 ndc = (vec2(pixel) + at) / vec2(image_size);
        ndc = vec2(ndc.x * 2.0 - 1.0, 1.0 - ndc.y * 2.0);
        vec3 a = unproject_point(ndc, -1.0);
        bool shadowed = false;
        if (triangle >= 0) {
            // A midpoint gives the same ray without far-plane cancellation.
            vec3 direction = unproject_point(ndc, 0.0) - a;
            float denominator = dot(plane.xyz, direction);
            if (abs(denominator) < 1e-15) denominator = 1e-15;
            vec3 p = a + direction * ((plane.w - dot(plane.xyz, a)) / denominator);
            p += bias;
            shadowed = facing > 0.02 && blocked(p);
        } else if (light.z > 1e-3) {
            vec3 direction = unproject_point(ndc, 1.0) - a;
            float denominator = abs(direction.z) > 1e-12 ? direction.z : 1.0;
            float t = abs(direction.z) > 1e-12 ? (ground_z - a.z) / denominator : -1.0;
            vec3 p = a + t * direction;
            if (t > 0.0 && t < 1.0 && length(p.xy - ground_centre) < ground_reach) {
                p += vec3(0.0, 0.0, 2.0 * texel) + light * texel;
                shadowed = blocked(p);
            }
        }
        cover += shadowed ? 0.25 : 0.0;
    }
    coverage[i] = cover;
}
"""

_SETTLE_SOURCE = r"""
int triangle_at(ivec2 pixel, int linear_index) {
    if (!view_ids_native) return indices[linear_index];
    ivec2 texture_pixel = ivec2(pixel.x, image_size.y - 1 - pixel.y);
    uint encoded = texelFetch(view_triangle_ids_tex, texture_pixel, 0).r;
    return encoded == 0u ? -1 : int(encoded - 1u);
}
void main() {
    ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
    if (pixel.x >= image_size.x || pixel.y >= image_size.y) return;
    int i = pixel.y * image_size.x + pixel.x;
    bool model = triangle_at(pixel, i) >= 0;
    float covered = 0.0;
    float region = 0.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            ivec2 q = clamp(pixel + ivec2(x, y), ivec2(0), image_size - ivec2(1));
            int j = q.y * image_size.x + q.x;
            if ((triangle_at(q, j) >= 0) == model) {
                covered += coverage[j];
                region += 1.0;
            }
        }
    }
    float flag = covered / max(region, 1e-9) >= 0.5 ? (model ? 1.0 : 2.0) : 0.0;
    // ``indices`` is uploaded in NumPy's top-left row order, while the native
    // depth/ID attachment is sampled in GPU texture coordinates (bottom-left).
    // Resident consumers need those rows aligned. The compatibility readback
    // keeps its historical orientation so its NumPy masks remain unchanged.
    ivec2 output_pixel = pixel;
    if (resident_alignment) output_pixel.y = image_size.y - 1 - pixel.y;
    imageStore(flag_img, output_pixel, vec4(flag));
}
"""


class GpuShadowPass:
    """Reconstruct and settle four shadow samples per pixel on the GPU.

    The compatibility path returns two NumPy masks; the resident path returns
    the packed R32F flag texture directly so face-map compute can consume it.
    World-point images and the eight CPU reconstruction passes disappear.
    """

    def __init__(self):
        self._cover_shader = None
        self._settle_shader = None
        self.shadow_texture = None
        self.shadow_id_texture = None
        self._flags_texture = None
        self._flags_size = None
        self.last_metrics = {}
        self.preparation = None

    def close(self):
        self._cover_shader = self._settle_shader = None
        self.shadow_texture = None
        self.shadow_id_texture = None
        self._flags_texture = None
        self._flags_size = None
        self.preparation = None

    def render(self, view, normals, light, pack, view_id_texture=None,
               return_texture=False):
        import gpu
        import time
        from ...core.shadow import ground_level

        started = time.perf_counter()
        ensure_context()
        width, height = int(view.bw), int(view.bh)
        view_ids_native = view_id_texture is not None
        if view_ids_native and (int(view_id_texture.width),
                                int(view_id_texture.height)) != (width, height):
            raise ValueError("resident view IDs must match the shadow view dimensions")
        light_matrix, texel, smap = pack
        if smap is None:
            if self.shadow_texture is None:
                raise ValueError("a resident shadow depth texture is required when its CPU map is omitted")
            map_width, map_height = int(self.shadow_texture.width), int(self.shadow_texture.height)
            shadow_depth_values = np.empty(0, dtype=np.float32)
        else:
            shadow_depth_values = np.asarray(smap, dtype=np.float32)
            map_height, map_width = map(int, shadow_depth_values.shape)
        points = view.tris.reshape(-1, 3)
        lo, hi = (self.preparation.bounds if self.preparation is not None
                  else (points.min(axis=0), points.max(axis=0)))
        centre = (lo + hi) / 2.0
        reach = 4.0 * max(float(np.linalg.norm(hi - lo)), 1e-6)
        ground_z = (self.preparation.ground_z if self.preparation is not None
                    else ground_level(view.tris))
        planes = np.column_stack((normals, np.einsum('ij,ij->i', normals, view.tris[:, 0])))
        inverse = np.linalg.inv(view.M)
        affine_rays = bool(np.abs(inverse[3, :2]).max() < 1e-12)
        ray_planes = []
        for z in (-1.0, 0.0, 1.0):
            projected = np.array(((0, 0, z, 1), (1, 0, z, 1), (0, 1, z, 1)), np.float64) @ inverse.T
            projected = projected[:, :3] / projected[:, 3:4]
            rays = np.zeros((3, 4), np.float64)
            rays[:, :3] = (projected[0], projected[1] - projected[0], projected[2] - projected[0])
            ray_planes.append(rays.reshape(-1))
        transforms = np.asarray(np.r_[inverse.T.reshape(-1), light_matrix.T.reshape(-1), *ray_planes], dtype=np.float32)
        view_indices = (np.asarray(view.index, dtype=np.int32) if not view_ids_native
                        else np.zeros(1, dtype=np.int32))
        data = [view_indices,
                np.asarray(planes, dtype=np.float32),
                np.asarray(transforms, dtype=np.float32),
                shadow_depth_values,
                np.zeros(width * height, dtype=np.float32),
                np.zeros(0, dtype=np.uint32)]
        prepared = time.perf_counter()
        resources = []
        for slot, (array, kind) in enumerate(zip(data, ('INT', 'FLOAT', 'FLOAT', 'FLOAT', 'FLOAT', 'UINT'))):
            initial = np.ascontiguousarray(array)
            if slot == 5:
                if self._flags_size != (width, height):
                    self._flags_texture = gpu.types.GPUTexture((width, height), format='R32F')
                    self._flags_size = (width, height)
                resource = self._flags_texture
            elif slot == 2:
                resource = gpu.types.GPUUniformBuf(gpu.types.Buffer('FLOAT', [initial.size], initial.reshape(-1)))
            elif slot == 3:
                resource = self.shadow_texture or gpu.types.GPUTexture(
                    (smap.shape[1], smap.shape[0]), format='R32F',
                    data=gpu.types.Buffer('FLOAT', [smap.shape[0], smap.shape[1]], initial.reshape(-1)))
            else:
                resource = gpu.types.GPUStorageBuf(initial)
            resources.append((initial, resource))
        uploaded = time.perf_counter()
        if self._cover_shader is None:
            info = gpu.types.GPUShaderCreateInfo()
            info.local_group_size(8, 8, 1)
            for slot, typ, name, access in ((0, 'int', 'indices', {'READ'}),
                                            (1, 'vec4', 'planes', {'READ'}),
                                            (4, 'float', 'coverage', {'WRITE'})):
                info.storage_buf(slot, typ, name + '[]', qualifiers=access)
            info.typedef_source('struct ProjectionData { mat4 inverse_view; mat4 light_view; vec4 ray_planes[9]; };')
            info.uniform_buf(0, 'ProjectionData', 'projections')
            info.sampler(0, 'FLOAT_2D', 'shadow_img')
            info.sampler(1, 'UINT_2D', 'shadow_ids_img')
            info.sampler(2, 'UINT_2D', 'view_triangle_ids_tex')
            info.push_constant('IVEC2', 'image_size')
            info.push_constant('IVEC2', 'map_size')
            info.push_constant('VEC3', 'light')
            info.push_constant('FLOAT', 'texel')
            info.push_constant('FLOAT', 'ground_z')
            info.push_constant('VEC2', 'ground_centre')
            info.push_constant('FLOAT', 'ground_reach')
            info.push_constant('BOOL', 'affine_rays')
            info.push_constant('BOOL', 'map_native')
            info.push_constant('BOOL', 'view_ids_native')
            info.compute_source(_COVER_SOURCE)
            self._cover_shader = gpu.shader.create_from_info(info)
            info = gpu.types.GPUShaderCreateInfo()
            info.local_group_size(8, 8, 1)
            info.storage_buf(0, 'int', 'indices[]', qualifiers={'READ'})
            info.storage_buf(1, 'float', 'coverage[]', qualifiers={'READ'})
            info.sampler(0, 'UINT_2D', 'view_triangle_ids_tex')
            info.image(0, 'R32F', 'FLOAT_2D', 'flag_img', qualifiers={'WRITE'})
            info.push_constant('IVEC2', 'image_size')
            info.push_constant('BOOL', 'resident_alignment')
            info.push_constant('BOOL', 'view_ids_native')
            info.compute_source(_SETTLE_SOURCE)
            self._settle_shader = gpu.shader.create_from_info(info)
        native_map = (self.shadow_texture is not None
                      and self.shadow_id_texture is not None)
        shadow_ids = (self.shadow_id_texture if native_map else
                      gpu.types.GPUTexture((1, 1), format='R32UI'))
        view_ids = view_id_texture if view_ids_native else shadow_ids
        try:
            shader = self._cover_shader
            shader.bind()
            for name, slot in (('indices', 0), ('planes', 1), ('coverage', 4)):
                shader.storage_block(name, resources[slot][1])
            shader.uniform_block('projections', resources[2][1])
            shader.uniform_sampler('shadow_img', resources[3][1])
            shader.uniform_sampler('shadow_ids_img', shadow_ids)
            shader.uniform_sampler('view_triangle_ids_tex', view_ids)
            shader.uniform_int('image_size', (width, height))
            shader.uniform_int('map_size', (map_width, map_height))
            shader.uniform_float('light', tuple(float(v) for v in light))
            shader.uniform_float('texel', float(texel))
            shader.uniform_float('ground_z', ground_z)
            shader.uniform_float('ground_centre', tuple(float(v) for v in centre[:2]))
            shader.uniform_float('ground_reach', reach)
            shader.uniform_int('affine_rays', int(affine_rays))
            shader.uniform_int('map_native', int(native_map))
            shader.uniform_int('view_ids_native', int(view_ids_native))
            gpu.compute.dispatch(shader, (width + 7) // 8, (height + 7) // 8, 1)
            shader = self._settle_shader
            shader.bind()
            for name, index in (('indices', 0), ('coverage', 4)):
                shader.storage_block(name, resources[index][1])
            shader.uniform_sampler('view_triangle_ids_tex', view_ids)
            shader.image('flag_img', resources[5][1])
            shader.uniform_int('image_size', (width, height))
            shader.uniform_int('resident_alignment', int(return_texture))
            shader.uniform_int('view_ids_native', int(view_ids_native))
            gpu.compute.dispatch(shader, (width + 7) // 8, (height + 7) // 8, 1)
            submitted = time.perf_counter()
            flags = (None if return_texture else
                     np.frombuffer(resources[5][1].read(), dtype=np.float32)
                     .copy().reshape(height, width))
        finally:
            resources.clear()
        index_buffer_bytes = int(data[0].nbytes)
        index_upload_bytes = 0 if view_ids_native else index_buffer_bytes
        plane_table_upload_bytes = int(data[1].nbytes)
        projection_upload_bytes = int(data[2].nbytes)
        shadow_depth_upload_bytes = int(data[3].nbytes if self.shadow_texture is None else 0)
        coverage_init_upload_bytes = int(data[4].nbytes)
        upload_bytes = (index_buffer_bytes + plane_table_upload_bytes
                        + projection_upload_bytes + shadow_depth_upload_bytes
                        + coverage_init_upload_bytes)
        self.last_metrics = {'passes': 2, 'upload_bytes': upload_bytes,
                             'index_upload_bytes': index_upload_bytes,
                             'index_buffer_bytes': index_buffer_bytes,
                             'view_index_pixels_avoided': (
                                 width * height if view_ids_native else 0),
                             'view_id_texture_used': bool(view_ids_native),
                             'view_id_texture_readback_bytes': 0,
                             'plane_table_upload_bytes': plane_table_upload_bytes,
                             'projection_upload_bytes': projection_upload_bytes,
                             'shadow_depth_upload_bytes': shadow_depth_upload_bytes,
                             'coverage_init_upload_bytes': coverage_init_upload_bytes,
                             'readback_bytes': 0 if return_texture else flags.nbytes,
                             'cpu_prepare_ms': (prepared-started)*1000,
                             'storage_upload_ms': (uploaded-prepared)*1000,
                             'submit_ms': (submitted-uploaded)*1000,
                             'completion_ms': (time.perf_counter()-submitted)*1000,
                             'total_ms': (time.perf_counter() - started) * 1000.0,
                             'resident_flags': bool(return_texture),
                             'cpu_fallback': False}
        if return_texture:
            return self._flags_texture
        return flags == 1, flags == 2
