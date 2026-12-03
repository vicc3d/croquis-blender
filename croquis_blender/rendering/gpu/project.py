"""Resident triangle projection and accurate q planes on FP64-capable GPUs.

The caller retains the existing CPU projection path when shader FP64 is not
available. Double precision is used only to derive per-triangle coefficients;
rasterization and output images remain float32.
"""
from __future__ import annotations

import time
from collections import OrderedDict
import numpy as np


def _read_camera_buffers(framebuffer, width, height, readback_depth):
    depth = None
    if readback_depth:
        pixels = np.asarray(framebuffer.read_color(
            0, 0, width, height, 1, 0, 'FLOAT'), dtype=np.float32).reshape(height, width)
    ids = np.asarray(framebuffer.read_color(
        0, 0, width, height, 1, 1, 'UINT'), dtype=np.uint32).reshape(height, width)
    index = ids[::-1].astype(np.int64)
    index -= 1
    if readback_depth:
        depth = np.where(index >= 0, pixels[::-1], -np.inf).astype(np.float64)
    return depth, index


_PREPARE = r"""
void main() {
    uint i = uint(first_triangle) + gl_GlobalInvocationID.x;
    if (i >= uint(triangle_count)) return;
    dvec3 a = dvec3(points[i*3u].xyz);
    dvec3 b = dvec3(points[i*3u+1u].xyz);
    dvec3 c = dvec3(points[i*3u+2u].xyz);
    dvec3 normal = cross(b-a, c-a);
    dvec4 plane = transpose(state.inverse_clip) * dvec4(normal, -dot(normal,a));
    double denominator = plane.z;
    dvec3 q = dvec3(0.0);
    if (state.parameters.y != 0.0) {
        denominator *= state.parameters.y;
        if (abs(denominator) > double(1e-30)) {
            q = dvec3(-plane.x, -plane.y, -(plane.z*state.parameters.x+plane.w)) / denominator;
        }
    } else if (abs(denominator) > double(1e-30)) {
        q = dvec3(plane.x,plane.y,plane.w) / denominator;
    }
    q_planes[i] = vec4(float(q.x*2.0/state.parameters.z),
                       float(q.y*2.0/state.parameters.w), float(q.z), 0.0);
}
"""


# Bound retained depth results by both count and estimated payload.  The GPU
# estimate includes the R32F and R32UI output attachments sampled by later passes and
# the D32F depth attachment owned by its framebuffer.
_RESULT_CACHE_ENTRIES = 2
_RESULT_CACHE_CPU_BYTES = 64 * 1024 * 1024
_RESULT_CACHE_GPU_BYTES = 64 * 1024 * 1024
_LOCAL_GEOMETRY_CACHE_BYTES = 512 * 1024 * 1024


class GpuProjector:
    def __init__(self):
        import gpu
        info = gpu.types.GPUShaderCreateInfo()
        info.local_group_size(64)
        info.storage_buf(0, 'vec4', 'points[]', qualifiers={'READ'})
        info.storage_buf(1, 'vec4', 'q_planes[]', qualifiers={'WRITE'})
        info.typedef_source('struct ProjectionState { dmat4 inverse_clip; dvec4 parameters; };')
        info.uniform_buf(0, 'ProjectionState', 'state')
        info.push_constant('INT', 'triangle_count')
        info.push_constant('INT', 'first_triangle')
        info.compute_source(_PREPARE)
        self._compute = gpu.shader.create_from_info(info)
        info = gpu.types.GPUShaderCreateInfo()
        info.vertex_in(0, 'VEC3', 'position')
        info.vertex_in(1, 'INT', 'face_id')
        interface = gpu.types.GPUStageInterfaceInfo('croquis_project_iface')
        interface.flat('INT', 'triangle_id')
        interface.flat('VEC3', 'q_coefficients')
        info.vertex_out(interface)
        info.storage_buf(0, 'vec4', 'q_planes[]', qualifiers={'READ'})
        info.push_constant('MAT4', 'mvp')
        info.push_constant('FLOAT', 'z_scale')
        info.push_constant('VEC2', 'half_size')
        info.push_constant('INT', 'triangle_id_offset')
        info.fragment_out(0, 'FLOAT', 'out_depth')
        info.fragment_out(1, 'UINT', 'out_triangle_id')
        info.vertex_source('''void main() {
            gl_Position = mvp * vec4(position,1.0);
            gl_Position.z = z_scale*(gl_Position.z+gl_Position.w)-gl_Position.w;
            triangle_id = face_id + triangle_id_offset;
            q_coefficients = q_planes[uint(face_id)].xyz;
        }''')
        info.fragment_source('''void main() {
            vec2 pixel = gl_FragCoord.xy-half_size;
            float q=q_coefficients.z+dot(q_coefficients.xy,pixel);
            out_depth=q;
            out_triangle_id=uint(triangle_id)+1u;
        }''')
        self._draw = gpu.shader.create_from_info(info)
        self._key = None
        self._batch = self._points = self._q_planes = None
        self._framebuffer = self._color = self._id_texture = self._depth = None
        self._size = None
        self._count = 0
        self._bounds = None
        self._origin = np.zeros(3)
        self._result_cache = OrderedDict()
        self._result_cache_cpu_bytes = 0
        self._result_cache_gpu_bytes = 0
        self.result_cache_hits = 0
        self.result_cache_misses = 0
        self._local_geometry = OrderedDict()
        self._local_geometry_bytes = 0
        self._local_instance_q = OrderedDict()
        self._local_instance_q_bytes = 0

    @property
    def id_texture(self):
        """Integer face-ID attachment for the most recently rendered frame."""
        return self._id_texture

    def close(self):
        self._result_cache.clear()
        self._result_cache_cpu_bytes = self._result_cache_gpu_bytes = 0
        self._local_geometry.clear()
        self._local_geometry_bytes = 0
        self._local_instance_q.clear()
        self._local_instance_q_bytes = 0
        self._batch = self._points = self._q_planes = None
        self._framebuffer = self._color = self._id_texture = self._depth = None
        self._compute = self._draw = None
        self._key = self._bounds = None

    def discard_cached_id_texture(self, id_texture):
        """Evict the raster result whose resident IDs have been modified."""
        for key, result in self._result_cache.items():
            if result[4] is id_texture:
                del self._result_cache[key]
                self._result_cache_cpu_bytes -= result[-2]
                self._result_cache_gpu_bytes -= result[-1]
                return

    def _geometry(self, triangles, key):
        import gpu
        if key is not None and key == self._key and self._batch is not None:
            return 0, True
        world = np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 3)
        lo, hi = world.reshape(-1, 3).min(axis=0), world.reshape(-1, 3).max(axis=0)
        self._origin = (lo + hi) * .5
        # Keep small architectural details when a model is far from the
        # world origin. The matrix translation is rebased in double precision.
        tris = np.ascontiguousarray(world - self._origin, dtype=np.float32)
        count = len(tris)
        if count >= 2**24:
            raise ValueError('Triangle ID count exceeds the validated limit of fewer than 2**24')
        points = np.ones((count*3,4), dtype=np.float32)
        points[:,:3] = tris.reshape(-1,3)
        self._points = gpu.types.GPUStorageBuf(points)
        self._q_planes = gpu.types.GPUStorageBuf(np.zeros((count,4),dtype=np.float32))
        fmt=gpu.types.GPUVertFormat()
        fmt.attr_add(id='position',comp_type='F32',len=3,fetch_mode='FLOAT')
        fmt.attr_add(id='face_id',comp_type='I32',len=1,fetch_mode='INT')
        vertices=gpu.types.GPUVertBuf(format=fmt,len=count*3)
        vertices.attr_fill('position',tris.reshape(-1,3))
        ids=np.repeat(np.arange(count,dtype=np.int32),3)
        vertices.attr_fill('face_id',ids.reshape(-1,1))
        self._batch=gpu.types.GPUBatch(type='TRIS',buf=vertices)
        lo, hi = (lo - self._origin).astype(np.float32), (hi - self._origin).astype(np.float32)
        self._bounds=np.array([(x,y,z) for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])],np.float64)
        self._key,self._count=key,count
        return int(points.nbytes+count*16+tris.nbytes+ids.nbytes), False

    @staticmethod
    def _local_resource_size(triangle_count):
        # Three vec4 positions and the draw vertex/face ID attributes for each
        # triangle. Per-instance q planes are budgeted separately.
        return int(triangle_count * 96 + 96)

    def _make_local_room(self, required, active_asset_keys, active_instance_keys):
        while (self._local_geometry_bytes + self._local_instance_q_bytes + required
               > _LOCAL_GEOMETRY_CACHE_BYTES):
            old_instance = next((key for key in self._local_instance_q
                                 if key not in active_instance_keys), None)
            if old_instance is not None:
                _buffer, size = self._local_instance_q.pop(old_instance)
                self._local_instance_q_bytes -= size
                continue
            old_asset = next((key for key in self._local_geometry
                              if key not in active_asset_keys), None)
            if old_asset is not None:
                old = self._local_geometry.pop(old_asset)
                self._local_geometry_bytes -= old['cache_bytes']
                continue
            return False
        return True

    def _local_asset(self, asset, active_asset_keys, active_instance_keys):
        """Return GPU buffers for a local mesh, uploading only on a new key."""
        import gpu

        key = asset.key
        cached = self._local_geometry.get(key)
        if cached is not None:
            self._local_geometry.move_to_end(key)
            return cached, 0, True

        vertices = np.asarray(asset.vertices, dtype=np.float64).reshape(-1, 3)
        triangles = np.asarray(asset.triangles, dtype=np.int32).reshape(-1, 3)
        count = len(triangles)
        if count >= 2**24:
            raise ValueError('Triangle ID count exceeds the validated limit of fewer than 2**24')
        if count == 0:
            return None, 0, True
        size = self._local_resource_size(count)
        if size > _LOCAL_GEOMETRY_CACHE_BYTES:
            return None, 0, False
        if not self._make_local_room(size, active_asset_keys, active_instance_keys):
            return None, 0, False

        local_triangles = vertices[triangles]
        low = local_triangles.reshape(-1, 3).min(axis=0)
        high = local_triangles.reshape(-1, 3).max(axis=0)
        origin = (low + high) * 0.5
        positions = np.ascontiguousarray(
            (local_triangles.reshape(-1, 3) - origin).astype(np.float32))
        points = np.ones((count * 3, 4), dtype=np.float32)
        points[:, :3] = positions
        point_buffer = gpu.types.GPUStorageBuf(points)

        fmt = gpu.types.GPUVertFormat()
        fmt.attr_add(id='position', comp_type='F32', len=3, fetch_mode='FLOAT')
        fmt.attr_add(id='face_id', comp_type='I32', len=1, fetch_mode='INT')
        vertex_buffer = gpu.types.GPUVertBuf(format=fmt, len=count * 3)
        vertex_buffer.attr_fill('position', positions)
        ids = np.repeat(np.arange(count, dtype=np.int32), 3).reshape(-1, 1)
        vertex_buffer.attr_fill('face_id', ids)
        batch = gpu.types.GPUBatch(type='TRIS', buf=vertex_buffer)

        lo, hi = (low - origin).astype(np.float32), (high - origin).astype(np.float32)
        bounds = np.array([(x, y, z) for x in (lo[0], hi[0])
                           for y in (lo[1], hi[1])
                           for z in (lo[2], hi[2])], dtype=np.float64)
        resource = {'points': point_buffer,
                    'batch': batch, 'count': count, 'origin': origin,
                    'bounds': bounds, 'cache_bytes': size}
        self._local_geometry[key] = resource
        self._local_geometry_bytes += size
        return resource, size, False

    def _local_instance_buffer(self, instance, resource, active_asset_keys,
                               active_instance_keys):
        import gpu

        key = (instance.asset.key, int(instance.triangle_offset))
        cached = self._local_instance_q.get(key)
        if cached is not None:
            self._local_instance_q.move_to_end(key)
            return cached[0], 0, True
        size = int(resource['count'] * 16)
        if not self._make_local_room(size, active_asset_keys, active_instance_keys):
            return None, 0, False
        buffer = gpu.types.GPUStorageBuf(
            np.zeros((resource['count'], 4), dtype=np.float32))
        self._local_instance_q[key] = (buffer, size)
        self._local_instance_q_bytes += size
        return buffer, size, False

    def render_local(self, instances, matrix, width, height, perspective,
                     geometry_key=None, readback=True, readback_depth=True):
        """Render local mesh assets with per-instance matrices.

        Mesh coordinates and indices remain in context-owned GPU buffers.
        Each instance updates only its transform uniforms and global face-ID
        offset. Unsupported or over-budget input raises ``ValueError`` so the
        caller can use the established world-space path.
        """
        import gpu

        started = time.perf_counter()
        ensure = np.array(matrix, dtype=np.float64).reshape(4, 4)
        width, height = int(width), int(height)
        live_instances = [instance for instance in instances
                          if len(instance.asset.triangles)]
        if not live_instances:
            raise ValueError('Local geometry path requires at least one triangle')
        local_state = tuple(
            (instance.asset.key, int(instance.triangle_offset),
             np.asarray(instance.matrix, dtype=np.float64).reshape(4, 4).tobytes(order='C'))
            for instance in live_instances)
        cache_key = None
        if geometry_key is not None:
            try:
                hash(geometry_key)
                cache_key = (geometry_key, local_state, ensure.tobytes(order='C'),
                             width, height, bool(perspective), readback, readback_depth)
            except (TypeError, ValueError):
                cache_key = None
        if cache_key is not None:
            cached_result = self._result_cache.get(cache_key)
            if cached_result is not None:
                self.result_cache_hits += 1
                self._result_cache.move_to_end(cache_key)
                depth, index, framebuffer, color, id_texture, depth_texture, triangle_count, cpu_bytes, gpu_bytes = cached_result
                self._id_texture = id_texture
                return (depth if readback else None), (index if readback else None), {
                    'total_ms': (time.perf_counter() - started) * 1000,
                    'projection': 'gpu_fp64_local_instances',
                    'geometry_cache_hit': True, 'local_geometry': True,
                    'local_mesh_cache_hits': len(live_instances),
                    'local_mesh_cache_misses': 0, 'local_mesh_upload_bytes': 0,
                    'instance_count': len(live_instances), 'instance_uniform_bytes': 0,
                    'upload_bytes': 0, 'readback_bytes': 0, 'depth_readback_bytes': 0,
                    'native_id_readback_bytes': 0,
                    'triangles': triangle_count,
                    'backend': gpu.platform.backend_type_get().lower(),
                    'cpu_fallback': False, 'result_cache_hit': True,
                    'result_cache_hits': self.result_cache_hits,
                    'result_cache_misses': self.result_cache_misses,
                    'passes': {'depth': 'gpu_raster', 'triangle_id': 'gpu_raster',
                               'q_plane_preparation': 'gpu_compute_fp64'}}, color
        self.result_cache_misses += 1

        active_keys = {instance.asset.key for instance in live_instances}
        active_instance_keys = {(instance.asset.key, int(instance.triangle_offset))
                                for instance in live_instances}
        resources = []
        geometry_upload_bytes = 0
        asset_hits = 0
        workspace_init_bytes = 0
        instance_buffer_hits = 0
        for instance in live_instances:
            resource, upload_bytes, cache_hit = self._local_asset(
                instance.asset, active_keys, active_instance_keys)
            if resource is None:
                raise ValueError('Local geometry exceeds the retained GPU mesh budget')
            q_planes, workspace_bytes, q_cache_hit = self._local_instance_buffer(
                instance, resource, active_keys, active_instance_keys)
            if q_planes is None:
                raise ValueError('Local instance workspaces exceed the retained GPU mesh budget')
            resources.append((instance, resource, q_planes))
            geometry_upload_bytes += upload_bytes
            workspace_init_bytes += workspace_bytes
            asset_hits += int(cache_hit)
            instance_buffer_hits += int(q_cache_hit)

        triangle_count = max(int(instance.triangle_offset) + resource['count']
                             for instance, resource, _q_planes in resources)
        if triangle_count >= 2**24:
            raise ValueError('Triangle ID count exceeds the validated limit of fewer than 2**24')
        if cache_key is None:
            if self._size != (width, height):
                self._color = gpu.types.GPUTexture((width, height), format='R32F')
                self._id_texture = gpu.types.GPUTexture((width, height), format='R32UI')
                self._depth = gpu.types.GPUTexture((width, height), format='DEPTH_COMPONENT32F')
                self._framebuffer = gpu.types.GPUFrameBuffer(
                    color_slots=[self._color, self._id_texture], depth_slot=self._depth)
                self._size = (width, height)
            color, id_texture, depth_texture, framebuffer = (
                self._color, self._id_texture, self._depth, self._framebuffer)
        else:
            color = gpu.types.GPUTexture((width, height), format='R32F')
            id_texture = gpu.types.GPUTexture((width, height), format='R32UI')
            self._id_texture = id_texture
            depth_texture = gpu.types.GPUTexture((width, height), format='DEPTH_COMPONENT32F')
            framebuffer = gpu.types.GPUFrameBuffer(
                color_slots=[color, id_texture], depth_slot=depth_texture)

        draw = self._draw
        if draw is None:
            raise ValueError('GPU projector shader is unavailable')
        compute = self._compute
        if compute is None:
            raise ValueError('GPU projector compute shader is unavailable')
        group_limit = gpu.capabilities.max_work_group_count_get(0)
        instance_uniform_bytes = 0
        prepared = []
        scene_max_ratio = 2.0
        for instance, resource, q_planes in resources:
            model = np.asarray(instance.matrix, dtype=np.float64).reshape(4, 4)
            clip = ensure @ model
            origin = resource['origin']
            clip[:, 3] += clip[:, :3] @ origin
            a = b = 0.0
            if perspective:
                k = int(np.argmax(np.abs(clip[3, :3])))
                if abs(clip[3, k]) < 1e-14:
                    raise ValueError('Projection does not provide perspective w')
                a = float(clip[2, k] / clip[3, k])
                b = float(clip[2, 3] - a * clip[3, 3])
                if (abs(b) < 1e-14 or not np.allclose(
                        clip[2, :3], a * clip[3, :3], rtol=1e-10, atol=1e-10)):
                    raise ValueError('Projection needs the general CPU preparation path')
            try:
                inverse_clip = np.linalg.inv(clip)
            except np.linalg.LinAlgError as exc:
                raise ValueError('Projection matrix is singular') from exc
            state = np.r_[inverse_clip.flatten(order='F'), a, b, width, height].astype(np.float64)
            uniform = gpu.types.GPUUniformBuf(gpu.types.Buffer(
                'FLOAT', [state.nbytes // 4], state.view(np.float32)))
            instance_uniform_bytes += int(state.nbytes + clip.nbytes)
            if perspective and b < 0 and a > 0:
                max_ratio = a + 1.0
            else:
                projected_bounds = resource['bounds'] @ clip[:, :3].T + clip[:, 3]
                mask = projected_bounds[:, 3] > 1e-10
                max_ratio = float(np.max(
                    (projected_bounds[mask, 2] + projected_bounds[mask, 3])
                    / projected_bounds[mask, 3], initial=2.0))
            scene_max_ratio = max(scene_max_ratio, max_ratio)
            prepared.append((instance, resource, q_planes, clip, uniform))
        z_scale = min(1.0, 2.0 / (scene_max_ratio * (1.0 + 1e-6)))
        old = (gpu.state.viewport_get(), gpu.state.depth_test_get(),
               gpu.state.depth_mask_get(), gpu.state.blend_get())
        depth = index = None
        try:
            with framebuffer.bind():
                gpu.state.viewport_set(0, 0, width, height)
                gpu.state.depth_test_set('LESS')
                gpu.state.depth_mask_set(True)
                gpu.state.blend_set('NONE')
                framebuffer.clear(color=(0, 0, 0, 0), depth=1.0)
                for instance, resource, q_planes, clip, uniform in prepared:
                    compute.bind()
                    compute.storage_block('points', resource['points'])
                    compute.storage_block('q_planes', q_planes)
                    compute.uniform_block('state', uniform)
                    compute.uniform_int('triangle_count', resource['count'])
                    for first in range(0, resource['count'], group_limit * 64):
                        compute.uniform_int('first_triangle', first)
                        groups = min(group_limit, (resource['count'] - first + 63) // 64)
                        gpu.compute.dispatch(compute, groups, 1, 1)

                    draw.bind()
                    draw.storage_block('q_planes', q_planes)
                    draw.uniform_float('mvp', clip.astype(np.float32).flatten(order='F').tolist())
                    draw.uniform_float('z_scale', z_scale)
                    draw.uniform_float('half_size', (width * .5, height * .5))
                    draw.uniform_int('triangle_id_offset', int(instance.triangle_offset))
                    resource['batch'].draw(draw)
                if readback:
                    depth, index = _read_camera_buffers(framebuffer, width, height, readback_depth)
        finally:
            gpu.state.viewport_set(*old[0])
            gpu.state.depth_test_set(old[1])
            gpu.state.depth_mask_set(old[2])
            gpu.state.blend_set(old[3])

        cpu_bytes = (0 if depth is None else depth.nbytes) + (0 if index is None else index.nbytes)
        depth_readback_bytes = width * height * 4 if depth is not None else 0
        gpu_bytes = int(width * height * 12)
        if (cache_key is not None and cpu_bytes <= _RESULT_CACHE_CPU_BYTES
                and gpu_bytes <= _RESULT_CACHE_GPU_BYTES):
            if depth is not None:
                depth.setflags(write=False)
            if index is not None:
                index.setflags(write=False)
            self._result_cache[cache_key] = (
                depth, index, framebuffer, color, id_texture, depth_texture,
                triangle_count, cpu_bytes, gpu_bytes)
            self._result_cache_cpu_bytes += cpu_bytes
            self._result_cache_gpu_bytes += gpu_bytes
            while (len(self._result_cache) > _RESULT_CACHE_ENTRIES
                   or self._result_cache_cpu_bytes > _RESULT_CACHE_CPU_BYTES
                   or self._result_cache_gpu_bytes > _RESULT_CACHE_GPU_BYTES):
                _old_key, old_result = self._result_cache.popitem(last=False)
                self._result_cache_cpu_bytes -= old_result[-2]
                self._result_cache_gpu_bytes -= old_result[-1]
        return depth, index, {
            'total_ms': (time.perf_counter() - started) * 1000,
            'projection': 'gpu_fp64_local_instances',
            'geometry_cache_hit': geometry_upload_bytes == 0,
            'local_geometry': True,
            'local_mesh_cache_hits': asset_hits,
            'local_mesh_cache_misses': len(resources) - asset_hits,
            'local_mesh_upload_bytes': int(geometry_upload_bytes),
            'instance_count': len(resources),
            'local_instance_buffer_hits': instance_buffer_hits,
            'local_instance_buffer_misses': len(resources) - instance_buffer_hits,
            'local_workspace_init_bytes': int(workspace_init_bytes),
            'instance_uniform_bytes': instance_uniform_bytes,
            'upload_bytes': int(geometry_upload_bytes + workspace_init_bytes
                                + instance_uniform_bytes),
            'depth_readback_bytes': depth_readback_bytes,
            'native_id_readback_bytes': width * height * 4 if readback else 0,
            'readback_bytes': (width * height * 4 if readback else 0) + depth_readback_bytes,
            'triangles': triangle_count,
            'triangle_id_format': 'R32UI',
            'backend': gpu.platform.backend_type_get().lower(),
            'cpu_fallback': False, 'result_cache_hit': False,
            'result_cache_hits': self.result_cache_hits,
            'result_cache_misses': self.result_cache_misses,
            'passes': {'depth': 'gpu_raster', 'triangle_id': 'gpu_raster_integer_attachment',
                       'q_plane_preparation': 'gpu_compute_fp64'}}, color

    def render(self, triangles, matrix, width, height, perspective, geometry_key=None,
               local_instances=None, readback=True, readback_depth=True):
        import gpu
        if local_instances is not None:
            return self.render_local(local_instances, matrix, width, height,
                                     perspective, geometry_key, readback=readback,
                                     readback_depth=readback_depth)
        started=time.perf_counter()
        matrix=np.array(matrix,dtype=np.float64).reshape(4,4)
        width, height = int(width), int(height)
        cache_key = None
        if geometry_key is not None:
            try:
                hash(geometry_key)
                cache_key = (geometry_key, matrix.shape, matrix.dtype.str,
                             matrix.tobytes(order='C'), width, height, bool(perspective),
                             readback, readback_depth)
            except (TypeError, ValueError):
                # Unhashable/ambiguous caller keys are not safe cache identities.
                cache_key = None
        if cache_key is not None:
            cached_result = self._result_cache.get(cache_key)
            if cached_result is not None:
                self.result_cache_hits += 1
                self._result_cache.move_to_end(cache_key)
                depth, index, framebuffer, color, id_texture, depth_texture, triangle_count, cpu_bytes, gpu_bytes = cached_result
                self._id_texture = id_texture
                metrics={'total_ms':(time.perf_counter()-started)*1000,
                         'projection':'gpu_fp64','geometry_cache_hit':True,
                         'upload_bytes':0,'readback_bytes':0,'depth_readback_bytes':0,
                         'native_id_readback_bytes':0,
                         'triangles':triangle_count,
                         'backend':gpu.platform.backend_type_get().lower(),
                         'cpu_fallback':False,'result_cache_hit':True,
                         'result_cache_hits':self.result_cache_hits,
                         'result_cache_misses':self.result_cache_misses,
                         'triangle_id_format': 'R32UI',
                         'passes':{'depth':'gpu_raster','triangle_id':'gpu_raster_integer_attachment',
                                   'q_plane_preparation':'gpu_compute_fp64'}}
                return (depth if readback else None), (index if readback else None), metrics, color
        self.result_cache_misses += 1
        upload,cached=self._geometry(triangles,geometry_key)
        matrix[:, 3] += matrix[:, :3] @ self._origin
        a=b=0.0
        if perspective:
            k=int(np.argmax(np.abs(matrix[3,:3])))
            if abs(matrix[3,k]) < 1e-14:
                raise ValueError('Projection does not provide perspective w')
            a=float(matrix[2,k]/matrix[3,k])
            b=float(matrix[2,3]-a*matrix[3,3])
            if abs(b)<1e-14 or not np.allclose(matrix[2,:3],a*matrix[3,:3],rtol=1e-10,atol=1e-10):
                raise ValueError('Projection needs the general CPU preparation path')
        state=np.r_[np.linalg.inv(matrix).flatten(order='F'),a,b,width,height].astype(np.float64)
        uniform=gpu.types.GPUUniformBuf(gpu.types.Buffer('FLOAT',[state.nbytes//4],state.view(np.float32)))
        compute=self._compute
        compute.bind()
        compute.storage_block('points',self._points)
        compute.storage_block('q_planes',self._q_planes)
        compute.uniform_block('state',uniform)
        compute.uniform_int('triangle_count',self._count)
        group_limit=gpu.capabilities.max_work_group_count_get(0)
        for first in range(0,self._count,group_limit*64):
            compute.uniform_int('first_triangle',first)
            gpu.compute.dispatch(compute,min(group_limit,(self._count-first+63)//64),1,1)
        if cache_key is None:
            if self._size != (width,height):
                self._color=gpu.types.GPUTexture((width,height),format='R32F')
                self._id_texture=gpu.types.GPUTexture((width,height),format='R32UI')
                self._depth=gpu.types.GPUTexture((width,height),format='DEPTH_COMPONENT32F')
                self._framebuffer=gpu.types.GPUFrameBuffer(
                    color_slots=[self._color,self._id_texture],depth_slot=self._depth)
                self._size=(width,height)
            color, id_texture, depth_texture, framebuffer = (
                self._color, self._id_texture, self._depth, self._framebuffer)
        else:
            color=gpu.types.GPUTexture((width,height),format='R32F')
            id_texture=gpu.types.GPUTexture((width,height),format='R32UI')
            self._id_texture=id_texture
            depth_texture=gpu.types.GPUTexture((width,height),format='DEPTH_COMPONENT32F')
            framebuffer=gpu.types.GPUFrameBuffer(
                color_slots=[color,id_texture],depth_slot=depth_texture)
        if perspective and b<0 and a>0:
            max_ratio=a+1.0
        else:
            bounds=self._bounds @ matrix[:,:3].T+matrix[:,3]
            mask=bounds[:,3]>1e-10
            max_ratio=float(np.max((bounds[mask,2]+bounds[mask,3])/bounds[mask,3],initial=2.0))
        z_scale=min(1.0,2.0/(max_ratio*(1+1e-6)))
        draw=self._draw
        draw.bind()
        draw.storage_block('q_planes',self._q_planes)
        draw.uniform_float('mvp',matrix.astype(np.float32).flatten(order='F').tolist())
        draw.uniform_float('z_scale',z_scale)
        draw.uniform_float('half_size',(width*.5,height*.5))
        draw.uniform_int('triangle_id_offset', 0)
        old=(gpu.state.viewport_get(),gpu.state.depth_test_get(),gpu.state.depth_mask_get(),gpu.state.blend_get())
        depth = index = None
        try:
            with framebuffer.bind():
                gpu.state.viewport_set(0,0,width,height)
                gpu.state.depth_test_set('LESS');gpu.state.depth_mask_set(True);gpu.state.blend_set('NONE')
                framebuffer.clear(color=(0,0,0,0),depth=1.0)
                self._batch.draw(draw)
                if readback:
                    depth, index = _read_camera_buffers(framebuffer, width, height, readback_depth)
        finally:
            gpu.state.viewport_set(*old[0]);gpu.state.depth_test_set(old[1]);gpu.state.depth_mask_set(old[2]);gpu.state.blend_set(old[3])
        cpu_bytes = (0 if depth is None else depth.nbytes) + (0 if index is None else index.nbytes)
        depth_readback_bytes = width * height * 4 if depth is not None else 0
        gpu_bytes=int(width*height*12)
        if (cache_key is not None and cpu_bytes <= _RESULT_CACHE_CPU_BYTES
                and gpu_bytes <= _RESULT_CACHE_GPU_BYTES):
            if depth is not None:
                depth.setflags(write=False)
            if index is not None:
                index.setflags(write=False)
            self._result_cache[cache_key]=(depth,index,framebuffer,color,id_texture,depth_texture,
                                           self._count,cpu_bytes,gpu_bytes)
            self._result_cache_cpu_bytes += cpu_bytes
            self._result_cache_gpu_bytes += gpu_bytes
            while (len(self._result_cache) > _RESULT_CACHE_ENTRIES
                   or self._result_cache_cpu_bytes > _RESULT_CACHE_CPU_BYTES
                   or self._result_cache_gpu_bytes > _RESULT_CACHE_GPU_BYTES):
                _old_key, old = self._result_cache.popitem(last=False)
                self._result_cache_cpu_bytes -= old[-2]
                self._result_cache_gpu_bytes -= old[-1]
        metrics={'total_ms':(time.perf_counter()-started)*1000,'projection':'gpu_fp64',
                 'geometry_cache_hit':cached,'upload_bytes':upload+state.nbytes,
                 'depth_readback_bytes':depth_readback_bytes,
                 'native_id_readback_bytes':width * height * 4 if readback else 0,
                 'readback_bytes':(width * height * 4 if readback else 0) + depth_readback_bytes,
                 'triangle_id_format':'R32UI',
                 'result_cache_hit':False,'result_cache_hits':self.result_cache_hits,
                 'result_cache_misses':self.result_cache_misses,
                 'triangles':self._count,'backend':gpu.platform.backend_type_get().lower(),'cpu_fallback':False,
                 'passes':{'depth':'gpu_raster',
                           'triangle_id':'gpu_raster_integer_attachment',
                           'q_plane_preparation':'gpu_compute_fp64'}}
        return depth,index,metrics,color
