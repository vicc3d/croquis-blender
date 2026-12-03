"""GPU even-odd coverage and ordered compositing for Croquis stroke polygons."""
from __future__ import annotations

import gc
import hashlib
import time
from collections import OrderedDict

import numpy as np

from .context import ensure_context

from ...core.drawing import INK


_COVERAGE_CACHE_ENTRIES = 2
_COVERAGE_CACHE_GPU_BYTES = 32 * 1024 * 1024
_COVERAGE_CACHE_CPU_BYTES = 64 * 1024 * 1024
_PAPER_CACHE_ENTRIES = 2
_PAPER_CACHE_GPU_BYTES = 64 * 1024 * 1024


def _create_paper_copy_shader(gpu):
    info = gpu.types.GPUShaderCreateInfo()
    info.local_group_size(8, 8, 1)
    info.sampler(0, 'FLOAT_2D', 'paper_img')
    info.image(0, 'RGBA32F', 'FLOAT_2D', 'target_img', qualifiers={'WRITE'})
    info.push_constant('IVEC2', 'image_size')
    info.compute_source(r'''void main() {
        ivec2 p = ivec2(gl_GlobalInvocationID.xy);
        if (p.x >= image_size.x || p.y >= image_size.y) return;
        imageStore(target_img, p, texelFetch(paper_img, p, 0));
    }''')
    return gpu.shader.create_from_info(info)


_COVERAGE_SOURCE = r"""
        bool edge_crosses(vec2 a, vec2 b, float y, out float x) {
            bool hit = (y >= a.y && y < b.y) || (y >= b.y && y < a.y);
            if (hit) x = a.x + (y - a.y) * (b.x - a.x) / (b.y - a.y);
            return hit;
        }
        float row_coverage(int pixel_x, int pixel_y, uint first_vertex, uint vertex_count) {
            float covered = 0.0;
            for (int subrow = 0; subrow < 4; ++subrow) {
                float y = float(pixel_y) + (float(subrow) + 0.5) * 0.25;
                uint left_crossings = 0u;
                for (uint e = 0u; e < uint(vertex_count); ++e) {
                    vec2 a = vertices[first_vertex + e];
                    vec2 b = vertices[first_vertex + (e + 1u) % uint(vertex_count)];
                    float x;
                    if (edge_crosses(a, b, y, x) && x <= float(pixel_x)) {
                        left_crossings += 1u;
                    }
                }
                bool inside = (left_crossings & 1u) != 0u;
                float cursor = float(pixel_x);
                float right = cursor + 1.0;
                for (uint step = 0u; step < uint(vertex_count); ++step) {
                    float next_x = right;
                    for (uint e = 0u; e < uint(vertex_count); ++e) {
                        vec2 a = vertices[first_vertex + e];
                        vec2 b = vertices[first_vertex + (e + 1u) % uint(vertex_count)];
                        float x;
                        if (edge_crosses(a, b, y, x) && x > cursor + 1e-7) {
                            next_x = min(next_x, x);
                        }
                    }
                    if (next_x >= right - 1e-7) {
                        if (inside) covered += right - cursor;
                        break;
                    }
                    if (inside) covered += next_x - cursor;
                    uint same_x = 0u;
                    for (uint e = 0u; e < uint(vertex_count); ++e) {
                        vec2 a = vertices[first_vertex + e];
                        vec2 b = vertices[first_vertex + (e + 1u) % uint(vertex_count)];
                        float x;
                        if (edge_crosses(a, b, y, x) && abs(x - next_x) <= 1e-7) {
                            same_x += 1u;
                        }
                    }
                    if ((same_x & 1u) != 0u) inside = !inside;
                    cursor = next_x;
                }
            }
            return clamp(covered * 0.25, 0.0, 1.0);
        }
"""


def _create_shader(gpu):
    info = gpu.types.GPUShaderCreateInfo()
    info.local_group_size(8, 8, 1)
    info.storage_buf(0, "vec2", "vertices[]", qualifiers={"READ"})
    info.image(0, "RGBA32F", "FLOAT_2D", "target_img", qualifiers={"READ", "WRITE"})
    info.push_constant("INT", "vertex_count")
    info.push_constant("IVEC2", "bbox_min")
    info.push_constant("IVEC2", "bbox_size")
    info.push_constant("IVEC2", "image_size")
    info.push_constant("FLOAT", "opacity")
    info.push_constant("BOOL", "transparent")
    info.push_constant("VEC3", "ink_color")
    info.compute_source(_COVERAGE_SOURCE + """        void main() {
            ivec2 local = ivec2(gl_GlobalInvocationID.xy);
            if (local.x >= bbox_size.x || local.y >= bbox_size.y) return;
            ivec2 p = bbox_min + local;
            if (p.x < 0 || p.y < 0 || p.x >= image_size.x || p.y >= image_size.y) return;
            int core_y = image_size.y - 1 - p.y;
            float coverage = row_coverage(p.x, core_y, 0u, uint(vertex_count));
            float alpha = coverage * opacity;
            if (alpha <= 0.0) return;
            vec4 dst = imageLoad(target_img, p);
            vec3 ink = ink_color;
            if (transparent) {
                float out_a = alpha + dst.a * (1.0 - alpha);
                vec3 premul = ink * alpha + dst.rgb * dst.a * (1.0 - alpha);
                dst = vec4(out_a > 1e-8 ? premul / out_a : vec3(0.0), out_a);
            } else {
                dst.rgb = mix(dst.rgb, ink, alpha);
                dst.a = 1.0;
            }
            imageStore(target_img, p, dst);
        }
    """)
    return gpu.shader.create_from_info(info)


def _create_linearize_shader(gpu):
    info = gpu.types.GPUShaderCreateInfo()
    info.local_group_size(8, 8, 1)
    info.image(0, "RGBA32F", "FLOAT_2D", "target_img", qualifiers={"READ", "WRITE"})
    info.push_constant("IVEC2", "image_size")
    info.compute_source("""
        vec3 srgb_to_linear(vec3 c) {
            vec3 low = c / 12.92;
            vec3 high = pow((c + 0.055) / 1.055, vec3(2.4));
            return mix(high, low, lessThanEqual(c, vec3(0.04045)));
        }
        void main() {
            ivec2 p = ivec2(gl_GlobalInvocationID.xy);
            if (p.x >= image_size.x || p.y >= image_size.y) return;
            vec4 c = imageLoad(target_img, p);
            c.rgb = srgb_to_linear(c.rgb);
            imageStore(target_img, p, c);
        }
    """)
    return gpu.shader.create_from_info(info)


def _create_fill_composite_shader(gpu):
    info = gpu.types.GPUShaderCreateInfo()
    info.local_group_size(8, 8, 1)
    info.image(0, "RGBA32F", "FLOAT_2D", "target_img", qualifiers={"READ", "WRITE"})
    info.image(1, "RGBA32F", "FLOAT_2D", "fill_img", qualifiers={"READ"})
    info.push_constant("IVEC2", "image_size")
    info.push_constant("IVEC2", "fill_size")
    info.push_constant("IVEC2", "subject_origin")
    info.push_constant("IVEC2", "subject_size")
    info.push_constant("BOOL", "transparent")
    info.compute_source("""
        vec3 fill_at(ivec2 top_pixel) {
            vec2 source = (vec2(top_pixel) + vec2(0.5))
                        * vec2(fill_size) / vec2(subject_size) - vec2(0.5);
            vec2 clamped = clamp(source, vec2(0.0), vec2(fill_size - ivec2(1)));
            ivec2 p0 = ivec2(floor(clamped));
            ivec2 p1 = min(p0 + ivec2(1), fill_size - ivec2(1));
            vec2 f = clamped - vec2(p0);
            ivec2 a = ivec2(p0.x, fill_size.y - 1 - p0.y);
            ivec2 b = ivec2(p1.x, fill_size.y - 1 - p0.y);
            ivec2 c = ivec2(p0.x, fill_size.y - 1 - p1.y);
            ivec2 d = ivec2(p1.x, fill_size.y - 1 - p1.y);
            vec3 top = mix(imageLoad(fill_img, a).rgb, imageLoad(fill_img, b).rgb, f.x);
            vec3 bottom = mix(imageLoad(fill_img, c).rgb, imageLoad(fill_img, d).rgb, f.x);
            return mix(top, bottom, f.y);
        }
        void main() {
            ivec2 p = ivec2(gl_GlobalInvocationID.xy);
            if (p.x >= image_size.x || p.y >= image_size.y) return;
            ivec2 core = ivec2(p.x, image_size.y - 1 - p.y);
            ivec2 local = core - subject_origin;
            if (local.x < 0 || local.y < 0 ||
                local.x >= subject_size.x || local.y >= subject_size.y) return;
            vec4 base = imageLoad(target_img, p);
            vec3 factor = clamp(fill_at(local), 0.0, 1.0);
            if (transparent) {
                float wash_a = 1.0 - min(factor.r, min(factor.g, factor.b));
                vec3 wash = clamp(vec3(1.0) - (vec3(1.0) - factor) / max(wash_a, 1e-6), 0.0, 1.0);
                float solid = clamp(base.a, 0.0, 1.0);
                float alpha = solid + (1.0 - solid) * wash_a;
                vec3 rgb = base.rgb * factor * solid + wash * ((1.0 - solid) * wash_a);
                base = vec4(rgb / (alpha > 1e-6 ? alpha : 1.0), alpha);
            } else {
                base.rgb *= factor;
            }
            imageStore(target_img, p, base);
        }
    """)
    return gpu.shader.create_from_info(info)


def _create_batch_shader(gpu):
    info = gpu.types.GPUShaderCreateInfo()
    info.local_group_size(8, 8, 1)
    for slot, kind, name in ((0, 'vec2', 'vertices'), (1, 'ivec2', 'stroke_ranges'),
                             (2, 'ivec4', 'bounds'), (3, 'float', 'opacities'),
                             (4, 'ivec2', 'tile_ranges'), (5, 'int', 'tile_strokes')):
        info.storage_buf(slot, kind, name + '[]', qualifiers={'READ'})
    info.image(0, 'R32F', 'FLOAT_2D', 'keep_img', qualifiers={'WRITE'})
    info.push_constant('IVEC2', 'image_size')
    info.push_constant('INT', 'tiles_x')
    info.push_constant('INT', 'tile_size')
    info.compute_source(_COVERAGE_SOURCE + r'''
        void main() {
            ivec2 p=ivec2(gl_GlobalInvocationID.xy);
            if (p.x>=image_size.x || p.y>=image_size.y) return;
            int tile=(p.y/tile_size)*tiles_x+p.x/tile_size;
            ivec2 range=tile_ranges[tile];
            float keep=1.0;
            for (int i=0;i<range.y;++i) {
                int stroke=tile_strokes[range.x+i];
                ivec4 b=bounds[stroke];
                if (p.x<b.x || p.y<b.y || p.x>=b.z || p.y>=b.w) continue;
                ivec2 vertices_range=stroke_ranges[stroke];
                float cover=row_coverage(p.x,image_size.y-1-p.y,
                                          uint(vertices_range.x),uint(vertices_range.y));
                keep*=1.0-cover*opacities[stroke];
            }
            imageStore(keep_img,p,vec4(keep));
        }
    ''')
    return gpu.shader.create_from_info(info)


def _create_coverage_composite_shader(gpu):
    info = gpu.types.GPUShaderCreateInfo()
    info.local_group_size(8, 8, 1)
    info.image(0, 'RGBA32F', 'FLOAT_2D', 'target_img', qualifiers={'READ', 'WRITE'})
    info.image(1, 'R32F', 'FLOAT_2D', 'keep_img', qualifiers={'READ'})
    info.push_constant('IVEC2', 'image_size')
    info.push_constant('BOOL', 'transparent')
    info.push_constant('VEC3', 'ink_color')
    info.compute_source(r'''void main() {
            ivec2 p=ivec2(gl_GlobalInvocationID.xy);
            if (p.x>=image_size.x || p.y>=image_size.y) return;
            float keep=imageLoad(keep_img,p).r;
            if (keep>=1.0) return;
            float alpha=1.0-keep;
            vec4 dst=imageLoad(target_img,p);
            if (transparent) {
                float a=alpha+dst.a*keep;
                vec3 premul=ink_color*alpha+dst.rgb*dst.a*keep;
                dst=vec4(a>1e-8?premul/a:vec3(0.0),a);
            } else {
                dst=vec4(mix(dst.rgb,ink_color,alpha),1.0);
            }
            imageStore(target_img,p,dst);
        }
    ''')
    return gpu.shader.create_from_info(info)


class GpuStrokePass:
    """Rasterize ``Layers.strokes`` in order; all other layer construction is shared."""

    def __init__(self, batch_threshold=64):
        self._shader = None
        self._linearize_shader = None
        self._fill_composite_shader = None
        self._batch_shader = None
        self.batch_threshold = batch_threshold
        self._coverage_composite = None
        self._paper_copy_shader = None
        self._paper_cache = OrderedDict()
        self._paper_cache_gpu_bytes = 0
        self._paper_cache_hit = False
        self._coverage_cache = OrderedDict()
        self._coverage_cache_gpu_bytes = 0
        self._coverage_cache_cpu_bytes = 0
        self._coverage_cache_hit = False
        self._coverage_frame_hits = 0
        self._coverage_frame_misses = 0
        self._coverage_cache_hits_total = 0
        self._coverage_cache_misses_total = 0

    def close(self):
        self._shader = None
        self._linearize_shader = None
        self._fill_composite_shader = None
        self._batch_shader = None
        self._coverage_composite = None
        self._paper_copy_shader = None
        self._paper_cache.clear()
        self._paper_cache_gpu_bytes = 0
        self._paper_cache_hit = False
        self._coverage_cache.clear()
        self._coverage_cache_gpu_bytes = 0
        self._coverage_cache_cpu_bytes = 0
        self._coverage_cache_hit = False
        gc.collect()

    def _paper_texture(self, gpu, sheet):
        key = id(sheet)
        cached = self._paper_cache.get(key)
        if cached is not None and cached[0] is sheet:
            self._paper_cache.move_to_end(key)
            self._paper_cache_hit = True
            return cached[1], 0

        height, width = sheet.shape[:2]
        rgba = np.empty((height, width, 4), dtype=np.float32)
        rgba[:, :, :3] = np.asarray(sheet, dtype=np.float32) / np.float32(255.0)
        rgba[:, :, 3] = 1.0
        initial = gpu.types.Buffer('FLOAT', [height, width, 4], rgba[::-1].reshape(-1))
        texture = gpu.types.GPUTexture((width, height), format='RGBA32F', data=initial)
        uploaded = int(rgba.nbytes)
        if uploaded <= _PAPER_CACHE_GPU_BYTES:
            while (self._paper_cache
                   and (len(self._paper_cache) >= _PAPER_CACHE_ENTRIES
                        or self._paper_cache_gpu_bytes + uploaded > _PAPER_CACHE_GPU_BYTES)):
                _old_key, (_old_sheet, _old_texture, old_bytes) = self._paper_cache.popitem(last=False)
                self._paper_cache_gpu_bytes -= old_bytes
            self._paper_cache[key] = (sheet, texture, uploaded)
            self._paper_cache_gpu_bytes += uploaded
        return texture, uploaded

    def _apply_coverage(self, gpu, texture, coverage_texture, transparent):
        if self._coverage_composite is None:
            self._coverage_composite = _create_coverage_composite_shader(gpu)
        shader = self._coverage_composite
        shader.bind()
        shader.image('target_img', texture)
        shader.image('keep_img', coverage_texture)
        shader.uniform_int('image_size', (texture.width, texture.height))
        shader.uniform_int('transparent', int(transparent))
        shader.uniform_float('ink_color', tuple(float(c)/255 for c in INK))
        gpu.compute.dispatch(shader, (texture.width+7)//8, (texture.height+7)//8, 1)

    def _batch(self, gpu, layers, texture):
        width, height = layers.width, layers.height
        semantic_key = getattr(layers, 'stroke_cache_key', None)
        cacheable = semantic_key is not None
        if cacheable:
            try:
                hash(semantic_key)
            except (TypeError, ValueError):
                cacheable = False
        digest = hashlib.blake2b(digest_size=32) if cacheable else None
        signature = []
        signature_bytes = 0
        if cacheable:
            digest.update(np.asarray((width, height), dtype=np.int64).tobytes())
            for stroke in layers.strokes:
                points = np.ascontiguousarray(np.asarray(stroke.outline, dtype=np.float32))
                opacity = np.asarray((np.clip(stroke.opacity, 0.0, 1.0),),
                                     dtype=np.float32).tobytes()
                metadata = (points.dtype.str, tuple(points.shape), len(opacity))
                digest.update(repr(metadata).encode('ascii'))
                if points.nbytes:
                    digest.update(memoryview(points).cast('B'))
                digest.update(opacity)
                points_bytes = points.tobytes(order='C')
                signature.append((metadata, points_bytes, opacity))
                signature_bytes += len(points_bytes) + len(opacity)
            cache_key = (semantic_key, width, height, digest.digest())
            cached = self._coverage_cache.get(cache_key)
            if cached is not None:
                coverage_texture, cached_signature, gpu_bytes, cpu_bytes = cached
                if cached_signature == tuple(signature):
                    self._coverage_cache.move_to_end(cache_key)
                    self._coverage_cache_hit = True
                    self._coverage_frame_hits += 1
                    self._coverage_cache_hits_total += 1
                    self._apply_coverage(gpu, texture, coverage_texture, layers.transparent)
                    return 1, 0
                # A digest collision can never produce a stale mask.
                self._coverage_cache.pop(cache_key)
                self._coverage_cache_gpu_bytes -= gpu_bytes
                self._coverage_cache_cpu_bytes -= cpu_bytes
        self._coverage_cache_hit = False
        self._coverage_frame_misses += int(cacheable)
        self._coverage_cache_misses_total += int(cacheable)
        vertices, bounds, ranges, opacities = [], [], [], []
        offset = 0
        for stroke in layers.strokes:
            points = np.asarray(stroke.outline, np.float32)
            if len(points) < 3 or stroke.opacity <= 0:
                continue
            x0, y0 = np.maximum(np.floor(points.min(axis=0)).astype(np.int64), 0)
            x1, y1 = np.minimum(np.ceil(points.max(axis=0)).astype(np.int64), (width, height))
            if x1 <= x0 or y1 <= y0:
                continue
            vertices.append(points)
            ranges.append((offset, len(points)))
            offset += len(points)
            bounds.append((x0, height-y1, x1, height-y0))
            opacities.append(np.clip(stroke.opacity, 0, 1))
        if not vertices:
            return 0, 0
        bounds = np.asarray(bounds, np.int32)
        tile_size = 32
        tiles_x, tiles_y = (width+tile_size-1)//tile_size, (height+tile_size-1)//tile_size
        lower = bounds[:, :2] // tile_size
        upper = (bounds[:, 2:]-1) // tile_size
        nx, ny = (upper-lower+1).T
        counts = nx.astype(np.int64)*ny
        ids = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
        local = np.arange(len(ids))-np.repeat(np.cumsum(counts)-counts, counts)
        tiles = (lower[ids, 1]+local//nx[ids])*tiles_x+lower[ids, 0]+local%nx[ids]
        order = np.argsort(tiles, kind='stable')
        counts = np.bincount(tiles, minlength=tiles_x*tiles_y)
        tile_ranges = np.column_stack((np.cumsum(counts)-counts, counts)).astype(np.int32)
        data = (np.concatenate(vertices), np.asarray(ranges, np.int32), bounds,
                np.asarray(opacities, np.float32), tile_ranges, np.asarray(ids[order], np.int32))
        if self._batch_shader is None:
            self._batch_shader = _create_batch_shader(gpu)
        shader = self._batch_shader
        shader.bind()
        resources = [gpu.types.GPUStorageBuf(np.ascontiguousarray(array)) for array in data]
        for name, resource in zip(('vertices', 'stroke_ranges', 'bounds', 'opacities', 'tile_ranges', 'tile_strokes'), resources):
            shader.storage_block(name, resource)
        coverage_texture = gpu.types.GPUTexture((width, height), format='R32F')
        shader.image('keep_img', coverage_texture)
        shader.uniform_int('image_size', (width, height))
        shader.uniform_int('tiles_x', tiles_x)
        shader.uniform_int('tile_size', tile_size)
        gpu.compute.dispatch(shader, (width+7)//8, (height+7)//8, 1)
        self._apply_coverage(gpu, texture, coverage_texture, layers.transparent)
        gpu_bytes = int(width * height * 4)
        cpu_bytes = int(signature_bytes)
        if (cacheable and gpu_bytes <= _COVERAGE_CACHE_GPU_BYTES
                and cpu_bytes <= _COVERAGE_CACHE_CPU_BYTES):
            self._coverage_cache[cache_key] = (
                coverage_texture, tuple(signature), gpu_bytes, cpu_bytes)
            self._coverage_cache_gpu_bytes += gpu_bytes
            self._coverage_cache_cpu_bytes += cpu_bytes
            while (len(self._coverage_cache) > _COVERAGE_CACHE_ENTRIES
                   or self._coverage_cache_gpu_bytes > _COVERAGE_CACHE_GPU_BYTES
                   or self._coverage_cache_cpu_bytes > _COVERAGE_CACHE_CPU_BYTES):
                _old_key, (_old_texture, _old_signature, old_gpu_bytes, old_cpu_bytes) = (
                    self._coverage_cache.popitem(last=False))
                self._coverage_cache_gpu_bytes -= old_gpu_bytes
                self._coverage_cache_cpu_bytes -= old_cpu_bytes
        return 2, sum(array.nbytes for array in data)

    def render(self, layers):
        import gpu

        started = time.perf_counter()
        ensure_context()
        self._coverage_cache_hit = False
        self._coverage_frame_hits = 0
        self._coverage_frame_misses = 0
        self._paper_cache_hit = False
        height, width = layers.height, layers.width
        fill_texture = getattr(layers, "gpu_fill_texture", None)
        paper_upload_bytes = 0
        base_initialization_upload_bytes = 0
        resident_paper_copy = not layers.transparent and fill_texture is not None
        if resident_paper_copy:
            paper_texture, paper_upload_bytes = self._paper_texture(gpu, layers.sheet)
            texture = gpu.types.GPUTexture((width, height), format='RGBA32F')
            if self._paper_copy_shader is None:
                self._paper_copy_shader = _create_paper_copy_shader(gpu)
            paper_shader = self._paper_copy_shader
            paper_shader.bind()
            paper_shader.uniform_sampler('paper_img', paper_texture)
            paper_shader.image('target_img', texture)
            paper_shader.uniform_int('image_size', (width, height))
            gpu.compute.dispatch(paper_shader, (width + 7) // 8, (height + 7) // 8, 1)
            paper_initialization_dispatches = 1
        else:
            if layers.transparent:
                base = np.zeros((height, width, 4), dtype=np.float32)
                ox, oy = layers.origin
                w, h = layers.size
                if fill_texture is None:
                    film = layers.film_rgba().astype(np.float32)
                    base[oy:oy + h, ox:ox + w] = film
                else:
                    base[oy:oy + h, ox:ox + w, :3] = layers.sheet[oy:oy + h, ox:ox + w] / 255.0
                    if layers.solid is not None:
                        base[oy:oy + h, ox:ox + w, 3] = layers.solid
            else:
                rgb = layers.coloured_sheet().astype(np.float32) / 255.0
                base = np.concatenate((rgb, np.ones((height, width, 1), dtype=np.float32)), axis=2)
            initial = gpu.types.Buffer("FLOAT", [height, width, 4], base[::-1].reshape(-1))
            texture = gpu.types.GPUTexture((width, height), format="RGBA32F", data=initial)
            base_initialization_upload_bytes = int(base.nbytes)
            paper_initialization_dispatches = 0
        if self._shader is None:
            self._shader = _create_shader(gpu)
        shader = self._shader
        upload_bytes = paper_upload_bytes + base_initialization_upload_bytes
        dispatches = paper_initialization_dispatches
        if fill_texture is not None:
            if self._fill_composite_shader is None:
                self._fill_composite_shader = _create_fill_composite_shader(gpu)
            self._fill_composite_shader.bind()
            self._fill_composite_shader.image("target_img", texture)
            self._fill_composite_shader.image("fill_img", fill_texture)
            self._fill_composite_shader.uniform_int("image_size", (width, height))
            self._fill_composite_shader.uniform_int(
                "fill_size", (fill_texture.width, fill_texture.height))
            self._fill_composite_shader.uniform_int("subject_origin", layers.origin)
            self._fill_composite_shader.uniform_int("subject_size", layers.size)
            self._fill_composite_shader.uniform_int("transparent", int(layers.transparent))
            gpu.compute.dispatch(self._fill_composite_shader,
                                 (width + 7) // 8, (height + 7) // 8, 1)
            dispatches += 1
        shader.bind()
        shader.image("target_img", texture)
        batched = len(layers.strokes) >= self.batch_threshold
        if batched:
            count, uploaded = self._batch(gpu, layers, texture)
            dispatches += count
            upload_bytes += uploaded
        for stroke in (() if batched else layers.strokes):
            outline = np.asarray(stroke.outline, dtype=np.float32)
            if len(outline) < 3 or stroke.opacity <= 0:
                continue
            x0 = max(0, int(np.floor(outline[:, 0].min())))
            y0 = max(0, int(np.floor(outline[:, 1].min())))
            x1 = min(width, int(np.ceil(outline[:, 0].max())))
            y1 = min(height, int(np.ceil(outline[:, 1].max())))
            bw, bh = x1 - x0, y1 - y0
            if bw <= 0 or bh <= 0:
                continue
            initial_vertices = np.ascontiguousarray(outline)
            storage = gpu.types.GPUStorageBuf(initial_vertices)
            shader.storage_block("vertices", storage)
            shader.uniform_int("vertex_count", len(outline))
            shader.uniform_int("bbox_min", (x0, height - y1))
            shader.uniform_int("bbox_size", (bw, bh))
            shader.uniform_int("image_size", (width, height))
            shader.uniform_float("opacity", float(max(0.0, min(1.0, stroke.opacity))))
            shader.uniform_int("transparent", int(layers.transparent))
            shader.uniform_float("ink_color", tuple(float(c) / 255.0 for c in INK))
            gpu.compute.dispatch(shader, (bw + 7) // 8, (bh + 7) // 8, 1)
            dispatches += 1
            upload_bytes += int(outline.nbytes)
            del storage, initial_vertices
        if self._linearize_shader is None:
            self._linearize_shader = _create_linearize_shader(gpu)
        shader_linear = self._linearize_shader
        shader_linear.bind()
        shader_linear.image("target_img", texture)
        shader_linear.uniform_int("image_size", (width, height))
        gpu.compute.dispatch(shader_linear, (width + 7) // 8, (height + 7) // 8, 1)
        dispatches += 1
        self.last_metrics = {
            "dispatches": dispatches,
            "upload_bytes": upload_bytes,
            "paper_copy_resident": resident_paper_copy,
            "paper_cache_hit": self._paper_cache_hit,
            "paper_cache_entries": len(self._paper_cache),
            "paper_cache_gpu_bytes": self._paper_cache_gpu_bytes,
            "paper_texture_upload_bytes": paper_upload_bytes,
            "base_initialization_upload_bytes": base_initialization_upload_bytes,
            "readback_bytes": 0,
            "total_ms": (time.perf_counter() - started) * 1000.0,
            "gpu_resident": True,
            "polygon_batch": batched,
            "coverage_cache_hit": self._coverage_cache_hit if batched else False,
            "coverage_cache_hits": self._coverage_frame_hits,
            "coverage_cache_misses": self._coverage_frame_misses,
            "coverage_cache_hits_total": self._coverage_cache_hits_total,
            "coverage_cache_misses_total": self._coverage_cache_misses_total,
            "coverage_cache_entries": len(self._coverage_cache),
            "coverage_cache_gpu_bytes": self._coverage_cache_gpu_bytes,
            "coverage_cache_cpu_bytes": self._coverage_cache_cpu_bytes,
            "scene_linear": True,
            "cpu_fallback": False,
        }
        return texture

    @staticmethod
    def read(texture, *, flip_y=True):
        """Synchronously materialize final texture for F12/CPU export only.

        By default the result is top-down for image consumers. Blender render
        passes use bottom-up rows, so callers publishing a pass can keep the
        texture's native row order and avoid a second full-frame flip copy.
        """
        raw = texture.read()
        pixels = np.frombuffer(raw, dtype=np.float32).reshape(
            texture.height, texture.width, 4)
        return pixels[::-1].copy() if flip_y else pixels.copy()
