"""Resolve surface IDs with the reference raster's coverage and tie rules."""
from __future__ import annotations

import time

import numpy as np

from ...core import visibility
from .context import ensure_context


_TILE_SIZE = 8
_MAX_TILE_REFERENCES = 1_000_000
_MAX_INPUT_FACES = 500_000
_LATER_WINS = 1 << 31


def _raster_tables(triangles, matrix, width, height, perspective):
    if len(triangles) > _MAX_INPUT_FACES:
        raise ValueError("exact ID face budget exceeded")
    (x, y, q, area), (x0, y0, x1, y1), live, source = visibility.depth_raster_inputs(
        triangles, matrix, width, height, perspective)
    faces = np.flatnonzero(live)
    side = np.maximum(x1[faces] - x0[faces], y1[faces] - y0[faces])
    buckets = np.searchsorted(visibility.DEPTH_BUCKET_SIDES, side)
    order = np.argsort(buckets, kind="stable")
    faces = faces[order]
    later_wins = buckets[order] < len(visibility.DEPTH_BUCKET_SIDES)
    bounds = np.column_stack((x0[faces], y0[faces], x1[faces], y1[faces])).astype(np.int32)

    tiles_x = (width + _TILE_SIZE - 1) // _TILE_SIZE
    tiles_y = (height + _TILE_SIZE - 1) // _TILE_SIZE
    tile_count = tiles_x * tiles_y
    tile_lo = bounds[:, :2] // _TILE_SIZE
    tile_span = (bounds[:, 2:] - 1) // _TILE_SIZE - tile_lo + 1
    repeats = tile_span[:, 0].astype(np.int64) * tile_span[:, 1]
    references = int(repeats.sum())
    if references > _MAX_TILE_REFERENCES:
        raise ValueError("exact ID tile reference budget exceeded")

    face_refs = np.repeat(np.arange(len(faces), dtype=np.int32), repeats)
    offsets_in_face = np.arange(references) - np.repeat(np.cumsum(repeats) - repeats, repeats)
    tile_dy, tile_dx = np.divmod(offsets_in_face, tile_span[face_refs, 0])
    tiles = (tile_lo[face_refs, 1] + tile_dy) * tiles_x + tile_lo[face_refs, 0] + tile_dx
    offsets = np.zeros(tile_count + 1, dtype=np.int32)
    np.cumsum(np.bincount(tiles, minlength=tile_count), out=offsets[1:])
    face_refs = face_refs[np.argsort(tiles, kind="stable")]

    projection = np.column_stack((x[faces], y[faces], q[faces], area[faces]))
    if not np.isfinite(projection).all():
        raise ValueError("nonfinite exact ID raster input")
    ids = (source[faces] + 1).astype(np.uint32)
    ids[later_wins] |= np.uint32(_LATER_WINS)
    tables = (offsets, face_refs, bounds, projection.view(np.uint32), ids)
    return tables, (tiles_x, tiles_y), len(faces), references


def _create_shader(gpu):
    info = gpu.types.GPUShaderCreateInfo()
    info.local_group_size(_TILE_SIZE, _TILE_SIZE)
    info.storage_buf(0, "int", "tile_offsets[]", qualifiers={"READ"})
    info.storage_buf(1, "int", "tile_faces[]", qualifiers={"READ"})
    info.storage_buf(2, "ivec4", "face_bounds[]", qualifiers={"READ"})
    info.storage_buf(3, "uint", "projection[]", qualifiers={"READ"})
    info.storage_buf(4, "uint", "face_ids[]", qualifiers={"READ"})
    info.image(0, "R32UI", "UINT_2D", "ids_out", qualifiers={"WRITE"})
    info.push_constant("IVEC2", "image_size")
    info.push_constant("INT", "tiles_x")
    info.compute_source(r"""
        double projected(int word) {
            return packDouble2x32(uvec2(projection[word], projection[word + 1]));
        }

        void main() {
            ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
            if (any(greaterThanEqual(pixel, image_size))) return;
            int tile = int(gl_WorkGroupID.y) * tiles_x + int(gl_WorkGroupID.x);
            double px = double(pixel.x) + 0.5lf;
            double py = double(pixel.y) + 0.5lf;
            double best = packDouble2x32(uvec2(0u, 0xfff00000u));
            uint result = 0u;
            for (int entry = tile_offsets[tile]; entry < tile_offsets[tile + 1]; ++entry) {
                int face = tile_faces[entry];
                ivec4 bounds = face_bounds[face];
                if (any(lessThan(pixel, bounds.xy)) || any(greaterThanEqual(pixel, bounds.zw))) {
                    continue;
                }
                int base = face * 20;
                double x0 = projected(base);
                double x1 = projected(base + 2);
                double x2 = projected(base + 4);
                double y0 = projected(base + 6);
                double y1 = projected(base + 8);
                double y2 = projected(base + 10);
                double area = projected(base + 18);
                precise double w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) / area;
                precise double w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) / area;
                precise double w2 = 1.0lf - w0 - w1;
                if (!(w0 >= -1e-6lf && w1 >= -1e-6lf && w2 >= -1e-6lf)) continue;
                precise double q = w0 * projected(base + 12) + w1 * projected(base + 14)
                                   + w2 * projected(base + 16);
                uint id = face_ids[face];
                if (q > best || (q == best && (id & 0x80000000u) != 0u)) {
                    best = q;
                    result = id & 0x7fffffffu;
                }
            }
            imageStore(ids_out, ivec2(pixel.x, image_size.y - 1 - pixel.y), uvec4(result));
        }
    """)
    return gpu.shader.create_from_info(info)


class GpuMaterialIdPass:
    """Use tiled FP64 compute for the exact per-pixel raster on eligible views."""

    def __init__(self):
        self.texture = None
        self._shader = None
        self.last_metrics = {}

    def close(self):
        self.texture = self._shader = None

    def rasterize(self, triangles, matrix, width, height, perspective):
        import gpu

        started = time.perf_counter()
        buffers = []
        try:
            ensure_context()
            if self._shader is None:
                self._shader = _create_shader(gpu)
            tables, groups, faces, references = _raster_tables(
                triangles, matrix, width, height, perspective)
            prepared = time.perf_counter()
            if (self.texture is None or self.texture.width != width
                    or self.texture.height != height):
                self.texture = gpu.types.GPUTexture((width, height), format="R32UI")
            shader = self._shader
            shader.bind()
            names = ("tile_offsets", "tile_faces", "face_bounds", "projection", "face_ids")
            upload_bytes = 0
            for name, data in zip(names, tables):
                if not data.size:
                    data = np.zeros(4, dtype=data.dtype)
                upload_bytes += data.nbytes
                buffer = gpu.types.GPUStorageBuf(data)
                buffers.append(buffer)
                shader.storage_block(name, buffer)
            shader.image("ids_out", self.texture)
            shader.uniform_int("image_size", (width, height))
            shader.uniform_int("tiles_x", groups[0])
            gpu.compute.dispatch(shader, *groups, 1)
        except (RuntimeError, ValueError, TypeError, MemoryError) as exc:
            self.last_metrics = {"fallback_reason": str(exc)}
            return False
        finally:
            buffers.clear()
        self.last_metrics = {
            "faces": faces, "tile_references": references,
            "upload_bytes": upload_bytes,
            "prepare_ms": (prepared - started) * 1000,
            "submit_ms": (time.perf_counter() - started) * 1000,
        }
        return True
