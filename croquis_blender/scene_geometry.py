# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Victor Crespo (3dvic.com · github.com/vicc3d)
"""Evaluated mesh capture and bounded, invalidation-aware geometry caching."""
from __future__ import annotations

import hashlib
import math
import weakref
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from .scene_materials import ImageColourCache, _image_avg

#: Faces meeting at more than this (degrees) make an edge a hand draws.
HARD_ANGLE = 30.0
#: Less than this, the faces are one flat surface.
FLAT_ANGLE = 0.5


@dataclass(frozen=True)
class _GeometryCacheEntry:
    """One owned payload and the metadata required to validate and evict it."""

    arrays: tuple[np.ndarray, ...]
    signature: bytes
    size: int
    token: int = 0


@dataclass(frozen=True)
class LocalMeshAsset:
    """Immutable local-space vertex/index payload shared by instances.

    ``key`` identifies the evaluated local mesh and its cutout-filtered
    triangle order. It deliberately excludes any object transform.
    """

    key: bytes
    vertices: np.ndarray
    triangles: np.ndarray

    def __post_init__(self):
        vertices = np.ascontiguousarray(self.vertices, dtype=np.float64)
        triangles = np.ascontiguousarray(self.triangles, dtype=np.int32)
        vertices.setflags(write=False)
        triangles.setflags(write=False)
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "triangles", triangles)


@dataclass(frozen=True)
class LocalMeshInstance:
    """One local-mesh placement in the flattened world-triangle ordering."""

    asset: LocalMeshAsset
    matrix: np.ndarray
    triangle_offset: int

    def __post_init__(self):
        matrix = np.array(self.matrix, dtype=np.float64, order="C", copy=True).reshape(4, 4)
        matrix.setflags(write=False)
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "triangle_offset", int(self.triangle_offset))


# ---- Geometry ------------------------------------------------------------

def _arr(coll, attr, n, width, dtype):
    out = np.empty(n * width, dtype=dtype)
    if n:
        coll.foreach_get(attr, out)
    return out.reshape(n, width) if width > 1 else out


def _geometry_content_signature(arrays):
    """Compact signature of ordered geometry buffers, including dtype/shape."""
    digest = hashlib.sha256()
    for source in arrays:
        array = np.ascontiguousarray(source)
        shape = tuple(array.shape)
        dtype = array.dtype.str
        digest.update(dtype.encode("ascii"))
        digest.update(repr(shape).encode("ascii"))
        if array.nbytes:
            digest.update(memoryview(array).cast("B"))
    return digest.digest()


def _instance_geometry_signature(core_signature, matrix, cutouts):
    """Combine one local-core signature with its exact instance inputs."""
    transform = np.asarray(matrix, dtype=np.float64)
    transform = np.ascontiguousarray(transform)
    cutout_signature = tuple(sorted(cutouts))
    digest = hashlib.sha256()
    digest.update(core_signature)
    digest.update(transform.dtype.str.encode("ascii"))
    digest.update(repr(tuple(transform.shape)).encode("ascii"))
    if transform.nbytes:
        digest.update(memoryview(transform).cast("B"))
    digest.update(repr(cutout_signature).encode("ascii"))
    return digest.digest()


def _signature_nbytes(signature):
    return len(signature)


def _arrays_exact_equal(left, right):
    return (len(left) == len(right)
            and all(a.dtype == b.dtype and a.shape == b.shape
                    and np.array_equal(a.view(np.uint8).reshape(-1),
                                       b.view(np.uint8).reshape(-1))
                    for a, b in zip(left, right)))


def _capture_mesh_core(mesh):
    """Owned local-space inputs shared by instances of the same evaluated mesh."""
    nv = len(mesh.vertices)
    co = _arr(mesh.vertices, "co", nv, 3, np.float32).astype(np.float64)
    mesh.calc_loop_triangles()
    nt = len(mesh.loop_triangles)
    tv = _arr(mesh.loop_triangles, "vertices", nt, 3, np.int32)
    tmat = _arr(mesh.loop_triangles, "material_index", nt, 1, np.int32)
    pmat = _arr(mesh.polygons, "material_index", len(mesh.polygons), 1, np.int32)
    tpoly = _arr(mesh.loop_triangles, "polygon_index", nt, 1, np.int32)
    ne, npoly, nl = len(mesh.edges), len(mesh.polygons), len(mesh.loops)
    ev = _arr(mesh.edges, "vertices", ne, 2, np.int32)
    loop_edge = _arr(mesh.loops, "edge_index", nl, 1, np.int32)
    total = _arr(mesh.polygons, "loop_total", npoly, 1, np.int32)
    pnorm = _arr(mesh.polygons, "normal", npoly, 3, np.float32).astype(np.float64)
    loop_poly = np.repeat(np.arange(npoly), total) if npoly else np.zeros(0, np.int64)
    order = np.argsort(loop_edge, kind="stable")
    le, lp = loop_edge[order], loop_poly[order]
    count = np.bincount(le, minlength=ne) if ne else np.zeros(0, np.int64)
    first = np.full(ne, -1, np.int64)
    second = np.full(ne, -1, np.int64)
    if len(le):
        starts = np.r_[0, np.cumsum(count)[:-1]]
        has1 = count >= 1
        first[has1] = lp[starts[has1]]
        has2 = count >= 2
        second[has2] = lp[starts[has2] + 1]
    sharp = np.zeros(ne, bool)
    attr = mesh.attributes.get("sharp_edge")
    if attr is not None and attr.domain == "EDGE" and ne:
        attr.data.foreach_get("value", sharp)
    values = (co, tv, tmat, tpoly, pmat, ev, pnorm, le, lp, count,
              first, second, sharp)
    read_calls = sum(int(n > 0) for n in
                     (nv, nt, nt, len(mesh.polygons), nt, ne, nl,
                      len(mesh.polygons), len(mesh.polygons)))
    if attr is not None and attr.domain == "EDGE" and ne:
        read_calls += 1
    # Never retain Blender-owned buffers or a temporary evaluated mesh.
    return (tuple(np.array(value, copy=True, order="C") for value in values),
            read_calls)


def _mesh_parts_from_core(core, matrix, cutouts=()):
    """Transform an owned local mesh core into the established world-space output."""
    (local_co, tv, tmat, tpoly, pmat, ev, local_normals, le, lp, count,
     first, second, sharp) = core
    ne = len(ev)
    m = np.array(matrix, dtype=np.float64).reshape(4, 4)
    L, t = m[:3, :3], m[:3, 3]
    co = local_co @ L.T + t
    gone = np.isin(pmat, list(cutouts)) if len(cutouts) else np.zeros(len(pmat), bool)
    if gone.any() and len(tv):
        keep_t = ~gone[tpoly]
        tv, tmat = tv[keep_t], tmat[keep_t]
    tris = co[tv] if len(tv) else np.zeros((0, 3, 3))
    pnorm = local_normals.copy()
    # Normals to world: by the inverse transpose.
    try:
        N = np.linalg.inv(L).T
    except np.linalg.LinAlgError:
        N = L
    pnorm = pnorm @ N.T
    pnorm /= np.maximum(np.linalg.norm(pnorm, axis=1), 1e-12)[:, None]
    cos_hard = math.cos(math.radians(HARD_ANGLE))
    cos_flat = math.cos(math.radians(FLAT_ANGLE))
    dot = np.ones(ne)
    two = count == 2
    dot[two] = np.einsum("ij,ij->i", pnorm[first[two]], pnorm[second[two]])
    hard_e = (count != 2) | sharp | (dot < cos_hard)
    soft_e = ~hard_e & (dot < cos_flat)
    if gone.any():
        # An edge of a picture's sheet only: not drawn.
        kept = np.bincount(le, weights=(~gone[lp]).astype(np.float64),
                           minlength=ne) if len(le) else np.zeros(ne)
        only_gone = (count > 0) & (kept == 0)
        hard_e &= ~only_gone
        soft_e &= ~only_gone
    seg = co[ev] if ne else np.zeros((0, 2, 3))
    soft_n = np.stack([pnorm[first[soft_e]], pnorm[second[soft_e]]], axis=1) \
        if soft_e.any() else np.zeros((0, 2, 3))
    return tris, tmat, seg[hard_e], seg[soft_e], soft_n


def mesh_parts(mesh, matrix, cutouts=()):
    """One mesh in world space: ``(tris, tri_mat, hard, soft, soft_n)``."""
    core, _reads = _capture_mesh_core(mesh)
    return _mesh_parts_from_core(core, matrix, cutouts)


_geometry_caches = weakref.WeakSet()
_cache_hooks = []


def _install_cache_hooks():
    if _cache_hooks:
        return
    try:
        import bpy
        from bpy.app.handlers import persistent
    except ImportError:
        return

    @persistent
    def changed(_scene, depsgraph):
        # Consume updates when they are delivered. Asking for them after a
        # later evaluated_depsgraph_get() can return an already-cleared list.
        updates = tuple(depsgraph.updates)
        for cache in list(_geometry_caches):
            cache.invalidate_updates(updates)

    @persistent
    def reset(*_args):
        for cache in list(_geometry_caches):
            cache.clear()
            cache.invalidations += 1
        _image_avg.clear()

    for handlers, callback in ((bpy.app.handlers.depsgraph_update_post, changed),
                               (bpy.app.handlers.load_pre, reset),
                               (bpy.app.handlers.undo_post, reset),
                               (bpy.app.handlers.redo_post, reset)):
        handlers.append(callback)
        _cache_hooks.append((handlers, callback))


def register():
    _install_cache_hooks()


def unregister():
    for cache in list(_geometry_caches):
        cache.clear()
    for handlers, callback in _cache_hooks:
        if callback in handlers:
            handlers.remove(callback)
    _cache_hooks.clear()
    _image_avg.clear()


class GeometryCache:
    """Bounded cache for unchanged evaluated mesh/instance geometry.

    Blender IDs are used only as transient lookup keys; cache values are
    owned NumPy arrays. Camera and material color changes do not invalidate
    this data. Depsgraph object/mesh updates do. Owned local-space extraction
    is shared across instances of one evaluated mesh; world-space outputs
    keep their existing contract. Both cache layers share one byte budget and
    one LRU eviction order.
    """

    def __init__(self, max_bytes=512 * 1024 * 1024):
        self.max_bytes = max(1, int(max_bytes))
        self._world_bytes = 0
        self._world_entries = OrderedDict()
        self._core_entries = OrderedDict()
        self._eviction_order = OrderedDict()
        self._candidate_world = set()
        self._candidate_cores = set()
        self._candidate_object_cores = {}
        self._object_cores = {}
        self._core_objects = {}
        self._core_bytes = 0
        self._token_counter = 0
        self.last_token = 0
        self.hits = 0
        self.misses = 0
        self.core_hits = 0
        self.core_misses = 0
        self.core_foreach_get_calls = 0
        self.core_signature_computations = 0
        self.core_revalidations = 0
        self.last_geometry_signature = None
        self.invalidations = 0
        self.image_colours = ImageColourCache()
        _geometry_caches.add(self)
        _install_cache_hooks()

    @staticmethod
    def _ptr(value):
        try:
            return int(value.as_pointer())
        except (AttributeError, ReferenceError):
            return id(value)

    def _remove_world(self, key):
        entry = self._world_entries.pop(key, None)
        self._eviction_order.pop(("world", key), None)
        self._candidate_world.discard(key)
        if entry is not None:
            self._world_bytes -= entry.size

    def _remove_core(self, key):
        entry = self._core_entries.pop(key, None)
        self._eviction_order.pop(("core", key), None)
        if entry is not None:
            self._core_bytes -= entry.size
        self._candidate_cores.discard(key)
        for object_id in self._core_objects.pop(key, ()):
            object_cores = self._object_cores.get(object_id)
            if object_cores is not None:
                object_cores.discard(key)
                if not object_cores:
                    self._object_cores.pop(object_id, None)
            candidate_cores = self._candidate_object_cores.get(object_id)
            if candidate_cores is not None:
                candidate_cores.discard(key)
                if not candidate_cores:
                    self._candidate_object_cores.pop(object_id, None)

    def _remember_object_core(self, object_id, core_key):
        if core_key not in self._core_entries:
            return
        self._object_cores.setdefault(object_id, set()).add(core_key)
        self._core_objects.setdefault(core_key, set()).add(object_id)

    def _track(self, kind, key):
        token = (kind, key)
        self._eviction_order[token] = None
        self._eviction_order.move_to_end(token)
        while (self._world_bytes + self._core_bytes > self.max_bytes
               and self._eviction_order):
            (old_kind, old_key), _ = self._eviction_order.popitem(last=False)
            if old_kind == "world":
                self._remove_world(old_key)
            else:
                self._remove_core(old_key)

    def _store_core(self, key, core, signature):
        size = sum(array.nbytes for array in core) + _signature_nbytes(signature)
        if size > self.max_bytes:
            return False
        self._core_entries[key] = _GeometryCacheEntry(core, signature, size)
        self._core_bytes += size
        self._track("core", key)
        return key in self._core_entries

    def _clear_candidates(self, core_key):
        self._candidate_cores.discard(core_key)
        self._candidate_world = {
            key for key in self._candidate_world
            if (key[1], key[2]) != core_key
        }
        for object_id, candidate_cores in list(self._candidate_object_cores.items()):
            candidate_cores.discard(core_key)
            if not candidate_cores:
                self._candidate_object_cores.pop(object_id, None)

    def _discard_worlds_for_core(self, core_key):
        for key in list(self._world_entries):
            if (key[1], key[2]) == core_key:
                self._remove_world(key)

    def _capture_or_validate_core(self, core_key, mesh, *, candidate=False):
        """Capture current local data; reuse cached core only after exact validation."""
        cached = self._core_entries.get(core_key)
        cached_core = cached.arrays if cached is not None else None
        cached_signature = cached.signature if cached is not None else None
        fresh_core, reads = _capture_mesh_core(mesh)
        self.core_foreach_get_calls += reads
        self.core_revalidations += int(cached_core is not None or candidate)
        unchanged = (cached_core is not None
                     and _arrays_exact_equal(cached_core, fresh_core))
        if unchanged:
            self._clear_candidates(core_key)
            self._eviction_order.move_to_end(("core", core_key))
            return cached_core, cached_signature

        # Exact comparison is the correctness check. Hashing is only needed
        # for changed data that will be stored under a new content identity.
        fresh_signature = _geometry_content_signature(fresh_core)
        self.core_signature_computations += 1

        # A missing old core cannot be proven equal from a digest alone, so
        # fail closed and rebuild any candidate world-space outputs.
        if cached_core is not None or candidate:
            self._discard_worlds_for_core(core_key)
            if cached_core is not None:
                self._remove_core(core_key)
            self._clear_candidates(core_key)
        self.core_misses += 1
        self._store_core(core_key, fresh_core, fresh_signature)
        return fresh_core, fresh_signature

    def local_asset(self, obj, mesh, cutouts=()):
        """Return an already-captured local asset without reading Blender data.

        The returned asset shares the cached vertex array. Its triangle index
        array is filtered in the same order as the world-space capture when
        cutouts are present. A cache miss returns ``None``; callers must not
        treat this accessor as permission to capture or validate a mesh.
        """
        original = getattr(obj, "original", obj)
        mesh_data = getattr(obj, "data", None)
        data_id = self._ptr(getattr(mesh_data, "original", mesh_data)) if mesh_data else 0
        mesh_id = self._ptr(mesh)
        core_key = (data_id, mesh_id)
        cached = self._core_entries.get(core_key)
        if cached is None:
            return None
        core = cached.arrays
        local_co, triangle_vertices, _triangle_materials, triangle_polygons, \
            polygon_materials = core[:5]
        cutout_key = tuple(sorted(int(slot) for slot in cutouts))
        if cutout_key:
            hidden = np.isin(polygon_materials, cutout_key)
            if hidden.any() and len(triangle_vertices):
                triangle_vertices = triangle_vertices[~hidden[triangle_polygons]]
        key_digest = hashlib.sha256()
        key_digest.update(cached.signature)
        key_digest.update(repr(cutout_key).encode("ascii"))
        # Retaining object-to-core bookkeeping is important if Blender later
        # reports an object-level evaluated geometry update.
        self._remember_object_core(self._ptr(original), core_key)
        return LocalMeshAsset(key_digest.digest(), local_co, triangle_vertices)

    def invalidate_updates(self, updates):
        updates = tuple(updates)
        changed_objects = set()
        changed_meshes = set()
        flush = False
        material_refresh = False
        shading_meshes = set()
        geometry_meshes = set()
        for update in updates:
            item = getattr(update, "id", None)
            if item is None:
                continue
            kind = getattr(getattr(item, "bl_rna", None), "identifier", "")
            if kind in {"Material", "ShaderNodeTree"}:
                material_refresh = True
            elif kind == "Mesh":
                mesh_id = self._ptr(getattr(item, "original", item))
                if getattr(update, "is_updated_geometry", False):
                    geometry_meshes.add(mesh_id)
                elif getattr(update, "is_updated_shading", False):
                    shading_meshes.add(mesh_id)
        # Blender 5.3 reports material-node edits as geometry updates on
        # evaluated objects that use the material. When the corresponding
        # mesh update is shading-only, its vertices/topology did not change;
        # retaining the exact geometry cache avoids rereading and hashing every
        # vertex/edge/face on a material edit. A real mesh geometry update in
        # the same batch disables this shortcut (for example sharp-edge edits).
        skip_material_shading_refresh = bool(
            material_refresh and shading_meshes and not geometry_meshes)
        known_non_geometry = {"Camera", "Light", "Material", "Image", "Scene",
                              "Collection", "World", "Texture", "ShaderNodeTree",
                              "CompositorNodeTree"}
        for update in updates:
            item = getattr(update, "id", None)
            if item is None:
                flush = True
                continue
            kind = getattr(getattr(item, "bl_rna", None), "identifier", "")
            if kind == 'Image':
                self.image_colours.clear()
            if kind not in {"Object", "Mesh"} | known_non_geometry:
                flush = True
                continue
            if kind in known_non_geometry:
                continue
            # A pure object transform is already represented in the key,
            # including nonuniform/negative scale. Mesh updates remain
            # conservative: material indices and sharp-edge flags are arrays
            # captured here too, even if Blender categorizes them as shading.
            if (kind == 'Object' and getattr(update, 'is_updated_transform', False)
                    and not getattr(update, 'is_updated_geometry', True)
                    and not getattr(update, 'is_updated_shading', True)):
                continue
            original_id = self._ptr(getattr(item, "original", item))
            if kind == 'Object':
                if (skip_material_shading_refresh
                        and not getattr(update, 'is_updated_transform', False)
                        and getattr(update, 'is_updated_shading', False)):
                    data = getattr(getattr(item, "original", item), "data", None)
                    data_id = self._ptr(getattr(data, "original", data)) if data else 0
                    if data_id in shading_meshes:
                        continue
                changed_objects.add(original_id)
            else:
                if (kind == 'Mesh' and skip_material_shading_refresh
                        and original_id in shading_meshes):
                    continue
                changed_meshes.add(original_id)
        if flush:
            self.clear()
            self.invalidations += 1
            return
        if changed_objects or changed_meshes:
            for key in list(self._world_entries):
                if (key[0] in changed_objects or key[1] in changed_meshes
                        or key[2] in changed_meshes):
                    self._candidate_world.add(key)
                    self.invalidations += 1
            for key in list(self._core_entries):
                if key[0] in changed_meshes or key[1] in changed_meshes:
                    self._candidate_cores.add(key)
                    self.invalidations += 1
            for object_id in changed_objects:
                candidate_cores = self._object_cores.get(object_id)
                if candidate_cores:
                    self._candidate_object_cores.setdefault(object_id, set()).update(
                        candidate_cores)

    def geometry(self, obj, mesh, matrix, cutouts=(), *, reusable_core=False):
        original = getattr(obj, "original", obj)
        mesh_data = getattr(obj, "data", None)
        object_id = self._ptr(original)
        data_id = self._ptr(getattr(mesh_data, "original", mesh_data)) if mesh_data else 0
        mesh_id = self._ptr(mesh)
        transform = tuple(float(x) for row in matrix for x in row)
        key = (object_id, data_id, mesh_id, transform, tuple(sorted(cutouts)))
        cached = self._world_entries.get(key)
        core_key = (data_id, mesh_id)
        if reusable_core:
            self._remember_object_core(object_id, core_key)
        object_core_candidates = self._candidate_object_cores.get(object_id, ())
        core_candidate = (core_key in self._candidate_cores
                          or core_key in object_core_candidates)
        needs_validation = (key in self._candidate_world
                            or (reusable_core and core_candidate))
        if cached is not None and not needs_validation:
            self.hits += 1
            self.last_token = cached.token
            self.last_geometry_signature = cached.signature
            self._eviction_order.move_to_end(("world", key))
            return cached.arrays

        if reusable_core:
            cached_core = self._core_entries.get(core_key)
            core = cached_core.arrays if cached_core is not None else None
            core_signature = cached_core.signature if cached_core is not None else None
            if needs_validation:
                core, core_signature = self._capture_or_validate_core(
                    core_key, mesh, candidate=True)
                cached = self._world_entries.get(key)
                if cached is not None:
                    self.hits += 1
                    self.last_token = cached.token
                    self.last_geometry_signature = cached.signature
                    self._eviction_order.move_to_end(("world", key))
                    return cached.arrays
            elif core is None:
                core, core_signature = self._capture_or_validate_core(core_key, mesh)
            else:
                self.core_hits += 1
                self._eviction_order.move_to_end(("core", core_key))
            result = _mesh_parts_from_core(core, matrix, cutouts)
            self.last_geometry_signature = _instance_geometry_signature(
                core_signature, matrix, cutouts)
        else:
            if cached is not None and needs_validation:
                refreshed = mesh_parts(mesh, matrix, cutouts)
                refreshed_signature = _geometry_content_signature(refreshed)
                if (refreshed_signature == cached.signature
                        and _arrays_exact_equal(cached.arrays, refreshed)):
                    self._candidate_world.discard(key)
                    self.hits += 1
                    self.last_token = cached.token
                    self.last_geometry_signature = cached.signature
                    self._eviction_order.move_to_end(("world", key))
                    return cached.arrays
                self._remove_world(key)
                result = refreshed
                self.last_geometry_signature = refreshed_signature
            else:
                result = mesh_parts(mesh, matrix, cutouts)
                self.last_geometry_signature = _geometry_content_signature(result)

        self.misses += 1
        self._token_counter += 1
        self.last_token = self._token_counter
        # Own the arrays so a temporary evaluated mesh can be released safely.
        result = tuple(np.array(a, copy=True, order="C") for a in result)
        size = sum(a.nbytes for a in result) + _signature_nbytes(
            self.last_geometry_signature)
        if reusable_core:
            self._remember_object_core(object_id, core_key)
        if size > self.max_bytes:
            return result
        self._world_entries[key] = _GeometryCacheEntry(
            result, self.last_geometry_signature, size, self.last_token)
        self._world_bytes += size
        self._track("world", key)
        return result

    def clear(self):
        self._world_entries.clear()
        self._core_entries.clear()
        self._eviction_order.clear()
        self._candidate_world.clear()
        self._candidate_cores.clear()
        self._candidate_object_cores.clear()
        self._object_cores.clear()
        self._core_objects.clear()
        self._world_bytes = self._core_bytes = 0
        self.image_colours.clear()
        self.hits = self.misses = self.core_hits = self.core_misses = 0
        self.core_foreach_get_calls = 0
        self.core_signature_computations = 0
        self.core_revalidations = 0
        self.last_geometry_signature = None


