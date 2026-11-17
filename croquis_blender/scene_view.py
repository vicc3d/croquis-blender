# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Victor Crespo (3dvic.com · github.com/vicc3d)
"""A Blender scene, read the way Croquis draws.

Croquis draws from a few things only: the camera (its two matrices, where
it stands and looks), the model's triangles with each one's colour, the
edges to draw (hard ones always, soft ones where the surface turns away),
and the sun. :class:`BlenderView` gathers them from the scene once, on the
main thread, with NumPy over each mesh's arrays, and the drawing runs on
what it gathered.

Which edges: an edge between two faces is drawn when they meet at a real
angle (more than :data:`HARD_ANGLE`), when it is marked sharp, at the
border of a surface, or loose; between faces that turn a little (a
cylinder's sides) it is soft, drawn where it is the silhouette; between
flat neighbours (a triangulated face) it is not drawn at all.
"""
from __future__ import annotations

import hashlib

import numpy as np
from .rendering.contracts import SceneSnapshot, SnapshotMeshInstance

# Re-export the capture and cache API for existing users of scene_view.
from .scene_geometry import (
    FLAT_ANGLE, HARD_ANGLE, GeometryCache, LocalMeshAsset, LocalMeshInstance,
    _arr, _arrays_exact_equal,
    _cache_hooks, _capture_mesh_core, _geometry_caches,
    _geometry_content_signature, _install_cache_hooks,
    _instance_geometry_signature, _mesh_parts_from_core, _signature_nbytes,
    mesh_parts, register, unregister,
)
from .scene_materials import (
    DEFAULT_FACE_COLOR, ImageColourCache, _alpha_from_image, _image_avg,
    _image_colour, _to_srgb, material_colour,
)


class _V:
    """What Croquis asks of a point or a direction: x(), y(), z()."""

    __slots__ = ("v",)

    def __init__(self, v) -> None:
        self.v = (float(v[0]), float(v[1]), float(v[2]))

    def x(self) -> float:
        return self.v[0]

    def y(self) -> float:
        return self.v[1]

    def z(self) -> float:
        return self.v[2]


class _M:
    """A 4×4 matrix as Croquis multiplies and reads it (``data()`` in
    columns, as Qt gives it)."""

    def __init__(self, m) -> None:
        self.m = np.array(m, dtype=np.float64).reshape(4, 4)

    def __mul__(self, other: "_M") -> "_M":
        return _M(self.m @ other.m)

    def data(self) -> list:
        return list(self.m.T.reshape(-1))


class Camera:
    """A camera Croquis can draw from: the projection (OpenGL's, which is
    Blender's too) and the view, where it stands, where it looks, which
    way is up, and the width over the height of the picture."""

    def __init__(self, projection, view, perspective: bool, aspect: float) -> None:
        self._p = _M(projection)
        self._v = _M(view)
        self.perspective = perspective
        self.aspect = aspect
        inv = np.linalg.inv(self._v.m)
        self._eye = inv[:3, 3]
        self._fwd = -inv[:3, 2] / max(np.linalg.norm(inv[:3, 2]), 1e-12)
        self._up = inv[:3, 1] / max(np.linalg.norm(inv[:3, 1]), 1e-12)
        self.target = _V(self._eye + self._fwd * 10.0)

    def projection_matrix(self) -> _M:
        return self._p

    def view_matrix(self) -> _M:
        return self._v

    def eye(self) -> _V:
        return _V(self._eye)

    def forward(self) -> _V:
        return _V(self._fwd)

    def up_vector(self) -> _V:
        return _V(self._up)

    def aim_at(self, points: np.ndarray) -> None:
        """The target at the depth of ``points`` (the model): where the
        strokes' directions are measured."""
        if not len(points):
            return
        d = float(np.median((points - self._eye) @ self._fwd))
        self.target = _V(self._eye + self._fwd * max(d, 1e-3))


def _world_fallback_instance(triangles, triangle_offset):
    """Represent one ineligible evaluated object without flattening peers.

    The evaluated world-space triangles become a private asset with an
    identity transform. Eligible neighbors continue to use their shared local
    mesh assets and original transforms.
    """
    triangles = np.ascontiguousarray(triangles, dtype=np.float64).reshape(-1, 3, 3)
    if not len(triangles):
        return None
    vertices = triangles.reshape(-1, 3)
    indices = np.arange(len(vertices), dtype=np.int32).reshape(-1, 3)
    signature = _geometry_content_signature((triangles,))
    key = hashlib.sha256(b"croquis-world-fallback-v1" + signature).digest()
    asset = LocalMeshAsset(key, vertices, indices)
    return LocalMeshInstance(asset, np.eye(4, dtype=np.float64), triangle_offset)


def camera_from_object(cam_obj, depsgraph, scene) -> Camera:
    """The scene's camera, at the render's size and pixel shape."""
    r = scene.render
    x = max(1, int(r.resolution_x * r.resolution_percentage / 100))
    y = max(1, int(r.resolution_y * r.resolution_percentage / 100))
    proj = cam_obj.calc_matrix_camera(depsgraph, x=x, y=y,
                                      scale_x=r.pixel_aspect_x,
                                      scale_y=r.pixel_aspect_y)
    view = cam_obj.matrix_world.inverted()
    return Camera(proj, view, cam_obj.data.type != "ORTHO",
                  (x * r.pixel_aspect_x) / (y * r.pixel_aspect_y))


def camera_from_view(region, rv3d) -> Camera:
    """What a 3D viewport shows, at its own shape."""
    return Camera(rv3d.window_matrix, rv3d.view_matrix, rv3d.is_perspective,
                  region.width / max(1, region.height))


#: Constraints that keep an object turned toward its target.
_FACING = {"TRACK_TO", "LOCKED_TRACK", "DAMPED_TRACK"}


def see_through(obj) -> bool:
    """A figure that keeps facing the camera, such as a person or a tree on
    a card turned to the view by a tracking constraint. A sketcher leaves
    those out, so the drawing leaves the whole object out."""
    own = getattr(obj, "original", obj)
    for con in getattr(own, "constraints", ()):
        target = getattr(con, "target", None)
        if (con.type in _FACING and not con.mute and target is not None
                and target.type == "CAMERA"):
            return True
    return False


#: A material on more faces than this is not a picture on a sheet.
CUTOUT_FACES = 16


def cutout_slots(obj, mesh) -> set:
    """The material slots that are pictures on a sheet (a figure, a tree
    on a plane): their transparency from an image, on a few faces in one
    plane. Drawn, such a sheet would be a solid black rectangle, so its
    figure is left out, as a sketcher leaves it out."""
    mats = [ms.material for ms in obj.material_slots] or list(mesh.materials)
    candidates = [i for i, material in enumerate(mats) if _alpha_from_image(material)]
    if not candidates:
        return set()
    out = set()
    np_ = len(mesh.polygons)
    if not np_:
        return out
    pmat = _arr(mesh.polygons, "material_index", np_, 1, np.int32)
    normals = None
    for i in candidates:
        sel = np.nonzero(pmat == i)[0]
        if not len(sel) or len(sel) > CUTOUT_FACES:
            continue
        if normals is None:
            normals = _arr(mesh.polygons, "normal", np_, 3, np.float32)
        n = normals[sel]
        if np.all(np.abs(n @ n[0]) > 0.999):
            out.add(i)
    return out


class BlenderView:
    """The scene as Croquis's drawing reads a viewport: ``camera``,
    ``scene`` (with the sun), ``hlr_geometry()`` and ``croquis_colours``."""

    DEFAULT_FACE_COLOR = DEFAULT_FACE_COLOR

    def __init__(self, context, depsgraph, camera: Camera, cache=None) -> None:
        from .core import palette as pal
        self.camera = camera
        self.scene = _Sun(context.scene)
        # Cache lifetime is owned by the caller/session. A one-off drawing
        # gets a private cache so Blender ID reuse across load/undo cannot
        # return stale geometry. Interactive engine sessions can inject one.
        self.cache = cache if cache is not None else GeometryCache()
        self.cache.invalidate_updates(getattr(depsgraph, "updates", ()))
        tris, hard, soft, soft_n, marker, tone = [], [], [], [], [], []
        image_cache = self.cache.image_colours
        image_cache.begin_capture()
        geometry_signatures = []
        material_keys = []
        gpu_local_instances = []
        gpu_local_complete = True
        triangle_offset = 0
        cache: dict = {}

        def colour_of(rgb):
            if rgb not in cache:
                cache[rgb] = (pal.nearest_marker(rgb), pal._lightness(rgb))
            return cache[rgb]

        for inst in depsgraph.object_instances:
            obj = inst.object
            if obj.type not in {"MESH", "CURVE", "SURFACE", "META", "FONT"}:
                continue
            is_mesh = obj.type == "MESH"
            # Each evaluated mesh entry has its own final instance matrix.
            # A mesh that is itself an instancer can emit geometry that is not
            # represented by that one local mesh, so keep that case on the
            # authoritative world-space path.
            supported_instance = (is_mesh
                                  and not bool(getattr(obj, "is_instancer", False)))
            try:
                mesh = obj.data if obj.type == "MESH" else obj.to_mesh()
            except RuntimeError:
                gpu_local_complete = False
                continue
            if mesh is None:
                gpu_local_complete = False
                continue
            if see_through(obj):
                if obj.type != "MESH":
                    obj.to_mesh_clear()
                continue
            try:
                cutouts = cutout_slots(obj, mesh)
                t, tm, h, s, sn = self.cache.geometry(
                    obj, mesh, inst.matrix_world, cutouts,
                    reusable_core=is_mesh)
                geometry_signatures.append(self.cache.last_geometry_signature)
                if supported_instance:
                    asset = self.cache.local_asset(obj, mesh, cutouts)
                    if asset is not None and len(asset.triangles) == len(t):
                        gpu_local_instances.append(LocalMeshInstance(
                            asset, inst.matrix_world, triangle_offset))
                    else:
                        fallback = _world_fallback_instance(t, triangle_offset)
                        if fallback is not None:
                            gpu_local_instances.append(fallback)
                        elif len(t):
                            gpu_local_complete = False
                elif len(t):
                    fallback = _world_fallback_instance(t, triangle_offset)
                    if fallback is None:
                        gpu_local_complete = False
                    else:
                        gpu_local_instances.append(fallback)
                slots = [ms.material for ms in obj.material_slots] or list(mesh.materials)
                cols = [material_colour(mt, image_cache) for mt in slots] or [None]
                per = np.array([colour_of(tuple(round(v, 3) for v in (c or DEFAULT_FACE_COLOR)))
                                for c in cols], dtype=np.float64)
                material_keys.append(tuple(per.reshape(-1)))
                idx = np.clip(tm, 0, len(per) - 1)
                tris.append(t)
                marker.append(per[idx, 0].astype(np.int64))
                tone.append(per[idx, 1])
                hard.append(h)
                soft.append(s)
                soft_n.append(sn)
                triangle_offset += len(t)
            finally:
                if obj.type != "MESH":
                    obj.to_mesh_clear()
        cat = lambda xs, shape: (xs[0] if len(xs) == 1 else np.concatenate(xs)) if xs else np.zeros(shape)  # noqa: E731
        self._tris = cat(tris, (0, 3, 3))
        self.material_key = tuple(material_keys)
        self._geom = (self._tris, cat(hard, (0, 2, 3)), cat(soft, (0, 2, 3)),
                      cat(soft_n, (0, 2, 3)))
        self.geometry_key = (self.cache, tuple(geometry_signatures))
        self.gpu_local_instances = tuple(gpu_local_instances)
        self.gpu_local_complete = bool(gpu_local_complete)
        self.croquis_colours = (self._tris, cat(marker, (0,)).astype(np.int64),
                                cat(tone, (0,)))
        # Deduplicate immutable local payloads for the renderer-neutral scene
        # contract. Instance offsets remain aligned with the world-space
        # triangle ordering retained above for CPU consumers.
        local_assets = []
        asset_indices = {}
        snapshot_instances = []
        for instance in self.gpu_local_instances:
            asset_index = asset_indices.get(instance.asset.key)
            if asset_index is None:
                asset_index = len(local_assets)
                asset_indices[instance.asset.key] = asset_index
                local_assets.append(instance.asset)
            snapshot_instances.append(SnapshotMeshInstance(
                asset_index=asset_index,
                matrix=instance.matrix,
                triangle_offset=instance.triangle_offset,
                triangle_count=len(instance.asset.triangles),
            ))
        self.snapshot = SceneSnapshot.from_owned_arrays(
            triangles=self._tris,
            hard_edges=self._geom[1],
            soft_edges=self._geom[2],
            soft_normals=self._geom[3],
            marker_colour=self.croquis_colours[1],
            tone=self.croquis_colours[2],
            # Stable content token from compact capture signatures and material
            # keys; avoid hashing world-sized arrays or Python's randomized hash.
            revision=hashlib.sha256(repr((tuple(geometry_signatures),
                                          tuple(material_keys))).encode("utf-8")).digest(),
            local_assets=tuple(local_assets),
            instances=tuple(snapshot_instances),
            local_geometry_complete=self.gpu_local_complete,
        )
        camera.aim_at(self._tris.reshape(-1, 3)[::7])

    def hlr_geometry(self):
        return self._geom

    def __len__(self) -> int:
        return len(self._tris)


class _Sun:
    """The scene, as far as Croquis asks: where its sun is."""

    def __init__(self, scene) -> None:
        self._scene = scene

    def croquis_sun(self):
        """Toward the first visible Sun lamp, or ``None`` (then the classic
        light)."""
        for obj in self._scene.objects:
            if obj.type == "LIGHT" and obj.data.type == "SUN" and obj.visible_get():
                z = np.array(obj.matrix_world.to_3x3().col[2], dtype=np.float64)
                n = np.linalg.norm(z)
                if n > 1e-9:
                    return tuple(z / n)
        return None
