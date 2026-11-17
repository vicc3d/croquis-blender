"""Geometry-dependent preparation shared by successive GPU frames.

The oriented plane IDs must keep NumPy's lexicographic ordering: those IDs
also seed the marker texture. Cache the two possible orientations, then rank
only the keys present in the current view instead of sorting every triangle.
"""
from __future__ import annotations

import numpy as np
from collections import OrderedDict

from ..core import marker, shadow
from .plane_keys import unique_rows_int64


class FrameFields:
    """Bounded, deterministic paper/noise cache owned by one render session."""

    def __init__(self, max_bytes=128 * 1024 * 1024):
        self.max_bytes = max_bytes
        self._items = OrderedDict()
        self._bytes = 0

    def clear(self):
        self._items.clear()
        self._bytes = 0

    def _get(self, key, create):
        if key in self._items:
            self._items.move_to_end(key)
            return self._items[key]
        value = create()
        if value.nbytes <= self.max_bytes:
            while self._items and self._bytes + value.nbytes > self.max_bytes:
                _, old = self._items.popitem(last=False)
                self._bytes -= old.nbytes
            value.setflags(write=False)
            self._items[key] = value
            self._bytes += value.nbytes
        return value

    def paper(self, kind, width, height, image=''):
        from ..core import paper
        # Image edits can preserve the same path/name/dimensions. Read custom
        # paper fresh; procedural papers are deterministic immutable fields.
        if kind == 'custom':
            return paper.make(kind, width, height, image=image)
        return self._get(('paper', kind, width, height),
                         lambda: paper.make(kind, width, height))

    def fade(self, subject, scale):
        from ..core import compose
        noise = self._get(('fade', subject.shape, scale),
                          lambda: marker._noise(subject.shape, 90.0 * scale, 61))
        return compose.fade_map(subject, scale, wander=noise)


class GeometryPreparation:
    """Prepare camera-independent triangle data with a bounded geometry LRU."""

    def __init__(self, max_bytes=256 * 1024 * 1024, max_entries=2):
        self.max_bytes = max(0, int(max_bytes))
        self.max_entries = max(1, int(max_entries))
        self.clear()

    def clear(self):
        self._items = OrderedDict()
        self._bytes = 0
        self.key = None
        self.normals = self.centres = self.distances = None
        self.positive = self.negative = None
        self.bounds = self.ground_z = None
        self._key_count = 0
        self._material_key = None
        self._material_resolution = False
        self._material_face_candidates = None
        self.hits = self.misses = 0

    @staticmethod
    def _entry_bytes(entry):
        normals, centres, distances, positive, negative, bounds, _key_count, _ground_z = entry
        return sum(array.nbytes for array in
                   (normals, centres, distances, positive, negative, *bounds))

    def _activate(self, entry, key):
        (self.normals, self.centres, self.distances, self.positive,
         self.negative, self.bounds, self._key_count, self.ground_z) = entry
        self.key = key
        # Resolution is tied to both this geometry and its current material
        # layout, so an LRU switch always starts with unknown material state.
        self._material_key = None
        self._material_resolution = False
        self._material_face_candidates = None

    @staticmethod
    def _freeze(entry):
        arrays = (entry[0], entry[1], entry[2], entry[3], entry[4], *entry[5])
        for array in arrays:
            array.setflags(write=False)
        return entry

    def prepare(self, triangles, key=None):
        cacheable = key is not None
        if cacheable:
            try:
                hash(key)
            except TypeError:
                cacheable = False
        if cacheable and key == self.key and self.normals is not None:
            self.hits += 1
            if key in self._items:
                self._items.move_to_end(key)
            return self
        if cacheable and key in self._items:
            self.hits += 1
            entry = self._items[key]
            self._items.move_to_end(key)
            self._activate(entry, key)
            return self

        self.misses += 1
        normals = marker.triangle_normals(triangles)
        centres = triangles.mean(axis=1)
        distances = np.einsum('ij,ij->i', normals, triangles[:, 0])
        keys = np.round(np.c_[normals * 50.0, distances * 20.0]).astype(np.int64)
        unique, ids = unique_rows_int64(keys)
        both, orientations = np.unique(np.concatenate((unique, -unique)), axis=0,
                                        return_inverse=True)
        ids = ids.reshape(-1)
        orientations = orientations.reshape(-1)
        positive = orientations[:len(unique)][ids]
        negative = orientations[len(unique):][ids]
        key_count = len(both)
        points = triangles.reshape(-1, 3)
        bounds = ((points.min(axis=0), points.max(axis=0)) if len(points)
                  else (np.zeros(3), np.zeros(3)))
        ground_z = shadow.ground_level(triangles)
        entry = (normals, centres, distances, positive, negative,
                 bounds, key_count, ground_z)
        self.key = None
        self.normals, self.centres, self.distances = normals, centres, distances
        self.positive, self.negative = positive, negative
        self.bounds, self.ground_z = bounds, ground_z
        self._key_count = key_count
        self._material_key = None
        self._material_resolution = False
        self._material_face_candidates = None

        size = self._entry_bytes(entry)
        if cacheable and size <= self.max_bytes and self.max_entries:
            self._freeze(entry)
            while self._items and (len(self._items) >= self.max_entries
                                   or self._bytes + size > self.max_bytes):
                _old_key, old_entry = self._items.popitem(last=False)
                self._bytes -= self._entry_bytes(old_entry)
            self._items[key] = entry
            self._bytes += size
        self.key = key
        return self

    def needs_material_resolution(self, colour, tone, material_key=None):
        """Flag overlapping-plane material ambiguity for the exact ID pass.

        Float raster depth cannot reproduce the reference's double-precision
        ordering for coincident imported surfaces carrying different paints.
        Only affected material layouts request the cached reference ID pass.
        """
        if material_key is not None and material_key == self._material_key:
            return self._material_resolution
        candidates = self.material_resolution_candidates(
            colour, tone, material_key=material_key)
        return bool(candidates.any())

    def material_resolution_candidates(self, colour, tone, material_key=None):
        """Return the conservative per-face set in ambiguous plane groups.

        Every face in a rounded coplanar group is a candidate when material
        marker/tone classes differ inside that group. The mask is cached with
        the same material identity as :meth:`needs_material_resolution` and
        is read-only so it can be shared by diagnostics and repair consumers.
        """
        if (material_key is not None and material_key == self._material_key
                and self._material_face_candidates is not None):
            return self._material_face_candidates
        if colour is None or tone is None or not len(colour):
            candidates = np.zeros(len(self.positive), dtype=bool)
            candidates.setflags(write=False)
            self._material_key = material_key
            self._material_resolution = False
            self._material_face_candidates = candidates
            return candidates
        classes = np.where(tone < marker.DARK_TONE, 0,
                           np.where(tone < marker.MID_TONE, 1, 2))
        codes = ((colour + 1) * 3 + classes).astype(np.int16)
        candidates = np.zeros(len(self.positive), dtype=bool)
        if codes.min() != codes.max():
            groups = np.minimum(self.positive, self.negative)
            minimum = np.full(self._key_count, 127, np.int16)
            maximum = np.full(self._key_count, -1, np.int16)
            np.minimum.at(minimum, groups, codes)
            np.maximum.at(maximum, groups, codes)
            ambiguous_groups = (maximum >= 0) & (minimum != maximum)
            candidates = ambiguous_groups[groups]
        candidates.setflags(write=False)
        self._material_key = material_key
        self._material_resolution = bool(candidates.any())
        self._material_face_candidates = candidates
        return candidates

    def face_tables(self, triangles, camera, light):
        """Return per-face shade values, normals and plane IDs."""
        normals = self.normals.copy()
        if not len(normals):
            return np.zeros(0, np.int8), normals, np.zeros(0, np.int64)
        if camera.perspective:
            eye = camera.eye()
            sight = self.centres - np.array((eye.x(), eye.y(), eye.z()))
        else:
            forward = camera.forward()
            sight = np.broadcast_to((forward.x(), forward.y(), forward.z()), normals.shape)
        flip = np.einsum('ij,ij->i', normals, sight) > 0
        normals[flip] *= -1.0
        oriented = np.where(flip, self.negative, self.positive)
        active = np.bincount(oriented, minlength=self._key_count) > 0
        rank = np.cumsum(active, dtype=np.int64) - 1
        plane_of = rank[oriented]
        lit = normals @ light
        value = np.where(lit > .45, 0, np.where(lit > -.05, 1, 2)).astype(np.int8)
        return value, normals, plane_of

    def face_values(self, index, triangles, camera, light):
        """Same pixel maps, normals and plane ordering as marker.face_values."""
        value, normals, plane_of = self.face_tables(triangles, camera, light)
        if not len(normals):
            return (np.full(index.shape, -1, np.int8),
                    np.full(index.shape, -1, np.int64), normals, plane_of)
        background = index < 0
        ix = np.where(background, 0, index)
        return (np.where(background, -1, value[ix]).astype(np.int8),
                np.where(background, -1, plane_of[ix]), normals, plane_of)
