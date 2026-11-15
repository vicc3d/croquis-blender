# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Victor Crespo (3dvic.com · github.com/vicc3d)
"""Material colours and image-average caching for scene capture."""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from pathlib import Path

import numpy as np

#: Croquis's default face: no paint of its own.
DEFAULT_FACE_COLOR = (0.96, 0.95, 0.925)


# ---- Colour --------------------------------------------------------------

def _to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


_image_avg: dict = {}


class ImageColourCache:
    """Cache clean file-image averages; dirty pixels are read every capture.

    Packed contents and file metadata are part of the key, so saving/repacking
    the same datablock/name/dimensions cannot reuse an older pixel average.
    """

    def __init__(self):
        self._clean = OrderedDict()
        self._capture = {}

    def clear(self):
        self._clean.clear()
        self._capture.clear()

    def begin_capture(self):
        self._capture.clear()

    def read(self, image):
        pointer = image.as_pointer()
        if pointer in self._capture:
            return self._capture[pointer]
        key = None
        if not image.is_dirty and image.source == 'FILE':
            import bpy
            path = Path(bpy.path.abspath(image.filepath, library=image.library))
            try:
                stat = path.stat()
                modified = (stat.st_mtime_ns, stat.st_size)
            except OSError:
                modified = None
            packed = image.packed_file
            if packed is not None:
                digest = hashlib.sha256(packed.data).digest()
            else:
                try:
                    with path.open('rb') as stream:
                        digest = hashlib.file_digest(stream, 'sha256').digest()
                except OSError:
                    digest = None
            if digest is not None:
                key = (pointer, tuple(image.size), image.channels, image.is_float,
                       image.has_data, image.colorspace_settings.name, image.alpha_mode,
                       str(path), modified, digest)
        if key is not None and key in self._clean:
            self._clean.move_to_end(key)
            value = self._clean[key]
        else:
            value = _image_colour(image, {})
            if key is not None:
                self._clean[key] = value
                while len(self._clean) > 128:
                    self._clean.popitem(last=False)
        self._capture[pointer] = value
        return value


def _image_colour(image, cache=None):
    """An image texture's average colour (sRGB), read once."""
    # Pixel edits do not reliably tag an Image in the depsgraph. Reuse an
    # average within one capture, never indefinitely by name and dimensions.
    if isinstance(cache, ImageColourCache):
        return cache.read(image)
    cache = {} if cache is None else cache
    key = (image.as_pointer(), image.size[0], image.size[1])
    if key not in cache:
        try:
            px = np.empty(image.size[0] * image.size[1] * image.channels, np.float32)
            image.pixels.foreach_get(px)
            px = px.reshape(-1, image.channels)[:, :3]
            avg = px.mean(axis=0) if len(px) else np.array(DEFAULT_FACE_COLOR)
            # Float images hold linear light; byte ones are already sRGB.
            cache[key] = (_to_srgb(avg) if image.is_float else avg)
        except Exception:                # noqa: BLE001 (an image not loaded)
            cache[key] = None
    return cache[key]


def material_colour(mat, image_cache=None):
    """The colour a sketcher would read on a material, sRGB 0..1: its
    Principled BSDF's base colour (or the average of the image there), else
    its viewport colour. ``None`` for no material."""
    if mat is None:
        return None
    if mat.use_nodes and mat.node_tree is not None:
        for node in mat.node_tree.nodes:
            base = node.inputs.get("Base Color") if hasattr(node, "inputs") else None
            if base is None:
                continue
            if base.is_linked:
                src = base.links[0].from_node
                img = getattr(src, "image", None)
                if img is not None:
                    c = _image_colour(img, image_cache)
                    if c is not None:
                        return tuple(float(v) for v in c)
                break
            return tuple(float(v) for v in _to_srgb(np.array(base.default_value[:3])))
    return tuple(float(v) for v in _to_srgb(np.array(mat.diffuse_color[:3])))


def _alpha_from_image(mat) -> bool:
    """Whether the material's transparency comes from an image (a cut-out:
    a figure, a tree drawn on a plane)."""
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return False
    for node in mat.node_tree.nodes:
        alpha = node.inputs.get("Alpha") if hasattr(node, "inputs") else None
        if alpha is not None and alpha.is_linked:
            return True
    return False


