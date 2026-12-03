# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Victor Crespo (3dvic.com · github.com/vicc3d)
"""Light and shade laid in with grey markers, as in a quick sketch.

Every face gets one of three values by how the light falls on it: the white
of the paper where it is lit, a light grey where it turns from the light, a
darker grey where it faces away; and where something stands between it and
the light (:mod:`.shadow`), a cool grey, the cast shadow. A sketcher does not
shade more finely than that. Under the greys, the colour of each material in
the nearest marker of the box (:mod:`.palette`), lighter where the light
falls.

The grey goes on as a broad marker does: parallel strokes, a little darker
where two overlap, along the face (up a wall, across a roof); the edges are
ragged, and the whole fill sits a little off the ink lines, never quite on
them, as when the marker goes on fast after the pen.

NumPy over images: the visible triangle of every pixel comes from the depth
buffer of :mod:`.visibility`.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from threading import Lock
from dataclasses import dataclass

import numpy as np

#: Warm greys (alcohol markers): the light one, and the dark one laid over.
LIGHT_GREY = (196, 190, 181)
DARK_GREY = (150, 144, 136)
#: Cast shadows: a cool grey, as in a marker sketch.
SHADOW_GREY = (140, 148, 160)
#: High contrast: the shade and the shadows near black.
CONTRAST_DARK = (92, 90, 88)
CONTRAST_SHADOW = (70, 74, 84)
COLOUR_MODES = ("colour", "greys", "contrast", "none")
#: A material's lightness below which it reads dark, and mid.
DARK_TONE, MID_TONE = 0.42, 0.68
LIGHTS = ("classic", "sun")
MEDIUMS = ("marker", "watercolour")
_NOISE_CACHE_MAX_BYTES = 80 * 1024 * 1024
_NOISE_CACHE = OrderedDict()
_NOISE_CACHE_BYTES = 0
_NOISE_CACHE_LOCK = Lock()


@dataclass
class MarkerStyle:
    """``offset`` and ``width`` in pixels at the reference height (1000)."""
    enabled: bool = True
    light: str = "classic"        # from the upper left, or the model's sun
    offset: float = 12.0          # how far the fill sits off the lines
    width: float = 26.0           # the marker's nib
    strength: float = 1.0         # 0..1.5, how much grey
    shadows: bool = True          # cast shadows, in cool grey
    colour: bool = True           # the materials (see colour_mode)
    colour_mode: str = "colour"   # colour, greys, contrast or none
    medium: str = "marker"        # or "watercolour"
    hatching: bool = False        # the shade in ink
    hatch_along: bool = True      # hatching along the faces (or diagonal)
    hatch_turn: float = 0.0       # degrees added to the hatching
    natural: bool = False         # each area its own turn of the hand
    ink_texture: bool = False     # high contrast: a dry brush's edge


def triangle_normals(tris: np.ndarray) -> np.ndarray:
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.linalg.norm(n, axis=1)
    ln[ln < 1e-20] = 1.0
    return n / ln[:, None]



def light_direction(camera, scene, kind: str):
    """Unit vector toward the light, in world axes. ``classic``: from the
    upper left and a little behind the viewer, the sketcher's habit, so the
    drawing always reads; ``sun``: the scene's Sun lamp, from its
    ``croquis_sun()`` (the classic light when there is none)."""
    if kind == "sun":
        own = getattr(scene, "croquis_sun", None)
        d = own() if callable(own) else None
        if d is not None:
            v = np.array(d, dtype=np.float64)
            return v / max(np.linalg.norm(v), 1e-12)
    f = camera.forward()
    u = camera.up_vector()
    fwd = np.array([f.x(), f.y(), f.z()])
    up = np.array([u.x(), u.y(), u.z()])
    right = np.cross(fwd, up)
    right /= max(np.linalg.norm(right), 1e-12)
    v = -0.62 * right + 0.70 * up - 0.35 * fwd
    return v / np.linalg.norm(v)


def face_values(index: np.ndarray, tris: np.ndarray, camera, light) -> tuple:
    """``(values, plane)`` images: 0 paper, 1 light grey, 2 dark grey, -1
    background; and an id per plane (faces in one plane share it), -1 for
    the background."""
    normals = triangle_normals(tris)
    # Two-sided: every face turned toward the eye.
    if camera.perspective:
        e = camera.eye()
        sight = tris.mean(axis=1) - np.array([e.x(), e.y(), e.z()])
    else:
        f = camera.forward()
        sight = np.broadcast_to(np.array([f.x(), f.y(), f.z()]), normals.shape)
    flip = np.einsum("ij,ij->i", normals, sight) > 0
    normals[flip] *= -1.0
    lit = normals @ light
    value = np.where(lit > 0.45, 0, np.where(lit > -0.05, 1, 2)).astype(np.int8)
    # A plane: its normal and its distance from the origin, rounded.
    dist = np.einsum("ij,ij->i", normals, tris[:, 0])
    key = np.round(np.c_[normals * 50.0, dist * 20.0]).astype(np.int64)
    _u, plane_of = np.unique(key, axis=0, return_inverse=True)
    plane_of = plane_of.reshape(-1)
    bg = index < 0
    ix = np.where(bg, 0, index)
    values = np.where(bg, -1, value[ix]).astype(np.int8)
    plane = np.where(bg, -1, plane_of[ix]).astype(np.int64)
    return values, plane, normals, plane_of


def _screen_angle(camera, M, width, height, p, d):
    from . import visibility as vis
    a = vis.to_clip(np.array([p, p + d]), M)
    if (a[:, 3] <= 1e-9).any():
        return None
    x, y, _q = vis._screen(a, width, height, bool(camera.perspective))
    return math.atan2(y[1] - y[0], x[1] - x[0])


def level_angle(camera, M, width: int, height: int) -> float:
    """The strokes' direction on a floor or a roof: along whichever of its
    world axes runs flatter on the paper."""
    t = camera.target
    centre = np.array([t.x(), t.y(), t.z()])
    cand = [c for c in (_screen_angle(camera, M, width, height, centre, np.array([1.0, 0, 0])),
                        _screen_angle(camera, M, width, height, centre, np.array([0, 1.0, 0])))
            if c is not None]
    return min(cand, key=lambda c: abs(math.sin(c))) if cand else 0.0


def long_axis_angles(plane: np.ndarray, angles: np.ndarray,
                     ratio: float = 2.2) -> np.ndarray:
    """Turn the strokes of every long, narrow area (a board, a slat, a
    beam as seen) along its length: the main axis of its pixels, when it is
    ``ratio`` times longer than wide. Squarer areas keep ``angles``."""
    ys, xs = np.nonzero(plane >= 0)
    ids = plane[ys, xs]
    return _long_axis_angles_from_samples(ids, xs, ys, angles, ratio)


def long_axis_angles_from_face_ids(index: np.ndarray, plane_of: np.ndarray,
                                   angles: np.ndarray,
                                   ratio: float = 2.2) -> np.ndarray:
    """Apply the long-area rule without materializing a per-pixel plane map.

    ``index`` is the visible triangle ID image and ``plane_of`` maps each
    triangle to its oriented plane. This is the resident-map path's CPU
    reduction until those moments are computed on the GPU.
    """
    ys, xs = np.nonzero(index >= 0)
    if not len(xs):
        return angles
    face_ids = np.asarray(index[ys, xs], dtype=np.int64)
    plane_ids = np.asarray(plane_of, dtype=np.int64)[face_ids]
    valid = (plane_ids >= 0) & (plane_ids < len(angles))
    return _long_axis_angles_from_samples(plane_ids[valid], xs[valid], ys[valid],
                                          angles, ratio)


def long_axis_angles_from_moments(moments: np.ndarray, angles: np.ndarray,
                                  ratio: float = 2.2) -> np.ndarray:
    """Apply the long-area rule from per-plane integer coordinate moments.

    ``moments`` columns are count, sum(x), sum(y), sum(x²), sum(y²), and
    sum(xy). They can be reduced on the GPU without returning a pixel map.
    """
    values = np.asarray(moments, dtype=np.uint64)
    out = np.asarray(angles).copy()
    if values.ndim != 2 or values.shape[1] != 6:
        raise ValueError("face moments must have six integer columns")
    count = values[:, 0].astype(np.float64)
    if len(count) > len(out):
        raise ValueError("face moment plane count exceeds the angle table")
    ok = count > 30
    safe_count = np.where(count > 0, count, 1.0)
    mx = values[:, 1].astype(np.float64) / safe_count
    my = values[:, 2].astype(np.float64) / safe_count
    cxx = np.maximum(values[:, 3].astype(np.float64) / safe_count - mx * mx, 0.0)
    cyy = np.maximum(values[:, 4].astype(np.float64) / safe_count - my * my, 0.0)
    cxy = values[:, 5].astype(np.float64) / safe_count - mx * my
    tr = cxx + cyy
    det = cxx * cyy - cxy * cxy
    disc = np.sqrt(np.maximum(tr * tr / 4 - det, 0.0))
    l1, l2 = tr / 2 + disc, np.maximum(tr / 2 - disc, 1e-9)
    long = ok & (l1 / l2 > ratio * ratio)
    axis = 0.5 * np.arctan2(2 * cxy, cxx - cyy)
    out[:len(count)][long] = axis[long]
    return out


def _long_axis_angles_from_samples(ids, xs, ys, angles, ratio):
    n = len(angles)
    if not len(ids):
        return angles
    cnt = np.bincount(ids, minlength=n).astype(np.float64)
    ok = cnt > 30
    cnt[cnt == 0] = 1.0
    mx = np.bincount(ids, xs, minlength=n) / cnt
    my = np.bincount(ids, ys, minlength=n) / cnt
    dx, dy = xs - mx[ids], ys - my[ids]
    cxx = np.bincount(ids, dx * dx, minlength=n) / cnt
    cyy = np.bincount(ids, dy * dy, minlength=n) / cnt
    cxy = np.bincount(ids, dx * dy, minlength=n) / cnt
    tr = cxx + cyy
    det = cxx * cyy - cxy * cxy
    disc = np.sqrt(np.maximum(tr * tr / 4 - det, 0.0))
    l1, l2 = tr / 2 + disc, np.maximum(tr / 2 - disc, 1e-9)
    long = ok & (l1 / l2 > ratio * ratio)
    axis = 0.5 * np.arctan2(2 * cxy, cxx - cyy)
    out = angles.copy()
    out[long[:n]] = axis[:n][long[:n]]
    return out


def stroke_angles(normals: np.ndarray, plane_of: np.ndarray, n_planes: int,
                  camera, M: np.ndarray, width: int, height: int) -> np.ndarray:
    """The marker's direction on screen for each plane, radians: up a wall
    (the world's vertical, as drawn), and across a floor or a roof along
    whichever of its world axes runs flatter on the paper."""
    from . import visibility as vis
    angle = np.zeros(max(1, n_planes))
    if not len(plane_of):
        return angle
    first = np.full(max(1, n_planes), -1)
    first[plane_of[::-1]] = np.arange(len(plane_of))[::-1]
    t = camera.target
    centre = np.array([t.x(), t.y(), t.z()])
    persp = bool(camera.perspective)

    def screen_angle(p, d):
        a = vis.to_clip(np.array([p, p + d]), M)
        if (a[:, 3] <= 1e-9).any():
            return None
        x, y, _q = vis._screen(a, width, height, persp)
        return math.atan2(y[1] - y[0], x[1] - x[0])

    # Measured at the camera's target, so the same two for every plane: up
    # a wall, and across a floor. Once, not once per plane (411 000 planes
    # took 19 s).
    up = screen_angle(centre, np.array([0.0, 0.0, 1.0]))
    wall = up if up is not None else math.pi / 2
    ax = screen_angle(centre, np.array([1.0, 0.0, 0.0]))
    ay = screen_angle(centre, np.array([0.0, 1.0, 0.0]))
    cand = [c for c in (ax, ay) if c is not None]
    floor = min(cand, key=lambda c: abs(math.sin(c))) if cand else 0.0
    seen = first >= 0
    is_wall = np.abs(normals[np.maximum(first, 0), 2]) < 0.7
    angle[seen & is_wall] = wall
    angle[seen & ~is_wall] = floor
    return angle


def _box_blur(a: np.ndarray, r: int) -> np.ndarray:
    if r < 1:
        return a
    k = 2 * r + 1
    p = np.pad(a, r, mode="edge")
    c = np.cumsum(np.cumsum(p, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def _shift(a: np.ndarray, dx: int, dy: int, fill) -> np.ndarray:
    out = np.full_like(a, fill)
    h, w = a.shape
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    out[yd, xd] = a[ys, xs]
    return out


def noise_grid(shape, cell: float, seed: int):
    """Seeded grid and one-dimensional interpolation data for smooth noise."""
    h, w = shape
    gh, gw = int(h / cell) + 3, int(w / cell) + 3
    grid = np.random.default_rng(seed).random((gh, gw))

    def axis(size, grid_size):
        locations = np.linspace(0, grid_size - 2.001, size)
        lower = locations.astype(int)
        fraction = locations - lower
        return lower, fraction * fraction * (3 - 2 * fraction)

    return grid, axis(h, gh), axis(w, gw)


def _noise(shape, cell: float, seed: int) -> np.ndarray:
    """Smooth noise in 0..1 with features about ``cell`` pixels wide."""
    global _NOISE_CACHE_BYTES
    shape = tuple(int(v) for v in shape)
    cell = float(cell)
    seed = int(seed)
    key = (shape, cell, seed)
    with _NOISE_CACHE_LOCK:
        cached = _NOISE_CACHE.get(key)
        if cached is not None:
            _NOISE_CACHE.move_to_end(key)
            return cached
    g, (y0, fy), (x0, fx) = noise_grid(shape, cell, seed)
    fy, fx = fy[:, None], fx[None, :]
    a = g[y0][:, x0]
    b = g[y0][:, x0 + 1]
    c = g[y0 + 1][:, x0]
    d = g[y0 + 1][:, x0 + 1]
    result = a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy
    result.setflags(write=False)
    if result.nbytes <= _NOISE_CACHE_MAX_BYTES:
        with _NOISE_CACHE_LOCK:
            prior = _NOISE_CACHE.get(key)
            if prior is not None:
                _NOISE_CACHE.move_to_end(key)
                return prior
            _NOISE_CACHE[key] = result
            _NOISE_CACHE_BYTES += result.nbytes
            while _NOISE_CACHE_BYTES > _NOISE_CACHE_MAX_BYTES and _NOISE_CACHE:
                _old_key, old = _NOISE_CACHE.popitem(last=False)
                _NOISE_CACHE_BYTES -= old.nbytes
    return result


def _marker_pass(soft: np.ndarray, angle_px: np.ndarray, plane: np.ndarray,
                 nib: float, seed: int, skip: float = 0.0, grid=None,
                 streak=None) -> np.ndarray:
    """How much ink one pass of the marker leaves at each pixel (0..1):
    parallel strokes ``nib`` wide at ``angle_px`` (per pixel), overlapping a
    little, each stroke a touch lighter or darker, over the blurred fill
    ``soft``. Each stroke stops at its own point near the edge of the fill:
    some fall short, some run past. ``skip``: the share of strokes left out,
    so the paper shows between them (a lit face done quickly)."""
    h, w = soft.shape
    yy, xx = grid if grid is not None else (
        np.arange(h, dtype=np.float64)[:, None],
        np.arange(w, dtype=np.float64)[None, :],
    )
    # Across the strokes: the coordinate normal to their direction.
    u = -xx * np.sin(angle_px) + yy * np.cos(angle_px)
    spacing = nib * 0.82
    band = np.floor(u / spacing).astype(np.int64)
    local = u - band * spacing
    overlap = local < (nib - spacing)
    # Each stroke its own density (hash of the band and the plane).
    hsh = (band * 73856093) ^ (plane * 19349663) ^ seed
    dens = 0.80 + 0.20 * ((hsh & 1023) / 1023.0)
    reach = (((hsh >> 10) & 1023) / 1023.0 - 0.5) * 0.5
    cover = np.clip((soft + reach - 0.42) / 0.12, 0.0, 1.0)
    if skip > 0:
        cover = cover * (((hsh >> 20) & 1023) / 1023.0 >= skip)
    # The strokes' own streaks: lighter and darker along each one.
    if streak is None:
        streak = _noise((h, w), nib * 0.35, seed + 5)
    else:                                # the shared field, moved per pass
        streak = np.roll(streak, (seed * 37) % max(1, streak.shape[0]), axis=0)
    streak = 0.88 + 0.12 * streak
    ink = dens * streak * np.where(overlap, 1.45, 1.0)
    return np.clip(cover * ink, 0.0, 1.0)


def tone_masks(tone, col, mode: str):
    """``(mid, dark)`` bool images: the faces whose material reads mid or
    dark. In colour mode only the materials with no marker (greys,
    blacks); in greys mode, every material."""
    if tone is None or mode not in ("colour", "greys"):
        return None, None
    eligible = tone >= 0
    if mode == "colour" and col is not None:
        eligible &= col < 0
    dark = eligible & (tone < DARK_TONE)
    mid = eligible & (tone >= DARK_TONE) & (tone < MID_TONE)
    return mid, dark


def colour_mode(style) -> str:
    return style.colour_mode if style.colour else "none"


def paint(base: np.ndarray, values: np.ndarray, plane: np.ndarray,
          angles: np.ndarray, style: MarkerStyle, scale: float,
          colour: np.ndarray | None = None, tone: np.ndarray | None = None,
          jitter: np.ndarray | None = None, *, _in_place: bool = False) -> np.ndarray:
    """Lay the markers on ``base`` (H, W, 3 floats 0..255): the colours
    first (``colour``: a marker index per pixel, -1 none), the greys over
    them; ``values`` 0 lit, 1 turned, 2 away, 3 cast shadow, -1 nothing;
    ``tone``: the material's lightness per pixel (-1 none), so a dark
    material is laid dark whatever the light. ``jitter``: per plane, a
    turn of the strokes (radians), for a less even hand.
    The fills shifted by the offset, with ragged edges; multiplied, as a
    marker's ink is."""
    if not style.enabled:
        return base
    h, w = values.shape
    dx = int(round(style.offset * scale * 0.8))
    dy = int(round(style.offset * scale * 0.6))
    vals = _shift(values, dx, dy, -1)
    pl = _shift(plane, dx, dy, -1)
    ang = angles if jitter is None else angles + jitter[:len(angles)]
    angle_px = np.where(pl >= 0, ang[np.clip(pl, 0, len(ang) - 1)], ang[-1])
    mode = colour_mode(style)
    rough = _noise((h, w), 18.0 * scale, 11)
    r = max(1, int(round(3.0 * scale)))
    # fill_layer owns its all-white scratch image and consumes the painted
    # result immediately, so it can skip a second full-frame copy. Public
    # callers keep the original non-mutating default.
    out = base if _in_place else base.copy()
    nib = max(4.0, style.width * scale)
    # Coordinates broadcast from two one-dimensional vectors. The old full
    # meshgrid held two extra H×W float arrays for every render, although the
    # marker arithmetic only needs row and column coordinates.
    grid_y = np.arange(h, dtype=np.float64)[:, None]
    grid_x = np.arange(w, dtype=np.float64)[None, :]
    streak = _noise((h, w), nib * 0.35, 5)

    def prepare(ind):
        rows = np.nonzero(ind.any(axis=1))[0]
        if not len(rows):
            return None
        cols = np.nonzero(ind.any(axis=0))[0]
        # Only the box the fill takes, and a margin for its ragged edge.
        m = r + 2
        y0, y1 = max(0, rows[0] - m), min(h, rows[-1] + m + 1)
        x0, x1 = max(0, cols[0] - m), min(w, cols[-1] + m + 1)
        box = (slice(y0, y1), slice(x0, x1))
        # Keep the full-frame masks boolean.  Most of each mask is outside
        # this box, so converting it to float before cropping needlessly
        # allocates and writes another H×W array for every marker pass.
        soft = _box_blur(ind[box].astype(np.float64), r) + (rough[box] - 0.5) * 0.25
        return box, soft

    def lay(ind, tint, seed, turn, strength, skip=0.0, prepared=None):
        if prepared is None:
            prepared = prepare(ind)
        if prepared is None:
            return
        box, soft = prepared
        ys, xs = box
        ink = _marker_pass(soft, angle_px[box] + turn, pl[box], nib, seed, skip,
                           (grid_y[ys], grid_x[:, xs]), streak[box])
        alpha = np.clip(ink * strength, 0.0, 1.0)[:, :, None]
        t = np.array(tint, dtype=np.float64)[None, None, :] / 255.0
        out[box] *= 1.0 - alpha * (1.0 - t)

    col = _shift(colour, dx, dy, -1) if colour is not None else None
    if col is not None and mode == "colour":
        from .palette import MARKERS
        for k in np.unique(col[col >= 0]):
            here = col == k
            # Where the light falls, the colour goes on lighter and quicker:
            # some strokes left out, the paper showing between them.
            lit = here & (vals == 0)
            lay(lit, MARKERS[int(k)], 101 + int(k), -0.05,
                0.6, skip=0.4)
            lay(here & ~lit, MARKERS[int(k)], 131 + int(k),
                -0.05, 0.85)
    mid, dark = tone_masks(_shift(tone, dx, dy, -1.0) if tone is not None else None,
                           col, mode)
    if mid is not None:
        # The material's own tone: a dark one dark, a mid one grey, lit or not.
        lay(mid | dark, LIGHT_GREY, 71, 0.03, 0.62 * style.strength)
        dark_prepared = prepare(dark)
        lay(dark, DARK_GREY, 73, -0.08, 0.7 * style.strength,
            prepared=dark_prepared)
        lay(dark, DARK_GREY, 79, 0.1, 0.55 * style.strength,
            prepared=dark_prepared)
    if mode == "contrast":
        dark_value = vals == 2
        shadow_value = vals == 3
        passes = [(dark_value, CONTRAST_DARK, 37, 0.12),
                  (dark_value, CONTRAST_DARK, 41, -0.1),
                  (shadow_value, CONTRAST_SHADOW, 53, 0.06),
                  (shadow_value, CONTRAST_SHADOW, 59, -0.1)]
    else:
        dark_value = vals == 2
        shadow_value = vals == 3
        passes = [((vals == 1) | dark_value, LIGHT_GREY, 21, 0.0),
                  (dark_value, DARK_GREY, 37, 0.12),
                  (shadow_value, SHADOW_GREY, 53, 0.06),
                  (shadow_value, SHADOW_GREY, 59, -0.1)]
    prepared_masks = {}
    for ind, grey, seed, turn in passes:
        key = id(ind)
        if key not in prepared_masks:
            prepared_masks[key] = prepare(ind)
        lay(ind, grey, seed, turn, 0.62 * style.strength,
            prepared=prepared_masks[key])
    return out
