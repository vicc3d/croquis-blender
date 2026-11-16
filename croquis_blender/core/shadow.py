# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Victor Crespo (3dvic.com · github.com/vicc3d)
"""Cast shadows: which of the pixels the view shows the light cannot reach.

The ground: as a modeller's own view does, the shadows also fall on a
level ground under the model (where it stands, or at zero) even when the model
has no floor of its own.

A shadow map: the model's triangles drawn into a depth buffer seen from the
light (a parallel view along it, as the sun's rays are), with the same
rasteriser as the view (:mod:`.visibility`). Every pixel of the view is
taken back to its point on the model, and that point is in shadow when the
light's buffer has something nearer the light in front of it.
"""
from __future__ import annotations

import numpy as np

from . import visibility as vis

#: The shadow map's longer side, in texels.
MAP_SIZE = 1024


def light_matrix(tris: np.ndarray, light: np.ndarray):
    """A parallel "clip" matrix looking along ``-light`` that frames every
    triangle, as ``(M, texel)``: texel = the world size of one texel."""
    L = light / max(np.linalg.norm(light), 1e-12)
    a = np.array([0.0, 0.0, 1.0]) if abs(L[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(a, L)
    u /= np.linalg.norm(u)
    v = np.cross(L, u)
    pts = tris.reshape(-1, 3)
    su, sv, sd = pts @ u, pts @ v, pts @ L
    cu, cv, cd = (su.min() + su.max()) / 2, (sv.min() + sv.max()) / 2, (sd.min() + sd.max()) / 2
    hu = max((su.max() - su.min()) / 2, 1e-6) * 1.01
    hv = max((sv.max() - sv.min()) / 2, 1e-6) * 1.01
    hd = max((sd.max() - sd.min()) / 2, 1e-6) * 1.05
    # x_ndc = (p·u - cu)/hu, y_ndc = (p·v - cv)/hv, z_ndc = -(p·L - cd)/hd:
    # nearness q = -z_ndc grows toward the light.
    M = np.zeros((4, 4))
    M[0, :3], M[0, 3] = u / hu, -cu / hu
    M[1, :3], M[1, 3] = v / hv, -cv / hv
    M[2, :3], M[2, 3] = -L / hd, cd / hd
    M[3, 3] = 1.0
    return M, max(hu, hv) * 2.0 / MAP_SIZE


def pixel_points(view, index: np.ndarray, normals: np.ndarray, tris: np.ndarray,
                 at=(0.5, 0.5)):
    """World point of every model pixel of the view (where ``index`` ≥ 0),
    as (K, 3), plus the pixels' (row, col): the sight ray through the point
    ``at`` of the pixel (its centre by default), met with the plane of the
    triangle seen there."""
    rows, cols = np.nonzero(index >= 0)
    if not len(rows):
        return np.empty((0, 3)), rows, cols
    h, w = index.shape
    Minv = np.linalg.inv(view.M)
    nx = (cols + at[0]) / w * 2.0 - 1.0
    ny = 1.0 - (rows + at[1]) / h * 2.0

    def unproject(z):
        c = np.stack([nx, ny, np.full_like(nx, z), np.ones_like(nx)], axis=1)
        p = c @ Minv.T
        return p[:, :3] / p[:, 3:4]

    A, B = unproject(-1.0), unproject(1.0)
    t_idx = index[rows, cols]
    n = normals[t_idx]
    d = np.einsum("ij,ij->i", n, tris[t_idx, 0])
    D = B - A
    den = np.einsum("ij,ij->i", n, D)
    den = np.where(np.abs(den) < 1e-15, 1e-15, den)
    t = (d - np.einsum("ij,ij->i", n, A)) / den
    return A + t[:, None] * D, rows, cols


def _blocked(P: np.ndarray, M: np.ndarray, smap: np.ndarray) -> np.ndarray:
    # The shadow map uses an affine light matrix. Skip its constant fourth
    # clip coordinate for this common path; retain the general homogeneous
    # transform for caller-supplied projective maps.
    if (M[3, 0] == 0.0 and M[3, 1] == 0.0
            and M[3, 2] == 0.0 and M[3, 3] == 1.0):
        c = P @ M[:3, :3].T + M[:3, 3]
    else:
        c = P @ M[:, :3].T + M[:, 3]
    x = ((c[:, 0] * 0.5 + 0.5) * MAP_SIZE).astype(np.int64)
    y = ((0.5 - c[:, 1] * 0.5) * MAP_SIZE).astype(np.int64)
    q = -c[:, 2]
    inside = (x >= 0) & (x < MAP_SIZE) & (y >= 0) & (y < MAP_SIZE)
    out = np.zeros(len(P), dtype=bool)
    xi, yi = np.clip(x, 0, MAP_SIZE - 1), np.clip(y, 0, MAP_SIZE - 1)
    out[inside] = smap[yi[inside], xi[inside]] > q[inside] + 1e-6
    return out


#: The share of the model's height, from its foot, where it can stand.
STAND_SHARE = 0.25


def ground_level(tris: np.ndarray) -> float:
    """The ground's height: where the model stands, or zero if that is
    higher (where a render usually puts its ground).

    The model stands on the level that holds most of its undersides near its
    foot: the slabs of a house, not the bottom of a sunken patio or a pool,
    which would leave the house floating over a ground below it. A model
    with no undersides there (a terrain, a single plane) stands on its foot.
    """
    if not len(tris):
        return 0.0
    z = tris[:, :, 2]
    foot, top = float(z.min()), float(z.max())
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area = np.linalg.norm(cross, axis=1)
    under = (cross[:, 2] < -0.97 * area) & (z.max(axis=1) <= foot + STAND_SHARE * (top - foot))
    if not under.any():
        return min(foot, 0.0)
    keys = np.round(z[under].mean(axis=1) * 50.0).astype(np.int64)
    levels, inv = np.unique(keys, return_inverse=True)
    sums = np.bincount(inv, weights=area[under])
    return min(float(levels[int(np.argmax(sums))]) / 50.0, 0.0)


def shadow_map(tris: np.ndarray, light: np.ndarray, depth_provider=None):
    """``(M, texel, smap)``: the light's matrix, a texel's world size and
    the depth buffer seen from the light, shared by the model's and the
    ground's shadows."""
    L = light / max(np.linalg.norm(light), 1e-12)
    M, texel = light_matrix(tris, L)
    if depth_provider is None:
        smap, _sidx = vis.depth_buffer(
            tris, M, MAP_SIZE, MAP_SIZE, persp=False, include_index=False)
    else:
        smap, _sidx, _metrics = depth_provider(tris, M, MAP_SIZE, MAP_SIZE, False)
    return M, texel, smap


def ground_shadow(view, light: np.ndarray, reach: float = 4.0, pack=None,
                  at=(0.5, 0.5), depth_provider=None) -> np.ndarray:
    """(H, W) bools: the background pixels where the view sees the level
    ground (:func:`ground_level`), no farther than ``reach`` times the
    model's size from it, and the model shades it."""
    index, tris = view.index, view.tris
    h, w = index.shape
    out = np.zeros((h, w), dtype=bool)
    if not len(tris) or light[2] <= 1e-3:
        return out
    L = light / max(np.linalg.norm(light), 1e-12)
    rows, cols = np.nonzero(index < 0)
    if not len(rows):
        return out
    z0 = ground_level(tris)
    Minv = np.linalg.inv(view.M)
    nx = (cols + at[0]) / w * 2.0 - 1.0
    ny = 1.0 - (rows + at[1]) / h * 2.0

    def unproject(z):
        c = np.stack([nx, ny, np.full_like(nx, z), np.ones_like(nx)], axis=1)
        p = c @ Minv.T
        return p[:, :3] / p[:, 3:4]

    A, B = unproject(-1.0), unproject(1.0)
    dz = B[:, 2] - A[:, 2]
    t = np.where(np.abs(dz) > 1e-12, (z0 - A[:, 2]) / np.where(np.abs(dz) > 1e-12, dz, 1.0), -1.0)
    hit = (t > 0.0) & (t < 1.0)
    P = A + t[:, None] * (B - A)
    pts = tris.reshape(-1, 3)
    centre = (pts.min(axis=0) + pts.max(axis=0)) / 2.0
    size = max(float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))), 1e-6)
    hit &= np.linalg.norm(P[:, :2] - centre[:2], axis=1) < reach * size
    if not hit.any():
        return out
    M, texel, smap = pack if pack is not None else shadow_map(
        tris, L, depth_provider=depth_provider)
    P = P[hit] + np.array([0.0, 0.0, 2.0 * texel]) + L * texel
    out[rows[hit], cols[hit]] = _blocked(P, M, smap)
    return out


def _ground_shadow_pixel_bounds(view, tris: np.ndarray, M: np.ndarray,
                                smap: np.ndarray, light: np.ndarray,
                                z0: float, reach: float, centre: np.ndarray,
                                size: float, texel: float):
    """Conservative screen bounds of all ground points that could be blocked.

    The finite texels in the light depth map bound every possible blocker,
    including maps supplied by a caller. Intersecting their light-space x/y
    rectangle with the ground plane produces a conservative world rectangle.
    If either projection is singular or crosses its eye plane, use the full
    image instead of risking a missed pixel.
    """
    index = view.index
    h, w = index.shape
    if reach < 0.0:
        return 0, 0, 0, 0
    active = ~np.isnan(smap) & (smap > -np.inf)
    active_x = np.flatnonzero(active.any(axis=0))
    active_y = np.flatnonzero(active.any(axis=1))
    if not len(active_x) or not len(active_y):
        return 0, 0, 0, 0

    map_size = smap.shape[0]
    # Expand by two light texels to cover int truncation at cell boundaries and
    # the fixed world-space lift used before the shadow lookup.
    x0 = max(0, int(active_x[0]) - 2)
    x1 = min(smap.shape[1], int(active_x[-1]) + 3)
    y0 = max(0, int(active_y[0]) - 2)
    y1 = min(smap.shape[0], int(active_y[-1]) + 3)
    clip_x = np.array([2.0 * x0 / smap.shape[1] - 1.0,
                       2.0 * x1 / smap.shape[1] - 1.0])
    clip_y = np.array([1.0 - 2.0 * y1 / map_size,
                       1.0 - 2.0 * y0 / map_size])
    light_corners = np.array([
        [clip_x[0], clip_y[0]], [clip_x[1], clip_y[0]],
        [clip_x[1], clip_y[1]], [clip_x[0], clip_y[1]],
    ])
    axes = np.asarray(M[:2, :2], dtype=np.float64)
    if abs(float(np.linalg.det(axes))) <= 1e-12:
        return 0, 0, h, w
    delta = np.array([0.0, 0.0, 2.0 * texel]) + light * texel
    light_z = z0 + delta[2]
    rhs = (light_corners - M[:2, 2][None, :] * light_z
           - M[:2, 3][None, :])
    world_q_xy = np.linalg.solve(axes, rhs.T).T
    ground_xy = world_q_xy - delta[:2]
    radius = reach * size
    lo, hi = ground_xy.min(axis=0), ground_xy.max(axis=0)

    # When the finite depth texels sit inside the projected triangle bounds,
    # this is the renderer's own shadow map. Intersect with the exact ground
    # projection of those triangles to avoid carrying the whole rectangular
    # light-map bound through the pixel loop. Custom/synthetic packs whose
    # active area lies elsewhere keep the broader map-only bound above.
    points = tris.reshape(-1, 3)
    clip = vis.to_clip(points, M)
    if np.isfinite(clip).all() and np.all(clip[:, 3] > 1e-9):
        cx, cy = clip[:, 0] / clip[:, 3], clip[:, 1] / clip[:, 3]
        expected_x0 = max(0, int(np.floor((cx.min() * 0.5 + 0.5) * smap.shape[1])) - 2)
        expected_x1 = min(smap.shape[1], int(np.ceil((cx.max() * 0.5 + 0.5) * smap.shape[1])) + 2)
        expected_y0 = max(0, int(np.floor((0.5 - cy.max() * 0.5) * map_size)) - 2)
        expected_y1 = min(map_size, int(np.ceil((0.5 - cy.min() * 0.5) * map_size)) + 2)
        if (x0 >= expected_x0 and x1 <= expected_x1
                and y0 >= expected_y0 and y1 <= expected_y1):
            height = points[:, 2] - z0
            caster_ground = points[:, :2] - (height / light[2])[:, None] * light[:2]
            ground_margin = max(5.0 * texel, 1e-9)
            lo = np.maximum(lo, caster_ground.min(axis=0) - ground_margin)
            hi = np.minimum(hi, caster_ground.max(axis=0) + ground_margin)

    lo = np.maximum(lo, centre[:2] - radius)
    hi = np.minimum(hi, centre[:2] + radius)
    if np.any(hi < lo):
        return 0, 0, 0, 0

    corners = np.array([
        [lo[0], lo[1], z0], [hi[0], lo[1], z0],
        [hi[0], hi[1], z0], [lo[0], hi[1], z0],
    ], dtype=np.float64)
    clip = vis.to_clip(corners, view.M)
    if (not np.isfinite(clip).all() or np.any(clip[:, 3] <= 1e-9)):
        return 0, 0, h, w
    sx, sy, _q = vis._screen(clip, w, h, persp=False)
    if not np.isfinite(sx).all() or not np.isfinite(sy).all():
        return 0, 0, h, w
    # A one-pixel guard covers sub-pixel sample positions and the conservative
    # raster footprint of the light-space texel expansion above.
    x0 = max(0, int(np.floor(sx.min() - 1.0)))
    x1 = min(w, int(np.ceil(sx.max() + 1.0)))
    y0 = max(0, int(np.floor(sy.min() - 1.0)))
    y1 = min(h, int(np.ceil(sy.max() + 1.0)))
    return y0, x0, y1, x1


def _ground_shadow_caster_hull(tris: np.ndarray, M: np.ndarray,
                               smap: np.ndarray, light: np.ndarray,
                               z0: float, texel: float):
    """Return a proven conservative ground-space caster hull, or ``None``.

    The shadow depth map must be affine and the rectangle of active texel
    centres must fit within the projected casters. Its four corners prove
    containment for every active centre by convexity. This check keeps custom
    maps from making the hull an unsafe crop. The returned margin covers the
    active texel footprint and the world-space lift used by ``_blocked``.
    """
    M = np.asarray(M, dtype=np.float64)
    if (M.shape != (4, 4) or not np.isfinite(M).all()
            or not np.allclose(M[3], [0.0, 0.0, 0.0, 1.0], atol=1e-12)
            or not np.isfinite(light).all() or light[2] <= 1e-3):
        return None
    points = np.asarray(tris, dtype=np.float64).reshape(-1, 3)
    if not len(points) or not np.isfinite(points).all():
        return None
    # Parallel projection of every triangle vertex onto the ground plane.
    caster_ground = points[:, :2] - ((points[:, 2] - z0) / light[2])[:, None] * light[:2]
    hull = _convex_hull_2d(caster_ground)
    if hull is None:
        return None

    axes = M[:2, :2]
    if abs(float(np.linalg.det(axes))) <= 1e-12:
        return None
    active = ~np.isnan(smap) & (smap > -np.inf)
    active_x = np.flatnonzero(active.any(axis=0))
    active_y = np.flatnonzero(active.any(axis=1))
    if not len(active_x) or not len(active_y):
        return None
    hmap, wmap = smap.shape
    # The rectangle of active texel centres contains every active centre.
    # Prove its four corners lie in the expanded caster hull; convexity then
    # proves the whole rectangle does too, without walking every map texel.
    clip_x = 2.0 * (np.array([active_x[0], active_x[-1]]) + 0.5) / wmap - 1.0
    clip_y = 1.0 - 2.0 * (np.array([active_y[0], active_y[-1]]) + 0.5) / hmap
    clip = np.array([[x, y] for x in clip_x for y in clip_y])
    rhs = clip - M[:2, 2][None, :] * z0 - M[:2, 3][None, :]
    centres = np.linalg.solve(axes, rhs.T).T
    cell_corners = np.array([[sx / wmap, sy / hmap]
                             for sx in (-1.0, 1.0)
                             for sy in (-1.0, 1.0)])
    inv_axes = np.linalg.inv(axes)
    cell_radius = float(np.linalg.norm(cell_corners @ inv_axes.T, axis=1).max())
    eps = max(1e-9, abs(float(texel)) * 1e-6)
    if not _inside_expanded_convex_2d(centres, hull, cell_radius + eps).all():
        return None

    # Queries are lifted before lookup. Convert that shift back to the ground
    # plane; then allow two half-cell radii (centre proof and queried texel).
    delta_z = 2.0 * texel + light[2] * texel
    lift_on_ground = np.linalg.solve(axes, M[:2, 2] * delta_z)
    margin = 2.0 * cell_radius + float(np.linalg.norm(lift_on_ground)) + eps
    return hull, margin, lift_on_ground


def _convex_hull_2d(points: np.ndarray):
    """Monotone-chain hull in counter-clockwise order; degenerate sets fail."""
    unique = np.unique(np.asarray(points, dtype=np.float64), axis=0)
    if len(unique) < 3:
        return None
    ordered = unique[np.lexsort((unique[:, 1], unique[:, 0]))]

    def cross(o, a, b):
        return ((a[0] - o[0]) * (b[1] - o[1])
                - (a[1] - o[1]) * (b[0] - o[0]))

    lower = []
    for point in ordered:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0.0:
            lower.pop()
        lower.append(point)
    upper = []
    for point in ordered[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0.0:
            upper.pop()
        upper.append(point)
    hull = np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)
    return hull if len(hull) >= 3 else None


def _inside_expanded_convex_2d(points: np.ndarray, hull: np.ndarray,
                               margin: float) -> np.ndarray:
    """Whether each point is inside a CCW convex hull expanded by a disk."""
    points = np.asarray(points, dtype=np.float64)
    edges = np.roll(hull, -1, axis=0) - hull
    offsets = points[:, None, :] - hull[None, :, :]
    cross = edges[None, :, 0] * offsets[:, :, 1] - edges[None, :, 1] * offsets[:, :, 0]
    limits = -max(float(margin), 0.0) * np.linalg.norm(edges, axis=1)[None, :]
    return np.all(cross >= limits, axis=1)


def _expanded_convex_polygon_2d(hull: np.ndarray, margin: float):
    """Vertices of the outward-offset half-plane hull, or ``None`` if unsafe."""
    hull = np.asarray(hull, dtype=np.float64)
    if hull.ndim != 2 or hull.shape[1] != 2 or len(hull) < 3:
        return None
    if not np.isfinite(hull).all() or not np.isfinite(margin):
        return None
    edges = np.roll(hull, -1, axis=0) - hull
    lengths = np.linalg.norm(edges, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths <= 1e-12):
        return None
    # For a CCW hull, (dy, -dx) points outwards. This is the same line
    # offset used by _inside_expanded_convex_2d, with a tiny extra guard for
    # floating point error in the later screen projection.
    normals = np.column_stack((edges[:, 1], -edges[:, 0])) / lengths[:, None]
    scale = max(1.0, float(np.max(np.abs(hull))))
    offset = max(float(margin), 0.0) + scale * 1e-9
    rhs = np.einsum('ij,ij->i', normals, hull) + offset
    previous_normals = np.roll(normals, 1, axis=0)
    previous_rhs = np.roll(rhs, 1)
    determinant = (previous_normals[:, 0] * normals[:, 1]
                   - previous_normals[:, 1] * normals[:, 0])
    if (not np.isfinite(determinant).all()
            or np.any(np.abs(determinant) <= 1e-10)):
        return None
    x = (previous_rhs * normals[:, 1]
         - previous_normals[:, 1] * rhs) / determinant
    y = (previous_normals[:, 0] * rhs
         - previous_rhs * normals[:, 0]) / determinant
    expanded = np.column_stack((x, y))
    return expanded if np.isfinite(expanded).all() else None


def _screen_hull_sample_candidates(rows: np.ndarray, cols: np.ndarray,
                                   screen_hull: np.ndarray,
                                   offsets: np.ndarray,
                                   screen_epsilon: float = 0.02):
    """Keep each sample inside a conservative convex hull.

    Horizontal scan intervals avoid allocating a point-by-edge array for the
    full candidate set. The small pixel-space epsilon only adds candidates.
    """
    rows, cols = np.asarray(rows), np.asarray(cols)
    if not len(rows):
        per_sample = np.zeros((len(offsets), 0), dtype=bool)
        return per_sample.any(axis=0), per_sample
    y0, y1 = int(rows.min()), int(rows.max())
    scan_rows = np.arange(y0, y1 + 1, dtype=np.float64)
    intervals = {}
    for offset_y in np.unique(offsets[:, 1]):
        scan_y = scan_rows + offset_y
        left = np.full(len(scan_y), np.inf, dtype=np.float64)
        right = np.full(len(scan_y), -np.inf, dtype=np.float64)
        for a, b in zip(screen_hull, np.roll(screen_hull, -1, axis=0)):
            dy = b[1] - a[1]
            if abs(float(dy)) <= 1e-12:
                on_edge = np.abs(scan_y - a[1]) <= screen_epsilon
                if on_edge.any():
                    left[on_edge] = np.minimum(left[on_edge], min(a[0], b[0]))
                    right[on_edge] = np.maximum(right[on_edge], max(a[0], b[0]))
                continue
            valid = ((scan_y >= min(a[1], b[1]) - screen_epsilon)
                     & (scan_y <= max(a[1], b[1]) + screen_epsilon))
            if not valid.any():
                continue
            t = np.clip((scan_y[valid] - a[1]) / dy, 0.0, 1.0)
            x = a[0] + t * (b[0] - a[0])
            left[valid] = np.minimum(left[valid], x)
            right[valid] = np.maximum(right[valid], x)
        intervals[float(offset_y)] = (left, right)

    per_sample = np.zeros((len(offsets), len(rows)), dtype=bool)
    row_index = rows.astype(np.int64, copy=False) - y0
    for sample, (offset_x, offset_y) in enumerate(offsets):
        left, right = intervals[float(offset_y)]
        lo, hi = left[row_index] - screen_epsilon, right[row_index] + screen_epsilon
        sample_x = cols + offset_x
        per_sample[sample] = ((lo <= hi) & (sample_x >= lo)
                              & (sample_x <= hi))
    return per_sample.any(axis=0), per_sample


def _clip_world_polygon_to_view_frustum(world: np.ndarray, M: np.ndarray,
                                        epsilon: float = 1e-8):
    """Clip a convex world-space polygon to the OpenGL clip volume planes.

    Clip distances are linear in world coordinates. The relaxed near/far
    bounds include a tiny numerical margin; the positive-w bound keeps the
    subsequent perspective divide finite. ``None`` indicates unsafe or
    degenerate geometry and asks the caller to use the full candidate path.
    """
    polygon = np.asarray(world, dtype=np.float64)
    matrix = np.asarray(M, dtype=np.float64)
    if (polygon.ndim != 2 or polygon.shape[1] != 3 or len(polygon) < 3
            or matrix.shape != (4, 4) or not np.isfinite(polygon).all()
            or not np.isfinite(matrix).all() or not np.isfinite(epsilon)
            or epsilon <= 0.0):
        return None

    def distances(points):
        clip = vis.to_clip(points, matrix)
        if not np.isfinite(clip).all():
            return None
        return (clip[:, 3] - epsilon,
                clip @ vis._NEAR + epsilon,
                clip[:, 3] - clip[:, 2] + epsilon)

    for plane_index in range(3):
        values = distances(polygon)
        if values is None:
            return None
        signed = values[plane_index]
        clipped = []
        previous = polygon[-1]
        previous_distance = float(signed[-1])
        previous_inside = previous_distance >= 0.0
        for current, current_distance in zip(polygon, signed):
            current_distance = float(current_distance)
            current_inside = current_distance >= 0.0
            if current_inside != previous_inside:
                denominator = previous_distance - current_distance
                if not np.isfinite(denominator) or abs(denominator) <= 1e-15:
                    return None
                t = previous_distance / denominator
                if not np.isfinite(t) or t < -1e-12 or t > 1.0 + 1e-12:
                    return None
                clipped.append(previous + np.clip(t, 0.0, 1.0) * (current - previous))
            if current_inside:
                clipped.append(current)
            previous = current
            previous_distance = current_distance
            previous_inside = current_inside
        if len(clipped) < 3:
            return None
        polygon = np.asarray(clipped, dtype=np.float64)
        if not np.isfinite(polygon).all():
            return None

    clip = vis.to_clip(polygon, matrix)
    if (not np.isfinite(clip).all()
            or np.any(clip[:, 3] <= epsilon * (1.0 - 1e-6))
            or np.any(clip @ vis._NEAR < -epsilon * (1.0 + 1e-6))
            or np.any(clip[:, 3] - clip[:, 2] < -epsilon * (1.0 + 1e-6))):
        return None
    return polygon, clip


def _ground_shadow_screen_candidate_mask(view, rows: np.ndarray,
                                         cols: np.ndarray,
                                         offsets: np.ndarray, z0: float,
                                         light: np.ndarray, texel: float,
                                         caster_hull, centre=None,
                                         radius: float | None = None):
    """Conservative screen-space broad phase; ``None`` means use full path."""
    if caster_hull is None:
        # The exact radial predicate is a circle around centre, so its
        # axis-aligned square is a conservative screen-space envelope even
        # when the depth buffer cannot prove a caster hull (custom packs).
        if centre is None or radius is None or not np.isfinite(radius) or radius < 0:
            return None
        cx, cy = np.asarray(centre, dtype=np.float64)[:2]
        if not np.isfinite([cx, cy]).all():
            return None
        effective = np.array([
            [cx - radius, cy - radius], [cx + radius, cy - radius],
            [cx + radius, cy + radius], [cx - radius, cy + radius],
        ], dtype=np.float64)
    else:
        hull, margin, ground_lift = caster_hull
        lift = np.array([0.0, 0.0, 2.0 * texel]) + light * texel
        # The world-space final predicate tests P.xy + lift.xy + ground_lift.
        # Move that constant to the polygon before projecting it to the camera.
        expanded = _expanded_convex_polygon_2d(hull, margin)
        if expanded is None:
            return None
        effective = expanded - (lift[:2] + ground_lift)[None, :]
    world = np.column_stack((effective, np.full(len(effective), z0)))
    # A finite, well-conditioned plane homography and positive clip/near
    # homography is needed before clipping the envelope to the visible region.
    if _ground_plane_homography(view.M, z0) is None:
        return None
    clipped = _clip_world_polygon_to_view_frustum(world, view.M)
    if clipped is None:
        return None
    _world_clipped, clip = clipped
    h, w = view.index.shape
    sx, sy, _q = vis._screen(clip, w, h, persp=False)
    if not np.isfinite(sx).all() or not np.isfinite(sy).all():
        return None
    screen_hull = _convex_hull_2d(np.column_stack((sx, sy)))
    if screen_hull is None:
        return None
    return _screen_hull_sample_candidates(rows, cols, screen_hull, offsets)


def _unproject_ground_rays(nx: np.ndarray, ny: np.ndarray, Minv: np.ndarray):
    """Unproject matching NDC x/y rays at the near and far clip planes."""
    def unproject(z):
        c = np.stack((nx, ny, np.full_like(nx, z), np.ones_like(nx)), axis=-1)
        p = c @ Minv.T
        return p[..., :3] / p[..., 3:4]

    return unproject(-1.0), unproject(1.0)


def _ground_plane_homography(M: np.ndarray, z0: float):
    """Inverse screen→ground homography and clip-z/w rows, or ``None``."""
    M = np.asarray(M, dtype=np.float64)
    if M.shape != (4, 4) or not np.isfinite(M).all():
        return None
    H = np.array([
        [M[0, 0], M[0, 1], M[0, 2] * z0 + M[0, 3]],
        [M[1, 0], M[1, 1], M[1, 2] * z0 + M[1, 3]],
        [M[3, 0], M[3, 1], M[3, 2] * z0 + M[3, 3]],
    ], dtype=np.float64)
    try:
        if (abs(float(np.linalg.det(H))) <= 1e-12
                or not np.isfinite(np.linalg.cond(H))
                or np.linalg.cond(H) > 1e12):
            return None
        inverse = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None
    z_row = np.array([M[2, 0], M[2, 1], M[2, 2] * z0 + M[2, 3]])
    w_row = H[2].copy()
    return inverse, z_row, w_row


def _ground_shadow_samples_homography(view, rows: np.ndarray, cols: np.ndarray,
                                      offsets: np.ndarray, chunk_size: int,
                                      z0: float, centre: np.ndarray, size: float,
                                      reach: float, L: np.ndarray, texel: float,
                                      pack, caster_hull):
    """Use per-sample screen candidates, falling back to the full batch safely."""
    h, w = view.index.shape
    # Without a proven caster hull, the radial square often covers most of
    # the camera frame. Skip building a dense screen mask and let the full
    # homography route handle isolated ambiguous samples locally.
    if caster_hull is None:
        return _ground_shadow_samples_homography_full(
            view, rows, cols, offsets, chunk_size, z0, centre, size, reach,
            L, texel, pack, caster_hull)
    mask_pair = _ground_shadow_screen_candidate_mask(
        view, rows, cols, offsets, z0, L, texel, caster_hull,
        centre=centre, radius=reach * size)
    if mask_pair is None:
        return _ground_shadow_samples_homography_full(
            view, rows, cols, offsets, chunk_size, z0, centre, size, reach,
            L, texel, pack, caster_hull)
    pixel_keep, sample_keep = mask_pair
    if sample_keep.shape != (len(offsets), len(rows)):
        return _ground_shadow_samples_homography_full(
            view, rows, cols, offsets, chunk_size, z0, centre, size, reach,
            L, texel, pack, caster_hull)
    # Sparse setup and scatter have a fixed cost. If the conservative mask
    # retains most pairs, the single batched NumPy path is faster; choose it
    # without changing candidate membership or output semantics.
    if np.count_nonzero(sample_keep) * 100 > sample_keep.size * 65:
        return _ground_shadow_samples_homography_full(
            view, rows, cols, offsets, chunk_size, z0, centre, size, reach,
            L, texel, pack, caster_hull)
    filtered_rows = rows[pixel_keep]
    filtered_cols = cols[pixel_keep]
    filtered_samples = sample_keep[:, pixel_keep]
    if not len(filtered_rows):
        return np.zeros((len(SAMPLES), h, w), dtype=bool)
    direct = _ground_shadow_samples_homography_sparse(
        view, filtered_rows, filtered_cols, filtered_samples, offsets,
        chunk_size, z0, centre, size, reach, L, texel, pack, caster_hull)
    if direct is not None:
        return direct
    # Invalid homography/depth values must use the old full candidate path.
    return _ground_shadow_samples_homography_full(
        view, rows, cols, offsets, chunk_size, z0, centre, size, reach,
        L, texel, pack, caster_hull)


def _ground_shadow_samples_homography_sparse(
        view, rows: np.ndarray, cols: np.ndarray,
        sample_candidates: np.ndarray, offsets: np.ndarray, chunk_size: int,
        z0: float, centre: np.ndarray, size: float, reach: float,
        L: np.ndarray, texel: float, pack, caster_hull):
    """Evaluate only screen-proven sample/pixel pairs; ``None`` means unsafe."""
    setup = _ground_plane_homography(view.M, z0)
    if setup is None:
        return None
    inverse, z_row, w_row = setup
    if (not np.isfinite(inverse).all() or not np.isfinite(z_row).all()
            or not np.isfinite(w_row).all()):
        return None
    h, w = view.index.shape
    M, _texel, smap = pack
    out = np.zeros((len(SAMPLES), h, w), dtype=bool)
    pixel_chunk = min(max(1, int(chunk_size)), 65536)
    lift = np.array([0.0, 0.0, 2.0 * texel]) + L * texel
    radius = reach * size
    radius_squared = radius * radius

    for start in range(0, len(rows), pixel_chunk):
        stop = min(start + pixel_chunk, len(rows))
        sample_ids, pixel_ids = np.nonzero(sample_candidates[:, start:stop])
        if not len(sample_ids):
            continue
        pixel_ids = pixel_ids + start
        nx = (cols[pixel_ids] + offsets[sample_ids, 0]) / w * 2.0 - 1.0
        ny = 1.0 - (rows[pixel_ids] + offsets[sample_ids, 1]) / h * 2.0
        hx = nx * inverse[0, 0] + ny * inverse[0, 1] + inverse[0, 2]
        hy = nx * inverse[1, 0] + ny * inverse[1, 1] + inverse[1, 2]
        denominator = nx * inverse[2, 0] + ny * inverse[2, 1] + inverse[2, 2]
        clip_z = nx * z_row[0] + ny * z_row[1] + z_row[2]
        clip_w = nx * w_row[0] + ny * w_row[1] + w_row[2]
        # Only numerically ambiguous sample/pixel pairs need the reference
        # ray intersection. A single point near the camera clip boundary must
        # not send every otherwise-safe candidate through the full old pass.
        uncertain = (~np.isfinite(hx) | ~np.isfinite(hy)
                     | ~np.isfinite(denominator)
                     | (np.abs(denominator) <= 1e-12)
                     | ~np.isfinite(clip_z) | ~np.isfinite(clip_w)
                     | (np.abs(clip_w) <= 1e-12))
        ratio = np.full(len(nx), np.nan, dtype=np.float64)
        ratio_ok = ~uncertain
        np.divide(clip_w, denominator, out=ratio, where=ratio_ok)
        uncertain |= ~np.isfinite(ratio) | (ratio <= 1e-9)
        depth = np.full(len(nx), np.nan, dtype=np.float64)
        depth_ok = ~uncertain
        np.divide(clip_z, clip_w, out=depth, where=depth_ok)
        uncertain |= (~np.isfinite(depth) | (np.abs(depth - 1.0) <= 1e-8)
                      | (np.abs(depth + 1.0) <= 1e-8))
        safe = np.flatnonzero(~uncertain)

        if len(safe):
            xy = np.column_stack((hx[safe] / denominator[safe],
                                  hy[safe] / denominator[safe]))
            finite_xy = np.isfinite(xy).all(axis=1)
            if not finite_xy.all():
                uncertain[safe[~finite_xy]] = True
                safe = safe[finite_xy]
                xy = xy[finite_xy]
            if len(safe):
                hit = (depth[safe] > -1.0) & (depth[safe] < 1.0)
                delta = xy - centre[:2]
                if np.isfinite(radius_squared):
                    distance_squared = (delta[:, 0] * delta[:, 0]
                                        + delta[:, 1] * delta[:, 1])
                    within_radius = distance_squared < radius_squared
                    boundary = np.abs(distance_squared - radius_squared) <= (
                        8.0 * np.spacing(np.float64(radius_squared)))
                    if boundary.any():
                        within_radius[boundary] = (
                            np.sqrt(distance_squared[boundary]) < radius)
                else:
                    within_radius = np.linalg.norm(delta, axis=1) < radius
                hit &= within_radius
                if caster_hull is not None:
                    hull, margin, ground_lift = caster_hull
                    candidate_xy = xy + lift[:2] + ground_lift[None, :]
                    hit &= _inside_expanded_convex_2d(
                        candidate_xy, hull, margin)
                selected = safe[np.flatnonzero(hit)]
                if len(selected):
                    selected_hit = np.flatnonzero(hit)
                    world = np.empty((len(selected_hit), 3), dtype=np.float64)
                    world[:, :2] = xy[selected_hit]
                    world[:, 2] = z0
                    world += lift
                    blocked = _blocked(world, M, smap)
                    out[sample_ids[selected], rows[pixel_ids[selected]],
                        cols[pixel_ids[selected]]] = blocked

        ray_pairs = np.flatnonzero(uncertain)
        if len(ray_pairs):
            try:
                inverse_view = np.linalg.inv(view.M)
            except np.linalg.LinAlgError:
                return None
            A, B = _unproject_ground_rays(nx[ray_pairs], ny[ray_pairs],
                                         inverse_view)
            dz = B[:, 2] - A[:, 2]
            valid_dz = np.abs(dz) > 1e-12
            t = np.where(valid_dz,
                         (z0 - A[:, 2]) / np.where(valid_dz, dz, 1.0),
                         -1.0)
            hit = (t > 0.0) & (t < 1.0)
            P = A + t[:, None] * (B - A)
            hit &= np.linalg.norm(P[:, :2] - centre[:2], axis=1) < radius
            world = P + lift
            if caster_hull is not None:
                hull, margin, ground_lift = caster_hull
                candidate_xy = world[:, :2] + ground_lift[None, :]
                hit &= _inside_expanded_convex_2d(candidate_xy, hull, margin)
            selected = np.flatnonzero(hit)
            if len(selected):
                blocked = _blocked(world[selected], M, smap)
                selected_pairs = ray_pairs[selected]
                out[sample_ids[selected_pairs], rows[pixel_ids[selected_pairs]],
                    cols[pixel_ids[selected_pairs]]] = blocked
    return out


def _ground_shadow_samples_homography_full(view, rows: np.ndarray, cols: np.ndarray,
                                           offsets: np.ndarray, chunk_size: int,
                                           z0: float, centre: np.ndarray,
                                           size: float, reach: float,
                                           L: np.ndarray, texel: float,
                                           pack, caster_hull):
    """Sample the full candidate set, using rays only for uncertain pairs."""
    h, w = view.index.shape
    out = np.zeros((len(SAMPLES), h, w), dtype=bool)
    setup = _ground_plane_homography(view.M, z0)
    if setup is None:
        return None
    inverse, z_row, w_row = setup
    if (not np.isfinite(inverse).all() or not np.isfinite(z_row).all()
            or not np.isfinite(w_row).all()):
        return None
    M, _texel, smap = pack
    # A cap keeps the stacked four-sample intermediates below 100 MiB even
    # when the caller requests a larger chunk.
    pixel_chunk = min(max(1, int(chunk_size)), 65536)
    lift = np.array([0.0, 0.0, 2.0 * texel]) + L * texel
    radius = reach * size
    radius_squared = radius * radius
    inverse_view = None
    for start in range(0, len(rows), pixel_chunk):
        stop = min(start + pixel_chunk, len(rows))
        chunk_rows, chunk_cols = rows[start:stop], cols[start:stop]
        nx = (chunk_cols[None, :] + offsets[:, 0, None]) / w * 2.0 - 1.0
        ny = 1.0 - (chunk_rows[None, :] + offsets[:, 1, None]) / h * 2.0
        # Apply the 3×3 screen-to-ground homography component-wise. Stacking
        # NDC into an extra channel only to multiply three short rows creates
        # another four-sample, per-pixel temporary on every chunk.
        hx = nx * inverse[0, 0] + ny * inverse[0, 1] + inverse[0, 2]
        hy = nx * inverse[1, 0] + ny * inverse[1, 1] + inverse[1, 2]
        denominator = nx * inverse[2, 0] + ny * inverse[2, 1] + inverse[2, 2]
        clip_z = nx * z_row[0] + ny * z_row[1] + z_row[2]
        clip_w = nx * w_row[0] + ny * w_row[1] + w_row[2]
        uncertain = (~np.isfinite(hx) | ~np.isfinite(hy)
                     | ~np.isfinite(denominator)
                     | (np.abs(denominator) <= 1e-12)
                     | ~np.isfinite(clip_z) | ~np.isfinite(clip_w)
                     | (np.abs(clip_w) <= 1e-12))
        ratio = np.full_like(denominator, np.nan)
        np.divide(clip_w, denominator, out=ratio, where=~uncertain)
        uncertain |= ~np.isfinite(ratio) | (ratio <= 1e-9)
        depth = np.full_like(clip_z, np.nan)
        np.divide(clip_z, clip_w, out=depth, where=~uncertain)
        uncertain |= (~np.isfinite(depth) | (np.abs(depth - 1.0) <= 1e-8)
                      | (np.abs(depth + 1.0) <= 1e-8))
        xy_x = np.full_like(hx, np.nan)
        xy_y = np.full_like(hy, np.nan)
        np.divide(hx, denominator, out=xy_x, where=~uncertain)
        np.divide(hy, denominator, out=xy_y, where=~uncertain)
        uncertain |= ~np.isfinite(xy_x) | ~np.isfinite(xy_y)

        safe = ~uncertain
        hit = safe & (depth > -1.0) & (depth < 1.0)
        delta_x, delta_y = xy_x - centre[0], xy_y - centre[1]
        distance_squared = delta_x * delta_x + delta_y * delta_y
        within_radius = distance_squared < radius_squared
        # Preserve the reference norm decision for points near the radius.
        boundary = np.abs(distance_squared - radius_squared) <= (
            8.0 * np.spacing(np.float64(radius_squared)))
        if boundary.any():
            within_radius[boundary] = (
                np.hypot(delta_x[boundary], delta_y[boundary]) < radius)
        hit &= within_radius
        if caster_hull is not None and hit.any():
            hull, margin, ground_lift = caster_hull
            candidate_xy = np.stack((xy_x + lift[0] + ground_lift[0],
                                     xy_y + lift[1] + ground_lift[1]), axis=-1)
            inside = np.zeros(hit.shape, dtype=bool)
            inside[hit] = _inside_expanded_convex_2d(
                candidate_xy[hit], hull, margin)
            hit &= inside
        for sample in range(len(SAMPLES)):
            selected = np.flatnonzero(hit[sample])
            if not len(selected):
                continue
            world = np.empty((len(selected), 3), dtype=np.float64)
            world[:, 0] = xy_x[sample, selected]
            world[:, 1] = xy_y[sample, selected]
            world[:, 2] = z0
            world += lift
            out[sample, chunk_rows[selected], chunk_cols[selected]] = _blocked(
                world, M, smap)

        ray_samples, ray_pixels = np.nonzero(uncertain)
        if len(ray_samples):
            if inverse_view is None:
                try:
                    inverse_view = np.linalg.inv(view.M)
                except np.linalg.LinAlgError:
                    return None
                if not np.isfinite(inverse_view).all():
                    return None
            ray_nx, ray_ny = nx[ray_samples, ray_pixels], ny[ray_samples, ray_pixels]
            A, B = _unproject_ground_rays(ray_nx, ray_ny, inverse_view)
            dz = B[:, 2] - A[:, 2]
            valid_dz = np.abs(dz) > 1e-12
            t = np.where(valid_dz,
                         (z0 - A[:, 2]) / np.where(valid_dz, dz, 1.0), -1.0)
            ray_hit = (t > 0.0) & (t < 1.0)
            points = A + t[:, None] * (B - A)
            ray_hit &= np.linalg.norm(points[:, :2] - centre[:2], axis=1) < radius
            world = points + lift
            if caster_hull is not None and ray_hit.any():
                hull, margin, ground_lift = caster_hull
                ray_hit &= _inside_expanded_convex_2d(
                    world[:, :2] + ground_lift[None, :], hull, margin)
            selected = np.flatnonzero(ray_hit)
            if len(selected):
                out[ray_samples[selected], chunk_rows[ray_pixels[selected]],
                    chunk_cols[ray_pixels[selected]]] = _blocked(
                        world[selected], M, smap)
    return out


def cast_shadow(view, normals: np.ndarray, light: np.ndarray, pack=None,
                at=(0.5, 0.5), depth_provider=None) -> np.ndarray:
    """(H, W) bools of the view: the model's pixels the light does not reach
    because something stands between them and it. ``normals``: per
    triangle, turned toward the eye."""
    index, tris = view.index, view.tris
    shadow = np.zeros(index.shape, dtype=bool)
    if not len(tris):
        return shadow
    L = light / max(np.linalg.norm(light), 1e-12)
    M, texel, smap = pack if pack is not None else shadow_map(
        tris, L, depth_provider=depth_provider)
    P, rows, cols = pixel_points(view, index, normals, tris, at)
    if not len(P):
        return shadow
    # Only what faces the light can be shadowed by something else; the
    # rest is in its own shade already.
    n = normals[index[rows, cols]]
    facing = n @ L
    n = np.where((facing < 0)[:, None], -n, n)
    # Lifted off its surface by a couple of texels, so a face does not
    # shadow itself.
    P = P + n * (2.0 * texel) + L * (1.0 * texel)
    shadow[rows, cols] = _blocked(P, M, smap) & (facing > 0.02)
    return shadow


#: Where in a pixel the shadow is looked at: four points, not the centre
#: alone (see :func:`settled`).
SAMPLES = ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75))


def cast_shadow_samples(view, normals: np.ndarray, light: np.ndarray, pack=None,
                        depth_provider=None) -> np.ndarray:
    """Model-shadow masks at all four pixel samples, sharing view setup.

    Each sample uses the same arithmetic and lookup order as
    :func:`cast_shadow`; the visible pixel list, camera inverse, triangle
    normals, plane distances, and light-facing test are computed once. The
    returned array has shape ``(4, H, W)`` in :data:`SAMPLES` order.
    """
    index, tris = view.index, view.tris
    h, w = index.shape
    out = np.zeros((len(SAMPLES), h, w), dtype=bool)
    if not len(tris):
        return out
    rows, cols = np.nonzero(index >= 0)
    if not len(rows):
        return out

    L = light / max(np.linalg.norm(light), 1e-12)
    M, texel, smap = pack if pack is not None else shadow_map(
        tris, L, depth_provider=depth_provider)
    t_idx = index[rows, cols]
    n = normals[t_idx]
    d = np.einsum("ij,ij->i", n, tris[t_idx, 0])
    facing = n @ L
    # A sample on a face turned away from the light is never shadowed by
    # another face. Cull it before unprojecting four sample rays and probing
    # the shadow map; boolean filtering preserves the original pixel order.
    facing_light = facing > 0.02
    if not facing_light.any():
        return out
    rows, cols = rows[facing_light], cols[facing_light]
    n, d, facing = n[facing_light], d[facing_light], facing[facing_light]
    Minv = np.linalg.inv(view.M)
    oriented = n  # every remaining sample faces the light

    for sample, at in enumerate(SAMPLES):
        nx = (cols + at[0]) / w * 2.0 - 1.0
        ny = 1.0 - (rows + at[1]) / h * 2.0

        def unproject(z):
            c = np.stack([nx, ny, np.full_like(nx, z), np.ones_like(nx)], axis=1)
            p = c @ Minv.T
            return p[:, :3] / p[:, 3:4]

        A, B = unproject(-1.0), unproject(1.0)
        D = B - A
        den = np.einsum("ij,ij->i", n, D)
        den = np.where(np.abs(den) < 1e-15, 1e-15, den)
        t = (d - np.einsum("ij,ij->i", n, A)) / den
        P = A + t[:, None] * D
        P = P + oriented * (2.0 * texel) + L * texel
        out[sample, rows, cols] = _blocked(P, M, smap) & (facing > 0.02)
    return out


def ground_shadow_samples(view, light: np.ndarray, reach: float = 4.0, pack=None,
                          depth_provider=None, chunk_size: int = 32768,
                          caster_hull_provider=None) -> np.ndarray:
    """Ground shadow masks at all four pixel samples, sharing view setup.

    The single-sample implementation remains the reference path. This path
    batches the four sample coordinates and reuses the ground level, camera
    inverse, model bounds, and shadow map setup that are identical per sample.
    The returned array has shape ``(4, H, W)`` in :data:`SAMPLES` order.
    """
    index, tris = view.index, view.tris
    h, w = index.shape
    out = np.zeros((len(SAMPLES), h, w), dtype=bool)
    if not len(tris) or light[2] <= 1e-3:
        return out
    L = light / max(np.linalg.norm(light), 1e-12)
    z0 = ground_level(tris)
    pts = tris.reshape(-1, 3)
    centre = (pts.min(axis=0) + pts.max(axis=0)) / 2.0
    size = max(float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))), 1e-6)
    M, texel, smap = pack if pack is not None else shadow_map(
        tris, L, depth_provider=depth_provider)
    y0, x0, y1, x1 = _ground_shadow_pixel_bounds(
        view, tris, M, smap, L, z0, reach, centre, size, texel)
    if y1 <= y0 or x1 <= x0:
        return out
    caster_hull = (caster_hull_provider(tris, M, smap, L, z0, texel)
                   if caster_hull_provider is not None else
                   _ground_shadow_caster_hull(tris, M, smap, L, z0, texel))
    local_rows, local_cols = np.nonzero(index[y0:y1, x0:x1] < 0)
    if not len(local_rows):
        return out
    rows, cols = local_rows + y0, local_cols + x0
    offsets = np.asarray(SAMPLES, dtype=np.float64)
    direct = _ground_shadow_samples_homography(
        view, rows, cols, offsets, chunk_size, z0, centre, size, reach,
        L, texel, (M, texel, smap), caster_hull)
    if direct is not None:
        return direct

    Minv = np.linalg.inv(view.M)
    nx = (cols[None, :] + offsets[:, 0, None]) / w * 2.0 - 1.0
    ny = 1.0 - (rows[None, :] + offsets[:, 1, None]) / h * 2.0

    # Chunk pixels to keep the four-sample temporary arrays bounded on large
    # renders while still doing each shared transform only once.
    ray_chunk = min(max(1, int(chunk_size)), 131072)
    for start in range(0, len(rows), ray_chunk):
        stop = min(start + ray_chunk, len(rows))
        nx_chunk, ny_chunk = nx[:, start:stop], ny[:, start:stop]

        A, B = _unproject_ground_rays(nx_chunk, ny_chunk, Minv)
        dz = B[:, :, 2] - A[:, :, 2]
        t = np.where(np.abs(dz) > 1e-12,
                     (z0 - A[:, :, 2]) / np.where(np.abs(dz) > 1e-12, dz, 1.0),
                     -1.0)
        hit = (t > 0.0) & (t < 1.0)
        P = A + t[:, :, None] * (B - A)
        hit &= np.linalg.norm(P[:, :, :2] - centre[:2], axis=2) < reach * size
        for sample in range(len(SAMPLES)):
            selected = np.flatnonzero(hit[sample])
            if not len(selected):
                continue
            world = P[sample, selected] + np.array([0.0, 0.0, 2.0 * texel]) + L * texel
            if caster_hull is not None:
                hull, margin, ground_lift = caster_hull
                candidate_xy = world[:, :2] + ground_lift
                inside = _inside_expanded_convex_2d(candidate_xy, hull, margin)
                selected, world = selected[inside], world[inside]
                if not len(selected):
                    continue
            out[sample, rows[start + selected], cols[start + selected]] = _blocked(
                world, M, smap)
    return out


def _box_sum3_accumulator_dtype(shape, max_value: int = 4):
    """Choose a prefix-sum integer wide enough for the full image total."""
    maximum_total = int(shape[0]) * int(shape[1]) * int(max_value)
    return np.int64 if maximum_total > np.iinfo(np.int32).max else np.int32


def _box_sum3_edge(values: np.ndarray) -> np.ndarray:
    """3×3 sum with edge replication and a safe integer accumulator."""
    values = np.asarray(values)
    dtype = _box_sum3_accumulator_dtype(values.shape, max_value=4)
    source = values.astype(dtype, copy=False)
    horizontal = np.pad(source, ((0, 0), (1, 1)), mode='edge')
    horizontal = ((horizontal[:, :-2] + horizontal[:, 1:-1])
                  + horizontal[:, 2:])
    vertical = np.pad(horizontal, ((1, 1), (0, 0)), mode='edge')
    return (vertical[:-2, :] + vertical[1:-1, :]) + vertical[2:, :]


def settled_samples(shades: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Settle four bool masks with integer coverage and edge-padded sums."""
    if shades.shape != (len(SAMPLES), *region.shape):
        raise ValueError('sample masks must have shape (4, H, W) matching region')
    reg = np.asarray(region, dtype=np.int32)
    h, w = reg.shape
    out = np.zeros((h, w), dtype=bool)
    if not h or not w:
        return out

    # Only a pixel with at least one shaded sample inside the region can
    # contribute to a settled pixel. The 3x3 sums add one pixel of support;
    # the extra pixel keeps artificial crop edges outside any potentially
    # covered output, preserving edge replication at the actual frame edge.
    affected = np.any(shades, axis=0) & (reg != 0)
    rows, cols = np.nonzero(affected)
    if not len(rows):
        return out
    y0, y1 = max(0, int(rows.min()) - 2), min(h, int(rows.max()) + 3)
    x0, x1 = max(0, int(cols.min()) - 2), min(w, int(cols.max()) + 3)
    box = np.s_[y0:y1, x0:x1]
    local_reg = reg[box]
    coverage_count = np.sum(shades[:, box[0], box[1]], axis=0, dtype=np.int32)
    covered_count = _box_sum3_edge(coverage_count * local_reg)
    region_count = _box_sum3_edge(local_reg)
    out[box] = (region[box] & (covered_count >= 2 * region_count))
    return out


def settled(shade, region: np.ndarray) -> np.ndarray:
    """A shadow that a hand would draw, from ``shade(at)`` (the (H, W)
    bools of a shadow looked at the point ``at`` of every pixel): looked
    at four points of each pixel, the share in shadow averaged with the
    pixels around within ``region`` (the model, or the ground), and shadow
    where half or more is. A railing's bars cast stripes finer than the
    pixels: looked at once per pixel they came out as a grid of dots (a
    moiré); averaged they give the band one shade. A shadow wider than a
    pixel or two keeps its edge where it was."""
    return settled_samples(np.stack([shade(at) for at in SAMPLES]), region)

