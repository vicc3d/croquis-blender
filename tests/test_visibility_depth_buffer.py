"""Exact reference checks for the CPU depth rasterizer's large-box path."""

import numpy as np

from croquis_blender.core.visibility import depth_buffer


def _meshgrid_reference(tris, width, height):
    """The pre-broadcast scalar raster loop, kept as a tiny test oracle."""
    zbuf = np.full((height, width), -np.inf, dtype=np.float64)
    index = np.full((height, width), -1, dtype=np.int64)
    for tid, tri in enumerate(tris):
        # Identity clip transform, orthographic projection.
        X = (tri[:, 0] * 0.5 + 0.5) * width
        Y = (0.5 - tri[:, 1] * 0.5) * height
        Q = -tri[:, 2]
        x0 = max(0, int(np.floor(X.min())))
        x1 = min(width, int(np.ceil(X.max()) + 1))
        y0 = max(0, int(np.floor(Y.min())))
        y1 = min(height, int(np.ceil(Y.max()) + 1))
        area = ((X[1] - X[0]) * (Y[2] - Y[0])
                - (X[2] - X[0]) * (Y[1] - Y[0]))
        if x1 <= x0 or y1 <= y0 or abs(area) <= 1e-12:
            continue
        xs = np.arange(x0, x1) + 0.5
        ys = np.arange(y0, y1) + 0.5
        px, py = np.meshgrid(xs, ys)
        ax, bx, cx = X
        ay, by, cy = Y
        w0 = ((bx - px) * (cy - py) - (cx - px) * (by - py)) / area
        w1 = ((cx - px) * (ay - py) - (ax - px) * (cy - py)) / area
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue
        q = w0 * Q[0] + w1 * Q[1] + w2 * Q[2]
        block = zbuf[y0:y1, x0:x1]
        nearer = inside & (q > block)
        block[nearer] = q[nearer]
        index[y0:y1, x0:x1][nearer] = tid
    return zbuf, index


def test_large_triangle_broadcast_matches_meshgrid_reference_and_tie_order():
    # Every triangle has a box larger than the 32 px batch path. The first two
    # are coplanar and coincident, so the stable first-triangle tie behavior
    # is checked alongside exact depth parity.
    tris = np.array([
        [[-0.93, -0.86, 0.25], [0.91, -0.78, 0.25], [-0.08, 0.94, 0.25]],
        [[-0.93, -0.86, 0.25], [0.91, -0.78, 0.25], [-0.08, 0.94, 0.25]],
        [[-0.72, -0.69, -0.2], [0.75, -0.63, -0.2], [0.02, 0.77, -0.2]],
    ], dtype=np.float64)
    expected_z, expected_index = _meshgrid_reference(tris, 97, 83)
    actual_z, actual_index = depth_buffer(tris, np.eye(4), 97, 83, False)
    np.testing.assert_array_equal(actual_z, expected_z)
    np.testing.assert_array_equal(actual_index, expected_index)
    assert np.any(actual_index == 0)
    assert not np.any(actual_index == 1)


def _small_batch_reference(tris, width, height):
    """Original batched reduction without the prefilter, for parity checks."""
    zbuf = np.full((height, width), -np.inf, dtype=np.float64)
    index = np.full((height, width), -1, dtype=np.int64)
    x, y, q = (tris[:, :, 0] * 0.5 + 0.5) * width, \
        (0.5 - tris[:, :, 1] * 0.5) * height, -tris[:, :, 2]
    x0 = np.clip(np.floor(x.min(axis=1)).astype(np.int64), 0, width)
    x1 = np.clip(np.ceil(x.max(axis=1)).astype(np.int64) + 1, 0, width)
    y0 = np.clip(np.floor(y.min(axis=1)).astype(np.int64), 0, height)
    y1 = np.clip(np.ceil(y.max(axis=1)).astype(np.int64) + 1, 0, height)
    area = ((x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0])
            - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0]))
    live = (x1 > x0) & (y1 > y0) & (np.abs(area) > 1e-12)
    side = np.maximum(x1 - x0, y1 - y0)
    done = ~live
    zf, xf = zbuf.reshape(-1), index.reshape(-1)
    for size in (2, 4, 8, 16, 32):
        group = np.nonzero(live & ~done & (side <= size))[0]
        done[group] = True
        oy, ox = np.divmod(np.arange(size * size), size)
        step = max(1, 4_000_000 // (size * size))
        for start in range(0, len(group), step):
            g = group[start:start + step]
            px = x0[g, None] + ox[None, :]
            py = y0[g, None] + oy[None, :]
            cx, cy = px + 0.5, py + 0.5
            x0v, x1v, x2v = x[g, 0, None], x[g, 1, None], x[g, 2, None]
            y0v, y1v, y2v = y[g, 0, None], y[g, 1, None], y[g, 2, None]
            a = area[g, None]
            w0 = ((x1v - cx) * (y2v - cy) - (x2v - cx) * (y1v - cy)) / a
            w1 = ((x2v - cx) * (y0v - cy) - (x0v - cx) * (y2v - cy)) / a
            w2 = 1.0 - w0 - w1
            ok = ((w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
                  & (px < x1[g, None]) & (py < y1[g, None]))
            if not ok.any():
                continue
            values = (w0 * q[g, 0, None] + w1 * q[g, 1, None]
                      + w2 * q[g, 2, None])[ok]
            pix = (py * width + px)[ok]
            tri = np.broadcast_to(g[:, None], ok.shape)[ok]
            np.maximum.at(zf, pix, values)
            win = values >= zf[pix]
            xf[pix[win]] = tri[win]
    return zbuf, index


def test_small_batches_prefilter_preserves_occlusion_and_tie_ids():
    shape = np.array([
        [-0.35, -0.30], [0.35, -0.30], [0.00, 0.36],
    ], dtype=np.float64)
    tris = np.array([
        np.column_stack((shape, np.full(3, 0.20))),
        np.column_stack((shape, np.full(3, 0.20))),  # equal-depth later ID wins
        np.column_stack((shape, np.full(3, -0.25))), # nearer occluder
        np.column_stack((shape, np.full(3, 0.60))),  # fully rejected behind it
    ])
    expected_z, expected_index = _small_batch_reference(tris, 48, 48)
    actual_z, actual_index = depth_buffer(tris, np.eye(4), 48, 48, False)
    np.testing.assert_array_equal(actual_z, expected_z)
    np.testing.assert_array_equal(actual_index, expected_index)
    depth_only, no_index = depth_buffer(
        tris, np.eye(4), 48, 48, False, include_index=False)
    np.testing.assert_array_equal(depth_only, expected_z)
    assert no_index is None
    assert np.any(actual_index == 2)
    assert not np.any(actual_index == 0)
    assert not np.any(actual_index == 1)
    assert not np.any(actual_index == 3)
