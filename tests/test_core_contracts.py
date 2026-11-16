"""CPython-only import and value contracts; intentionally runs without bpy."""
import sys

import numpy as np
import pytest

import croquis_blender.core
from croquis_blender.rendering import (
    RenderFrame, RenderRequest, SceneSnapshot, SnapshotMeshInstance,
)


def test_core_import_does_not_load_blender_integration():
    assert "bpy" not in sys.modules
    assert "croquis_blender.ops" not in sys.modules
    assert "croquis_blender.props" not in sys.modules


def test_snapshot_owns_geometry_and_exposes_read_only_arrays():
    source = np.arange(18, dtype=np.float64).reshape(2, 3, 3)
    snapshot = SceneSnapshot(source)
    source[:] = -1
    assert snapshot.triangles[0, 0, 0] == 0
    with pytest.raises(ValueError):
        snapshot.triangles[0, 0, 0] = 3


def test_snapshot_preserves_world_contract_and_reuses_capture_owned_buffers():
    triangles = np.arange(36, dtype=np.float64).reshape(4, 3, 3)
    hard_edges = np.arange(12, dtype=np.float64).reshape(2, 2, 3)
    asset = type("MeshAsset", (), {})()
    asset.key = b"shared mesh"
    asset.vertices = np.arange(15, dtype=np.float64).reshape(5, 3)
    asset.triangles = np.array(((0, 1, 2), (2, 3, 4)), dtype=np.int32)
    asset.vertices.setflags(write=False)
    asset.triangles.setflags(write=False)
    matrix_a = np.eye(4)
    matrix_b = np.eye(4)
    matrix_b[0, 3] = 3
    snapshot = SceneSnapshot.from_owned_arrays(
        triangles=triangles,
        hard_edges=hard_edges,
        soft_edges=np.zeros((0, 2, 3)),
        soft_normals=np.zeros((0, 2, 3)),
        local_assets=(asset,),
        instances=(
            SnapshotMeshInstance(0, matrix_a, 0, 2),
            SnapshotMeshInstance(0, matrix_b, 2, 2),
        ),
        local_geometry_complete=True,
        revision=17,
    )
    # Transfer-of-ownership avoids a second full-size world-array allocation.
    assert np.shares_memory(snapshot.triangles, triangles)
    assert np.shares_memory(snapshot.hard_edges, hard_edges)
    assert snapshot.triangles.shape == (4, 3, 3)
    assert snapshot.local_assets == (asset,)
    assert [instance.asset_index for instance in snapshot.instances] == [0, 0]
    assert [(instance.triangle_offset, instance.triangle_count)
            for instance in snapshot.instances] == [(0, 2), (2, 2)]
    assert snapshot.local_geometry_complete
    assert snapshot.revision == 17
    assert not snapshot.triangles.flags.writeable
    assert not snapshot.instances[0].matrix.flags.writeable
    with pytest.raises(ValueError):
        snapshot.instances[0].matrix[0, 0] = 2


def test_snapshot_rejects_instance_ranges_outside_world_triangles():
    asset = type("MeshAsset", (), {})()
    asset.key = b"mesh"
    asset.vertices = np.zeros((3, 3), dtype=np.float64)
    asset.triangles = np.zeros((2, 3), dtype=np.int32)
    asset.vertices.setflags(write=False)
    asset.triangles.setflags(write=False)
    with pytest.raises(ValueError, match="range exceeds world geometry"):
        SceneSnapshot(
            np.zeros((2, 3, 3)), local_assets=(asset,),
            instances=(SnapshotMeshInstance(0, np.eye(4), 1, 2),),
        )


def test_snapshot_requires_immutable_assets_and_complete_ordered_coverage():
    writable_asset = type("MeshAsset", (), {})()
    writable_asset.key = b"writable"
    writable_asset.vertices = np.zeros((3, 3), dtype=np.float64)
    writable_asset.triangles = np.zeros((1, 3), dtype=np.int32)
    with pytest.raises(ValueError, match="contiguous, immutable"):
        SceneSnapshot(np.zeros((1, 3, 3)), local_assets=(writable_asset,))

    asset = type("MeshAsset", (), {})()
    asset.key = b"immutable"
    asset.vertices = np.zeros((3, 3), dtype=np.float64)
    asset.triangles = np.zeros((1, 3), dtype=np.int32)
    asset.vertices.setflags(write=False)
    asset.triangles.setflags(write=False)
    with pytest.raises(ValueError, match="cover world geometry in order"):
        SceneSnapshot(
            np.zeros((2, 3, 3)), local_assets=(asset,),
            instances=(SnapshotMeshInstance(0, np.eye(4), 1, 1),),
            local_geometry_complete=True,
        )


def test_render_request_rejects_invalid_width_and_purpose():
    assert RenderRequest(1920).purpose == "diagnostic"
    with pytest.raises(ValueError):
        RenderRequest(0)
    with pytest.raises(ValueError):
        RenderRequest(1, purpose="unknown")


def test_render_frame_reports_gpu_residency_from_texture():
    assert not RenderFrame(generation=1).is_gpu_resident
    assert RenderFrame(generation=1, texture=object()).is_gpu_resident


def test_gpu_renderer_reuses_only_exact_simplification_inputs():
    from croquis_blender.core import strokes
    from croquis_blender.rendering.gpu.renderer import GpuRenderer

    renderer = GpuRenderer()
    original = strokes.simplify
    calls = []

    def counted(segs, outlines, height):
        calls.append(1)
        return original(segs, outlines, height)

    a = np.array([[i * 3., 0., i * 3. + 2., 1.] for i in range(12)])
    b = a.copy()
    b[:, 1] = 4.
    outline = np.arange(len(a)) % 3 == 0
    strokes.simplify = counted
    try:
        a_first = renderer._simplified_for("A", a, outline, 1000)
        b_first = renderer._simplified_for("B", b, outline, 1000)
        a_second = renderer._simplified_for("A", a.copy(), outline.copy(), 1000)
        for actual, expected in zip(a_first, a_second):
            np.testing.assert_array_equal(actual, expected)
        assert len(calls) == 2
        assert renderer._simplified_cache_hits == 1

        changed = a.copy()
        changed[0, 0] = np.nextafter(changed[0, 0], np.inf)
        renderer._simplified_for("A", changed, outline, 1000)
        assert len(calls) == 3
    finally:
        strokes.simplify = original
        renderer.close()


def test_cached_plane_order_is_exact_across_camera_sides_and_geometry_revisions():
    from croquis_blender.core import marker
    from croquis_blender.rendering.preparation import GeometryPreparation
    from croquis_blender.scene_view import Camera

    rng = np.random.default_rng(41)
    triangles = rng.normal(size=(253, 3, 3))
    # Duplicate planes, opposite winding and a degenerate face exercise key
    # merging and signed zero. IDs influence the marker's random texture.
    triangles = np.concatenate((triangles, triangles[:16], triangles[:16, ::-1],
                                np.zeros((1, 3, 3))))
    index = rng.integers(-1, len(triangles), size=(19, 27))
    preparation = GeometryPreparation().prepare(triangles, ('geometry', 1))
    for perspective in (False, True):
        for eye in ((6, -4, 3), (-6, 4, -3), (0, 0, 0)):
            matrix = np.eye(4)
            matrix[:3, 3] = -np.array(eye)
            camera = Camera(np.eye(4), matrix, perspective, 27/19)
            light = np.array((.5, -.2, .8))
            expected = marker.face_values(index, triangles, camera, light)
            actual = preparation.face_values(index, triangles, camera, light)
            for a, b in zip(actual, expected):
                np.testing.assert_array_equal(a, b)
    preparation.prepare(triangles, ('geometry', 1))
    assert (preparation.hits, preparation.misses) == (1, 1)
    changed = triangles.copy()
    changed[0, 0] += .37
    preparation.prepare(changed, ('geometry', 2))
    assert preparation.misses == 2
    for a, b in zip(preparation.face_values(index, changed, camera, light),
                    marker.face_values(index, changed, camera, light)):
        np.testing.assert_array_equal(a, b)


def test_geometry_preparation_lru_matches_fresh_data_and_bounds_payload_bytes():
    from croquis_blender.core import marker
    from croquis_blender.rendering.preparation import GeometryPreparation
    from croquis_blender.scene_view import Camera

    rng = np.random.default_rng(4207)
    base = rng.normal(size=(40, 3, 3))
    triangles_a = np.concatenate((base, base[:6], base[6:12, ::-1]))
    triangles_b = triangles_a.copy()
    triangles_b[:, :, 0] += 0.375
    triangles_c = triangles_a.copy()
    triangles_c[:, :, 1] -= 0.625

    def payload_bytes(preparation):
        return GeometryPreparation._entry_bytes((
            preparation.normals, preparation.centres, preparation.distances,
            preparation.positive, preparation.negative, preparation.bounds,
            preparation._key_count, preparation.ground_z))

    def assert_same_geometry(actual, expected):
        for name in ("normals", "centres", "distances", "positive", "negative"):
            np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
        for left, right in zip(actual.bounds, expected.bounds):
            np.testing.assert_array_equal(left, right)
        assert actual.ground_z == expected.ground_z
        assert actual._key_count == expected._key_count

    fresh_a = GeometryPreparation().prepare(triangles_a, ("fresh", "a"))
    fresh_b = GeometryPreparation().prepare(triangles_b, ("fresh", "b"))
    fresh_c = GeometryPreparation().prepare(triangles_c, ("fresh", "c"))
    size_a, size_b, size_c = map(payload_bytes, (fresh_a, fresh_b, fresh_c))

    # Two opposed coplanar faces require exact material-ID resolution. Moving
    # one face separates its plane while keeping the material-key token same.
    face = np.asarray([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    overlap = np.stack((face, face[::-1]))
    separated = overlap.copy()
    separated[1, :, 2] += 1.0
    fresh_overlap = GeometryPreparation().prepare(overlap, "fresh-overlap")
    cache = GeometryPreparation(max_bytes=size_a + size_b, max_entries=2)
    cache.prepare(overlap, "overlap")
    colour = np.array([0, 1])
    tone = np.array([.8, .8])
    assert cache.needs_material_resolution(colour, tone, "same-layout")
    cache.prepare(separated, "separated")
    assert not cache.needs_material_resolution(colour, tone, "same-layout")
    cache.prepare(overlap, "overlap")
    assert_same_geometry(cache, fresh_overlap)
    assert (cache.hits, cache.misses) == (1, 2)
    assert cache.needs_material_resolution(colour, tone, "same-layout")

    matrix = np.eye(4)
    matrix[:3, 3] = (-4.0, 2.0, -3.0)
    camera = Camera(np.eye(4), matrix, True, 1.0)
    index = np.asarray([[0, 1, -1], [1, 0, 1]], dtype=np.int64)
    light = np.asarray((.5, -.2, .8))
    for left, right in zip(cache.face_values(index, overlap, camera, light),
                           fresh_overlap.face_values(index, overlap, camera, light)):
        np.testing.assert_array_equal(left, right)

    # Clear the small fixture cache and exercise byte accounting/eviction with
    # three equal-shaped geometry entries and a two-entry LRU.
    cache.clear()
    cache = GeometryPreparation(max_bytes=size_a + size_b, max_entries=2)
    cache.prepare(triangles_a, "a")
    cache.prepare(triangles_b, "b")
    assert cache._bytes == size_a + size_b
    cache.prepare(triangles_a, "a")  # Make A newer than B.
    cache.prepare(triangles_c, "c")
    assert list(cache._items) == ["a", "c"]
    assert len(cache._items) <= 2
    assert cache._bytes <= cache.max_bytes
    cache.prepare(triangles_b, "b")
    assert cache.misses == 4
    assert cache._bytes <= cache.max_bytes
    assert_same_geometry(cache, fresh_b)
    assert size_c == size_a


def test_collinear_merge_preserves_reference_group_order_and_extreme_cells(monkeypatch):
    from croquis_blender.core import visibility
    rng = np.random.default_rng(123)
    segments = rng.integers(-1000, 1000, (8000, 4)).astype(np.float64) / 4
    segments[4000:, :2] = segments[:4000, 2:]
    outlines = rng.random(len(segments)) > .4
    actual = visibility.merge_collinear(segments, outlines, tol=1.5)

    def reference_groups(cells):
        _, ids, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
        return ids.reshape(-1), counts

    with monkeypatch.context() as scope:
        scope.setattr(visibility, '_cell_groups', reference_groups)
        expected = visibility.merge_collinear(segments, outlines, tol=1.5)
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b)
    extremes = np.array([[-2**62, 2**62], [2**62, -2**62], [-2**62, 2**62]], np.int64)
    for a, b in zip(visibility._cell_groups(extremes), reference_groups(extremes)):
        np.testing.assert_array_equal(a, b)


def test_material_surface_ambiguity_tracks_material_and_geometry_revisions():
    from croquis_blender.rendering.preparation import GeometryPreparation
    # Two opposite windings of the same imported sheet: a camera can see
    # either side, and hardware depth ties must not change its paint.
    triangle = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    triangles = np.stack((triangle, triangle[::-1]))
    prep = GeometryPreparation().prepare(triangles, 'coincident')
    colour = np.array([0, 1])
    tone = np.array([.8, .8])
    assert prep.needs_material_resolution(colour, tone, 'two paints')
    assert prep.needs_material_resolution(colour, tone, 'two paints')
    assert not prep.needs_material_resolution(np.array([0, 0]), tone, 'one paint')
    assert prep.needs_material_resolution(np.array([-1, -1]), np.array([.2, .8]), 'two greys')
    separated = triangles.copy()
    separated[1, :, 2] += 1
    prep.prepare(separated, 'separated')
    assert not prep.needs_material_resolution(colour, tone, 'two paints')


def _marker_paint_uncached_reference(base, values, plane, angles, style, scale,
                                    colour, tone, jitter):
    """Straightforward per-pass marker implementation for pixel parity tests."""
    from croquis_blender.core import marker as mk

    h, w = values.shape
    dx = int(round(style.offset * scale * 0.8))
    dy = int(round(style.offset * scale * 0.6))
    vals = mk._shift(values, dx, dy, -1)
    pl = mk._shift(plane, dx, dy, -1)
    ang = angles if jitter is None else angles + jitter[:len(angles)]
    angle_px = np.where(pl >= 0, ang[np.clip(pl, 0, len(ang) - 1)], ang[-1])
    mode = mk.colour_mode(style)
    rough = mk._noise((h, w), 18.0 * scale, 11)
    r = max(1, int(round(3.0 * scale)))
    out = base.copy()
    nib = max(4.0, style.width * scale)
    grid = np.mgrid[0:h, 0:w].astype(np.float64)
    streak = mk._noise((h, w), nib * 0.35, 5)

    def lay(ind, tint, seed, turn, strength, skip=0.0):
        rows = np.nonzero(ind.any(axis=1))[0]
        if not len(rows):
            return
        cols = np.nonzero(ind.any(axis=0))[0]
        margin = r + 2
        y0, y1 = max(0, rows[0] - margin), min(h, rows[-1] + margin + 1)
        x0, x1 = max(0, cols[0] - margin), min(w, cols[-1] + margin + 1)
        box = (slice(y0, y1), slice(x0, x1))
        soft = mk._box_blur(ind[box].astype(np.float64), r) \
            + (rough[box] - 0.5) * 0.25
        ink = mk._marker_pass(soft, angle_px[box] + turn, pl[box], nib,
                              seed, skip, (grid[0][box], grid[1][box]),
                              streak[box])
        alpha = np.clip(ink * strength, 0.0, 1.0)[:, :, None]
        tint_rgb = np.array(tint, dtype=np.float64)[None, None, :] / 255.0
        out[box] *= 1.0 - alpha * (1.0 - tint_rgb)

    col = mk._shift(colour, dx, dy, -1) if colour is not None else None
    if col is not None and mode == 'colour':
        from croquis_blender.core.palette import MARKERS
        for k in np.unique(col[col >= 0]):
            here = col == k
            lit = here & (vals == 0)
            lay(lit, MARKERS[int(k)], 101 + int(k), -0.05, 0.6, skip=0.4)
            lay(here & ~lit, MARKERS[int(k)], 131 + int(k), -0.05, 0.85)
    mid, dark = mk.tone_masks(
        mk._shift(tone, dx, dy, -1.0) if tone is not None else None,
        col, mode)
    if mid is not None:
        lay(mid | dark, mk.LIGHT_GREY, 71, 0.03, 0.62 * style.strength)
        lay(dark, mk.DARK_GREY, 73, -0.08, 0.7 * style.strength)
        lay(dark, mk.DARK_GREY, 79, 0.1, 0.55 * style.strength)
    if mode == 'contrast':
        passes = [(lambda v: v == 2, mk.CONTRAST_DARK, 37, 0.12),
                  (lambda v: v == 2, mk.CONTRAST_DARK, 41, -0.1),
                  (lambda v: v == 3, mk.CONTRAST_SHADOW, 53, 0.06),
                  (lambda v: v == 3, mk.CONTRAST_SHADOW, 59, -0.1)]
    else:
        passes = [(lambda v: (v == 1) | (v == 2), mk.LIGHT_GREY, 21, 0.0),
                  (lambda v: v == 2, mk.DARK_GREY, 37, 0.12),
                  (lambda v: v == 3, mk.SHADOW_GREY, 53, 0.06),
                  (lambda v: v == 3, mk.SHADOW_GREY, 59, -0.1)]
    for test, tint, seed, turn in passes:
        lay(test(vals), tint, seed, turn, 0.62 * style.strength)
    return out


def test_colour_marker_reuses_pass_preparation_with_exact_pixels():
    from croquis_blender.core import marker as mk, presets

    h, w = 64, 80
    values = np.full((h, w), -1, dtype=np.int8)
    values[4:38, 3:35] = 0
    values[11:47, 20:57] = 1
    values[20:55, 42:76] = 2
    values[36:61, 8:53] = 3
    plane = np.full((h, w), -1, dtype=np.int64)
    plane[4:38, 3:35] = 0
    plane[11:47, 20:57] = 1
    plane[20:55, 42:76] = 2
    plane[36:61, 8:53] = 3
    colour = np.full((h, w), -1, dtype=np.int16)
    colour[4:30, 3:30] = 0
    colour[15:45, 23:55] = 1
    colour[28:57, 46:76] = 2
    tone = np.full((h, w), -1.0, dtype=np.float64)
    tone[17:34, 28:48] = 0.3
    tone[30:50, 51:70] = 0.56
    angles = np.array([0.13, -0.27, 0.39, -0.08], dtype=np.float64)
    jitter = np.array([0.02, -0.04, 0.07, -0.03], dtype=np.float64)
    base = np.random.default_rng(812).uniform(190.0, 255.0, (h, w, 3))
    settings = presets.apply_preset(presets.DEFAULTS, 'colour_marker')
    style = presets.marker_style(settings)

    actual = mk.paint(base, values, plane, angles, style, 1.0,
                      colour=colour, tone=tone, jitter=jitter)
    in_place = mk.paint(base.copy(), values, plane, angles, style, 1.0,
                        colour=colour, tone=tone, jitter=jitter, _in_place=True)
    expected = _marker_paint_uncached_reference(
        base, values, plane, angles, style, 1.0, colour, tone, jitter)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(in_place, expected)


def test_vectorized_stroke_seeds_match_scalar_and_preserve_strokes(monkeypatch):
    from croquis_blender.core import strokes

    rng = np.random.default_rng(931)
    segs = rng.uniform(-1e9, 1e9, (257, 4))
    segs = np.vstack((segs, np.array([
        [0.5, -0.5, 1.5, -1.5],
        [2.5, -2.5, 3.5, -3.5],
        [4294967296.0, -4294967296.0, 4294967297.0, -4294967297.0],
    ])))
    for salt in (1, 2, 0x1_0000_0003):
        expected_seeds = np.asarray([strokes._seed(seg, salt) for seg in segs],
                                    dtype=np.uint64)
        np.testing.assert_array_equal(strokes._seeds(segs, salt), expected_seeds)
    wide = np.array([[9223372036854775808.0, 0, 1, 0]])
    np.testing.assert_array_equal(
        strokes._seeds(wide, 1), np.asarray([strokes._seed(wide[0], 1)], np.uint64))

    drawing = np.array([
        [0., 0., 50., 0.], [50., 0., 50., 45.], [50., 45., 0., 45.],
        [0., 45., 0., 0.], [0., 0., 50., 45.], [50., 0., 0., 45.],
        [12.5, 3.5, 38.5, 41.5], [6., 20., 44., 20.],
    ])
    style = strokes.LineStyle(hand=0.72, width=1.8, double_stroke=True,
                              breaks=True, overshoot=1.1)
    expected_strokes = strokes.strokes_for(drawing, None, style, 1000.0)
    scalar_vectorizer = lambda segments, salt: np.asarray(
        [strokes._seed(segment, salt) for segment in segments], dtype=np.uint64)
    with monkeypatch.context() as patch:
        patch.setattr(strokes, '_seeds', scalar_vectorizer)
        actual_strokes = strokes.strokes_for(drawing, None, style, 1000.0)
    assert len(actual_strokes) == len(expected_strokes)
    for actual, expected in zip(actual_strokes, expected_strokes):
        assert actual.opacity == expected.opacity
        np.testing.assert_array_equal(actual.outline, expected.outline)
