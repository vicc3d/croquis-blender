"""CPython-only import and value contracts; intentionally runs without bpy."""
import sys

import numpy as np
import pytest

import croquis_blender.core
from croquis_blender.rendering import RenderFrame, RenderRequest, SceneSnapshot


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
