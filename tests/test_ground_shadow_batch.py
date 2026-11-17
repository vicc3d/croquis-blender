"""Exact CPU differential coverage for batched ground shadow sampling."""
from types import SimpleNamespace

import numpy as np

from croquis_blender.core import marker, shadow


def _settled_float_reference(shades, region):
    cover = sum(shades[i].astype(np.float64) for i in range(4)) / 4.0
    reg = region.astype(np.float64)
    share = marker._box_blur(cover * reg, 1) / np.maximum(
        marker._box_blur(reg, 1), 1e-9)
    return region & (share >= 0.5)


def _box_sum3_full_integer_reference(values):
    """Independent full-frame edge-replicated 3x3 sum oracle."""
    values = np.asarray(values, dtype=np.int64)
    h, w = values.shape
    out = np.zeros((h, w), dtype=np.int64)
    if not h or not w:
        return out
    padded = np.pad(values, ((1, 1), (1, 1)), mode='edge')
    for dy in range(3):
        for dx in range(3):
            out += padded[dy:dy + h, dx:dx + w]
    return out


def _settled_full_integer_reference(shades, region):
    reg = np.asarray(region, dtype=np.int32)
    coverage = np.sum(shades, axis=0, dtype=np.int32) * reg
    covered = _box_sum3_full_integer_reference(coverage)
    region_count = _box_sum3_full_integer_reference(reg)
    return region & (covered >= 2 * region_count)


def test_integer_settling_matches_float_reference_on_random_and_edge_cases():
    rng = np.random.default_rng(8127)
    for shape in ((1, 1), (2, 7), (17, 23), (64, 41)):
        for _ in range(8):
            shades = rng.random((4, *shape)) < 0.5
            region = rng.random(shape) < 0.63
            np.testing.assert_array_equal(
                shadow.settled_samples(shades, region),
                _settled_float_reference(shades, region))

    # Exercise exact half coverage and repeated edge samples explicitly.
    region = np.ones((5, 7), dtype=bool)
    shades = np.zeros((4, 5, 7), dtype=bool)
    shades[:2, :, :] = True
    shades[:, 0, 0] = False
    shades[0, 0, 0] = True
    np.testing.assert_array_equal(
        shadow.settled_samples(shades, region),
        _settled_float_reference(shades, region))


def test_cropped_settling_matches_full_integer_and_float_references():
    rng = np.random.default_rng(19423)
    for shape in ((1, 1), (1, 2), (2, 1), (2, 7), (17, 23), (64, 41)):
        h, w = shape
        for _ in range(8):
            region = rng.random(shape) < 0.57
            shades = rng.random((4, *shape)) < 0.48
            # Dense support and empty support both exercise crop selection.
            if h > 2 and w > 2 and _ % 2:
                region[1:-1, 1:-1] = True
                shades[:, 1:-1, 1:-1] = rng.random(
                    (4, h - 2, w - 2)) < 0.82
            if _ == 0:
                shades[:] = False
            actual = shadow.settled_samples(shades, region)
            np.testing.assert_array_equal(
                actual, _settled_full_integer_reference(shades, region))
            np.testing.assert_array_equal(
                actual, _settled_float_reference(shades, region))

    # Zero-sized axes have no support or affected pixels and return a full,
    # correctly shaped empty output without asking edge padding to pad them.
    for shape in ((0, 0), (0, 5), (4, 0)):
        shades = np.zeros((4, *shape), dtype=bool)
        region = np.zeros(shape, dtype=bool)
        actual = shadow.settled_samples(shades, region)
        assert actual.shape == shape
        assert actual.dtype == np.bool_
        assert not actual.any()


def test_integer_prefix_sum_uses_wide_type_when_full_image_bound_overflows():
    assert shadow._box_sum3_accumulator_dtype((1280, 1280)) is np.int32
    assert shadow._box_sum3_accumulator_dtype((32768, 32768)) is np.int64
    values = np.full((4, 5), 4, dtype=np.int32)
    sums = shadow._box_sum3_edge(values)
    assert sums.dtype == np.int32
    np.testing.assert_array_equal(sums, np.full((4, 5), 36, dtype=np.int32))


def test_batched_ground_samples_match_four_reference_calls(monkeypatch):
    monkeypatch.setattr(shadow, 'MAP_SIZE', 16)
    tris = np.array([[
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 1.0],
    ]], dtype=np.float64)
    index = np.full((12, 14), -1, dtype=np.int32)
    index[4:8, 5:9] = 0
    view = SimpleNamespace(index=index, tris=tris, M=np.eye(4))

    smap = np.full((16, 16), -0.1, dtype=np.float64)
    smap[:, 8:] = 0.1
    pack = (np.eye(4), 0.01, smap)
    light = np.array([0.0, 0.0, 1.0])

    expected_samples = np.stack([
        shadow.ground_shadow(view, light, pack=pack, at=at)
        for at in shadow.SAMPLES
    ])
    actual_samples = shadow.ground_shadow_samples(view, light, pack=pack)

    np.testing.assert_array_equal(actual_samples, expected_samples)
    region = index < 0
    expected_settled = shadow.settled(
        lambda at: shadow.ground_shadow(view, light, pack=pack, at=at), region)
    actual_settled = shadow.settled_samples(actual_samples, region)
    np.testing.assert_array_equal(actual_settled, expected_settled)
    np.testing.assert_array_equal(
        actual_settled, _settled_float_reference(actual_samples, region))


def test_ground_plane_homography_matches_scalar_in_perspective(monkeypatch):
    monkeypatch.setattr(shadow, 'MAP_SIZE', 32)
    tris = np.array([[
        [-0.7, -0.7, 0.0], [0.7, -0.7, 0.0], [0.0, 0.7, 1.0],
    ]], dtype=np.float64)
    index = np.full((48, 64), -1, dtype=np.int32)
    view_matrix = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.12, -0.08, 0.0, 3.0],
    ], dtype=np.float64)
    view = SimpleNamespace(index=index, tris=tris, M=view_matrix)
    smap = np.full((32, 32), -0.1, dtype=np.float64)
    smap[5:27, 6:25] = 0.1
    pack = (np.eye(4), 0.01, smap)
    light = np.array([0.0, 0.0, 1.0])
    assert shadow._ground_plane_homography(view_matrix, 0.0) is not None
    expected = np.stack([
        shadow.ground_shadow(view, light, pack=pack, at=at)
        for at in shadow.SAMPLES
    ])
    actual = shadow.ground_shadow_samples(view, light, pack=pack)
    np.testing.assert_array_equal(actual, expected)
    region = index < 0
    settled = shadow.settled_samples(actual, region)
    np.testing.assert_array_equal(
        settled,
        shadow.settled(lambda at: shadow.ground_shadow(view, light, pack=pack, at=at),
                        region))
    np.testing.assert_array_equal(settled, _settled_float_reference(actual, region))

    # At the exact far plane the homography route must reject its proof and
    # let the near/far reference path apply its strict t < 1 gate.
    far_matrix = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.1, 0.0, 0.0, 3.0],
        [0.1, 0.0, 1.0, 3.0],
    ], dtype=np.float64)
    far_view = SimpleNamespace(index=index, tris=tris, M=far_matrix)
    assert shadow._ground_plane_homography(far_matrix, 0.0) is not None
    far_expected = np.stack([
        shadow.ground_shadow(far_view, light, pack=pack, at=at)
        for at in shadow.SAMPLES
    ])
    fallback = shadow._ground_shadow_samples_homography(
        far_view, np.array([24]), np.array([32]),
        np.asarray(shadow.SAMPLES, dtype=np.float64), 128, 0.0,
        np.array([0.0, 0.0, 0.0]), 2.0, 4.0, light, 0.01,
        pack, None)
    # A clipped far-plane sample may use the local ray path inside the
    # homography batch; it need not reject the entire batch. Any result must
    # preserve the reference's strict t < 1 rule.
    if fallback is not None:
        np.testing.assert_array_equal(fallback, far_expected)
    far_actual = shadow.ground_shadow_samples(far_view, light, pack=pack)
    np.testing.assert_array_equal(far_actual, far_expected)


def test_convex_caster_hull_keeps_exact_masks_with_small_and_large_chunks(monkeypatch):
    monkeypatch.setattr(shadow, 'MAP_SIZE', 64)
    tris = np.array([[
        [-0.5, -0.5, 1.0], [0.5, -0.5, 1.0], [0.5, 0.5, 1.0],
    ], [
        [-0.5, -0.5, 1.0], [0.5, 0.5, 1.0], [-0.5, 0.5, 1.0],
    ]], dtype=np.float64)
    index = np.full((512, 512), -1, dtype=np.int32)
    camera = np.eye(4)
    camera[0, :2] = [2 ** -0.5, -(2 ** -0.5)]
    camera[1, :2] = [2 ** -0.5, 2 ** -0.5]
    view = SimpleNamespace(index=index, tris=tris, M=camera)
    smap = np.full((64, 64), -np.inf, dtype=np.float64)
    for row in range(64):
        y = 1.0 - 2.0 * (row + 0.5) / 64
        for col in range(64):
            x = 2.0 * (col + 0.5) / 64 - 1.0
            if -0.3 <= x <= 0.3 and -0.3 <= y <= 0.3:
                smap[row, col] = -0.01
    pack = (np.eye(4), 0.01, smap)
    light = np.array([0.0, 0.0, 1.0])
    assert shadow._ground_shadow_caster_hull(
        tris, pack[0], smap, light, 0.0, pack[1]) is not None

    original_blocked = shadow._blocked
    reference_counts = []

    def count_reference(points, matrix, depth):
        reference_counts.append(len(points))
        return original_blocked(points, matrix, depth)

    monkeypatch.setattr(shadow, '_blocked', count_reference)
    expected_samples = np.stack([
        shadow.ground_shadow(view, light, pack=pack, at=at)
        for at in shadow.SAMPLES
    ])
    reference_sample_count = sum(reference_counts)
    direct_outputs = {}
    for chunk in (32768, 65536, 131072):
        direct_outputs[chunk] = shadow.ground_shadow_samples(
            view, light, pack=pack, chunk_size=chunk)
        np.testing.assert_array_equal(direct_outputs[chunk], expected_samples)
    actual_counts = []

    def count_batched(points, matrix, depth):
        actual_counts.append(len(points))
        return original_blocked(points, matrix, depth)

    monkeypatch.setattr(shadow, '_blocked', count_batched)

    monkeypatch.setattr(shadow, '_ground_plane_homography', lambda *args: None)
    # Keep this test focused on the existing ray fallback's chunk-size seam.
    monkeypatch.setattr(shadow, '_ground_plane_homography', lambda *args: None)

    actual_counts.clear()
    small_samples = shadow.ground_shadow_samples(view, light, pack=pack,
                                                 chunk_size=32768)
    np.testing.assert_array_equal(small_samples, expected_samples)
    actual_counts.clear()
    actual_samples = shadow.ground_shadow_samples(view, light, pack=pack,
                                                  chunk_size=131072)
    batched_sample_count = sum(actual_counts)
    np.testing.assert_array_equal(actual_samples, expected_samples)
    np.testing.assert_array_equal(
        shadow.settled_samples(actual_samples, index < 0),
        shadow.settled(lambda at: shadow.ground_shadow(view, light, pack=pack, at=at),
                        index < 0))
    assert batched_sample_count < reference_sample_count
