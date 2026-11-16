"""Differential coverage for sparse CPU stroke compositing."""
from types import SimpleNamespace

import numpy as np

from croquis_blender.core import raster


def _reference_lay_strokes(rgb, strokes, ink):
    """The original ordered per-stroke RGB update, kept as a small oracle."""
    flat = rgb.reshape(-1, 3)
    colour = np.asarray(ink, dtype=np.float64)
    h, w = rgb.shape[:2]
    for stroke in strokes:
        if len(stroke.outline) < 3:
            continue
        index, cover = raster.stroke_pixels(stroke.outline, w, h)
        if len(index):
            alpha = (cover * max(0.0, min(1.0, stroke.opacity)))[:, None]
            flat[index] += (colour - flat[index]) * alpha
    return rgb


def test_transmission_compositing_matches_ordered_reference_loop():
    rng = np.random.default_rng(90210)
    height, width = 31, 37
    outlines = [
        np.array([[-4.2, 3.1], [18.7, 5.4], [15.2, 12.6], [-2.0, 10.0]]),
        np.array([[8.2, 7.8], [29.5, 4.3], [33.1, 15.8], [13.4, 18.2]]),
        np.array([[2.5, 14.1], [23.8, 12.4], [27.2, 27.0], [5.7, 25.5]]),
        np.array([[17.1, -3.5], [24.4, 1.0], [21.0, 22.6], [15.2, 19.3]]),
        np.array([[35.4, 19.1], [40.2, 22.7], [34.0, 30.4], [30.2, 27.8]]),
        np.array([[3.0, 28.0], [7.0, 28.0]]),  # ignored degenerate outline
    ]
    opacities = (0.17, 0.83, 1.0, 0.42, 0.65, 0.9)
    strokes = [SimpleNamespace(outline=poly, opacity=opacity)
               for poly, opacity in zip(outlines, opacities)]
    ink = (29, 26, 23)
    original = rng.uniform(0.0, 255.0, size=(height, width, 3))
    expected = _reference_lay_strokes(original.copy(), strokes, ink)
    actual = raster.lay_strokes(original.copy(), strokes, ink)

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-10)
    expected_pixels = np.clip(np.rint(expected), 0, 255).astype(np.uint8)
    actual_pixels = np.clip(np.rint(actual), 0, 255).astype(np.uint8)
    np.testing.assert_array_equal(actual_pixels, expected_pixels)

    # Ensure this fixture actually exercises multiple strokes on the same pixels.
    counts = np.zeros(width * height, dtype=np.uint8)
    for stroke in strokes:
        if len(stroke.outline) >= 3:
            index, _cover = raster.stroke_pixels(stroke.outline, width, height)
            counts[index] += 1
    assert np.count_nonzero(counts >= 2) > 20


def test_batched_stroke_events_match_many_polygons_in_stable_order():
    rng = np.random.default_rng(41833)
    height, width = 97, 113
    strokes = []
    for _ in range(240):
        count = int(rng.integers(3, 9))
        centre = np.array([rng.uniform(-12, width + 12),
                           rng.uniform(-12, height + 12)])
        angles = np.sort(rng.uniform(0.0, 2.0 * np.pi, count))
        radii = rng.uniform(1.5, 18.0, size=(count, 2))
        outline = centre + np.column_stack((np.cos(angles), np.sin(angles))) * radii
        strokes.append(SimpleNamespace(outline=outline,
                                       opacity=float(rng.uniform(0.03, 1.0))))

    ink = (29, 26, 23)
    original = rng.uniform(0.0, 255.0, size=(height, width, 3))
    expected = _reference_lay_strokes(original.copy(), strokes, ink)
    actual = raster.lay_strokes(original.copy(), strokes, ink)

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-10)
    np.testing.assert_array_equal(
        np.clip(np.rint(actual), 0, 255).astype(np.uint8),
        np.clip(np.rint(expected), 0, 255).astype(np.uint8),
    )
