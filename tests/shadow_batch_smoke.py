"""Blender-run exact differential for batched CPU ground shadow sampling."""
import gc
import json
import os
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from croquis_blender.core import marker, shadow


def settled_float_reference(shades, region):
    cover = sum(shades[i].astype(np.float64) for i in range(4)) / 4.0
    reg = region.astype(np.float64)
    share = marker._box_blur(cover * reg, 1) / np.maximum(
        marker._box_blur(reg, 1), 1e-9)
    return region & (share >= 0.5)

out = Path(os.environ['CROQUIS_TEST_OUT'])
out.mkdir(parents=True, exist_ok=True)
report = {'status': 'failed', 'suite': 'ground_shadow_batch_differential'}
original_map_size = shadow.MAP_SIZE
try:
    # The fixture supplies a tiny synthetic shadow map, so no scene or GPU
    # rendering is involved. Blender provides the same NumPy used in checks.
    shadow.MAP_SIZE = 16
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
    changed_samples = int(np.count_nonzero(actual_samples != expected_samples))
    if changed_samples:
        raise AssertionError(f'batched sample masks differ at {changed_samples} pixels')

    region = index < 0
    expected_settled = shadow.settled(
        lambda at: shadow.ground_shadow(view, light, pack=pack, at=at), region)
    actual_settled = shadow.settled_samples(actual_samples, region)
    changed_settled = int(np.count_nonzero(actual_settled != expected_settled))
    if changed_settled:
        raise AssertionError(f'settled masks differ at {changed_settled} pixels')
    if np.count_nonzero(actual_settled != settled_float_reference(actual_samples, region)):
        raise AssertionError('integer settled mask differs from the prior float calculation')

    shadow.MAP_SIZE = 32
    perspective_tris = np.array([[
        [-0.7, -0.7, 0.0], [0.7, -0.7, 0.0], [0.0, 0.7, 1.0],
    ]], dtype=np.float64)
    perspective_index = np.full((48, 64), -1, dtype=np.int32)
    perspective_matrix = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.12, -0.08, 0.0, 3.0],
    ], dtype=np.float64)
    perspective_view = SimpleNamespace(index=perspective_index,
                                       tris=perspective_tris, M=perspective_matrix)
    perspective_map = np.full((32, 32), -0.1, dtype=np.float64)
    perspective_map[5:27, 6:25] = 0.1
    perspective_pack = (np.eye(4), 0.01, perspective_map)
    perspective_light = np.array([0.0, 0.0, 1.0])
    if shadow._ground_plane_homography(perspective_matrix, 0.0) is None:
        raise AssertionError('perspective ground homography was rejected')
    perspective_expected = np.stack([
        shadow.ground_shadow(perspective_view, perspective_light,
                             pack=perspective_pack, at=at)
        for at in shadow.SAMPLES
    ])
    perspective_actual = shadow.ground_shadow_samples(
        perspective_view, perspective_light, pack=perspective_pack)
    changed_perspective = int(np.count_nonzero(
        perspective_actual != perspective_expected))
    if changed_perspective:
        raise AssertionError(f'perspective homography differs at {changed_perspective} pixels')
    perspective_region = perspective_index < 0
    perspective_settled = shadow.settled_samples(
        perspective_actual, perspective_region)
    perspective_settled_expected = shadow.settled(
        lambda at: shadow.ground_shadow(perspective_view, perspective_light,
                                        pack=perspective_pack, at=at),
        perspective_region)
    if (np.count_nonzero(perspective_settled != perspective_settled_expected)
            or np.count_nonzero(perspective_settled != settled_float_reference(
                perspective_actual, perspective_region))):
        raise AssertionError('perspective homography settled mask differs')

    # Only the left-column samples land exactly on the far plane. Verify they
    # use local ray fallback while the right-column samples remain sparse.
    local_tris = np.array([[[-0.1, -0.1, 0.0], [0.1, -0.1, 0.0],
                            [0.0, 0.1, 1.0]]], dtype=np.float64)
    local_matrix = np.eye(4)
    local_matrix[2, 0] = 0.1
    local_matrix[2, 3] = 1.05
    local_view = SimpleNamespace(index=np.full((1, 1), -1, dtype=np.int32),
                                 tris=local_tris, M=local_matrix)
    local_map = np.full((16, 16), 0.1, dtype=np.float64)
    local_pack = (np.eye(4), 0.01, local_map)
    local_rays = []
    original_ray_unproject = shadow._unproject_ground_rays

    def count_sample_rays(nx, ny, inverse):
        local_rays.append(len(nx))
        return original_ray_unproject(nx, ny, inverse)

    shadow._unproject_ground_rays = count_sample_rays
    try:
        local_actual = shadow._ground_shadow_samples_homography_sparse(
            local_view, np.array([0]), np.array([0]), np.ones((4, 1), dtype=bool),
            np.asarray(shadow.SAMPLES, dtype=np.float64), 128, 0.0,
            np.zeros(3), 1.0, 4.0, perspective_light, 0.01,
            local_pack, None)
    finally:
        shadow._unproject_ground_rays = original_ray_unproject
    local_expected = np.stack([
        shadow.ground_shadow(local_view, perspective_light,
                             pack=local_pack, at=at)
        for at in shadow.SAMPLES
    ])
    if local_actual is None or np.count_nonzero(local_actual != local_expected):
        raise AssertionError('sample-local far-plane fallback differs from scalar rays')
    if sum(local_rays) != 2:
        raise AssertionError(f'expected two ambiguous samples to use local rays, got {local_rays}')

    local_rays.clear()
    shadow._unproject_ground_rays = count_sample_rays
    try:
        local_full_actual = shadow._ground_shadow_samples_homography_full(
            local_view, np.array([0]), np.array([0]),
            np.asarray(shadow.SAMPLES, dtype=np.float64), 128, 0.0,
            np.zeros(3), 1.0, 4.0, perspective_light, 0.01,
            local_pack, None)
    finally:
        shadow._unproject_ground_rays = original_ray_unproject
    if (local_full_actual is None
            or np.count_nonzero(local_full_actual != local_expected)):
        raise AssertionError('full homography mixed safe/boundary samples differ')
    if sum(local_rays) != 2:
        raise AssertionError(
            f'full homography did not send only two boundary samples to rays: {local_rays}')
    local_settled = shadow.settled_samples(local_full_actual, local_view.index < 0)
    local_settled_expected = shadow.settled(
        lambda at: shadow.ground_shadow(local_view, perspective_light,
                                        pack=local_pack, at=at),
        local_view.index < 0)
    if np.count_nonzero(local_settled != local_settled_expected):
        raise AssertionError('full homography mixed safe/boundary settled masks differ')

    far_matrix = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.1, 0.0, 0.0, 3.0],
        [0.1, 0.0, 1.0, 3.0],
    ], dtype=np.float64)
    far_view = SimpleNamespace(index=perspective_index,
                               tris=perspective_tris, M=far_matrix)
    far_expected = np.stack([
        shadow.ground_shadow(far_view, perspective_light,
                             pack=perspective_pack, at=at)
        for at in shadow.SAMPLES
    ])
    far_actual = shadow.ground_shadow_samples(
        far_view, perspective_light, pack=perspective_pack)
    if np.count_nonzero(far_actual != far_expected):
        raise AssertionError('near/far fallback differs at the exact far plane')
    shadow.MAP_SIZE = 16

    rng = np.random.default_rng(8127)
    random_settled_cases = 0
    for shape in ((1, 1), (2, 7), (17, 23), (64, 41)):
        for _ in range(8):
            random_masks = rng.random((4, *shape)) < 0.5
            random_region = rng.random(shape) < 0.63
            integer = shadow.settled_samples(random_masks, random_region)
            floating = settled_float_reference(random_masks, random_region)
            if np.count_nonzero(integer != floating):
                raise AssertionError(f'integer settling differs on random shape {shape}')
            random_settled_cases += 1
    if (shadow._box_sum3_accumulator_dtype((1280, 1280)) is not np.int32
            or shadow._box_sum3_accumulator_dtype((32768, 32768)) is not np.int64):
        raise AssertionError('settled prefix-sum dtype does not cover the image bound')
    prefix_sums = shadow._box_sum3_edge(np.full((4, 5), 4, dtype=np.int32))
    if (prefix_sums.dtype != np.int32
            or np.count_nonzero(prefix_sums != 36)):
        raise AssertionError('int32 3x3 edge sum differs on a constant fixture')

    # Culling back-facing model pixels must leave all four sample masks
    # identical while avoiding unnecessary shadow-map probes.
    shadow.MAP_SIZE = 16
    cast_tris = np.array([
        [[-0.8, -0.8, 0.2], [0.8, -0.8, 0.2], [0.0, 0.8, 0.2]],
        [[0.2, -0.8, 0.2], [0.8, 0.8, 0.2], [0.8, -0.8, 0.2]],
    ], dtype=np.float64)
    cast_index = np.full((16, 16), -1, dtype=np.int32)
    cast_index[3:13, 2:7] = 0
    cast_index[3:13, 9:14] = 1
    cast_view = SimpleNamespace(index=cast_index, tris=cast_tris, M=np.eye(4))
    cast_normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    cast_light = np.array([0.0, 0.0, 1.0])
    cast_map = np.full((16, 16), 1.0, dtype=np.float64)
    cast_pack = (np.eye(4), 0.01, cast_map)
    cast_expected = np.stack([
        shadow.cast_shadow(cast_view, cast_normals, cast_light,
                           pack=cast_pack, at=at)
        for at in shadow.SAMPLES
    ])
    original_blocked = shadow._blocked
    cast_candidate_counts = []

    def count_cast_candidates(points, matrix, depth):
        cast_candidate_counts.append(len(points))
        return original_blocked(points, matrix, depth)

    shadow._blocked = count_cast_candidates
    try:
        cast_actual = shadow.cast_shadow_samples(
            cast_view, cast_normals, cast_light, pack=cast_pack)
    finally:
        shadow._blocked = original_blocked
    changed_cast = int(np.count_nonzero(cast_actual != cast_expected))
    if changed_cast:
        raise AssertionError(f'cast shadow samples differ at {changed_cast} pixels')
    if sum(cast_candidate_counts) >= 4 * int(np.count_nonzero(cast_index >= 0)):
        raise AssertionError('back-facing cast candidates were not culled')

    # A second fixture whose finite map texels are proven to lie inside a
    # triangular caster footprint exercises the convex-hull candidate crop.
    shadow.MAP_SIZE = 64
    hull_tris = np.array([[
        [-0.5, -0.5, 1.0], [0.5, -0.5, 1.0], [0.5, 0.5, 1.0],
    ], [
        [-0.5, -0.5, 1.0], [0.5, 0.5, 1.0], [-0.5, 0.5, 1.0],
    ]], dtype=np.float64)
    hull_index = np.full((512, 512), -1, dtype=np.int32)
    hull_camera = np.eye(4)
    hull_camera[0, :2] = [2 ** -0.5, -(2 ** -0.5)]
    hull_camera[1, :2] = [2 ** -0.5, 2 ** -0.5]
    hull_view = SimpleNamespace(index=hull_index, tris=hull_tris, M=hull_camera)
    hull_map = np.full((64, 64), -np.inf, dtype=np.float64)
    for row in range(64):
        y = 1.0 - 2.0 * (row + 0.5) / 64
        for col in range(64):
            x = 2.0 * (col + 0.5) / 64 - 1.0
            if -0.3 <= x <= 0.3 and -0.3 <= y <= 0.3:
                hull_map[row, col] = -0.01
    hull_pack = (np.eye(4), 0.01, hull_map)
    hull_light = np.array([0.0, 0.0, 1.0])
    hull_crop = shadow._ground_shadow_caster_hull(
        hull_tris, hull_pack[0], hull_map, hull_light, 0.0, hull_pack[1])
    if hull_crop is None:
        raise AssertionError('proven triangular caster hull was not enabled')
    hull_points = hull_tris.reshape(-1, 3)
    hull_centre = (hull_points.min(axis=0) + hull_points.max(axis=0)) / 2.0
    hull_size = max(float(np.linalg.norm(
        hull_points.max(axis=0) - hull_points.min(axis=0))), 1e-6)
    by0, bx0, by1, bx1 = shadow._ground_shadow_pixel_bounds(
        hull_view, hull_tris, hull_pack[0], hull_map, hull_light,
        0.0, 4.0, hull_centre, hull_size, hull_pack[1])
    candidate_rows, candidate_cols = np.nonzero(
        hull_index[by0:by1, bx0:bx1] < 0)
    candidate_rows, candidate_cols = candidate_rows + by0, candidate_cols + bx0
    screen_keep = shadow._ground_shadow_screen_candidate_mask(
        hull_view, candidate_rows, candidate_cols,
        np.asarray(shadow.SAMPLES, dtype=np.float64), 0.0,
        hull_light, hull_pack[1], hull_crop)
    if screen_keep is None:
        raise AssertionError('screen-space hull proof was unexpectedly unavailable')
    screen_pixels, screen_samples = screen_keep
    if (screen_samples.shape != (4, len(candidate_rows))
            or not np.array_equal(screen_pixels, screen_samples.any(axis=0))):
        raise AssertionError('per-sample screen candidates do not match pixel union')
    if (int(screen_pixels.sum()) >= len(candidate_rows)
            or int(screen_samples.sum()) >= 4 * len(candidate_rows)):
        raise AssertionError('screen-space hull did not conservatively reduce candidates')
    original_blocked = shadow._blocked
    reference_candidates = []

    def count_reference(points, matrix, depth):
        reference_candidates.append(len(points))
        return original_blocked(points, matrix, depth)

    shadow._blocked = count_reference
    hull_expected = np.stack([
        shadow.ground_shadow(hull_view, hull_light, pack=hull_pack, at=at)
        for at in shadow.SAMPLES
    ])
    reference_candidate_count = sum(reference_candidates)
    reference_candidates.clear()
    rotated_view = SimpleNamespace(
        index=np.full((64, 64), -1, dtype=np.int32), tris=hull_tris, M=hull_camera)
    rotated_expected = np.stack([
        shadow.ground_shadow(rotated_view, hull_light, pack=hull_pack, at=at)
        for at in shadow.SAMPLES
    ])
    rotated_actual = shadow.ground_shadow_samples(
        rotated_view, hull_light, pack=hull_pack)
    changed_rotated = int(np.count_nonzero(rotated_actual != rotated_expected))
    if changed_rotated:
        raise AssertionError(f'rotated orthographic homography differs at {changed_rotated} pixels')
    shadow._blocked = original_blocked
    for chunk in (32768, 65536, 131072):
        chunk_result = shadow.ground_shadow_samples(
            hull_view, hull_light, pack=hull_pack, chunk_size=chunk)
        np.testing.assert_array_equal(chunk_result, hull_expected)
    batched_candidates = []

    def count_batched(points, matrix, depth):
        batched_candidates.append(len(points))
        return original_blocked(points, matrix, depth)

    shadow._blocked = count_batched
    original_homography = shadow._ground_plane_homography
    shadow._ground_plane_homography = lambda *args: None
    batched_candidates.clear()
    hull_small = shadow.ground_shadow_samples(
        hull_view, hull_light, pack=hull_pack, chunk_size=32768)
    small_candidate_count = sum(batched_candidates)
    if np.count_nonzero(hull_small != hull_expected):
        raise AssertionError('small chunk masks differ from scalar reference')
    batched_candidates.clear()
    hull_actual = shadow.ground_shadow_samples(
        hull_view, hull_light, pack=hull_pack, chunk_size=131072)
    batched_candidate_count = sum(batched_candidates)
    shadow._ground_plane_homography = original_homography
    shadow._blocked = original_blocked
    changed_hull = int(np.count_nonzero(hull_actual != hull_expected))
    if changed_hull:
        raise AssertionError(f'convex-hull samples differ at {changed_hull} pixels')
    hull_settled = shadow.settled_samples(hull_actual, hull_index < 0)
    hull_settled_expected = shadow.settled(
        lambda at: shadow.ground_shadow(hull_view, hull_light, pack=hull_pack, at=at),
        hull_index < 0)
    changed_hull_settled = int(np.count_nonzero(hull_settled != hull_settled_expected))
    if changed_hull_settled:
        raise AssertionError(f'convex-hull settled masks differ at {changed_hull_settled} pixels')
    if np.count_nonzero(hull_settled != settled_float_reference(hull_actual, hull_index < 0)):
        raise AssertionError('integer hull settled mask differs from the prior float calculation')
    if batched_candidate_count >= reference_candidate_count:
        raise AssertionError('convex-hull crop did not reduce blocked candidates')

    # Perspective projection also uses per-sample candidates. A square caster
    # hull encloses the finite map area so the proof must be active.
    perspective_hull_tris = np.array([[
        [-0.8, -0.8, 1.0], [0.8, -0.8, 1.0], [0.8, 0.8, 1.0],
    ], [
        [-0.8, -0.8, 1.0], [0.8, 0.8, 1.0], [-0.8, 0.8, 1.0],
    ]], dtype=np.float64)
    perspective_hull_index = np.full((96, 112), -1, dtype=np.int32)
    perspective_hull_view = SimpleNamespace(
        index=perspective_hull_index, tris=perspective_hull_tris,
        M=perspective_matrix)
    perspective_hull_map = np.full((64, 64), -np.inf, dtype=np.float64)
    perspective_hull_map[23:41, 23:41] = -0.01
    perspective_hull_pack = (np.eye(4), 0.01, perspective_hull_map)
    perspective_hull_crop = shadow._ground_shadow_caster_hull(
        perspective_hull_tris, perspective_hull_pack[0], perspective_hull_map,
        perspective_light, 0.0, perspective_hull_pack[1])
    if perspective_hull_crop is None:
        raise AssertionError('perspective caster hull proof was not enabled')
    perspective_hull_points = perspective_hull_tris.reshape(-1, 3)
    perspective_hull_centre = (
        perspective_hull_points.min(axis=0)
        + perspective_hull_points.max(axis=0)) / 2.0
    perspective_hull_size = max(float(np.linalg.norm(
        perspective_hull_points.max(axis=0)
        - perspective_hull_points.min(axis=0))), 1e-6)
    p_y0, p_x0, p_y1, p_x1 = shadow._ground_shadow_pixel_bounds(
        perspective_hull_view, perspective_hull_tris, perspective_hull_pack[0],
        perspective_hull_map, perspective_light, 0.0, 4.0,
        perspective_hull_centre, perspective_hull_size, perspective_hull_pack[1])
    p_rows, p_cols = np.nonzero(
        perspective_hull_index[p_y0:p_y1, p_x0:p_x1] < 0)
    p_rows, p_cols = p_rows + p_y0, p_cols + p_x0
    p_screen = shadow._ground_shadow_screen_candidate_mask(
        perspective_hull_view, p_rows, p_cols,
        np.asarray(shadow.SAMPLES, dtype=np.float64), 0.0,
        perspective_light, perspective_hull_pack[1], perspective_hull_crop)
    if p_screen is None or not p_screen[1].any():
        raise AssertionError('perspective per-sample screen proof was not enabled')
    perspective_hull_expected = np.stack([
        shadow.ground_shadow(perspective_hull_view, perspective_light,
                             pack=perspective_hull_pack, at=at)
        for at in shadow.SAMPLES
    ])
    perspective_hull_actual = shadow.ground_shadow_samples(
        perspective_hull_view, perspective_light, pack=perspective_hull_pack)
    changed_perspective_hull = int(np.count_nonzero(
        perspective_hull_actual != perspective_hull_expected))
    if changed_perspective_hull:
        raise AssertionError(
            f'perspective per-sample masks differ at {changed_perspective_hull} pixels')
    if np.count_nonzero(
            shadow.settled_samples(perspective_hull_actual, perspective_hull_index < 0)
            != shadow.settled(
                lambda at: shadow.ground_shadow(
                    perspective_hull_view, perspective_light,
                    pack=perspective_hull_pack, at=at),
                perspective_hull_index < 0)):
        raise AssertionError('perspective per-sample settled masks differ')

    # The radial square crosses behind the camera and the near plane. Clip it
    # in world space before projection, then compare every retained sample to
    # the scalar ray reference while proving the screen mask prunes pixels.
    crossing_matrix = np.array([
        [0.2, 0.0, 0.0, 0.0],
        [0.0, 0.2, 0.0, 0.0],
        [0.0, 0.0, 1.0, -1.0],
        [0.2, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    crossing_index = np.full((64, 80), -1, dtype=np.int32)
    crossing_tris = np.array([[[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0],
                               [0.0, 0.5, 1.0]]], dtype=np.float64)
    crossing_view = SimpleNamespace(index=crossing_index, tris=crossing_tris,
                                    M=crossing_matrix)
    crossing_pack = (np.eye(4), 0.01,
                     np.full((shadow.MAP_SIZE, shadow.MAP_SIZE),
                             0.1, dtype=np.float64))
    crossing_points = crossing_tris.reshape(-1, 3)
    crossing_centre = (crossing_points.min(axis=0)
                       + crossing_points.max(axis=0)) / 2.0
    crossing_size = max(float(np.linalg.norm(
        crossing_points.max(axis=0) - crossing_points.min(axis=0))), 1e-6)
    crossing_reach = 6.0 / crossing_size
    crossing_radius = crossing_reach * crossing_size
    crossing_rows, crossing_cols = np.nonzero(crossing_index < 0)
    crossing_world = np.array([
        [crossing_centre[0] - crossing_radius,
         crossing_centre[1] - crossing_radius, 0.0],
        [crossing_centre[0] + crossing_radius,
         crossing_centre[1] - crossing_radius, 0.0],
        [crossing_centre[0] + crossing_radius,
         crossing_centre[1] + crossing_radius, 0.0],
        [crossing_centre[0] - crossing_radius,
         crossing_centre[1] + crossing_radius, 0.0],
    ], dtype=np.float64)
    crossing_clip = shadow.vis.to_clip(crossing_world, crossing_matrix)
    if (np.all(crossing_clip[:, 3] > 1e-8)
            and np.all(crossing_clip @ shadow.vis._NEAR > 1e-8)):
        raise AssertionError('near-crossing fixture does not cross camera/near planes')
    crossing_clipped = shadow._clip_world_polygon_to_view_frustum(
        crossing_world, crossing_matrix)
    if crossing_clipped is None:
        raise AssertionError('near-crossing envelope did not produce a clipped polygon')
    crossing_screen = shadow._ground_shadow_screen_candidate_mask(
        crossing_view, crossing_rows, crossing_cols,
        np.asarray(shadow.SAMPLES, dtype=np.float64), 0.0,
        perspective_light, crossing_pack[1], None,
        centre=crossing_centre, radius=crossing_radius)
    if crossing_screen is None:
        raise AssertionError('clipped near-crossing envelope was rejected')
    crossing_pixels, crossing_samples = crossing_screen
    if (int(crossing_pixels.sum()) >= len(crossing_rows)
            or int(crossing_samples.sum()) >= 4 * len(crossing_rows)):
        raise AssertionError('clipped near-crossing screen envelope did not prune candidates')
    crossing_expected = np.stack([
        shadow.ground_shadow(crossing_view, perspective_light,
                             reach=crossing_reach, pack=crossing_pack, at=at)
        for at in shadow.SAMPLES
    ])
    crossing_actual = shadow.ground_shadow_samples(
        crossing_view, perspective_light, reach=crossing_reach,
        pack=crossing_pack)
    changed_crossing = int(np.count_nonzero(crossing_actual != crossing_expected))
    if changed_crossing:
        raise AssertionError(
            f'near-crossing clipped screen masks differ at {changed_crossing} pixels')
    crossing_region = crossing_index < 0
    if np.count_nonzero(
            shadow.settled_samples(crossing_actual, crossing_region)
            != shadow.settled(
                lambda at: shadow.ground_shadow(
                    crossing_view, perspective_light, reach=crossing_reach,
                    pack=crossing_pack, at=at), crossing_region)):
        raise AssertionError('near-crossing clipped settled mask differs')

    # A safe screen proof followed by an exact far-plane boundary must route
    # only the ambiguous pairs through the reference ray path.
    far_hull_view = SimpleNamespace(
        index=hull_index, tris=hull_tris, M=far_matrix)
    far_hull_mask = shadow._ground_shadow_screen_candidate_mask(
        far_hull_view, candidate_rows, candidate_cols,
        np.asarray(shadow.SAMPLES, dtype=np.float64), 0.0,
        hull_light, hull_pack[1], hull_crop)
    if far_hull_mask is None:
        raise AssertionError('far-plane fixture should have a safe screen hull')
    original_ray_unproject = shadow._unproject_ground_rays
    local_ray_pairs = []

    def count_local_ray_pairs(nx, ny, inverse):
        local_ray_pairs.append(len(nx))
        return original_ray_unproject(nx, ny, inverse)

    shadow._unproject_ground_rays = count_local_ray_pairs
    try:
        far_sparse = shadow._ground_shadow_samples_homography(
            far_hull_view, candidate_rows, candidate_cols,
            np.asarray(shadow.SAMPLES, dtype=np.float64), 32768, 0.0,
            hull_centre, hull_size, 4.0, hull_light, hull_pack[1],
            hull_pack, hull_crop)
    finally:
        shadow._unproject_ground_rays = original_ray_unproject
    far_hull_expected = np.stack([
        shadow.ground_shadow(far_hull_view, hull_light,
                             pack=hull_pack, at=at)
        for at in shadow.SAMPLES
    ])
    far_hull_actual = far_sparse
    changed_far_hull = int(np.count_nonzero(far_hull_actual != far_hull_expected))
    if changed_far_hull:
        raise AssertionError(
            f'per-sample near/far fallback differs at {changed_far_hull} pixels')
    if not local_ray_pairs:
        raise AssertionError('far-plane ambiguity did not use local ray fallback')
    report.update(status='passed', blender=bpy.app.version_string,
                  changed_sample_pixels=changed_samples,
                  changed_settled_pixels=changed_settled,
                  changed_cast_sample_pixels=changed_cast,
                  cast_shadow_candidates=sum(cast_candidate_counts),
                  changed_hull_sample_pixels=changed_hull,
                  changed_hull_settled_pixels=changed_hull_settled,
                  changed_rotated_homography_pixels=changed_rotated,
                  integer_settled_random_cases=random_settled_cases,
                  changed_perspective_homography_pixels=changed_perspective,
                  hull_candidate_crop_enabled=True,
                  screen_space_candidates=int(screen_pixels.sum()),
                  screen_sample_candidates=int(screen_samples.sum()),
                  pre_screen_candidates=int(len(candidate_rows)),
                  changed_perspective_hull_pixels=changed_perspective_hull,
                  changed_near_crossing_pixels=changed_crossing,
                  near_crossing_screen_candidates=int(crossing_pixels.sum()),
                  near_crossing_sample_candidates=int(crossing_samples.sum()),
                  changed_far_hull_pixels=changed_far_hull,
                  reference_blocked_candidates=reference_candidate_count,
                  batched_blocked_candidates=batched_candidate_count,
                  small_chunk_blocked_candidates=small_candidate_count,
                  sample_pixels=[int(mask.sum()) for mask in actual_samples],
                  settled_pixels=int(actual_settled.sum()))
except Exception as exc:
    report['error'] = repr(exc)
    report['traceback'] = traceback.format_exc()
finally:
    shadow.MAP_SIZE = original_map_size
    gc.collect()
    (out / 'shadow-batch-smoke.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('CROQUIS_SHADOW_BATCH_RESULT=' + json.dumps(report), flush=True)
sys.exit(0 if report['status'] == 'passed' else 1)
