"""GPU visibility/stroke passes against the shared CPU contracts (M3)."""
import json
import os
import sys
import traceback
import gc
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
out = Path(os.environ["CROQUIS_TEST_OUT"])
out.mkdir(parents=True, exist_ok=True)
result = {"status": "failed", "suite": "gpu_raster",
          "scope": "gpu_visibility_flags_segments_and_stroke_coverage_compositing",
          "backend_requested": os.getenv("CROQUIS_GPU_BACKEND"), "cpu_fallback": False,
          "cases": {}}
gpu_strokes = None
gpu_visibility = None
coverage_pass = None
texture = None
try:
    import gpu
    gpu.init()
    result["backend_effective"] = str(gpu.platform.backend_type_get()).lower()
    result["gpu"] = str(gpu.platform.vendor_get()) + " / " + str(gpu.platform.renderer_get())
    if result["backend_requested"] and result["backend_requested"].lower() != result["backend_effective"]:
        raise RuntimeError(f"requested {result['backend_requested']}, got {result['backend_effective']}")

    from croquis_blender.core.drawing import Layers
    from croquis_blender.core.strokes import Stroke
    from croquis_blender.core import raster, visibility
    from croquis_blender.rendering.gpu.visibility import GpuVisibilityPass
    from croquis_blender.rendering.gpu.strokes import GpuStrokePass

    gpu_visibility = GpuVisibilityPass()
    gpu_strokes = GpuStrokePass()

    # Fixed samples exercise the full visible-line contract: depth tolerance,
    # invalid/off-image samples, perspective q <= 0, and border neighborhoods.
    height, width = 29, 37
    rng = np.random.default_rng(2405)
    count = 4096
    sx = rng.uniform(-3.0, width + 3.0, count)
    sy = rng.uniform(-3.0, height + 3.0, count)
    sq = rng.uniform(-0.2, 8.0, count)
    on = rng.random(count) > 0.11
    zbuf = rng.uniform(-0.1, 8.0, (height, width))
    zbuf[rng.random((height, width)) < 0.08] = -np.inf
    for perspective in (False, True):
        expected = visibility._visible_pieces
        px = np.floor(sx).astype(np.int64); py = np.floor(sy).astype(np.int64)
        ix = np.clip(px, 0, width - 1); iy = np.clip(py, 0, height - 1)
        cpu_flags = on.copy()
        if perspective:
            cpu_flags &= sq > 0
        # The GPU pass treats any neighborhood outside the image as visible;
        # interior samples use the farthest-depth minimum and the same slack.
        outside = np.zeros(count, dtype=bool)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                outside |= ((px + dx < 0) | (px + dx >= width) | (py + dy < 0) | (py + dy >= height))
        near = np.full(count, np.inf)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                xx, yy = px + dx, py + dy
                valid = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
                vals = np.full(count, np.inf)
                vals[valid] = zbuf[yy[valid], xx[valid]]
                near = np.minimum(near, vals)
        cpu_flags &= outside | (sq + (0.004 * np.abs(sq) + 1e-12) >= near)
        actual_flags = gpu_visibility(sx, sy, sq, on, zbuf, width, height, perspective)
        if not np.array_equal(actual_flags, cpu_flags):
            wrong = np.flatnonzero(actual_flags != cpu_flags)[:12].tolist()
            raise AssertionError(f"visibility flags mismatch perspective={perspective}: {wrong}")

        # Run the production sample-to-segment coalescer twice, changing only
        # the visibility provider. This catches both flag and resulting run,
        # endpoint and midpoint drift, not merely approximate segment counts.
        n = np.full(8, 512, dtype=np.int64)
        ax = np.linspace(2, width - 4, len(n)); ay = np.linspace(2, height - 4, len(n))
        bx = ax + np.array([18, -12, 22, -19, 14, -11, 20, -17])
        by = ay + np.array([12, 15, -17, 19, -14, 16, -10, 17])
        aq = np.linspace(0.2, 4.0, len(n)); bq = np.linspace(4.2, 0.1, len(n))
        # Use a coherent image depth field for this segment-level differential.
        local_z = np.full((height, width), 2.0)
        local_z[8:20, 10:28] = 3.0
        pad = np.pad(local_z, 1, mode="constant", constant_values=-np.inf)
        far3 = np.full_like(local_z, np.inf)
        for dy in range(3):
            for dx in range(3):
                np.minimum(far3, pad[dy:dy + height, dx:dx + width], out=far3)
        gpu_piece = visibility._visible_pieces(ax, ay, aq, bx, by, bq, n,
                                                far3, width, height,
                                                perspective,
                                                sample_visibility=gpu_visibility,
                                                zbuf=local_z)
        cpu_piece = visibility._visible_pieces(ax, ay, aq, bx, by, bq, n,
                                                far3, width, height,
                                                perspective, sample_visibility=None,
                                                zbuf=local_z)
        if not all(np.array_equal(a, b) for a, b in zip(gpu_piece, cpu_piece)):
            raise AssertionError(f"visible segment arrays differ for perspective={perspective}")
        result["cases"][f"visibility_{'perspective' if perspective else 'orthographic'}"] = {
            "status": "passed", "samples": count,
            "visible_samples": int(actual_flags.sum()), "segments": int(len(gpu_piece[0])),
            "segments_exact": True,
        }

    # Deliberately include a concave polygon, a bow-tie self intersection,
    # overlapping polygons and frame-touching edges. Their order is part of
    # source-over compositing, including over transparent clear film.
    shapes = [
        np.array([[3, 4], [30, 4], [30, 10], [15, 10], [15, 25], [3, 25]], float),
        np.array([[18, 3], [34, 27], [18, 27], [34, 3]], float),
        np.array([[-1, 17], [19, 12], [37, 19], [14, 22]], float),
    ]
    strokes = [Stroke(shapes[0], 0.55), Stroke(shapes[1], 0.72), Stroke(shapes[2], 0.43)]
    for raster_mode, threshold in (("single", 1000000), ("tiled", 0)):
        gpu_strokes.batch_threshold = threshold
        for transparent in (False, True):
            sheet = np.full((32, 40, 3), [247.0, 243.0, 234.0])
            fill = np.ones((32, 40, 3)); fill[5:27, 7:34] = (0.84, 0.76, 0.63)
            solid = np.zeros((32, 40)); solid[9:23, 12:28] = 0.67
            layers = Layers(sheet, fill, strokes, (0, 0), (40, 32), transparent=transparent,
                            solid=solid if transparent else None)
            texture = gpu_strokes.render(layers)
            actual = GpuStrokePass.read(texture)
            if transparent:
                expected = layers.rgba().astype(np.float32) / 255.0
                # CPU film output is byte-quantized; GPU holds float scene-linear.
                expected[..., :3] = np.where(expected[..., :3] <= 0.04045,
                                             expected[..., :3] / 12.92,
                                             ((expected[..., :3] + 0.055) / 1.055) ** 2.4)
            else:
                srgb = layers.pixels().astype(np.float32) / 255.0
                expected = np.concatenate([srgb, np.ones((*srgb.shape[:2], 1), np.float32)], axis=2)
                expected[..., :3] = np.where(expected[..., :3] <= 0.04045,
                                             expected[..., :3] / 12.92,
                                             ((expected[..., :3] + 0.055) / 1.055) ** 2.4)
            delta = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
            max_error = float(delta.max())
            tolerance = 2.0 / 255.0
            if max_error > tolerance:
                iy, ix, channel = np.unravel_index(int(delta.argmax()), delta.shape)
                raise AssertionError(f"stroke {transparent=} max error {max_error:.8g} at {(ix, iy, channel)}")
            result["cases"][("strokes_transparent" if transparent else "strokes_opaque") + "_" + raster_mode] = {
                "status": "passed", "polygons": len(strokes), "coverage_cases": ["concave", "self_intersection", "overlap", "frame_edge"],
                "max_absolute_error": max_error, "tolerance_abs": tolerance,
                "readback_bytes": int(actual.nbytes), "gpu_metrics": dict(gpu_strokes.last_metrics),
                "source_over_order": "first_to_last",
            }
            del texture
            texture = None
            gc.collect()

    # Keep exact per-stroke coverage for two alternating stable states. Each
    # hit still composites onto the newly built paper/fill/alpha base.
    coverage_pass = GpuStrokePass(batch_threshold=0)

    def coverage_layers(stroke_values, key, colour, transparent=False):
        sheet = np.full((32, 40, 3), colour, dtype=np.float32)
        fill = np.ones((32, 40, 3), dtype=np.float64)
        fill[5:27, 7:34] = (0.84, 0.76, 0.63)
        solid = np.zeros((32, 40), dtype=np.float64)
        solid[9:23, 12:28] = 0.67
        layers = Layers(sheet, fill, stroke_values, (0, 0), (40, 32),
                        transparent=transparent, solid=solid if transparent else None)
        layers.stroke_cache_key = key
        return layers

    def render_coverage(active_pass, active_layers):
        active_texture = active_pass.render(active_layers)
        pixels = GpuStrokePass.read(active_texture)
        del active_texture
        return pixels

    coverage_a_key = ("gpu-raster-coverage", "A", 40, 32)
    coverage_b_key = ("gpu-raster-coverage", "B", 40, 32)
    coverage_a_strokes = [Stroke(np.array(shapes[0], copy=True), 0.55),
                          Stroke(np.array(shapes[2], copy=True), 0.43)]
    coverage_b_strokes = [Stroke(np.array(shapes[1], copy=True), 0.72),
                          Stroke(np.array(shapes[2], copy=True) + (1.0, -0.5), 0.43)]
    coverage_a = coverage_layers(coverage_a_strokes, coverage_a_key,
                                 (247.0, 243.0, 234.0))
    render_coverage(coverage_pass, coverage_a)
    if coverage_pass.last_metrics["coverage_cache_misses"] != 1:
        raise AssertionError("first coverage state must be a cache miss")
    coverage_b = coverage_layers(coverage_b_strokes, coverage_b_key,
                                 (236.0, 238.0, 240.0), transparent=True)
    coverage_b_pixels = render_coverage(coverage_pass, coverage_b)
    coverage_a_again = coverage_layers(coverage_a_strokes, coverage_a_key,
                                       (251.0, 249.0, 246.0))
    coverage_a_again_pixels = render_coverage(coverage_pass, coverage_a_again)
    if coverage_pass.last_metrics["coverage_cache_hits"] != 1:
        raise AssertionError("A/B/A must reuse the retained first coverage mask")

    # Transparency and the new paper base changed, so this comparison proves
    # the hit reuses only coverage and composites each current base afresh.
    coverage_a_fresh_pass = GpuStrokePass(batch_threshold=0)
    coverage_a_fresh_pixels = render_coverage(coverage_a_fresh_pass, coverage_a_again)
    coverage_a_error = float(np.abs(coverage_a_again_pixels.astype(np.float64)
                                    - coverage_a_fresh_pixels.astype(np.float64)).max())
    if coverage_a_error > 3e-6:
        raise AssertionError(f"A/B/A cached coverage differs from fresh pass: {coverage_a_error}")
    coverage_a_fresh_pass.close()
    coverage_b_fresh_pass = GpuStrokePass(batch_threshold=0)
    coverage_b_fresh_pixels = render_coverage(coverage_b_fresh_pass, coverage_b)
    coverage_b_error = float(np.abs(coverage_b_pixels.astype(np.float64)
                                    - coverage_b_fresh_pixels.astype(np.float64)).max())
    if coverage_b_error > 3e-6:
        raise AssertionError(f"B cached coverage differs from fresh pass: {coverage_b_error}")
    coverage_b_fresh_pass.close()
    coverage_a_transparent = coverage_layers(coverage_a_strokes, coverage_a_key,
                                             (249.0, 250.0, 252.0), transparent=True)
    coverage_a_transparent_pixels = render_coverage(coverage_pass, coverage_a_transparent)
    if coverage_pass.last_metrics["coverage_cache_hits"] != 1:
        raise AssertionError("transparency changes must reuse only the unchanged coverage mask")
    coverage_a_transparent_fresh = GpuStrokePass(batch_threshold=0)
    coverage_a_transparent_fresh_pixels = render_coverage(coverage_a_transparent_fresh,
                                                          coverage_a_transparent)
    coverage_a_transparent_error = float(np.abs(
        coverage_a_transparent_pixels.astype(np.float64)
        - coverage_a_transparent_fresh_pixels.astype(np.float64)).max())
    if coverage_a_transparent_error > 3e-6:
        raise AssertionError(
            f"transparent cached coverage differs from fresh pass: {coverage_a_transparent_error}")
    coverage_a_transparent_fresh.close()

    # Same semantic key with different stroke bytes, and changed semantic key
    # with the same strokes, must both be misses.
    coverage_mutated = [Stroke(np.array(shapes[0], copy=True) + (0.25, 0.0), 0.55),
                         Stroke(np.array(shapes[2], copy=True), 0.43)]
    mutated_layers = coverage_layers(coverage_mutated, coverage_a_key,
                                     (247.0, 243.0, 234.0))
    render_coverage(coverage_pass, mutated_layers)
    if coverage_pass.last_metrics["coverage_cache_misses"] != 1:
        raise AssertionError("same-key stroke content change must miss exact coverage cache")
    mutated_key_layers = coverage_layers(coverage_a_strokes,
                                        ("gpu-raster-coverage", "A-key-change", 40, 32),
                                        (247.0, 243.0, 234.0))
    render_coverage(coverage_pass, mutated_key_layers)
    if coverage_pass.last_metrics["coverage_cache_misses"] != 1:
        raise AssertionError("changed semantic coverage key must miss")
    if (len(coverage_pass._coverage_cache) > 2
            or coverage_pass._coverage_cache_gpu_bytes > 32 * 1024 * 1024
            or coverage_pass._coverage_cache_cpu_bytes > 64 * 1024 * 1024):
        raise AssertionError("coverage LRU exceeded an entry or byte bound")
    coverage_pass.close()
    if coverage_pass._coverage_cache or coverage_pass._coverage_cache_gpu_bytes:
        raise AssertionError("closing coverage pass must release cached GPU masks")
    result["cases"]["coverage_lru_a_b_a"] = {
        "status": "passed", "exact_strokes": True,
        "changed_base_and_transparency_composited": True,
        "max_abs_delta_vs_fresh": coverage_a_error,
        "max_abs_delta_b_vs_fresh": coverage_b_error,
        "max_abs_delta_transparent_a_vs_fresh": coverage_a_transparent_error,
        "gpu_cache_bytes": 32 * 40 * 4,
        "lru_entries_after_close": len(coverage_pass._coverage_cache),
    }

    result.update({"status": "passed", "passes": {
        "visibility_flags_and_segment_arrays": "gpu_compute_exact_cpu_parity",
        "stroke_even_odd_coverage_and_alpha_order": "gpu_compute_cpu_differential"}})
except Exception as exc:
    result["error"] = repr(exc)
    result["traceback"] = traceback.format_exc()
finally:
    if gpu_visibility:
        gpu_visibility.close()
    if gpu_strokes:
        gpu_strokes.close()
    if coverage_pass:
        coverage_pass.close()
    if texture is not None:
        del texture
    gc.collect()
    (out / "gpu-raster-smoke.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("CROQUIS_GPU_RASTER_RESULT=" + json.dumps(result, sort_keys=True))

sys.exit(0 if result["status"] == "passed" else 1)
