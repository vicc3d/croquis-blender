"""Physical GPU paint pass versus the legacy CPU high-contrast ink fill."""
import gc
import json
import os
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
out = Path(os.environ["CROQUIS_TEST_OUT"])
out.mkdir(parents=True, exist_ok=True)
result = {"status": "failed", "suite": "gpu_paint", "scope": "gpu_ink_cpu_differential",
          "backend_requested": os.getenv("CROQUIS_GPU_BACKEND") or None,
          "cpu_fallback": False}
paint_pass = None
texture = None
stage = "gpu_initialize"

try:
    import gpu
    gpu.init()
    backend = str(gpu.platform.backend_type_get()).lower()
    result.update({"blender": bpy.app.version_string, "backend_effective": backend,
                   "build_hash": bpy.app.build_hash.decode(errors="replace") if isinstance(bpy.app.build_hash, bytes) else str(bpy.app.build_hash),
                   "gpu": str(gpu.platform.vendor_get()) + " / " + str(gpu.platform.renderer_get())})
    if result["backend_requested"] and backend != result["backend_requested"]:
        raise RuntimeError(f"GPU backend mismatch: requested {result['backend_requested']}, got {backend}")

    from croquis_blender.core.drawing import INK
    from croquis_blender.core.ink import paint as cpu_paint
    from croquis_blender.core.marker import MarkerStyle, paint as cpu_marker_paint
    from croquis_blender.rendering.gpu.paint import GpuPaintPass
    from croquis_blender.rendering.gpu import paint as paint_module

    class _ZeroInitializedNumpy:
        """Reference the previous buffer setup while keeping NumPy otherwise intact."""
        def __getattr__(self, name):
            return getattr(np, name)

        @staticmethod
        def empty(*args, **kwargs):
            return np.zeros(*args, **kwargs)

    zero_init_cases = {}

    def compare_zero_init_reference(name, render_again, optimized_pixels):
        original_numpy = paint_module.np
        try:
            paint_module.np = _ZeroInitializedNumpy()
            reference_texture = render_again()
            reference_pixels = paint_pass.readback(reference_texture)
        finally:
            paint_module.np = original_numpy
        exact = bool(np.array_equal(optimized_pixels, reference_pixels))
        zero_init_cases[name] = {
            "exact_rgba_match": exact,
            "sha256": __import__("hashlib").sha256(
                np.ascontiguousarray(optimized_pixels).tobytes()).hexdigest(),
        }
        if not exact:
            raise AssertionError(f"{name}: uninitialized and zero-initialized buffers differ")

    height, width = 48, 64
    values = np.zeros((height, width), dtype=np.int16)
    values[8:40, 7:57] = 2
    values[19:35, 24:43] = 3
    tone = np.full((height, width), -1.0, dtype=np.float32)
    tone[13:28, 44:53] = 0.3
    plane = np.zeros((height, width), dtype=np.int16)
    angles = np.array([0.23], dtype=np.float32)
    style = MarkerStyle(colour_mode="contrast", offset=0, width=6, strength=1.0,
                        ink_texture=False)
    base = np.full((height, width, 3), 255.0, dtype=np.float64)
    expected = cpu_paint(base, values, tone, scale=1.0, ink=INK,
                         texture=False, strength=style.strength) / 255.0

    paint_pass = GpuPaintPass()
    stage = "gpu_shader_compile_dispatch_draw"
    texture = paint_pass.render(values, plane=plane, angles=angles, tone=tone,
                                style=style, scale=1.0, medium="ink")
    expected_initialization_bytes = width * height * 4 * np.dtype(np.float32).itemsize
    if (paint_pass.last_diagnostics.get("buffer_initialization_upload_bytes")
            != expected_initialization_bytes
            or paint_pass.last_diagnostics.get("cpu_zero_init_bytes_avoided")
            != expected_initialization_bytes):
        raise AssertionError("paint output-buffer initialization metrics are inconsistent")
    stage = "gpu_texture_readback"
    actual_rgba = paint_pass.readback(texture)
    compare_zero_init_reference(
        "ink_contrast", lambda: paint_pass.render(
            values, plane=plane, angles=angles, tone=tone, style=style,
            scale=1.0, medium="ink"), actual_rgba)
    actual = actual_rgba[:, :, :3]
    delta = np.abs(actual.astype(np.float64) - expected)
    max_error = float(delta.max())
    mean_error = float(delta.mean())
    p99_error = float(np.percentile(delta, 99))
    tolerance = 2.0 / 255.0
    result.update({"resolution": [width, height], "tolerance_abs": tolerance,
                   "mean_absolute_error": mean_error, "p99_absolute_error": p99_error,
                   "max_absolute_error": max_error,
                   "pixels_over_tolerance": int(np.any(delta > tolerance, axis=2).sum()),
                   "gpu_metrics": dict(paint_pass.last_diagnostics),
                   "readback_bytes": int(actual_rgba.nbytes)})
    paint_cases = {"ink_contrast": {"mean_absolute_error": mean_error,
                                    "p99_absolute_error": p99_error,
                                    "max_absolute_error": max_error,
                                    "pixels_over_tolerance": int(np.any(delta > tolerance, axis=2).sum()),
                                    "gpu_metrics": dict(paint_pass.last_diagnostics),
                                    "readback_bytes": int(actual_rgba.nbytes)}}
    if max_error > tolerance:
        stage = "cpu_gpu_math_compare"
        raise AssertionError(f"GPU ink fill max error {max_error:.8g} exceeds {tolerance:.8g}")

    # Marker fixture deliberately combines background -1, negative plane IDs,
    # non-zero offsets, jitter, a mask touching the framebuffer edge, and a
    # cropped interior region. These catch indexing, noise/angle selection,
    # blur-border, and local/global streak-coordinate mismatches.
    marker_values = np.full((height, width), -1, dtype=np.int16)
    marker_values[0:25, 0:29] = 2
    marker_values[5:20, 13:38] = 1
    marker_values[25:43, 31:63] = 3
    # visibility/depth_buffer IDs are int64 in the real renderer; preserve
    # that dtype because NumPy 2 rejects multiplying int16 IDs by hash salts.
    marker_plane = np.full((height, width), -1, dtype=np.int64)
    marker_plane[0:25, 0:29] = 0
    marker_plane[5:20, 13:38] = 1
    marker_plane[25:43, 31:63] = 1
    marker_colour = np.full((height, width), -1, dtype=np.int16)
    marker_colour[2:22, 2:27] = 0
    marker_colour[25:43, 33:61] = 1
    marker_tone = np.full((height, width), -1.0, dtype=np.float32)
    marker_tone[7:18, 17:36] = 0.3
    marker_angles = np.array([0.13, -0.27], dtype=np.float32)
    marker_jitter = np.array([0.07, -0.11], dtype=np.float32)

    def compare_marker_case(case_name, style, colour_input, tone_input):
        global stage
        base_rgb = np.full((height, width, 3), 255.0, dtype=np.float64)
        stage = f"{case_name}_cpu_reference"
        cpu_rgb = cpu_marker_paint(base_rgb, marker_values, marker_plane, marker_angles,
                                   style, 1.0, colour=colour_input, tone=tone_input,
                                   jitter=marker_jitter) / 255.0
        stage = f"{case_name}_shader_compile_dispatch_draw"
        texture_out = paint_pass.render(marker_values, plane=marker_plane, angles=marker_angles,
                                        jitter=marker_jitter, colour=colour_input, tone=tone_input,
                                        style=style, scale=1.0, medium="marker")
        expected_init_bytes = width * height * 4 * np.dtype(np.float32).itemsize
        if (paint_pass.last_diagnostics.get("buffer_initialization_upload_bytes")
                != expected_init_bytes
                or paint_pass.last_diagnostics.get("cpu_zero_init_bytes_avoided")
                != expected_init_bytes):
            raise AssertionError(f"{case_name}: output-buffer initialization accounting mismatch")
        stage = f"{case_name}_texture_readback"
        rgba = paint_pass.readback(texture_out)
        compare_zero_init_reference(
            case_name, lambda: paint_pass.render(
                marker_values, plane=marker_plane, angles=marker_angles,
                jitter=marker_jitter, colour=colour_input, tone=tone_input,
                style=style, scale=1.0, medium="marker"), rgba)
        stage = f"{case_name}_cpu_gpu_math_compare"
        difference = np.abs(rgba[:, :, :3].astype(np.float64) - cpu_rgb)
        case_max = float(difference.max())
        case_metrics = {"resolution": [width, height], "tolerance_abs": tolerance,
                        "mean_absolute_error": float(difference.mean()),
                        "p99_absolute_error": float(np.percentile(difference, 99)),
                        "max_absolute_error": case_max,
                        "pixels_over_tolerance": int(np.any(difference > tolerance, axis=2).sum()),
                        "gpu_metrics": dict(paint_pass.last_diagnostics),
                        "readback_bytes": int(rgba.nbytes)}
        worst_y, worst_x, worst_channel = np.unravel_index(int(np.argmax(difference)), difference.shape)
        case_metrics["worst_sample"] = {
            "x": int(worst_x), "y": int(worst_y), "channel": int(worst_channel),
            "actual": float(rgba[worst_y, worst_x, worst_channel]),
            "expected": float(cpu_rgb[worst_y, worst_x, worst_channel]),
            "value": int(marker_values[worst_y, worst_x]),
            "plane": int(marker_plane[worst_y, worst_x]),
            "colour": int(colour_input[worst_y, worst_x]) if colour_input is not None else -1,
            "tone": float(tone_input[worst_y, worst_x]) if tone_input is not None else -1.0,
        }
        paint_cases[case_name] = case_metrics
        if case_max > tolerance:
            result["cases"] = paint_cases
            raise AssertionError(f"{case_name} max error {case_max:.8g} exceeds {tolerance:.8g}")
        texture_out = None

    compare_marker_case("marker_greys_offset_jitter_edge_crop",
                        MarkerStyle(colour_mode="greys", offset=4, width=7, strength=0.9),
                        None, None)
    compare_marker_case("marker_colour_ids_tone_negative_background",
                        MarkerStyle(colour_mode="colour", offset=2, width=6, strength=1.0),
                        marker_colour, marker_tone)
    result["zero_initialization_ab"] = {
        "reference": "pre-optimization zero-filled NumPy output/scratch buffers",
        "cases": zero_init_cases,
        "all_rgba_exact": all(case["exact_rgba_match"] for case in zero_init_cases.values()),
    }
    result["status"] = "passed"
    result["passes"] = {"ink_and_marker_compute": "gpu_compute", "cpu_reference": "core.ink.paint + core.marker.paint"}
    result["cases"] = paint_cases
except Exception as exc:
    result["failure_stage"] = stage
    result["error"] = repr(exc)
    result["traceback"] = traceback.format_exc()
finally:
    if paint_pass is not None:
        paint_pass.close()
    texture = None
    paint_pass = None
    gc.collect()
    (out / "gpu-paint-smoke.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("CROQUIS_GPU_PAINT_RESULT=" + json.dumps(result, sort_keys=True))

sys.exit(0 if result["status"] == "passed" else 1)
