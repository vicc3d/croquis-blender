"""GPU watercolour washes versus core.watercolour.paint, without fallback."""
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
result = {"status": "failed", "suite": "gpu_watercolour",
          "scope": "gpu_watercolour_cpu_differential_multiple_washes",
          "backend_requested": os.getenv("CROQUIS_GPU_BACKEND") or None,
          "cpu_fallback": False, "cases": {}}
paint_pass = None
face_map_pass = None
textures = []
texture = None
warm_texture = None
resident_texture = None
resident_maps_texture = None
triangle_ids_texture = None
fixture_shader = None
fixture_resources = []
try:
    import gpu
    gpu.init()
    result["backend_effective"] = str(gpu.platform.backend_type_get()).lower()
    result["gpu"] = str(gpu.platform.vendor_get()) + " / " + str(gpu.platform.renderer_get())
    if result["backend_requested"] and result["backend_requested"].lower() != result["backend_effective"]:
        raise RuntimeError(f"requested {result['backend_requested']}, got {result['backend_effective']}")
    from croquis_blender.core import ink, marker, watercolour
    from croquis_blender.core.drawing import INK
    from croquis_blender.rendering.gpu.face_maps import GpuFaceMapPass
    from croquis_blender.rendering.gpu.paint import GpuPaintPass

    h, w = 40, 48
    yy, xx = np.mgrid[:h, :w]
    values = np.full((h, w), -1, dtype=np.int8)
    values[(xx > 7) & (xx < 39) & (yy > 5) & (yy < 35)] = 0
    values[(xx > 10) & (xx < 27) & (yy > 12) & (yy < 31)] = 2
    values[(xx > 27) & (yy > 14) & (yy < 26)] = 3
    plane = np.where(values >= 0, np.where(xx < 24, 0, 1), -1)
    angles = np.array([0.12, -0.4], dtype=np.float64)
    jitter = np.array([0.03, -0.02], dtype=np.float64)
    colour = np.where((values >= 0) & (xx < 24), 3, -1)
    tone = np.where((values >= 0) & (yy > 20), 0.32, -1.0)
    fade = np.clip(1.1 - np.hypot((xx - 23) / 28, (yy - 20) / 23), 0.0, 1.0)
    base = np.full((h, w, 3), 255.0)
    paint_pass = GpuPaintPass()
    cases = (
        ("colour_five_washes_tone_fade", marker.MarkerStyle(colour_mode="colour", medium="watercolour",
                                                             strength=0.9, offset=3.0), colour, tone, fade),
        ("greys_tone_multiwash", marker.MarkerStyle(colour_mode="greys", medium="watercolour",
                                                     strength=0.9, offset=2.0), None, tone, None),
        ("contrast_shade_cast", marker.MarkerStyle(colour_mode="contrast", medium="watercolour",
                                                    strength=1.0, offset=0.0), None, tone, None),
    )
    for name, style, colours, tones, fade_map in cases:
        if marker.colour_mode(style) == "contrast":
            # In the actual drawing pipeline contrast has precedence over
            # medium and uses the dedicated ink pass.
            expected = ink.paint(base, values, tones, 0.04, INK,
                                 texture=style.ink_texture,
                                 strength=min(1.0, style.strength))
        else:
            expected = watercolour.paint(base, values, colours, style, 0.04, tone=tones)
        texture = paint_pass.render(values, plane=plane, angles=angles, jitter=jitter,
                                    colour=colours, tone=tones, style=style, scale=0.04,
                                    fade=fade_map, medium="watercolour")
        textures.append(texture)
        actual = paint_pass.readback(texture)[:, :, :3]
        expected_factor = expected / 255.0
        if fade_map is not None:
            expected_factor = (255.0 - (255.0 - expected) * fade_map[:, :, None]) / 255.0
        delta = np.abs(actual.astype(np.float64) - expected_factor.astype(np.float64))
        pos = np.unravel_index(int(delta.argmax()), delta.shape)
        max_error = float(delta.max())
        tolerance = 2.0 / 255.0
        if max_error > tolerance:
            raise AssertionError(f"{name}: GPU/CPU max abs error {max_error:.8g} > {tolerance:.8g} at {pos}")
        cold_metrics = dict(paint_pass.last_diagnostics)
        initialized_arrays = 4 if marker.colour_mode(style) == "contrast" else 8
        expected_init_bytes = initialized_arrays * h * w * np.dtype(np.float32).itemsize
        if (cold_metrics.get("buffer_initialization_upload_bytes") != expected_init_bytes
                or cold_metrics.get("cpu_zero_init_bytes_avoided") != expected_init_bytes):
            raise AssertionError(f"{name}: watercolour scratch initialization accounting mismatch")
        warm_texture = paint_pass.render(values, plane=plane, angles=angles, jitter=jitter,
                                         colour=colours, tone=tones, style=style, scale=0.04,
                                         fade=fade_map, medium="watercolour")
        textures.append(warm_texture)
        warm_actual = paint_pass.readback(warm_texture)[:, :, :3]
        warm_delta = np.abs(warm_actual.astype(np.float64) - expected_factor.astype(np.float64))
        warm_metrics = dict(paint_pass.last_diagnostics)
        if float(warm_delta.max()) > tolerance:
            raise AssertionError(f"{name}: warm GPU/CPU max abs error {warm_delta.max():.8g} > {tolerance:.8g}")
        needs_noise = marker.colour_mode(style) != 'contrast' or style.ink_texture
        if warm_metrics.get("noise_cache_misses", 0) != 0 or (needs_noise and warm_metrics.get("noise_cache_hits", 0) <= 0):
            raise AssertionError(f"{name}: warm rerender did not hit the resident noise cache: {warm_metrics}")
        result["cases"][name] = {
            "status": "passed", "max_absolute_error": max_error,
            "mean_absolute_error": float(delta.mean()), "p99_absolute_error": float(np.percentile(delta, 99)),
            "worst_sample": {"y": int(pos[0]), "x": int(pos[1]), "channel": int(pos[2]),
                             "expected": float(expected_factor[pos]), "actual": float(actual[pos])},
            "gpu_metrics_cold": cold_metrics, "gpu_metrics_warm": warm_metrics,
            "warm_max_absolute_error": float(warm_delta.max()),
            "readback_bytes": int(actual.nbytes), "tolerance_abs": tolerance,
        }

    # Build the integer face-ID attachment from a compute shader, then derive
    # the full-resolution RGBA32F maps on GPU. Only a small per-face table is
    # supplied by the fixture; no pixel map is uploaded for the resident path.
    valid = values >= 0
    face_rows = np.unique(np.column_stack((
        values[valid], plane[valid], colour[valid], tone[valid])), axis=0)
    face_values = np.ascontiguousarray(face_rows[:, 0], dtype=np.float32)
    face_planes = np.ascontiguousarray(face_rows[:, 1], dtype=np.float32)
    face_colours = np.ascontiguousarray(face_rows[:, 2], dtype=np.float32)
    face_tones = np.ascontiguousarray(face_rows[:, 3], dtype=np.float32)
    triangle_ids_texture = gpu.types.GPUTexture((w, h), format="R32UI")
    fixture_info = gpu.types.GPUShaderCreateInfo()
    fixture_info.local_group_size(8, 8, 1)
    for slot, name in enumerate(("face_values", "face_planes", "face_colours", "face_tones")):
        fixture_info.storage_buf(slot, "float", f"{name}[]", qualifiers={"READ"})
    fixture_info.image(0, "R32UI", "UINT_2D", "ids_out", qualifiers={"WRITE"})
    fixture_info.push_constant("INT", "width")
    fixture_info.push_constant("INT", "height")
    fixture_info.push_constant("INT", "face_count")
    for name, values_table in (("face_values", face_values), ("face_planes", face_planes),
                               ("face_colours", face_colours), ("face_tones", face_tones)):
        initial = gpu.types.Buffer("FLOAT", [len(values_table)], values_table)
        fixture_resources.append(initial)
        storage = gpu.types.GPUStorageBuf(initial)
        fixture_resources.append(storage)
    shader_source = r"""
        void main() {
            ivec2 p = ivec2(gl_GlobalInvocationID.xy);
            if (p.x >= width || p.y >= height) return;
            int y = height - 1 - p.y;
            int v = -1;
            if (p.x > 7 && p.x < 39 && y > 5 && y < 35) v = 0;
            if (p.x > 10 && p.x < 27 && y > 12 && y < 31) v = 2;
            if (p.x > 27 && y > 14 && y < 26) v = 3;
            int pl = v < 0 ? -1 : (p.x < 24 ? 0 : 1);
            int c = v >= 0 && p.x < 24 ? 3 : -1;
            float t = v >= 0 && y > 20 ? 0.32 : -1.0;
            uint encoded = 0u;
            for (int f = 0; f < face_count; ++f) {
                if (int(face_values[f]) == v && int(face_planes[f]) == pl
                        && int(face_colours[f]) == c
                        && ((face_tones[f] >= 0.0) == (t >= 0.0))) {
                    encoded = uint(f + 1);
                    break;
                }
            }
            imageStore(ids_out, p, uvec4(encoded, 0u, 0u, 0u));
        }
    """
    fixture_info.compute_source(shader_source)
    fixture_shader = gpu.shader.create_from_info(fixture_info)
    fixture_shader.bind()
    for slot, (name, initial, storage) in enumerate(zip(
            ("face_values", "face_planes", "face_colours", "face_tones"),
            fixture_resources[0::2], fixture_resources[1::2])):
        fixture_shader.storage_block(name, storage)
    fixture_shader.image("ids_out", triangle_ids_texture)
    fixture_shader.uniform_int("width", w)
    fixture_shader.uniform_int("height", h)
    fixture_shader.uniform_int("face_count", len(face_values))
    gpu.compute.dispatch(fixture_shader, (w + 7) // 8, (h + 7) // 8, 1)
    face_map_pass = GpuFaceMapPass()
    resident_maps_texture = face_map_pass.render(
        triangle_ids_texture, face_values, face_planes, face_colours, face_tones)
    resident_style = marker.MarkerStyle(
        colour_mode="colour", medium="watercolour", strength=0.9, offset=3.0)
    resident_expected = watercolour.paint(base, values, colour, resident_style, 0.04,
                                          tone=tone) / 255.0
    resident_texture = paint_pass.render(
        None, style=resident_style, scale=0.04, medium="watercolour",
        resident_maps=resident_maps_texture, resident_colour_available=True,
        resident_tone_available=True, resident_marker_ids=(3,))
    textures.append(resident_texture)
    resident_actual = paint_pass.readback(resident_texture)[:, :, :3]
    resident_delta = np.abs(resident_actual.astype(np.float64) - resident_expected)
    resident_max_error = float(resident_delta.max())
    resident_metrics = dict(paint_pass.last_diagnostics)
    if resident_max_error > 2.0 / 255.0:
        raise AssertionError(
            f"resident watercolour: GPU/CPU max abs error {resident_max_error:.8g} "
            f"> {2.0 / 255.0:.8g}")
    if (resident_metrics.get("resident_maps_used") is not True
            or resident_metrics.get("pixel_map_upload_bytes") != 0
            or resident_metrics.get("resident_map_readback_bytes") != 0
            or resident_metrics.get("cpu_fallback") is not False):
        raise AssertionError(f"resident watercolour used a CPU map path: {resident_metrics}")
    if resident_metrics["wash_layers"] != 5:
        raise AssertionError("resident watercolour scheduled washes outside the face palette")
    result["cases"]["resident_colour_five_washes_tone"] = {
        "status": "passed", "max_absolute_error": resident_max_error,
        "mean_absolute_error": float(resident_delta.mean()),
        "resident_face_count": int(len(face_values)),
        "gpu_face_map_metrics": dict(face_map_pass.last_metrics),
        "gpu_paint_metrics": resident_metrics,
        "pixel_map_upload_bytes": 0,
        "resident_map_readback_bytes": 0,
        "tolerance_abs": 2.0 / 255.0,
    }
    result.update({"status": "passed", "passes": {
        "watercolour_wash_compute_and_inter_wash_update": "gpu_compute",
        "cpu_reference": "core.watercolour.paint"}})
except Exception as exc:
    result["error"] = repr(exc)
    result["traceback"] = traceback.format_exc()
finally:
    texture = None
    warm_texture = None
    resident_texture = None
    resident_maps_texture = None
    triangle_ids_texture = None
    fixture_shader = None
    initial = storage = None
    fixture_resources.clear()
    textures.clear()
    if face_map_pass is not None:
        face_map_pass.close()
    if paint_pass is not None:
        paint_pass.close()
    gc.collect()
    (out / "gpu-watercolour-smoke.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("CROQUIS_GPU_WATERCOLOUR_RESULT=" + json.dumps(result, sort_keys=True))

sys.exit(0 if result["status"] == "passed" else 1)
