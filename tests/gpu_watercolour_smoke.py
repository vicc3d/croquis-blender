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
textures = []
texture = None
warm_texture = None
try:
    import gpu
    gpu.init()
    result["backend_effective"] = str(gpu.platform.backend_type_get()).lower()
    result["gpu"] = str(gpu.platform.vendor_get()) + " / " + str(gpu.platform.renderer_get())
    if result["backend_requested"] and result["backend_requested"].lower() != result["backend_effective"]:
        raise RuntimeError(f"requested {result['backend_requested']}, got {result['backend_effective']}")
    from croquis_blender.core import ink, marker, watercolour
    from croquis_blender.core.drawing import INK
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
    result.update({"status": "passed", "passes": {
        "watercolour_wash_compute_and_inter_wash_update": "gpu_compute",
        "cpu_reference": "core.watercolour.paint"}})
except Exception as exc:
    result["error"] = repr(exc)
    result["traceback"] = traceback.format_exc()
finally:
    texture = None
    warm_texture = None
    textures.clear()
    if paint_pass is not None:
        paint_pass.close()
    gc.collect()
    (out / "gpu-watercolour-smoke.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("CROQUIS_GPU_WATERCOLOUR_RESULT=" + json.dumps(result, sort_keys=True))

sys.exit(0 if result["status"] == "passed" else 1)
