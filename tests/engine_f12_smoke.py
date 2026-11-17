"""Invoke real F12 GPU renders and check the published scene-linear image."""
import json
import math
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
result = {"status": "failed", "suite": "engine_f12", "scope": "f12_published_exr_cpu_and_hybrid",
          "backend_requested": os.getenv("CROQUIS_GPU_BACKEND") or None, "cpu_fallback": False,
          "cases": {}}
registered = False
WIDTH, HEIGHT = 512, 320


def box_mean(a, size=11):
    radius = size // 2
    pad = np.pad(a, ((radius, radius), (radius, radius), (0, 0)), mode="reflect")
    integral = np.pad(pad.cumsum(0).cumsum(1), ((1, 0), (1, 0), (0, 0)))
    total = (integral[size:, size:] - integral[:-size, size:]
             - integral[size:, :-size] + integral[:-size, :-size])
    return total / float(size * size)


def ssim_map(expected, actual):
    x, y = expected.astype(np.float64), actual.astype(np.float64)
    mux, muy = box_mean(x), box_mean(y)
    vx = np.maximum(0.0, box_mean(x * x) - mux * mux)
    vy = np.maximum(0.0, box_mean(y * y) - muy * muy)
    cov = box_mean(x * y) - mux * muy
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    per_channel = ((2 * mux * muy + c1) * (2 * cov + c2)
                   / ((mux * mux + muy * muy + c1) * (vx + vy + c2)))
    return per_channel.mean(axis=2)


def edge_mask(rgb):
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
    gy, gx = np.gradient(lum)
    return np.hypot(gx, gy) >= 0.05


def edge_distance_p95(a, b):
    ya, xa = np.nonzero(a)
    yb, xb = np.nonzero(b)
    if not len(xa) or not len(xb):
        raise AssertionError("edge-distance mask is empty")

    def nearest(ax, ay, bx, by):
        out = np.empty(len(ax), dtype=np.float64)
        for start in range(0, len(ax), 128):
            dx = ax[start:start + 128, None] - bx[None, :]
            dy = ay[start:start + 128, None] - by[None, :]
            out[start:start + 128] = np.sqrt(np.min(dx * dx + dy * dy, axis=1))
        return out

    return float(np.percentile(np.r_[nearest(xa, ya, xb, yb), nearest(xb, yb, xa, ya)], 95))


def linear_to_srgb(rgb):
    rgb = np.clip(rgb, 0.0, 1.0)
    return np.where(rgb <= 0.0031308, rgb * 12.92,
                    1.055 * np.power(rgb, 1.0 / 2.4) - 0.055)
try:
    import croquis_blender as croquis
    from croquis_blender import ops, scene_view
    from croquis_blender.core import drawing, raster
    from croquis_blender.core import presets
    from croquis_blender import props
    croquis.register()
    registered = True
    scene = bpy.context.scene
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.mesh.primitive_cube_add(size=2, location=(0, 0, 0))
    bpy.context.object.data.materials.append(bpy.data.materials.new("F12 baseline gray"))
    bpy.ops.mesh.primitive_plane_add(size=8, location=(0, 0, -1.05))
    bpy.ops.object.camera_add(location=(5.5, -7.0, 4.5))
    camera = bpy.context.object
    from mathutils import Vector
    camera.rotation_euler = (Vector((0.0, 0.0, 0.4)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = camera
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(35), math.radians(20), math.radians(-30)))
    scene.render.engine = "CROQUIS_GPU"
    scene.render.resolution_x, scene.render.resolution_y = WIDTH, HEIGHT
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "32"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    settings = scene.croquis
    settings.preset = "colour_marker"
    settings.size = "1600"
    settings.paper = "white"

    cases = [(f'{style}_{kind}', style, transparent, opacity)
             for style in presets.PRESETS
             for kind, transparent, opacity in (("opaque", False, 0), ("transparent_half", True, 50))]
    for case_name, style_name, transparent, opacity in cases:
        settings.preset = style_name
        scene.render.film_transparent = transparent
        settings.opacity = opacity
        bpy.context.view_layer.update()
        settings.processing_mode = "cpu"
        cpu_layers, cpu_elapsed = ops.draw(bpy.context, settings=settings, width=WIDTH)
        if ops.last_backend() != "cpu":
            raise AssertionError(f"CPU reference draw used {ops.last_backend()!r}")
        # Independent CPU expected values: the saved legacy layers, not the
        # engine's own Combined conversion helper.
        if transparent:
            expected_srgb = cpu_layers.rgba().astype(np.float32) / 255.0
        else:
            rgb = cpu_layers.pixels().astype(np.float32) / 255.0
            expected_srgb = np.concatenate([rgb, np.ones((*rgb.shape[:2], 1), np.float32)], axis=2)
        expected_linear = expected_srgb.copy()
        c = expected_srgb[:, :, :3]
        expected_linear[:, :, :3] = np.where(c <= 0.04045, c / 12.92,
                                              ((c + 0.055) / 1.055) ** 2.4)

        # ROI masks are derived from the deterministic CPU geometry and
        # strokes before comparing images; they never depend on a pixel diff.
        camera_data, why = ops.camera_for(bpy.context, "camera")
        if camera_data is None:
            raise AssertionError(f"could not make CPU ROI camera: {why}")
        viewport = scene_view.BlenderView(bpy.context,
                                          bpy.context.evaluated_depsgraph_get(), camera_data)
        cpu_view = drawing.View(viewport, WIDTH, HEIGHT)
        maps = drawing.shade_maps(cpu_view, presets.marker_style(props.settings_dict(settings)))
        subject_roi = cpu_view.index >= 0
        shadow_roi = (maps["values"] == 3) & ~subject_roi
        detail_rgb = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float64)
        raster.lay_strokes(detail_rgb, cpu_layers.strokes, (255, 255, 255))
        detail_roi = detail_rgb.max(axis=2) > 0.0

        # Background Blender 5.3 releases Render Result pixels after a
        # background callback. A real F12 file publication checks the output
        # users receive and avoids treating a callback-only rect as success.
        exr_path = out / f"{case_name}.exr"
        scene.render.filepath = str(exr_path)
        f12_mode = "cpu" if case_name == cases[0][0] else "cpu_gpu"
        settings.processing_mode = f12_mode
        op_status = bpy.ops.render.render(write_still=True)
        if "FINISHED" not in op_status or not exr_path.is_file():
            raise AssertionError(f"F12 EXR publication failed: status={op_status}, exists={exr_path.is_file()}")
        exr = bpy.data.images.load(str(exr_path), check_existing=False)
        try:
            actual_size = tuple(int(v) for v in exr.size)
            if actual_size != (WIDTH, HEIGHT):
                raise AssertionError(f"F12 EXR size {actual_size}, expected {(WIDTH, HEIGHT)}")
            raw = np.empty(WIDTH * HEIGHT * 4, dtype=np.float32)
            exr.pixels.foreach_get(raw)
            actual = raw.reshape(HEIGHT, WIDTH, 4)[::-1].copy()
        finally:
            bpy.data.images.remove(exr)

        # Render layers and EXR use associated (premultiplied) alpha. Convert
        # to nominal Standard sRGB and straight alpha for the image gate.
        expected_exr = expected_linear.copy()
        expected_exr[:, :, :3] *= expected_exr[:, :, 3:4]
        delta = np.abs(actual.astype(np.float64) - expected_exr.astype(np.float64))
        actual_alpha = np.clip(actual[:, :, 3:4], 0.0, 1.0)
        actual_straight_linear = np.where(actual_alpha > 1e-8,
                                          actual[:, :, :3] / np.maximum(actual_alpha, 1e-8), 0.0)
        actual_srgb = linear_to_srgb(actual_straight_linear)
        actual_nominal = np.concatenate([actual_srgb, actual_alpha], axis=2)
        expected_nominal = expected_srgb.copy()
        image_delta = np.abs(actual_nominal[:, :, :3].astype(np.float64)
                             - expected_nominal[:, :, :3].astype(np.float64))
        rgb_mae = float(image_delta.mean())
        rgb_max = float(image_delta.max())
        alpha_max = float(delta[:, :, 3].max())
        ssim_values = ssim_map(expected_nominal[:, :, :3], actual_nominal[:, :, :3])
        ssim = float(ssim_values.mean())
        edges_expected = edge_mask(expected_nominal[:, :, :3])
        edges_actual = edge_mask(actual_nominal[:, :, :3])
        edge_p95 = edge_distance_p95(edges_expected, edges_actual)
        worst_pos = np.unravel_index(int(image_delta.argmax()), image_delta.shape)
        worst_sample = {"y": int(worst_pos[0]), "x": int(worst_pos[1]),
                        "expected": expected_exr[worst_pos[0], worst_pos[1], :3].tolist(),
                        "actual": actual[worst_pos[0], worst_pos[1], :3].tolist()}
        over = np.any(image_delta > 2.0 / 255.0, axis=2)
        wy, wx = worst_pos[:2]
        y0, y1 = max(0, wy - 2), min(actual.shape[0], wy + 3)
        x0, x1 = max(0, wx - 2), min(actual.shape[1], wx + 3)
        worst_sample["local_5x5_max_delta"] = delta[y0:y1, x0:x1, :3].max(axis=2).tolist()
        worst_sample["pixels_over_2_255"] = int(over.sum())
        worst_sample["per_channel_mean_abs_error"] = delta[:, :, :3].mean(axis=(0, 1)).tolist()
        roi_metrics = {}
        for roi_name, roi in (("subject", subject_roi), ("shadow", shadow_roi), ("detail", detail_roi)):
            if not roi.any():
                roi_metrics[roi_name] = {"pixels": 0, "status": "empty"}
                continue
            roi_metrics[roi_name] = {"pixels": int(roi.sum()),
                                     "mean_absolute_error_rgb": float(image_delta[roi].mean()),
                                     "ssim_rgb": float(ssim_values[roi].mean())}
        # Alpha can legitimately differ at a single geometry boundary pixel;
        # test it separately outside a fixed one-pixel image-edge band.
        pad = np.pad(edges_expected, 1)
        edge_band = np.zeros_like(edges_expected)
        for dy in range(3):
            for dx in range(3):
                edge_band |= pad[dy:dy + HEIGHT, dx:dx + WIDTH]
        alpha_safe = ~edge_band
        alpha_max_outside_edge = float(np.abs(actual_nominal[:, :, 3] - expected_nominal[:, :, 3])[alpha_safe].max()) if alpha_safe.any() else 0.0
        failed_rois = [n for n, v in roi_metrics.items() if v.get("pixels", 0) and
                       (v["mean_absolute_error_rgb"] > 2.0 / 255.0 or v["ssim_rgb"] < 0.99)]
        np.savez_compressed(out / f"{case_name}-f12-diff.npz", expected_nominal=expected_nominal,
                            actual_nominal=actual_nominal, subject_roi=subject_roi,
                            shadow_roi=shadow_roi, detail_roi=detail_roi,
                            rgb_abs_diff=image_delta)
        status = "failed" if (rgb_mae > 2.0 / 255.0 or ssim < 0.99 or edge_p95 > 1.0
                              or alpha_max_outside_edge > 1.0 / 255.0 or failed_rois) else "passed"
        case = {"status": status, "resolution": list(actual_size),
                "rgb_mae_nominal_srgb": rgb_mae, "rgb_max_nominal_srgb_record_only": rgb_max,
                "ssim_rgb": ssim, "edge_distance_p95_pixels": edge_p95,
                "alpha_max_scene_linear": alpha_max,
                "alpha_max_outside_1px_edge_band": alpha_max_outside_edge,
                "roi_metrics": roi_metrics, "worst_rgb_sample": worst_sample,
                "pixels_over_2_255_record_only": int(over.sum()),
                "alpha_min": float(actual[:, :, 3].min()),
                "alpha_max_value": float(actual[:, :, 3].max()),
                "transparent_pixels": int((actual[:, :, 3] == 0).sum()),
                "partial_alpha_pixels": int(((actual[:, :, 3] > 0) & (actual[:, :, 3] < 1)).sum()),
                "file": str(exr_path), "cpu_draw_seconds": cpu_elapsed,
                "processing_mode": f12_mode,
                "diff_artifact": str(out / f"{case_name}-f12-diff.npz"),
                "passes": {"Combined": "F12 published OPEN_EXR file"}}
        result["cases"][case_name] = case
        if status != "passed":
            raise AssertionError(f"{case_name}: F12 image gates failed: MAE {rgb_mae:.6g}, SSIM {ssim:.6g}, edge p95 {edge_p95:.3g}, alpha outside edge {alpha_max_outside_edge:.6g}, ROI failures={failed_rois}")
        if transparent:
            if case["transparent_pixels"] == 0 or case["partial_alpha_pixels"] == 0:
                raise AssertionError("transparent Film case did not preserve clear and partial alpha")
        elif case["alpha_min"] < 1.0 - 1e-6:
            raise AssertionError("opaque Film Combined alpha is not fully opaque")
        result["cases"][case_name] = case
    result.update({"status": "passed", "blender": bpy.app.version_string,
                   "build_hash": bpy.app.build_hash.decode(errors="replace") if isinstance(bpy.app.build_hash, bytes) else str(bpy.app.build_hash),
                   "combined_memory_image": "not inspected; background Blender clears Render Result after callback"})
except Exception as exc:
    result["error"] = repr(exc)
    result["traceback"] = traceback.format_exc()
finally:
    try:
        if bpy.context.scene and bpy.context.scene.render.engine == "CROQUIS_GPU":
            bpy.context.scene.render.engine = "BLENDER_EEVEE"
    except Exception:
        pass
    if registered:
        try:
            croquis.unregister()
        except Exception:
            pass
    (out / "engine-f12-smoke.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("CROQUIS_F12_RESULT=" + json.dumps(result, sort_keys=True))

sys.exit(0 if result["status"] == "passed" else 1)
