"""Windowed Blender 5.3 VIEW_3D integration test for Croquis Next-Gen viewport backend."""
from __future__ import annotations

import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

import bpy
from mathutils import Euler
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import croquis_blender as croquis  # noqa: E402
from croquis_blender import engine, props, scene_view  # noqa: E402
from croquis_blender.rendering.gpu.strokes import GpuStrokePass  # noqa: E402

out_dir = Path(os.environ["CROQUIS_TEST_OUT"]).resolve()
out_dir.mkdir(parents=True, exist_ok=True)
report = {
    "status": "failed",
    "suite": "nextgen_viewport_smoke",
    "scope": "live_view3d_camera_orbit_zero_blas_rebuild_presets_edits_shading_teardown",
    "backend_requested": os.getenv("CROQUIS_GPU_BACKEND") or None,
    "cases": {},
}

started = time.monotonic()
step_started = started
step = 0
draw_calls = []
original_view_draw = engine.CROQUIS_GPU.view_draw

orbit_ticks = 0
orbit_start_px = None
orbit_blas_misses_before = None
orbit_frames_start = 0

style_pixels_before = None
edit_pixels_before = None
shading_phase_started = None
shading_calls_start = 0


def _live_sessions():
    active = []
    for inst in list(engine._instances):
        try:
            if not inst._closed:
                active.append(inst)
        except ReferenceError:
            continue
    return active


def _tracked_view_draw(self, context, depsgraph):
    space = getattr(context, "space_data", None)
    shading = getattr(getattr(space, "shading", None), "type", "unknown")
    draw_calls.append({"shading": shading, "time": time.monotonic(), "backend": self._view_metrics.get("backend")})
    return original_view_draw(self, context, depsgraph)


engine.CROQUIS_GPU.view_draw = _tracked_view_draw
croquis.register()

import gpu  # noqa: E402

scene = bpy.context.scene
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"
scene.croquis.renderer_backend = "nextgen"
scene.croquis.paper = "cream"
scene.croquis.preset = "colour_marker"
scene.croquis.source = "camera"
assert props.RENDERER_BACKEND_NEXTGEN == "nextgen"

area = next(a for a in bpy.context.screen.areas if a.type == "VIEW_3D")
area.spaces.active.region_3d.view_perspective = "CAMERA"
area.spaces.active.overlay.show_overlays = False
scene.render.engine = "CROQUIS_GPU"
area.spaces.active.shading.type = "RENDERED"

try:
    report["backend_effective"] = str(gpu.platform.backend_type_get()).lower()
except Exception:
    report["backend_effective"] = None


def finish() -> None:
    resources = list(engine._resources)
    for a in bpy.context.screen.areas:
        if a.type == "VIEW_3D":
            a.spaces.active.shading.type = "SOLID"
    scene.render.engine = "BLENDER_EEVEE"
    croquis.unregister()
    engine.CROQUIS_GPU.view_draw = original_view_draw
    cleanup_ok = all(r.closed and r.nextgen is None and r.redraw_timer is None for r in resources)
    report["cleanup_ok"] = cleanup_ok
    if not cleanup_ok and report["status"] == "passed":
        report["status"] = "failed"
        report["error"] = "Next-Gen resources remained allocated after unregister"
    gc.collect()
    report["elapsed_seconds"] = time.monotonic() - started
    (out_dir / "nextgen-viewport-smoke.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("NEXTGEN_VIEWPORT_SMOKE=" + json.dumps(report), flush=True)
    bpy.ops.wm.quit_blender()


def advance():
    global step, step_started, orbit_ticks, orbit_start_px, orbit_blas_misses_before, orbit_frames_start
    global style_pixels_before, edit_pixels_before, shading_phase_started, shading_calls_start
    try:
        now = time.monotonic()
        if now - started > 120:
            raise TimeoutError(f"Next-Gen viewport test timed out at step {step}")
        if now - step_started > 15:
            raise TimeoutError(f"Step {step} did not advance in time")

        sessions = [s for s in _live_sessions() if s._view_texture is not None and s._view_metrics.get("backend") == "nextgen_gpu"]
        if any(s._view_metrics.get("stage") == "error" for s in _live_sessions()):
            err = next(s._view_metrics.get("error") for s in _live_sessions() if s._view_metrics.get("stage") == "error")
            raise RuntimeError(f"Next-Gen view_draw reported error: {err}")

        # Step 0: Wait for initial CAMERA view frame and check contract fields
        if step == 0:
            if not sessions:
                return 0.05
            cur = sessions[0]
            metrics = cur._view_metrics
            assert metrics["scene_linear"] is True
            assert metrics["zero_readback"] is True
            assert metrics["quality"] == "full"
            depsgraph = bpy.context.evaluated_depsgraph_get()
            cam = scene_view.camera_from_object(scene.camera.evaluated_get(depsgraph), depsgraph, scene)
            assert abs(cur._view_aspect - cam.aspect) < 1e-6
            px0 = GpuStrokePass.read(cur._view_texture)
            assert np.all(np.isfinite(px0)) and float(px0[:, :, :3].std()) > 0.01
            report["cases"]["camera_initial_draw"] = {
                "status": "passed",
                "passes_executed": metrics["passes_executed"],
                "resolution": metrics["resolution"],
                "max_callback_ms": round(cur._max_callback_ms, 3),
            }
            # Switch to PERSP free view and settle Step 1
            area.spaces.active.region_3d.view_perspective = "PERSP"
            area.tag_redraw()
            step = 1
            step_started = now
            return 0.08

        # Step 1: Wait 1 PERSP frame before starting 12-tick continuous orbit
        if step == 1:
            if not sessions or not sessions[0]._view_key or sessions[0]._view_key[-1] is not False:
                return 0.05
            cur = sessions[0]
            orbit_start_px = GpuStrokePass.read(cur._view_texture)
            orbit_blas_misses_before = int(cur._view_metrics["scene_stats"]["blas_misses"])
            orbit_frames_start = int(cur._frame_count)
            orbit_ticks = 0
            step = 2
            step_started = now
            return 0.02

        # Step 2: 12-step continuous camera orbit (no BLAS rebuilds, fast callbacks)
        if step == 2:
            if orbit_ticks < 12:
                rv3d = area.spaces.active.region_3d
                rv3d.view_rotation = Euler((0.0, 0.0, 0.14), "XYZ").to_quaternion() @ rv3d.view_rotation
                area.tag_redraw()
                orbit_ticks += 1
                step_started = now
                return 0.04
            cur = sessions[0]
            orbit_end_px = GpuStrokePass.read(cur._view_texture)
            blas_misses_after = int(cur._view_metrics["scene_stats"]["blas_misses"])
            fast_syncs = int(cur._view_metrics["scene_stats"]["sync_fast_path_count"])
            frames_published = int(cur._frame_count) - orbit_frames_start
            max_delta = float(np.abs(orbit_end_px - orbit_start_px).max())
            assert frames_published >= 4, f"Expected >=4 frames published during 12-tick orbit, got {frames_published}"
            assert blas_misses_after == orbit_blas_misses_before, (
                f"Expected 0 BLAS rebuilds during orbit: {orbit_blas_misses_before} -> {blas_misses_after}"
            )
            assert fast_syncs > 0, "Expected SceneBridge fast path hits during orbit"
            assert max_delta > 0.04, f"Orbit produced negligible pixel change: {max_delta}"
            report["cases"]["live_camera_orbit_zero_blas_rebuild"] = {
                "status": "passed",
                "orbit_ticks": orbit_ticks,
                "frames_published": frames_published,
                "blas_misses_before": orbit_blas_misses_before,
                "blas_misses_after": blas_misses_after,
                "fast_path_syncs": fast_syncs,
                "max_callback_ms": round(cur._max_callback_ms, 3),
                "max_pixel_delta": round(max_delta, 4),
            }
            style_pixels_before = orbit_end_px
            scene.croquis.preset = "watercolour"
            scene.croquis.paper = "kraft"
            scene.render.film_transparent = True
            scene.croquis.opacity = 50
            area.tag_redraw()
            step = 3
            step_started = now
            return 0.08

        # Step 3: Style + paper + transparent film update
        if step == 3:
            cur = sessions[0]
            if cur._view_metrics.get("passes_executed", 0) == 0:
                return 0.05
            if cur._frame_count <= orbit_frames_start + report["cases"]["live_camera_orbit_zero_blas_rebuild"]["frames_published"]:
                area.tag_redraw()
                return 0.05
            px_wc = GpuStrokePass.read(cur._view_texture)
            if px_wc.shape != style_pixels_before.shape:
                raise AssertionError("Viewport texture resized unexpectedly")
            delta = np.abs(px_wc[:, :, :3] - style_pixels_before[:, :, :3])
            changed_frac = float((delta.max(axis=2) > 0.01).mean())
            assert changed_frac > 0.05, f"Style/paper/film switch did not update pixels: {changed_frac}"
            assert float(px_wc[:, :, 3].min()) < 0.05, "Expected transparent sky pixels on clear film"
            report["cases"]["style_paper_transparent_update"] = {
                "status": "passed",
                "changed_pixel_fraction": round(changed_frac, 4),
                "sky_min_alpha": float(px_wc[:, :, 3].min()),
            }
            scene.render.film_transparent = False
            scene.croquis.preset = "colour_marker"
            scene.croquis.paper = "cream"
            edit_pixels_before = px_wc
            bpy.data.objects["Cube"].location.x += 0.65
            mat = bpy.data.materials.new("NextGen Red Mat")
            mat.use_nodes = True
            mat.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (0.85, 0.06, 0.04, 1.0)
            bpy.data.objects["Cube"].data.materials.clear()
            bpy.data.objects["Cube"].data.materials.append(mat)
            area.tag_redraw()
            step = 4
            step_started = now
            return 0.1

        # Step 4: Object transform & material edit update
        if step == 4:
            cur = sessions[0]
            px_ed = GpuStrokePass.read(cur._view_texture)
            changed_frac = float((np.abs(px_ed[:, :, :3] - edit_pixels_before[:, :, :3]).max(axis=2) > 0.01).mean())
            assert changed_frac > 0.05
            report["cases"]["scene_transform_and_material_edit"] = {
                "status": "passed",
                "changed_pixel_fraction": round(changed_frac, 4),
                "sync_full_count": cur._view_metrics["scene_stats"]["sync_full_count"],
            }
            area.spaces.active.shading.type = "SOLID"
            shading_phase_started = time.monotonic()
            shading_calls_start = len(draw_calls)
            step = 5
            step_started = now
            return 0.4

        # Step 5: Verify zero Next-Gen view_draw in SOLID, switch to MATERIAL
        if step == 5:
            solid_calls = [c for c in draw_calls[shading_calls_start:] if c["time"] >= shading_phase_started]
            assert not solid_calls, f"Unexpected Croquis view_draw in SOLID: {solid_calls}"
            area.spaces.active.shading.type = "MATERIAL"
            shading_phase_started = time.monotonic()
            shading_calls_start = len(draw_calls)
            step = 6
            step_started = now
            return 0.4

        # Step 6: Verify zero Next-Gen view_draw in MATERIAL, return to RENDERED
        if step == 6:
            mat_calls = [c for c in draw_calls[shading_calls_start:] if c["time"] >= shading_phase_started]
            assert not mat_calls, f"Unexpected Croquis view_draw in MATERIAL: {mat_calls}"
            area.spaces.active.shading.type = "RENDERED"
            shading_phase_started = time.monotonic()
            shading_calls_start = len(draw_calls)
            bpy.data.objects["Cube"].location.z += 0.05
            area.tag_redraw()
            step = 7
            step_started = now
            return 0.1

        # Step 7: Verify Next-Gen resumes cleanly in RENDERED
        if step == 7:
            rendered_calls = [
                c for c in draw_calls[shading_calls_start:]
                if c["time"] >= shading_phase_started and c["shading"] == "RENDERED"
            ]
            if not rendered_calls or not sessions:
                return 0.05
            report["cases"]["shading_isolation_and_resume"] = {
                "status": "passed",
                "solid_calls": 0,
                "material_calls": 0,
                "rendered_resumed_calls": len(rendered_calls),
            }
            report["status"] = "passed"
            finish()
            return None
    except Exception as exc:
        report["error"] = repr(exc)
        report["traceback"] = traceback.format_exc()
        finish()
        return None


bpy.app.timers.register(advance, first_interval=0.2)
