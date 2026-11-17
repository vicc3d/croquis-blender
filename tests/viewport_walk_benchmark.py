"""Three full-quality 30 s camera walks in the real windowed viewport."""
import gc
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import croquis_blender as croquis
from croquis_blender import engine, scene_view
from croquis_blender.rendering.gpu.strokes import GpuStrokePass
from croquis_blender.rendering.gpu.visibility import GpuVisibilityPass

OUT = Path(os.environ["CROQUIS_TEST_OUT"])
OUT.mkdir(parents=True, exist_ok=True)
PRESET = os.getenv("CROQUIS_WALK_PRESET", "colour_marker")
PROCESSING_MODE = os.getenv("CROQUIS_WALK_MODE", "cpu_gpu")
GC_MODE = os.getenv("CROQUIS_WALK_GC_MODE", "optimized")
CALLBACK_BUDGET_MS = float(os.getenv("CROQUIS_WALK_CALLBACK_BUDGET_MS", "4"))
WALK_SECONDS = float(os.getenv("CROQUIS_WALK_SECONDS", "30"))
WALK_COUNT = int(os.getenv("CROQUIS_WALK_COUNT", "3"))
PRESETS = {"ink", "grey_marker", "colour_marker", "watercolour", "hatched", "contrast"}
PROCESSING_MODES = {"cpu", "cpu_gpu"}
report = {
    "status": "failed", "suite": "viewport_walk_benchmark", "preset": PRESET,
    "backend": PROCESSING_MODE, "gc_mode": GC_MODE,
    "callback_budget_ms": CALLBACK_BUDGET_MS, "walk_seconds": WALK_SECONDS,
    "requested_walks": WALK_COUNT, "walks": [],
    "gc_diagnostic": {"calls": 0, "total_ms": 0.0,
                      "legacy_pass_collections_enabled": GC_MODE == "per_pass"},
    "observer": "no image readback during measured camera motion",
}
if PRESET not in PRESETS:
    raise ValueError(f"Unknown viewport walk preset: {PRESET}")
if PROCESSING_MODE not in PROCESSING_MODES:
    raise ValueError(f"Unknown viewport processing mode: {PROCESSING_MODE}")
if GC_MODE not in {"optimized", "per_pass"}:
    raise ValueError(f"Unknown viewport GC mode: {GC_MODE}")
if CALLBACK_BUDGET_MS < 0 or WALK_SECONDS <= 0 or WALK_COUNT < 1:
    raise ValueError("Callback budget must be nonnegative; walk duration/count must be positive")

gc_stats = {"calls": 0, "total_ms": 0.0}
original_visibility_call = GpuVisibilityPass.__call__
original_stroke_render = GpuStrokePass.render


def collect_after_pass(original):
    def wrapped(self, *args, **kwargs):
        try:
            return original(self, *args, **kwargs)
        finally:
            gc_started = time.perf_counter()
            gc.collect()
            gc_stats["calls"] += 1
            gc_stats["total_ms"] += (time.perf_counter() - gc_started) * 1000.0
    return wrapped


if GC_MODE == "per_pass":
    GpuVisibilityPass.__call__ = collect_after_pass(original_visibility_call)
    GpuStrokePass.render = collect_after_pass(original_stroke_render)
engine._VIEW_CALLBACK_BUDGET_MS = CALLBACK_BUDGET_MS

scene = bpy.context.scene
camera = scene.camera
area = next((item for item in bpy.context.screen.areas if item.type == "VIEW_3D"), None)
if camera is None or area is None:
    raise RuntimeError("The startup scene needs a camera and a 3D View")

initial_location = camera.location.copy()
initial_rotation = camera.rotation_euler.copy()
phase = "initial_settle"
walk_index = 0
walk_started = None
walk_started_stale_published = 0
walk_started_stale_discarded = 0
walk_event_times = {}
walk_camera_states = set()
walk_publications = []
walk_callback_times = []
walk_latest_key = None
final_frame_validation = None
phase_started = time.monotonic()
original_view_draw = engine.CROQUIS_GPU.view_draw
registered = False


def live_sessions():
    active = []
    for session in list(engine._instances):
        try:
            if not session._closed:
                active.append(session)
        except ReferenceError:
            continue
    return active


def camera_key():
    graph = bpy.context.evaluated_depsgraph_get()
    camera_value = scene_view.camera_from_object(
        camera.evaluated_get(graph), graph, scene)
    return engine.CROQUIS_GPU._camera_key(camera_value)


def record_view_draw(self, context, depsgraph):
    global final_frame_validation
    before = self._frame_count
    original_view_draw(self, context, depsgraph)
    if phase == "walking":
        callback_ms = self._view_metrics.get("callback_ms")
        if callback_ms is not None:
            walk_callback_times.append(float(callback_ms))
    if (phase in {"verifying", "ab_snapshot"} and self._view_texture is not None
            and self._view_key and self._view_key[0] == walk_latest_key):
        try:
            from croquis_blender.rendering.gpu.strokes import GpuStrokePass
            pixels = GpuStrokePass.read(self._view_texture, flip_y=False)
            import numpy as np
            expected_width = context.region.width
            expected_height = max(1, int(round(
                expected_width / max(self._view_aspect, 1e-6))))
            final_frame_validation = {
                "shape": list(pixels.shape),
                "expected_shape": [expected_height, expected_width, 4],
                "finite": bool(pixels.size and np.isfinite(pixels).all()),
                "sha256": hashlib.sha256(
                    np.ascontiguousarray(pixels).tobytes()).hexdigest(),
            }
            final_frame_validation["shape_matches_viewport"] = (
                final_frame_validation["shape"]
                == final_frame_validation["expected_shape"])
        except Exception as exc:
            final_frame_validation = {"error": repr(exc)}
    if self._frame_count <= before or not self._view_key:
        return
    published_key = self._view_key[0]
    event_time = walk_event_times.get(published_key)
    published_at = time.monotonic()
    walk_publications.append({
        "time": published_at,
        "key_known": event_time is not None,
        "event_to_publication_ms": ((published_at - event_time) * 1000.0
                                    if event_time is not None else None),
        "frame_age_ms": self._view_metrics.get("frame_age_ms"),
        "stale": bool(self._view_metrics.get("stale_frame_published", False)),
    })


def finish():
    global registered
    try:
        for item in bpy.context.screen.areas:
            if item.type == "VIEW_3D":
                item.spaces.active.shading.type = "SOLID"
        scene.render.engine = "BLENDER_EEVEE"
        if registered:
            croquis.unregister()
            registered = False
        engine.CROQUIS_GPU.view_draw = original_view_draw
        GpuVisibilityPass.__call__ = original_visibility_call
        GpuStrokePass.render = original_stroke_render
        report["redraw_resources_closed"] = all(
            resource.closed and resource.redraw_timer is None
            for resource in list(engine._resources))
        report["gc_diagnostic"].update(gc_stats)
        walks_complete = (len(report["walks"]) == WALK_COUNT
                          and all(walk["complete_frames_discarded"] == 0
                                  and walk["complete_latest_state_published"]
                                  and walk["frames_published_during_walk"] > 0
                                  for walk in report["walks"])
                          and bool(report.get("fixed_camera_frame", {}).get("sha256")))
        report["status"] = ("passed" if walks_complete
                            and report["redraw_resources_closed"] else "failed")
    except Exception as exc:
        report["status"] = "failed"
        report["cleanup_error"] = repr(exc)
    finally:
        gc.collect()
        (OUT / f"viewport-walk-{PRESET}.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8")
        print("CROQUIS_VIEWPORT_WALK_RESULT=" + json.dumps(report), flush=True)
        bpy.ops.wm.quit_blender()


def fail(message):
    report["error"] = message
    report["traceback"] = traceback.format_exc()
    finish()
    return None


def begin_walk(session, now):
    global phase, phase_started, walk_index, walk_started
    global walk_started_stale_published, walk_started_stale_discarded
    global walk_event_times, walk_camera_states
    global walk_publications, walk_latest_key
    global walk_callback_times, final_frame_validation
    walk_started = now
    walk_started_stale_published = session._published_stale_frames
    walk_started_stale_discarded = session._discarded_stale_frames
    walk_event_times = {}
    walk_camera_states = set()
    walk_publications = []
    walk_callback_times = []
    final_frame_validation = None
    walk_latest_key = None
    phase = "walking"
    phase_started = now


def advance():
    global phase, phase_started, walk_index, walk_latest_key, final_frame_validation
    try:
        now = time.monotonic()
        if now - phase_started > WALK_SECONDS + 75.0:
            raise TimeoutError(f"Viewport walk {walk_index + 1} stalled during {phase}")
        sessions = live_sessions()
        if not sessions:
            return 0.05
        session = sessions[-1]
        region = next((item for item in area.regions if item.type == "WINDOW"), None)
        if region is None:
            raise RuntimeError("3D View window region disappeared")

        if phase in {"initial_settle", "reset_settle"}:
            current_key = session._view_key[0] if session._view_key else None
            if (session._job is not None or session._view_dirty or current_key is None
                    or current_key != walk_latest_key):
                return 0.05
            if phase == "initial_settle":
                begin_walk(session, now)
                return 0.02
            walk_index += 1
            if walk_index >= WALK_COUNT:
                finish()
                return None
            begin_walk(session, now)
            return 0.02

        if phase == "ab_snapshot":
            current_key = session._view_key[0] if session._view_key else None
            if (session._job is not None or session._view_dirty
                    or current_key != walk_latest_key):
                return 0.05
            if final_frame_validation is None:
                area.tag_redraw()
                return 0.05
            if (not final_frame_validation.get("finite")
                    or not final_frame_validation.get("shape_matches_viewport")):
                raise AssertionError(f"Fixed-camera comparison frame failed validation: "
                                     f"{final_frame_validation}")
            report["fixed_camera_frame"] = final_frame_validation
            finish()
            return None

        elapsed = now - walk_started
        if elapsed < WALK_SECONDS:
            camera.location = initial_location + Vector((0.002, 0.0, 0.0)) * (
                len(walk_camera_states) + 1)
            camera.rotation_euler = (
                Vector((0.0, 0.0, 0.0)) - camera.location
            ).to_track_quat("-Z", "Y").to_euler()
            bpy.context.view_layer.update()
            key = camera_key()
            walk_latest_key = key
            walk_camera_states.add(key)
            walk_event_times[key] = now
            area.tag_redraw()
            return 0.05

        # The movement timer stops at exactly 30 s. Verify the final complete
        # image during a later GPU draw callback, outside the timed interval.
        if phase == "walking":
            phase = "verifying"
        current_key = session._view_key[0] if session._view_key else None
        if (session._job is not None or session._view_dirty
                or current_key != walk_latest_key):
            return 0.05
        if final_frame_validation is None:
            area.tag_redraw()
            return 0.05
        if ("error" in final_frame_validation
                or not final_frame_validation.get("shape_matches_viewport")
                or not final_frame_validation.get("finite")):
            raise AssertionError(f"Final complete viewport frame failed validation: "
                                 f"{final_frame_validation}")

        frame_publications = [item for item in walk_publications
                              if walk_started <= item["time"] <= walk_started + WALK_SECONDS]
        settled_publications = [item for item in walk_publications
                                if walk_started <= item["time"] <= now]
        event_latencies = [item["event_to_publication_ms"] for item in settled_publications
                           if item["event_to_publication_ms"] is not None]
        frame_ages = [item["frame_age_ms"] for item in settled_publications
                      if item["frame_age_ms"] is not None]
        import numpy as np
        duration = now - walk_started
        if duration < WALK_SECONDS or len(walk_camera_states) < 10 or not frame_publications:
            raise AssertionError(
                f"Walk {walk_index + 1} did not exercise enough full-quality movement: "
                f"{duration=:.3f}s, camera_states={len(walk_camera_states)}, "
                f"publications={len(frame_publications)}")
        report["walks"].append({
            "walk": walk_index + 1,
            "duration_seconds": duration,
            "camera_updates": len(walk_camera_states),
            "unique_camera_states": len(walk_camera_states),
            "frames_published_during_walk": len(frame_publications),
            "publication_rate_fps": len(frame_publications) / WALK_SECONDS,
            "event_to_publication_ms": {
                "samples": len(event_latencies),
                "p50": float(np.percentile(event_latencies, 50)) if event_latencies else None,
                "p95": float(np.percentile(event_latencies, 95)) if event_latencies else None,
                "p99": float(np.percentile(event_latencies, 99)) if event_latencies else None,
            },
            "frame_age_ms_p95": (float(np.percentile(frame_ages, 95))
                                  if frame_ages else None),
            "complete_frame_age_basis": "job_start_to_publication",
            "complete_frames_discarded": (
                session._discarded_stale_frames - walk_started_stale_discarded),
            "stale_frames_published": (
                session._published_stale_frames - walk_started_stale_published),
            "callback_ms": {
                "samples": len(walk_callback_times),
                "p50": float(np.percentile(walk_callback_times, 50))
                if walk_callback_times else None,
                "p95": float(np.percentile(walk_callback_times, 95))
                if walk_callback_times else None,
                "p99": float(np.percentile(walk_callback_times, 99))
                if walk_callback_times else None,
                "max": max(walk_callback_times, default=0.0),
            },
            "resolution": final_frame_validation["expected_shape"][1::-1],
            "viewport_region": [region.width, region.height],
            "frame_validation": final_frame_validation,
            "quality": "full configured viewport resolution",
            "complete_latest_state_published": current_key == walk_latest_key,
        })
        if walk_index + 1 >= WALK_COUNT:
            camera.location = initial_location.copy()
            camera.rotation_euler = initial_rotation.copy()
            bpy.context.view_layer.update()
            walk_latest_key = camera_key()
            walk_event_times[walk_latest_key] = time.monotonic()
            final_frame_validation = None
            area.tag_redraw()
            phase = "ab_snapshot"
            phase_started = time.monotonic()
            return 0.05
        camera.location = initial_location.copy()
        camera.rotation_euler = initial_rotation.copy()
        bpy.context.view_layer.update()
        walk_latest_key = camera_key()
        walk_event_times[walk_latest_key] = time.monotonic()
        area.tag_redraw()
        phase = "reset_settle"
        phase_started = time.monotonic()
        return 0.05
    except Exception as exc:
        report["error"] = repr(exc)
        report["traceback"] = traceback.format_exc()
        finish()
        return None


try:
    croquis.register()
    registered = True
    if GC_MODE == "per_pass":
        report["gc_diagnostic"]["legacy_pass_collections_enabled"] = True
    scene.croquis.processing_mode = PROCESSING_MODE
    scene.croquis.preset = PRESET
    scene.croquis.paper = "white"
    scene.croquis.source = "camera"
    area.spaces.active.region_3d.view_perspective = "CAMERA"
    area.spaces.active.overlay.show_overlays = False
    engine.CROQUIS_GPU.view_draw = record_view_draw
    scene.render.engine = "CROQUIS_GPU"
    area.spaces.active.shading.type = "RENDERED"
    phase_started = time.monotonic()
    walk_latest_key = camera_key()
    bpy.app.timers.register(advance, first_interval=0.2)
except Exception as exc:
    report["error"] = repr(exc)
    report["traceback"] = traceback.format_exc()
    finish()
