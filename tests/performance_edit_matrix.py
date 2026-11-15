"""Warm instance/geometry/material/light/style edits through GPU readback.

This is an executable acceptance gate, not a cache microbenchmark: every timed
sample mutates a real Blender scene, updates the dependency graph, captures it
through BlenderView, renders through GpuRenderer, and synchronously reads back
the completed 1920x1080 GPU texture.
"""
import gc
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from croquis_blender import scene_view as sv
from croquis_blender.core import presets
from croquis_blender.rendering import RenderRequest
from croquis_blender.rendering.gpu.renderer import GpuRenderer
from croquis_blender.rendering.gpu.strokes import GpuStrokePass

OUT = Path(os.environ["CROQUIS_TEST_OUT"]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
SAMPLE_COUNT = int(os.getenv("CROQUIS_PERF_EDIT_SAMPLES", "30"))
TARGET_P95_MS = 1000.0
TRIANGLE_TARGET = 1_700_000
WIDTH, HEIGHT = 1920, 1080
report = {
    "status": "running", "suite": "performance_instance_edit_matrix",
    "scope": "shared_mesh_object_instances_1080p_edit_to_gpu_readback",
    "target_p95_ms": TARGET_P95_MS,
    "requested_samples_per_edit": SAMPLE_COUNT,
    "resolution": [WIDTH, HEIGHT],
    "cold": {}, "edits": {}, "coverage": {},
    "equivalence_tolerance": {"sample_points": 256, "atol": 2e-6, "rtol": 2e-6},
}
renderer = None
cache = None
layers = None


def save_report():
    (OUT / "performance-edit-matrix.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")


def make_scene():
    scene = bpy.context.scene
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    grid = 190
    axis = np.linspace(-0.46, 0.46, grid + 1, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis)
    coords = np.column_stack((xx.ravel(), yy.ravel(),
                              (0.025 * np.sin(xx * 6.0) * np.cos(yy * 5.0)).ravel()))
    cells_y, cells_x = np.meshgrid(np.arange(grid), np.arange(grid), indexing="ij")
    a = (cells_y * (grid + 1) + cells_x).ravel()
    faces = np.empty((grid * grid * 2, 3), dtype=np.int32)
    faces[0::2] = np.column_stack((a, a + 1, a + grid + 2))
    faces[1::2] = np.column_stack((a, a + grid + 2, a + grid + 1))
    mesh = bpy.data.meshes.new("Shared 72k triangle surface")
    mesh.vertices.add(len(coords))
    mesh.vertices.foreach_set("co", coords.reshape(-1))
    mesh.loops.add(faces.size)
    mesh.loops.foreach_set("vertex_index", faces.reshape(-1))
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set("loop_start", np.arange(len(faces), dtype=np.int32) * 3)
    mesh.polygons.foreach_set("loop_total", np.full(len(faces), 3, dtype=np.int32))
    mesh.update(calc_edges=True)
    sharp_edge = mesh.attributes.get("sharp_edge")
    if sharp_edge is None:
        sharp_edge = mesh.attributes.new("sharp_edge", "BOOLEAN", "EDGE")
    sharp_edge.data.foreach_set("value", np.zeros(len(sharp_edge.data), dtype=np.bool_))
    del coords, xx, yy, cells_x, cells_y, a, faces

    material = bpy.data.materials.new("Editable shared surface material")
    material.use_nodes = True
    principled = material.node_tree.nodes.get("Principled BSDF")
    base_color = principled.inputs.get("Base Color")
    base_color.default_value = (0.18, 0.36, 0.72, 1.0)
    mesh.materials.append(material)

    objects = []
    columns, rows = 6, 4
    for index in range(columns * rows):
        obj = bpy.data.objects.new(f"Shared instance {index:02d}", mesh)
        scene.collection.objects.link(obj)
        col, row = index % columns, index // columns
        obj.location = ((col - (columns - 1) / 2) * 1.30,
                        (row - (rows - 1) / 2) * 1.30, 0.0)
        objects.append(obj)
    deform = objects[0].modifiers.new("Edited wave deformation", "WAVE")
    deform.height = 0.015
    deform.width = 0.75

    cam_data = bpy.data.cameras.new("Performance camera")
    camera = bpy.data.objects.new("Performance camera", cam_data)
    scene.collection.objects.link(camera)
    camera.location = (0.0, -13.8, 9.0)
    camera.rotation_euler = (Vector((0.0, 0.0, 0.0)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    cam_data.lens = 48
    scene.camera = camera

    sun_data = bpy.data.lights.new("Editable Croquis sun", type="SUN")
    sun = bpy.data.objects.new("Editable Croquis sun", sun_data)
    scene.collection.objects.link(sun)
    sun.rotation_euler = (math.radians(31), math.radians(18), math.radians(-24))

    scene.render.resolution_x = WIDTH
    scene.render.resolution_y = HEIGHT
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.0
    scene.render.film_transparent = False
    settings = presets.apply_preset(presets.DEFAULTS, "colour_marker")
    settings["paper"] = "white"
    settings["light"] = "sun"
    return scene, objects, camera, sun, material, principled, base_color, deform, settings


def render_frame(scene, camera_obj, settings, *, mutation=None, keep_pixels=False,
                 include_updates=False):
    started = time.perf_counter()
    hits_before, misses_before = cache.hits, cache.misses
    core_revalidations_before = cache.core_revalidations
    if os.getenv("CROQUIS_TRACE_CACHE_UPDATES"):
        cache._diagnostic_update_events = []
    if mutation is not None:
        mutation()
    bpy.context.view_layer.update()
    updated = time.perf_counter()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    update_info = []
    if include_updates:
        for update in getattr(depsgraph, "updates", ()):
            updated_id = getattr(update, "id", None)
            rna = getattr(updated_id, "bl_rna", None)
            update_info.append({
                "type": getattr(rna, "identifier", "unknown"),
                "name": getattr(updated_id, "name", ""),
                "id_ptr": sv.GeometryCache._ptr(updated_id) if updated_id else 0,
                "original_ptr": (sv.GeometryCache._ptr(getattr(updated_id, "original", updated_id))
                                 if updated_id else 0),
                "is_updated_transform": bool(getattr(update, "is_updated_transform", False)),
                "is_updated_geometry": bool(getattr(update, "is_updated_geometry", False)),
                "is_updated_shading": bool(getattr(update, "is_updated_shading", False)),
                "is_updated_data": bool(getattr(updated_id, "is_updated_data", False)),
            })
    camera = sv.camera_from_object(camera_obj.evaluated_get(depsgraph), depsgraph, scene)
    source = sv.BlenderView(bpy.context, depsgraph, camera, cache=cache)
    captured = time.perf_counter()
    frame_layers, passes, timings = renderer.render(
        source, RenderRequest(WIDTH, purpose="diagnostic", settings=settings), settings)
    rendered = time.perf_counter()
    if frame_layers.gpu_texture is None:
        raise AssertionError("GpuRenderer produced no GPU texture")
    pixels = GpuStrokePass.read(frame_layers.gpu_texture)
    completed = time.perf_counter()
    depth_stats = timings.get("depth", {})
    stroke_stats = timings.get("stroke_rasterization", {})
    depth_cache_observed = not timings.get("view_cache_hit", False)
    if pixels.shape != (HEIGHT, WIDTH, 4) or not np.isfinite(pixels).all():
        raise AssertionError(f"GPU readback invalid: shape={pixels.shape}")
    result = {
        "edit_and_depsgraph_ms": (updated - started) * 1000.0,
        "capture_ms": (captured - updated) * 1000.0,
        "renderer_ms": (rendered - captured) * 1000.0,
        "readback_ms": (completed - rendered) * 1000.0,
        "edit_to_readback_ms": (completed - started) * 1000.0,
        "cache_hits": int(cache.hits - hits_before),
        "cache_misses": int(cache.misses - misses_before),
        "core_revalidations": int(cache.core_revalidations - core_revalidations_before),
        "triangles": int(len(source._tris)),
        "passes": passes,
        "renderer_timings": timings,
        "line_stroke_cache_hits": int(timings.get("line_stroke_cache_hits", 0)),
        "line_stroke_cache_misses": int(timings.get("line_stroke_cache_misses", 0)),
        "simplification_cache_hits": int(timings.get("simplification_cache_hits", 0)),
        "simplification_cache_misses": int(timings.get("simplification_cache_misses", 0)),
        "depth_result_cache_hits": int(bool(depth_cache_observed and depth_stats.get("result_cache_hit"))),
        "depth_result_cache_misses": int(bool(depth_cache_observed
                                                and depth_stats.get("result_cache_hit") is False)),
        "depth_readback_bytes": int(depth_stats.get("readback_bytes", 0)),
        "coverage_cache_hits": int(stroke_stats.get("coverage_cache_hits", 0)),
        "coverage_cache_misses": int(stroke_stats.get("coverage_cache_misses", 0)),
        "coverage_cache_gpu_bytes": int(stroke_stats.get("coverage_cache_gpu_bytes", 0)),
        "coverage_cache_cpu_bytes": int(stroke_stats.get("coverage_cache_cpu_bytes", 0)),
        "pixels": pixels if keep_pixels else None,
    }
    if os.getenv("CROQUIS_TRACE_CACHE_UPDATES"):
        result["cache_update_events"] = list(cache._diagnostic_update_events)
    if include_updates:
        result["depsgraph_updates"] = update_info
        if os.getenv("CROQUIS_TRACE_CACHE_UPDATES"):
            result["evaluated_meshes"] = [{
                "object": inst.object.name,
                "object_ptr": sv.GeometryCache._ptr(inst.object),
                "object_original_ptr": sv.GeometryCache._ptr(
                    getattr(inst.object, "original", inst.object)),
                "mesh_ptr": sv.GeometryCache._ptr(inst.object.data),
                "mesh_original_ptr": sv.GeometryCache._ptr(
                    getattr(inst.object.data, "original", inst.object.data)),
                "mesh_is_updated_data": bool(getattr(inst.object.data, "is_updated_data", False)),
                "mesh_original_is_updated_data": bool(getattr(
                    getattr(inst.object.data, "original", inst.object.data),
                    "is_updated_data", False)),
            } for inst in depsgraph.object_instances if inst.object.type == "MESH"]
    frame_layers = None
    source = None
    if not keep_pixels:
        pixels = None
    return result


def verify_fresh_renderer(scene, camera_obj, settings, incremental_samples, label):
    """Compare representative pixels with a new capture/cache/renderer."""
    global renderer, cache
    fresh_renderer = GpuRenderer()
    fresh_cache = sv.GeometryCache()
    previous_renderer, previous_cache = renderer, cache
    try:
        renderer, cache = fresh_renderer, fresh_cache
        fresh = render_frame(scene, camera_obj, settings, keep_pixels=True)
        actual = fresh["pixels"]
        expected = incremental_samples
        delta = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
        threshold = 2e-6 + 2e-6 * np.abs(expected.astype(np.float64))
        threshold_failures = int(np.count_nonzero(delta > threshold))
        passed = threshold_failures == 0
        return {"status": "passed" if passed else "failed",
                "compared_pixels": int(actual.shape[0] * actual.shape[1]),
                "compared_channels": int(actual.size),
                "threshold_failures": threshold_failures,
                "max_abs_delta": float(delta.max(initial=0.0)),
                "mean_abs_delta": float(delta.mean()) if delta.size else 0.0,
                "label": label}
    finally:
        renderer, cache = previous_renderer, previous_cache
        fresh_renderer.close()
        fresh_renderer = None
        fresh_cache.clear()
        gc.collect()


def summarize(frames):
    fields = ("edit_and_depsgraph_ms", "capture_ms", "renderer_ms",
              "readback_ms", "edit_to_readback_ms")
    out = {"samples": len(frames)}
    for field in fields:
        values = np.asarray([frame[field] for frame in frames], dtype=np.float64)
        out[field] = {"median_ms": float(np.median(values)),
                      "p95_ms": float(np.percentile(values, 95)),
                      "max_ms": float(values.max(initial=0.0))}
    return out


try:
    import gpu
    gpu.init()
    requested_backend = os.getenv('CROQUIS_GPU_BACKEND')
    if requested_backend and gpu.platform.backend_type_get().lower() != requested_backend:
        raise AssertionError('Effective GPU backend differs from the requested backend')
    fixture_start = time.perf_counter()
    (scene, objects, camera_obj, sun_obj, material, principled,
     base_color, deform, settings) = make_scene()
    bpy.context.view_layer.update()
    fixture_ms = (time.perf_counter() - fixture_start) * 1000.0
    renderer = GpuRenderer()
    cache = sv.GeometryCache()
    if os.getenv("CROQUIS_TRACE_CACHE_UPDATES"):
        original_invalidate_updates = cache.invalidate_updates

        def observe_cache_updates(updates):
            updates = tuple(updates)
            events = getattr(cache, "_diagnostic_update_events", None)
            if events is not None:
                events.extend({
                    "type": getattr(getattr(getattr(update, "id", None),
                                             "bl_rna", None), "identifier", "unknown"),
                    "name": getattr(getattr(update, "id", None), "name", ""),
                    "id_ptr": sv.GeometryCache._ptr(getattr(update, "id", None)),
                    "original_ptr": sv.GeometryCache._ptr(getattr(
                        getattr(update, "id", None), "original", getattr(update, "id", None))),
                    "is_updated_transform": bool(getattr(update, "is_updated_transform", False)),
                    "is_updated_geometry": bool(getattr(update, "is_updated_geometry", False)),
                    "is_updated_shading": bool(getattr(update, "is_updated_shading", False)),
                    "is_updated_data": bool(getattr(getattr(update, "id", None),
                                                    "is_updated_data", False)),
                } for update in updates)
            return original_invalidate_updates(updates)

        cache.invalidate_updates = observe_cache_updates

    # This cold render is measured once and never mixed into any warm p95.
    cold = render_frame(scene, camera_obj, settings)
    report["cold"] = cold.copy()
    report["fixture"] = {
        "build_ms": fixture_ms,
        "shared_mesh_object_instances": len(objects),
        "shared_mesh_datablocks": len({obj.data.as_pointer() for obj in objects}),
        "collection_instances": 0,
        "geometry_nodes_instances": 0,
        "instance_coverage_note": "Object instances share one mesh datablock; Collection and Geometry Nodes instancing are not covered.",
        "triangles_per_instance": 190 * 190 * 2,
        "evaluated_triangles": cold["triangles"],
        "target_triangles": TRIANGLE_TARGET,
        "resolution": [WIDTH, HEIGHT],
    }
    if cold["triangles"] < TRIANGLE_TARGET:
        raise AssertionError(f"fixture has only {cold['triangles']} evaluated triangles")
    report["cold"]["cache_state"] = "empty session cache; excluded from edit p95"
    build_hash = bpy.app.build_hash
    if isinstance(build_hash, bytes):
        build_hash = build_hash.decode(errors="replace")
    report["environment"] = {
        "blender": bpy.app.version_string,
        "build_hash": str(build_hash),
        "numpy": np.__version__,
        "gpu_backend": str(gpu.platform.backend_type_get()).lower(),
        "gpu_vendor": str(gpu.platform.vendor_get()),
        "gpu_renderer": str(gpu.platform.renderer_get()),
    }
    save_report()

    transform_origin = objects[0].location.copy()
    cases = [
        ("instance_transform", lambda i: setattr(
            objects[0], "location",
            (transform_origin.x + (0.025 if i % 2 else -0.025),
             transform_origin.y, transform_origin.z))),
        ("geometry_modifier", lambda i: setattr(deform, "height", 0.012 + (i % 2) * 0.018)),
        ("sharp_edge", lambda i: setattr(
            objects[0].data.attributes.get("sharp_edge").data[0], "value", bool(i % 2))),
        ("material", lambda i: setattr(base_color, "default_value",
                                         ((0.16, 0.35, 0.72, 1.0) if i % 2 else (0.72, 0.28, 0.12, 1.0)))),
        ("sun", lambda i: setattr(sun_obj, "rotation_euler",
                                   (math.radians(31), math.radians(18), math.radians(-24 + (i % 2) * 12)))),
        ("style", lambda i: settings.__setitem__("strength", 85 if i % 2 else 115)),
    ]
    selected_cases = {
        name.strip() for name in os.getenv("CROQUIS_PERF_CASES", "").split(",")
        if name.strip()
    }
    if selected_cases:
        unknown_cases = selected_cases - {name for name, _edit in cases}
        if "sharp_edge" in selected_cases:
            unknown_cases.discard("sharp_edge")
        if unknown_cases:
            raise ValueError(f"Unknown performance edit case(s): {sorted(unknown_cases)}")
        cases = [(name, edit) for name, edit in cases if name in selected_cases]
        report["diagnostic_case_filter"] = sorted(selected_cases)
    else:
        cases = [(name, edit) for name, edit in cases if name != "sharp_edge"]

    for case_name, edit_factory in cases:
        warmup_frames = []
        warmup_equivalence = []
        # Prime both alternating states, in order, before collecting the
        # requested samples. These frames are reported but never enter p95.
        for state_index in range(2):
            warmup = render_frame(
                scene, camera_obj, settings,
                mutation=lambda i=state_index, change=edit_factory: change(i),
                keep_pixels=True)
            warmup_pixels = warmup.pop("pixels")
            warmup["state_index"] = state_index
            warmup_frames.append(warmup)
            warmup_equivalence.append(verify_fresh_renderer(
                scene, camera_obj, settings, warmup_pixels,
                f"{case_name} warmup state {state_index}"))
            warmup_pixels = None
        warm_frames = []
        equivalence = []
        for sample_index in range(SAMPLE_COUNT):
            compare = sample_index in (0, SAMPLE_COUNT - 1)
            deferred_edit = lambda i=sample_index, change=edit_factory: change(i)
            profiler = None
            if sample_index == 1 and os.getenv('CROQUIS_PROFILE'):
                import cProfile
                profiler = cProfile.Profile()
                profiler.enable()
            frame = render_frame(scene, camera_obj, settings, mutation=deferred_edit,
                                 keep_pixels=compare, include_updates=sample_index == 0)
            if profiler is not None:
                import pstats
                profiler.disable()
                with (OUT / f'{case_name}-profile.txt').open('w') as profile_out:
                    pstats.Stats(profiler, stream=profile_out).sort_stats('cumulative').print_stats(60)
            pixels = frame.pop("pixels")
            frame["sample_index"] = sample_index
            warm_frames.append(frame)
            if compare:
                equivalence.append(verify_fresh_renderer(
                    scene, camera_obj, settings, pixels,
                    f"{case_name} sample {sample_index}"))
            pixels = None
            report['progress'] = {'case': case_name, 'completed_samples': sample_index + 1,
                                  'last_frame_ms': frame['edit_to_readback_ms']}
            save_report()
            print("CROQUIS_EDIT_SAMPLE=" + json.dumps({
                "case": case_name, "index": sample_index,
                "edit_to_readback_ms": frame["edit_to_readback_ms"]}), flush=True)
        summary = summarize(warm_frames)
        p95 = summary["edit_to_readback_ms"]["p95_ms"]
        line_stroke_reuse = (case_name != "material" or all(
            frame["line_stroke_cache_hits"] > 0
            and frame["line_stroke_cache_misses"] == 0
            for frame in warm_frames))
        simplification_reuse = all(
            frame["simplification_cache_hits"] > 0
            and frame["simplification_cache_misses"] == 0
            for frame in warm_frames)
        depth_result_reuse = (case_name not in ("instance_transform", "geometry_modifier")
                              or any(frame["depth_result_cache_hits"] > 0
                                     for frame in warm_frames))
        coverage_cache_reuse = (case_name not in ("instance_transform", "geometry_modifier")
                                or all(frame["coverage_cache_hits"] > 0
                                       and frame["coverage_cache_misses"] == 0
                                       for frame in warm_frames))
        material_geometry_reuse = (case_name != "material" or all(
            frame["core_revalidations"] == 0 for frame in warm_frames))
        complete = len(warm_frames) == SAMPLE_COUNT and SAMPLE_COUNT >= 30 and not os.getenv('CROQUIS_PROFILE')
        warmup_equivalent = all(item["status"] == "passed" for item in warmup_equivalence)
        equivalent = (all(item["status"] == "passed" for item in equivalence)
                      and warmup_equivalent)
        status = ("passed" if complete and equivalent and line_stroke_reuse and depth_result_reuse
                  and simplification_reuse and coverage_cache_reuse and material_geometry_reuse
                  and p95 <= TARGET_P95_MS else "failed")
        report["edits"][case_name] = {
            "status": status,
            "coverage": {"requested_samples": SAMPLE_COUNT,
                         "completed_samples": len(warm_frames),
                         "warmup_frames": len(warmup_frames),
                         "cold_sample_separate": True,
                         "warmups_excluded_from_p95": True,
                         "equivalence_checks": len(equivalence),
                         "equivalence_passed": equivalent,
                         "material_line_stroke_reuse_after_cold_capture": line_stroke_reuse,
                         "repeated_simplification_state_reuse": simplification_reuse,
                         "material_edit_avoids_geometry_revalidation": material_geometry_reuse,
                         "repeated_depth_state_reuse": depth_result_reuse,
                         "repeated_coverage_state_reuse": coverage_cache_reuse},
            "target_p95_ms": TARGET_P95_MS,
            "summary": summary,
            "warmup": {
                "states": 2,
                "excluded_from_p95": True,
                "frames": warmup_frames,
                "equivalence": warmup_equivalence,
                "equivalence_passed": warmup_equivalent,
                "resource_totals": {
                    "geometry_cache_hits": sum(f["cache_hits"] for f in warmup_frames),
                    "geometry_cache_misses": sum(f["cache_misses"] for f in warmup_frames),
                    "line_stroke_cache_hits": sum(f["line_stroke_cache_hits"] for f in warmup_frames),
                    "line_stroke_cache_misses": sum(f["line_stroke_cache_misses"] for f in warmup_frames),
                    "simplification_cache_hits": sum(f["simplification_cache_hits"] for f in warmup_frames),
                    "simplification_cache_misses": sum(f["simplification_cache_misses"] for f in warmup_frames),
                    "depth_result_cache_hits": sum(f["depth_result_cache_hits"] for f in warmup_frames),
                    "depth_result_cache_misses": sum(f["depth_result_cache_misses"] for f in warmup_frames),
                    "depth_readback_bytes": sum(f["depth_readback_bytes"] for f in warmup_frames),
                    "coverage_cache_hits": sum(f["coverage_cache_hits"] for f in warmup_frames),
                    "coverage_cache_misses": sum(f["coverage_cache_misses"] for f in warmup_frames),
                    "coverage_cache_gpu_bytes": max((f["coverage_cache_gpu_bytes"] for f in warmup_frames), default=0),
                    "coverage_cache_cpu_bytes": max((f["coverage_cache_cpu_bytes"] for f in warmup_frames), default=0),
                },
            },
            "frames": warm_frames,
            "equivalence": equivalence,
            "cache_samples": [{"hits": f["cache_hits"], "misses": f["cache_misses"]}
                              for f in warm_frames],
            "line_stroke_cache": {
                "hits": sum(f["line_stroke_cache_hits"] for f in warm_frames),
                "misses": sum(f["line_stroke_cache_misses"] for f in warm_frames),
                "reused_after_cold_capture": line_stroke_reuse,
            },
            "depth_result_cache": {
                "hits": sum(f["depth_result_cache_hits"] for f in warm_frames),
                "misses": sum(f["depth_result_cache_misses"] for f in warm_frames),
                "readback_bytes": sum(f["depth_readback_bytes"] for f in warm_frames),
                "reused_after_cold_capture": depth_result_reuse,
            },
            "coverage_cache": {
                "hits": sum(f["coverage_cache_hits"] for f in warm_frames),
                "misses": sum(f["coverage_cache_misses"] for f in warm_frames),
                "reused_after_warmup": coverage_cache_reuse,
                "max_gpu_bytes": max((f["coverage_cache_gpu_bytes"] for f in warm_frames), default=0),
                "max_cpu_bytes": max((f["coverage_cache_cpu_bytes"] for f in warm_frames), default=0),
            },
            "passes": warm_frames[-1]["passes"] if warm_frames else {},
        }
        report["coverage"][case_name] = report["edits"][case_name]["coverage"]
        save_report()
        gc.collect()

    report["status"] = ("passed" if all(e["status"] == "passed"
                                         for e in report["edits"].values())
                        else "failed")
except Exception as exc:
    report["status"] = "failed"
    report["error"] = repr(exc)
    report["traceback"] = traceback.format_exc()
finally:
    layers = None
    if renderer is not None:
        renderer.close()
    renderer = None
    if cache is not None:
        cache.clear()
    cache = None
    try:
        sv.unregister()
    except Exception:
        pass
    gc.collect()
    save_report()
    print("CROQUIS_PERFORMANCE_EDIT_MATRIX=" + json.dumps(report, default=str), flush=True)
sys.exit(0 if report["status"] == "passed" else 1)

