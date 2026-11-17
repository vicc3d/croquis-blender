"""Deterministic ~100k unique evaluated-triangle CPU baseline, 1920x1080."""
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
out = Path(os.environ["CROQUIS_TEST_OUT"])
out.mkdir(parents=True, exist_ok=True)
result = {"status": "failed", "suite": "performance_cpu_diagnostic",
          "scope": "100k_unique_triangles_cpu_colour_marker_1920x1080_no_gate",
          "resolution": [1920, 1080], "backend": "cpu", "timings_seconds": {}}
registered = False
try:
    import croquis_blender as croquis
    from croquis_blender import ops, scene_view
    from croquis_blender.core import drawing, strokes, visibility
    croquis.register()
    registered = True
    scene = bpy.context.scene
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
    scene.render.resolution_percentage = 100

    # A slightly uneven 224 x 224 grid creates 100,352 unique triangles
    # (no linked instances or shared evaluated object data).
    n = 224
    axis = np.linspace(-4.0, 4.0, n + 1, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis)
    zz = 0.18 * np.sin(xx * 1.7) * np.cos(yy * 1.3)
    verts = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel())).tolist()
    faces = []
    stride = n + 1
    for y in range(n):
        row = y * stride
        for x in range(n):
            a = row + x
            b, c, d = a + 1, a + stride, a + stride + 1
            faces.append((a, b, d))
            faces.append((a, d, c))
    mesh = bpy.data.meshes.new("Perf100k unique grid")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new("Perf100k unique surface", mesh)
    scene.collection.objects.link(obj)
    obj.data.materials.append(bpy.data.materials.new("Perf marker face"))
    bpy.ops.object.camera_add(location=(8.2, -10.5, 8.0))
    camera = bpy.context.object
    from mathutils import Vector
    camera.rotation_euler = (Vector((0, 0, 0)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    camera.data.lens = 52
    scene.camera = camera
    bpy.context.view_layer.update()
    settings = scene.croquis
    settings.processing_mode = "cpu"
    settings.preset = "colour_marker"
    settings.source = "camera"
    settings.size = "0"
    settings.custom_width = 1920
    settings.paper = "white"

    timings = result["timings_seconds"]
    def timed(name, fn):
        def wrapped(*args, **kwargs):
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                timings[name] = timings.get(name, 0.0) + (time.perf_counter() - start)
        return wrapped

    original_view = scene_view.BlenderView
    def capture(*args, **kwargs):
        start = time.perf_counter()
        try:
            return original_view(*args, **kwargs)
        finally:
            timings["capture_evaluated_geometry"] = time.perf_counter() - start
    scene_view.BlenderView = capture
    visibility.depth_buffer = timed("view_depth_id", visibility.depth_buffer)
    visibility.visible_lines = timed("visible_edges_and_samples", visibility.visible_lines)
    drawing.shade_maps = timed("shade_maps", drawing.shade_maps)
    drawing.fill_layer = timed("marker_fill", drawing.fill_layer)
    strokes.strokes_for = timed("stroke_generation", strokes.strokes_for)
    drawing.Layers.pixels = timed("final_pixels_raster_and_compose", drawing.Layers.pixels)

    start = time.perf_counter()
    layers, draw_elapsed = ops.draw(bpy.context, settings=settings, width=1920)
    timings["ops_draw_total"] = time.perf_counter() - start
    # Force the pixel conversion that draw() intentionally leaves to export.
    image = layers.pixels()
    result.update({"status": "passed", "actual_unique_triangles": int(len(mesh.polygons)),
                   "evaluated_triangles": int(len(mesh.polygons)),
                   "vertices": int(len(mesh.vertices)), "objects": 1, "instances": 1,
                   "output_shape": list(image.shape), "stroke_polygons": len(layers.strokes),
                   "ops_draw_reported_seconds": draw_elapsed,
                   "pixel_sha256": __import__("hashlib").sha256(image.tobytes()).hexdigest(),
                   "unattributed_draw_seconds": max(0.0, timings["ops_draw_total"] - sum(
                       v for k, v in timings.items() if k != "ops_draw_total")),
                   "metrics_note": "Instrumentation wraps the named CPU stage entry points; the residual includes other drawing/composition work."})
except Exception as exc:
    result["error"] = repr(exc)
    result["traceback"] = traceback.format_exc()
finally:
    try:
        if registered:
            croquis.unregister()
    except Exception:
        pass
    (out / "perf-cpu-100k.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("CROQUIS_PERF_CPU_100K_RESULT=" + json.dumps(result, sort_keys=True))

sys.exit(0 if result["status"] == "passed" else 1)
