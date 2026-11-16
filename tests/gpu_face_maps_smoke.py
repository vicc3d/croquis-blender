"""GPU depth-ID to resident marker maps and fill differential smoke."""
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
report = {"status": "failed", "suite": "gpu_face_maps",
          "scope": "native_depth_id_to_resident_face_maps_and_marker_fill"}
depth_pass = face_pass = paint_pass = None
resident = fill = framebuffer = None
reuse_framebuffer = None
actual_maps = actual_fill = expected_fill = index = zbuf = None

try:
    import gpu
    gpu.init()
    backend = str(gpu.platform.backend_type_get()).lower()
    report["gpu_storage_buffer_api"] = {
        "methods": sorted(name for name in dir(gpu.types.GPUStorageBuf)
                          if not name.startswith("_") and callable(getattr(gpu.types.GPUStorageBuf, name, None))),
        "update_doc": getattr(getattr(gpu.types.GPUStorageBuf, "update", None), "__doc__", None),
    }
    requested = os.getenv("CROQUIS_GPU_BACKEND")
    if requested and backend != requested:
        raise RuntimeError(f"GPU backend mismatch: requested {requested}, got {backend}")

    from croquis_blender.core import marker
    from croquis_blender import scene_view as scene_view_module
    from croquis_blender.core import presets
    from croquis_blender.rendering import RenderRequest
    from croquis_blender.rendering.gpu.depth import GpuDepthPass
    from croquis_blender.rendering.gpu.face_maps import GpuFaceMapPass
    from croquis_blender.rendering.gpu.paint import GpuPaintPass
    from croquis_blender.rendering.gpu.renderer import GpuRenderer

    class Vector:
        def __init__(self, values): self.values = values
        def x(self): return self.values[0]
        def y(self): return self.values[1]
        def z(self): return self.values[2]

    class Camera:
        perspective = False
        def forward(self): return Vector((0.0, 0.0, -1.0))

    tris = np.asarray([
        [[-0.92, -0.72, -0.20], [-0.08, -0.72, -0.20], [-0.50, 0.74, -0.20]],
        [[0.08, -0.72, 0.25], [0.92, -0.72, 0.25], [0.50, 0.74, 0.25]],
        [[-0.35, -0.25, -0.55], [0.40, -0.25, -0.55], [0.02, 0.50, -0.55]],
    ], dtype=np.float64)
    width, height = 96, 72
    light = np.asarray((0.3, 0.4, 0.8660254037844386), dtype=np.float64)
    light /= np.linalg.norm(light)
    style = marker.MarkerStyle(colour_mode="colour", offset=2, width=6, strength=0.9)
    depth_pass = GpuDepthPass()
    zbuf, index, depth_metrics = depth_pass.render(
        tris, np.eye(4), width, height, False, geometry_key=("face-map-smoke", width, height))
    if depth_pass.texture is None or depth_metrics.get("cpu_fallback"):
        raise AssertionError("face-map smoke requires the native GPU depth/ID attachment")

    expected_values, expected_planes, normals, plane_of = marker.face_values(
        index, tris, Camera(), light)
    lit = normals @ light
    face_values = np.where(lit > .45, 0, np.where(lit > -.05, 1, 2)).astype(np.float32)
    face_planes = np.asarray(plane_of, dtype=np.float32)
    face_colours = np.asarray([0.0, 1.0, 2.0], dtype=np.float32)
    face_tones = np.asarray([0.72, 0.48, 0.28], dtype=np.float32)
    face_pass = GpuFaceMapPass()
    resident = face_pass.render(depth_pass.texture, face_values, face_planes,
                                face_colours, face_tones)
    first_table_metrics = dict(face_pass.last_metrics)
    if (first_table_metrics.get("face_table_allocations") != 4
            or not first_table_metrics.get("output_texture_recreated")):
        raise AssertionError("first face-map render did not allocate the expected resources")
    original_table_ids = tuple(id(buffer) for buffer in face_pass._table_buffers)
    original_texture_id = id(resident)

    framebuffer = gpu.types.GPUFrameBuffer(color_slots=[resident])
    with framebuffer.bind():
        actual_maps = np.asarray(framebuffer.read_color(
            0, 0, width, height, 4, 0, "FLOAT"), dtype=np.float32).reshape(
                height, width, 4)[::-1].copy()
    visible = index >= 0
    values_match = np.array_equal(actual_maps[:, :, 0][visible],
                                  expected_values.astype(np.float32)[visible])
    planes_match = np.array_equal(actual_maps[:, :, 1][visible],
                                  expected_planes.astype(np.float32)[visible])
    expected_colours = np.where(visible, face_colours[np.clip(index, 0, None)], -1.0)
    expected_tones = np.where(visible, face_tones[np.clip(index, 0, None)], -1.0)
    colours_match = np.array_equal(actual_maps[:, :, 2], expected_colours)
    tones_match = np.array_equal(actual_maps[:, :, 3], expected_tones)
    background_match = np.all(actual_maps[~visible] == -1.0)
    if not (values_match and planes_match and colours_match and tones_match and background_match):
        raise AssertionError("resident maps differ from CPU marker face maps")

    base = np.full((height, width, 3), 255.0, dtype=np.float64)
    expected_fill = marker.paint(base, expected_values, expected_planes,
                                 np.zeros(max(1, len(face_planes))), style, 1.0,
                                 colour=expected_colours, tone=expected_tones) / 255.0
    paint_pass = GpuPaintPass()
    fill = paint_pass.render(expected_values, plane=expected_planes, angles=np.zeros(
        max(1, len(face_planes))), style=style, scale=1.0, medium="marker",
        colour=expected_colours, tone=expected_tones, resident_maps=resident)
    actual_fill = paint_pass.readback(fill)[:, :, :3]
    fill_error = np.abs(actual_fill - expected_fill)
    tolerance = 2.0 / 255.0
    if float(fill_error.max(initial=0.0)) > tolerance:
        raise AssertionError(f"resident marker fill max error {fill_error.max():.8g} exceeds {tolerance:.8g}")
    paint_metrics = dict(paint_pass.last_diagnostics)
    if paint_metrics.get("map_upload_bytes") != 0 or paint_metrics.get("resident_map_readback_bytes") != 0:
        raise AssertionError("resident paint path transferred a full-resolution map")
    if first_table_metrics.get("map_upload_bytes") != 0 or first_table_metrics.get("map_readback_bytes") != 0:
        raise AssertionError("face-map producer transferred a full-resolution map")

    # Change table contents without changing their active size. Blender 5.3's
    # GPUStorageBuf.update accepts a Buffer and preserves the allocated store;
    # this must reuse all four table buffers and the output texture.
    changed_colours = np.asarray([2.0, 0.0, 1.0], dtype=np.float32)
    changed_tones = np.asarray([0.22, 0.52, 0.82], dtype=np.float32)
    resident_reuse = face_pass.render(depth_pass.texture, face_values, face_planes,
                                      changed_colours, changed_tones)
    if resident_reuse is not resident or id(resident_reuse) != original_texture_id:
        raise AssertionError("same-size face map render recreated its output texture")
    if tuple(id(buffer) for buffer in face_pass._table_buffers) != original_table_ids:
        raise AssertionError("same-capacity face map render recreated a table buffer")
    reuse_framebuffer = gpu.types.GPUFrameBuffer(color_slots=[resident_reuse])
    with reuse_framebuffer.bind():
        changed_maps = np.asarray(reuse_framebuffer.read_color(
            0, 0, width, height, 4, 0, "FLOAT"), dtype=np.float32).reshape(
                height, width, 4)[::-1].copy()
    changed_expected_colours = np.where(visible, changed_colours[np.clip(index, 0, None)], -1.0)
    changed_expected_tones = np.where(visible, changed_tones[np.clip(index, 0, None)], -1.0)
    if (not np.array_equal(changed_maps[:, :, 2], changed_expected_colours)
            or not np.array_equal(changed_maps[:, :, 3], changed_expected_tones)):
        raise AssertionError("GPUStorageBuf.update did not refresh changed face-table contents")
    face_metrics = dict(face_pass.last_metrics)
    if (face_metrics.get("face_table_reuses") != 4
            or face_metrics.get("face_table_allocations") != 0
            or face_metrics.get("output_texture_recreated")):
        raise AssertionError("same-capacity face map render did not reuse all GPU resources")
    reuse_framebuffer = None
    framebuffer = None
    changed_maps = None
    resident_reuse = None
    face_pass.close()
    face_close_cleared = (not face_pass._table_buffers and not face_pass._table_uploads
                          and face_pass._table_capacity == 0 and face_pass._maps is None)
    if not face_close_cleared:
        raise AssertionError("GpuFaceMapPass.close did not release retained resources")

    # Exercise the selection gate through the real scene adapter and renderer.
    # BlenderView supplies material marker/tone arrays even for default faces;
    # the resident path must map those per-face tables too.
    scene = bpy.context.scene
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.mesh.primitive_cube_add(size=1.5, location=(0.0, 0.0, 0.0))
    bpy.ops.object.camera_add(location=(0.0, -4.0, 0.0), rotation=(np.pi / 2.0, 0.0, 0.0))
    scene.camera = bpy.context.object
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    graph = bpy.context.evaluated_depsgraph_get()
    camera = scene_view_module.camera_from_object(scene.camera, graph, scene)
    source = scene_view_module.BlenderView(bpy.context, graph, camera)
    settings = presets.apply_preset(presets.DEFAULTS, "colour_marker")
    settings.update(shadows=False, hatching=False, unfinished=False,
                    construction=False, ground=False, weight=0)
    renderer = GpuRenderer()
    shadow_fallback_pass = None
    contrast_fallback_pass = None
    try:
        _layers, _passes, integration_metrics = renderer.render(
            source, RenderRequest(width), settings)
        if not integration_metrics.get("resident_face_maps_used"):
            raise AssertionError("GpuRenderer did not select resident face maps for the eligible BlenderView")
        integration_paint = renderer.paint_pass.last_diagnostics
        if integration_paint.get("map_upload_bytes") != 0:
            raise AssertionError("GpuRenderer uploaded per-pixel face maps in the resident path")
        settings["shadows"] = True
        _shadow_layers, _shadow_passes, shadow_metrics = renderer.render(
            source, RenderRequest(width), settings)
        if shadow_metrics.get("resident_face_maps_used"):
            raise AssertionError("shadow rendering must remain on the conservative CPU face-map path")
        if _shadow_passes.get("face_value_plane_angle_maps") != "cpu_legacy":
            raise AssertionError("shadow case must report the CPU face-map fallback")
        shadow_fallback_pass = _shadow_passes.get("face_value_plane_angle_maps")
        settings.update(shadows=False, materials="contrast")
        _contrast_layers, _contrast_passes, contrast_metrics = renderer.render(
            source, RenderRequest(width), settings)
        if contrast_metrics.get("resident_face_maps_used"):
            raise AssertionError("contrast marker mode must keep the CPU face-map path")
        if _contrast_passes.get("face_value_plane_angle_maps") != "cpu_legacy":
            raise AssertionError("contrast marker mode must report the CPU face-map fallback")
        contrast_fallback_pass = _contrast_passes.get("face_value_plane_angle_maps")
    finally:
        _layers = _passes = _shadow_layers = _shadow_passes = None
        _contrast_layers = _contrast_passes = None
        renderer.close()

    report.update({"status": "passed", "backend": backend,
        "resolution": [width, height], "triangles": len(tris),
        "visible_pixels": int(visible.sum()), "values_exact": values_match,
        "planes_exact": planes_match, "colours_exact": colours_match,
        "tones_exact": tones_match, "background_exact": bool(background_match),
        "fill_max_abs_error": float(fill_error.max(initial=0.0)),
        "fill_mean_abs_error": float(fill_error.mean()),
        "fill_tolerance": tolerance, "depth_metrics": depth_metrics,
        "face_map_metrics": face_metrics, "paint_metrics": paint_metrics,
        "face_table_first_render": first_table_metrics,
        "face_table_reuse": {"reused_buffers": face_metrics.get("face_table_reuses"),
                              "capacity": face_metrics.get("face_table_capacity"),
                              "output_texture_recreated": face_metrics.get("output_texture_recreated"),
                              "close_cleared_resources": face_close_cleared},
        "renderer_integration": {"resident_face_maps_used": True,
                                  "map_upload_bytes": int(integration_paint.get("map_upload_bytes", -1)),
                                  "face_maps": integration_metrics.get("face_maps", {}),
                                  "shadow_fallback_face_map_pass": shadow_fallback_pass,
                                  "contrast_fallback_face_map_pass": contrast_fallback_pass},
        "passes": {"depth_id": "gpu_raster", "face_maps": "gpu_compute",
                   "marker_fill": "gpu_compute", "cpu_reference": "core.marker.face_values + core.marker.paint"}})
except Exception as exc:
    report["error"] = repr(exc)
    report["traceback"] = traceback.format_exc()
finally:
    resident = fill = framebuffer = reuse_framebuffer = None
    actual_maps = actual_fill = expected_fill = index = zbuf = None
    if paint_pass: paint_pass.close()
    if face_pass: face_pass.close()
    if depth_pass: depth_pass.close()
    gc.collect()
    (out / "gpu-face-maps-smoke.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("CROQUIS_GPU_FACE_MAP_RESULT=" + json.dumps(report, sort_keys=True))

sys.exit(0 if report["status"] == "passed" else 1)
